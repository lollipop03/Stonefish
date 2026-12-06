"""Minimal, CPU-friendly Factorized Tactical Transformer for Arknights RL.

Architecture tailored for low-RAM CPU hosts (e.g. 2 vCPU AVX2, <1 GiB RAM):
- Follows the fused-QKV SDPA + segment-embedding + dual policy/value pattern
  with Pre-Norm RMSNorm for minimal memory & fast float32 CPU math.
- Token sequence: `[CLS] + TILE[0..N_t) + UNIT[0..N_u) + ENEMY[0..N_e)`
  (~45-85 tokens total; bidirectional self-attention across map, roster & waves).
- Autoregressive factorized pointer policy with exact legal masking:
    1. `unit`  in `[0..N_u]` (`N_u` = STOP deploying)
    2. `tile`  in `[0..N_t)` conditioned on chosen unit embedding (masked to legal empty tiles)
    3. `dir`   in `[0..3]`   conditioned on `[h_cls, h_unit, h_tile]` + 4-dir coverage features
- Scalar state value head `V(s)` from `[CLS]`.

Presets:
  - `nano` : d=32, heads=2, layers=1, ff=64   (~13K params,  ~52 KB fp32)
  - `tiny` : d=48, heads=4, layers=2, ff=96   (~44K params, ~176 KB fp32)  [default]
  - `small`: d=64, heads=4, layers=2, ff=128  (~77K params, ~308 KB fp32)
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

META_DIM = 14
TILE_DIM = 14
UNIT_DIM = 22
ENEMY_DIM = 12
DIR_FEAT_DIM = 4  # (danger_cov, new_danger_cov, route_cov, ally_heal_cov) per direction

NUM_SEGMENTS = 4  # 0=CLS, 1=TILE, 2=UNIT, 3=ENEMY
NUM_DIRS = 4

MODEL_PRESETS: dict[str, dict[str, int]] = {
    "nano": {"d_model": 32, "n_heads": 2, "n_layers": 1, "dim_ff": 64},
    "tiny": {"d_model": 48, "n_heads": 4, "n_layers": 2, "dim_ff": 96},
    "small": {"d_model": 64, "n_heads": 4, "n_layers": 2, "dim_ff": 128},
}


@dataclass(frozen=True)
class TransformerConfig:
    d_model: int = 48
    n_heads: int = 4
    n_layers: int = 2
    dim_ff: int = 96
    meta_dim: int = META_DIM
    tile_dim: int = TILE_DIM
    unit_dim: int = UNIT_DIM
    enemy_dim: int = ENEMY_DIM
    dir_feat_dim: int = DIR_FEAT_DIM

    @classmethod
    def from_preset(cls, preset: str = "tiny", **overrides: Any) -> "TransformerConfig":
        if preset not in MODEL_PRESETS:
            raise ValueError(f"Unknown preset '{preset}'. Choose from {sorted(MODEL_PRESETS)}.")
        params = dict(MODEL_PRESETS[preset])
        for k, v in overrides.items():
            if v is not None:
                params[k] = v
        return cls(**params)


class RMSNorm(nn.Module):
    """Lightweight Root-Mean-Square Layer Normalization (fewer ops than LayerNorm on CPU)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * inv_rms * self.weight


class FastEncoderBlock(nn.Module):
    """Pre-Norm bidirectional Transformer encoder block using fused QKV and PyTorch SDPA."""

    def __init__(self, d_model: int, n_heads: int, dim_ff: int) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = RMSNorm(d_model)
        self.ff1 = nn.Linear(d_model, dim_ff, bias=False)
        self.ff2 = nn.Linear(dim_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        """`valid_mask`: bool `(B, L)` where True means keep/attend."""
        bsz, seq_len, dim = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_mask = valid_mask[:, None, None, :] if valid_mask is not None else None
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        x = x + self.out_proj(out)

        ff_h = F.gelu(self.ff1(self.norm2(x)))
        x = x + self.ff2(ff_h)
        return x


def _masked_logits(logits: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    return logits.masked_fill(~valid_mask, -1e9)


def _safe_categorical(logits: torch.Tensor, valid_mask: torch.Tensor) -> torch.distributions.Categorical:
    masked = _masked_logits(logits, valid_mask)
    return torch.distributions.Categorical(logits=masked)


class TacticalTransformer(nn.Module):
    """Minimal pointer-attention Actor-Critic Transformer for sequential Arknights deployment."""

    def __init__(self, cfg: TransformerConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or TransformerConfig()
        d = self.cfg.d_model

        # Role-specific linear input projections + segment embedding
        self.meta_proj = nn.Linear(self.cfg.meta_dim, d)
        self.tile_proj = nn.Linear(self.cfg.tile_dim, d)
        self.unit_proj = nn.Linear(self.cfg.unit_dim, d)
        self.enemy_proj = nn.Linear(self.cfg.enemy_dim, d)
        self.segment_emb = nn.Embedding(NUM_SEGMENTS, d)
        self.in_norm = RMSNorm(d)

        # Shared bidirectional encoder backbone
        self.blocks = nn.ModuleList(
            [FastEncoderBlock(d, self.cfg.n_heads, self.cfg.dim_ff) for _ in range(self.cfg.n_layers)]
        )
        self.out_norm = RMSNorm(d)

        # 1) Unit pointer head (+ learnable STOP key)
        self.unit_q = nn.Linear(d, d, bias=False)
        self.unit_k = nn.Linear(d, d, bias=False)
        self.stop_key = nn.Parameter(torch.zeros(d))
        self.stop_bias = nn.Parameter(torch.tensor(-0.4))  # Mildly prefer deploying before stopping

        # 2) Tile pointer head conditioned on chosen unit + global [CLS]
        self.tile_q = nn.Linear(d * 2, d, bias=False)
        self.tile_k = nn.Linear(d, d, bias=False)
        # Residual bias from unit-tile affinity (learned on [tile_danger, tile_exposure])
        self.scale = 1.0 / math.sqrt(d)

        # 3) Facing direction head (4 dirs) conditioned on [h_cls, h_unit, h_tile] + exact 4-dir coverage
        self.dir_ctx = nn.Linear(d * 3, d)
        self.dir_feat_proj = nn.Linear(self.cfg.dir_feat_dim, d)
        self.dir_score = nn.Linear(d, 1)

        # 4) Value head on [CLS]
        self.value_head = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Linear(d, 1),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.orthogonal_(mod.weight, gain=math.sqrt(2.0) * 0.6)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)
        # Small output init for value & dir heads stabilizes early PPO updates
        last_val = self.value_head[-1]
        assert isinstance(last_val, nn.Linear)
        nn.init.orthogonal_(last_val.weight, gain=0.1)
        nn.init.zeros_(last_val.bias)
        nn.init.orthogonal_(self.dir_score.weight, gain=0.2)
        nn.init.zeros_(self.dir_score.bias)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def encode(
        self,
        meta: torch.Tensor,         # (B, META_DIM)
        tiles: torch.Tensor,        # (B, Nt, TILE_DIM)
        tile_valid: torch.Tensor,   # (B, Nt) bool
        units: torch.Tensor,        # (B, Nu, UNIT_DIM)
        unit_valid: torch.Tensor,   # (B, Nu) bool
        enemies: torch.Tensor,      # (B, Ne, ENEMY_DIM)
        enemy_valid: torch.Tensor,  # (B, Ne) bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = meta.size(0)
        nt = tiles.size(1)
        nu = units.size(1)
        ne = enemies.size(1)
        seg = self.segment_emb.weight  # (4, d)

        h_cls = self.meta_proj(meta).unsqueeze(1) + seg[0]
        h_tile = self.tile_proj(tiles) + seg[1]
        h_unit = self.unit_proj(units) + seg[2]
        h_enemy = self.enemy_proj(enemies) + seg[3]

        seq = self.in_norm(torch.cat([h_cls, h_tile, h_unit, h_enemy], dim=1))
        cls_valid = torch.ones((bsz, 1), dtype=torch.bool, device=meta.device)
        full_valid = torch.cat([cls_valid, tile_valid, unit_valid, enemy_valid], dim=1)

        for blk in self.blocks:
            seq = blk(seq, valid_mask=full_valid)
        seq = self.out_norm(seq)

        out_cls = seq[:, 0, :]
        out_tile = seq[:, 1 : 1 + nt, :]
        out_unit = seq[:, 1 + nt : 1 + nt + nu, :]
        value = self.value_head(out_cls).squeeze(-1)
        return out_cls, out_tile, out_unit, value

    def unit_logits(self, h_cls: torch.Tensor, h_unit: torch.Tensor) -> torch.Tensor:
        """Return `(B, Nu + 1)` logits where index `Nu` is STOP."""
        q = self.unit_q(h_cls)  # (B, d)
        k = self.unit_k(h_unit)  # (B, Nu, d)
        scores = torch.einsum("bd,bnd->bn", q, k) * self.scale
        stop_score = (q @ self.stop_key) * self.scale + self.stop_bias
        return torch.cat([scores, stop_score.unsqueeze(-1)], dim=-1)

    def tile_logits(
        self,
        h_cls: torch.Tensor,    # (B, d)
        h_unit_sel: torch.Tensor,  # (B, d)
        h_tile: torch.Tensor,   # (B, Nt, d)
    ) -> torch.Tensor:
        """Return `(B, Nt)` pointer logits over deployable tiles for the chosen unit."""
        q = self.tile_q(torch.cat([h_cls, h_unit_sel], dim=-1))
        k = self.tile_k(h_tile)
        return torch.einsum("bd,btd->bt", q, k) * self.scale

    def dir_logits(
        self,
        h_cls: torch.Tensor,       # (B, d)
        h_unit_sel: torch.Tensor,  # (B, d)
        h_tile_sel: torch.Tensor,  # (B, d)
        dir_feats: torch.Tensor,   # (B, 4, DIR_FEAT_DIM)
    ) -> torch.Tensor:
        """Return `(B, 4)` facing direction logits combining context and exact 4-dir coverage."""
        ctx = self.dir_ctx(torch.cat([h_cls, h_unit_sel, h_tile_sel], dim=-1)).unsqueeze(1)
        df = self.dir_feat_proj(dir_feats)
        return self.dir_score(F.gelu(ctx + df)).squeeze(-1)

    @torch.inference_mode()
    def act(
        self,
        obs: dict[str, torch.Tensor],
        dir_feat_fn: Any,
        *,
        deterministic: bool = False,
    ) -> tuple[int, int, int, float, float, torch.Tensor]:
        """Select `(unit_idx, tile_idx, dir_idx, log_prob, value, dir_feats[4,F])` for a single state (`B=1`).

        `unit_idx == Nu` represents STOP.
        """
        h_cls, h_tile, h_unit, value = self.encode(
            obs["meta"].unsqueeze(0),
            obs["tiles"].unsqueeze(0),
            obs["tile_valid"].unsqueeze(0),
            obs["units"].unsqueeze(0),
            obs["unit_valid"].unsqueeze(0),
            obs["enemies"].unsqueeze(0),
            obs["enemy_valid"].unsqueeze(0),
        )
        nu = obs["units"].size(0)
        u_mask = obs["unit_action_mask"].unsqueeze(0)  # (1, Nu + 1)
        u_logits = self.unit_logits(h_cls, h_unit)
        u_dist = _safe_categorical(u_logits, u_mask)
        if deterministic:
            u_idx = int(_masked_logits(u_logits, u_mask).argmax(dim=-1).item())
            u_t = torch.tensor([u_idx], dtype=torch.long)
        else:
            u_t = u_dist.sample()
            u_idx = int(u_t.item())
        lp = float(u_dist.log_prob(u_t).item())

        if u_idx == nu:
            zero_df = torch.zeros((NUM_DIRS, self.cfg.dir_feat_dim), dtype=torch.float32)
            return nu, 0, 0, lp, float(value.item()), zero_df

        h_u = h_unit[:, u_idx, :]  # (1, d)
        t_mask = obs["tile_action_mask"][u_idx].unsqueeze(0)  # (1, Nt)
        t_logits = self.tile_logits(h_cls, h_u, h_tile)
        t_dist = _safe_categorical(t_logits, t_mask)
        if deterministic:
            t_idx = int(_masked_logits(t_logits, t_mask).argmax(dim=-1).item())
            t_t = torch.tensor([t_idx], dtype=torch.long)
        else:
            t_t = t_dist.sample()
            t_idx = int(t_t.item())
        lp += float(t_dist.log_prob(t_t).item())

        df = dir_feat_fn(u_idx, t_idx)  # (4, DIR_FEAT_DIM) float32 tensor
        h_t = h_tile[:, t_idx, :]
        d_logits = self.dir_logits(h_cls, h_u, h_t, df.unsqueeze(0))
        d_dist = torch.distributions.Categorical(logits=d_logits)
        if deterministic:
            d_idx = int(d_logits.argmax(dim=-1).item())
            d_t = torch.tensor([d_idx], dtype=torch.long)
        else:
            d_t = d_dist.sample()
            d_idx = int(d_t.item())
        lp += float(d_dist.log_prob(d_t).item())

        return u_idx, t_idx, d_idx, lp, float(value.item()), df

    def evaluate_actions(
        self,
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute `(log_prob, entropy, value)` for a padded minibatch of rollout transitions."""
        h_cls, h_tile, h_unit, value = self.encode(
            batch["meta"],
            batch["tiles"],
            batch["tile_valid"],
            batch["units"],
            batch["unit_valid"],
            batch["enemies"],
            batch["enemy_valid"],
        )
        bsz = h_cls.size(0)
        nu = h_unit.size(1)
        b_idx = torch.arange(bsz, device=h_cls.device)

        u_act = batch["u_act"]  # (B,) in [0..Nu]
        t_act = batch["t_act"]  # (B,) in [0..Nt)
        d_act = batch["d_act"]  # (B,) in [0..3]
        is_deploy = u_act < nu

        u_logits = self.unit_logits(h_cls, h_unit)
        u_dist = _safe_categorical(u_logits, batch["unit_action_mask"])
        log_prob = u_dist.log_prob(u_act)
        entropy = u_dist.entropy()

        if bool(is_deploy.any().item()):
            safe_u = u_act.clamp(max=max(0, nu - 1))
            h_u = h_unit[b_idx, safe_u]  # (B, d)
            t_mask = batch["tile_action_mask"]  # (B, Nt) for selected unit
            # Guarantee non-empty mask on STOP rows so Categorical never produces NaN
            fallback = torch.zeros_like(t_mask)
            fallback[:, 0] = True
            safe_t_mask = torch.where(is_deploy.unsqueeze(-1), t_mask, fallback)

            t_logits = self.tile_logits(h_cls, h_u, h_tile)
            t_dist = _safe_categorical(t_logits, safe_t_mask)
            h_t = h_tile[b_idx, t_act]
            d_logits = self.dir_logits(h_cls, h_u, h_t, batch["dir_feats"])
            d_dist = torch.distributions.Categorical(logits=d_logits)

            dep_f = is_deploy.float()
            log_prob = log_prob + dep_f * (t_dist.log_prob(t_act) + d_dist.log_prob(d_act))
            entropy = entropy + dep_f * (t_dist.entropy() + d_dist.entropy())

        return log_prob, entropy, value

    def save_checkpoint(self, path: Path, extra: dict[str, Any] | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "format": "stonefish-rl-transformer-v1",
            "config": asdict(self.cfg),
            "state_dict": self.state_dict(),
        }
        if extra:
            payload["extra"] = extra
        torch.save(payload, path)

    @classmethod
    def load_checkpoint(cls, path: Path) -> tuple["TacticalTransformer", dict[str, Any]]:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        cfg = TransformerConfig(**ckpt["config"])
        model = cls(cfg)
        model.load_state_dict(ckpt["state_dict"])
        return model, dict(ckpt.get("extra") or {})
