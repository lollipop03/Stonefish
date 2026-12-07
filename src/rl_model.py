"""Lightweight Spatial-Bias Factorized Tactical Transformer (v2) for Arknights RL.

Designed for fast low-RAM CPU training across many real maps and diverse low-rarity operators:
- **Pre-Norm RMSNorm + Fused-QKV SDPA** (`SpatialEncoderBlock`) with **2D ALiBi distance bias**
  (`-softplus(slope_h) * dist(i, j)` over normalized map `(row, col)` coordinates of tiles and
  deployed units — only `n_heads` scalar parameters per layer, enabling zero-shot transfer across
  arbitrary grid dimensions!).
- **Low-Complexity & Economy-Aware Token Schema**:
    - `[CLS]` (`META_DIM = 16`): stage DP economy, LP, deploy limit, wave composition, progress,
      damage/heal coverage, estimated DP budget.
    - `TILE`  (`TILE_DIM = 17`): static geometry/threat/exposure/chokepoint + separated dynamic
      channels `(is_occupied, dmg_cov, heal_cov, ally_block)`.
    - `UNIT`  (`UNIT_DIM = 28`): combat stats + rarity, skill trigger type
      `(auto/passive, manual_infinite, manual_timed)`, fast-redeploy flag, dynamic DP affordability,
      and deployment coordinates.
    - `ENEMY` (`ENEMY_DIM = 12`): top unique wave threat profiles.
- **Factorized Autoregressive Pointer Policy with Exact Range-Projection Residuals**:
    1. `unit` in `[0..N_u]` (`N_u` = STOP deploying), gated by global stage/coverage context.
    2. `tile` in `[0..N_t)` combining pointer attention `dot(q(cls, unit), k(tile))` **plus** a
       unit-conditioned residual over exact per-tile range coverage (`PAIR_TILE_FEAT_DIM = 6`),
       so unseen low-star operators with arbitrary ranges generalize immediately to unseen maps.
    3. `dir`  in `[0..3]` combining `[h_cls, h_unit, h_tile]` with exact 4-direction coverage
       (`DIR_FEAT_DIM = 4`).
- **Multi-Pool Value Head (`V(s)`)**: pools `[h_cls, mean(h_tile), mean(h_unit), mean(h_enemy)]`
  for stable return estimation across 30+ heterogeneous maps.
- **Batched Lockstep Rollouts (`act_batch`)**: steps `B` environments per PyTorch call (~7x faster
  with `threads=1` on 1-core / 2-thread CPUs).

Presets:
  - `nano` : d=32, heads=2, layers=1, ff=64   (~22K params,  ~88 KB fp32)
  - `tiny` : d=48, heads=4, layers=2, ff=96   (~70K params, ~275 KB fp32)  [default]
  - `small`: d=64, heads=4, layers=2, ff=128  (~121K params, ~475 KB fp32)
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

META_DIM = 16
TILE_DIM = 17
UNIT_DIM = 28
ENEMY_DIM = 12
PAIR_TILE_FEAT_DIM = 6  # (max_danger, max_new_danger, max_route, max_heal_ally, tile_exposure, is_ground_route)
DIR_FEAT_DIM = 4        # (danger_cov, new_danger_cov, route_cov, ally_heal_cov)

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
    pair_tile_dim: int = PAIR_TILE_FEAT_DIM
    dir_feat_dim: int = DIR_FEAT_DIM
    spatial_bias: bool = True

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


class SpatialEncoderBlock(nn.Module):
    """Pre-Norm bidirectional Transformer encoder block with fused QKV, SDPA & 2D ALiBi bias."""

    def __init__(self, d_model: int, n_heads: int, dim_ff: int, *, use_spatial_bias: bool = True) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_spatial_bias = use_spatial_bias

        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        if use_spatial_bias:
            # Diverse initial distance decay slopes across heads (local + global heads)
            init_vals = torch.linspace(-1.5, 1.0, n_heads)
            self.raw_slopes = nn.Parameter(init_vals)
        else:
            self.register_parameter("raw_slopes", None)

        self.norm2 = RMSNorm(d_model)
        self.ff1 = nn.Linear(d_model, dim_ff, bias=False)
        self.ff2 = nn.Linear(dim_ff, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,           # (B, L) bool, True = keep
        dist_matrix: torch.Tensor | None = None,  # (B, L, L) float >= 0 (0 for non-spatial pairs)
    ) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, L, Dk)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if self.use_spatial_bias and self.raw_slopes is not None and dist_matrix is not None:
            slopes = F.softplus(self.raw_slopes).view(1, self.n_heads, 1, 1)
            attn_bias = -slopes * dist_matrix.unsqueeze(1)  # (B, H, L, L)
            attn_bias = attn_bias.masked_fill(~valid_mask[:, None, None, :], -1e9)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, dropout_p=0.0)
        else:
            attn_mask = valid_mask[:, None, None, :]
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0)

        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        x = x + self.out_proj(out)

        ff_h = F.gelu(self.ff1(self.norm2(x)))
        x = x + self.ff2(ff_h)
        return x


# Backwards-compatible alias
FastEncoderBlock = SpatialEncoderBlock


def _masked_logits(logits: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    return logits.masked_fill(~valid_mask, -1e9)


def _safe_categorical(logits: torch.Tensor, valid_mask: torch.Tensor) -> torch.distributions.Categorical:
    return torch.distributions.Categorical(logits=_masked_logits(logits, valid_mask))


def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mf = mask.float().unsqueeze(-1)
    denom = mf.sum(dim=1).clamp(min=1.0)
    return (x * mf).sum(dim=1) / denom


def _build_spatial_distances(
    tiles: torch.Tensor,       # (B, Nt, TILE_DIM) — cols 0,1 are (row_norm, col_norm)
    tile_valid: torch.Tensor,  # (B, Nt) bool
    units: torch.Tensor,       # (B, Nu, UNIT_DIM) — col 24 is is_deployed, cols 25,26 are (row_norm, col_norm)
    unit_valid: torch.Tensor,  # (B, Nu) bool
    num_enemies: int,
) -> torch.Tensor:
    """Compute pairwise normalized Euclidean distance `(B, L, L)` for spatial tokens only."""
    bsz, nt, _ = tiles.shape
    nu = units.shape[1]
    seq_len = 1 + nt + nu + num_enemies
    device = tiles.device
    dtype = tiles.dtype

    coords = torch.zeros((bsz, seq_len, 2), device=device, dtype=dtype)
    has_pos = torch.zeros((bsz, seq_len), device=device, dtype=torch.bool)

    coords[:, 1 : 1 + nt, :] = tiles[:, :, :2]
    has_pos[:, 1 : 1 + nt] = tile_valid

    dep_mask = unit_valid & (units[:, :, 24] > 0.5)
    coords[:, 1 + nt : 1 + nt + nu, :] = units[:, :, 25:27]
    has_pos[:, 1 + nt : 1 + nt + nu] = dep_mask

    diff = coords.unsqueeze(2) - coords.unsqueeze(1)  # (B, L, L, 2)
    dist = torch.sqrt(diff.pow(2).sum(dim=-1) + 1e-8)
    pair_spatial = has_pos.unsqueeze(2) & has_pos.unsqueeze(1)
    return torch.where(pair_spatial, dist, torch.zeros_like(dist))


class TacticalTransformer(nn.Module):
    """Minimal spatial-bias pointer-attention Actor-Critic Transformer (v2)."""

    def __init__(self, cfg: TransformerConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or TransformerConfig()
        d = self.cfg.d_model
        self.scale = 1.0 / math.sqrt(d)

        # Role-specific linear input projections + segment embedding
        self.meta_proj = nn.Linear(self.cfg.meta_dim, d)
        self.tile_proj = nn.Linear(self.cfg.tile_dim, d)
        self.unit_proj = nn.Linear(self.cfg.unit_dim, d)
        self.enemy_proj = nn.Linear(self.cfg.enemy_dim, d)
        self.segment_emb = nn.Embedding(NUM_SEGMENTS, d)
        self.in_norm = RMSNorm(d)

        # Bidirectional encoder stack with 2D ALiBi spatial distance bias
        self.blocks = nn.ModuleList(
            [
                SpatialEncoderBlock(
                    d, self.cfg.n_heads, self.cfg.dim_ff, use_spatial_bias=self.cfg.spatial_bias
                )
                for _ in range(self.cfg.n_layers)
            ]
        )
        self.out_norm = RMSNorm(d)

        # 1) Unit pointer head (+ learnable STOP conditioned on pooled stage state)
        self.unit_q = nn.Linear(d * 2, d, bias=False)
        self.unit_k = nn.Linear(d, d, bias=False)
        self.stop_head = nn.Linear(d * 2, 1)

        # 2) Tile pointer head + unit-conditioned pairwise range-coverage residual
        self.tile_q = nn.Linear(d * 2, d, bias=False)
        self.tile_k = nn.Linear(d, d, bias=False)
        self.pair_gate = nn.Linear(d, self.cfg.pair_tile_dim)

        # 3) Facing direction head (4 dirs) conditioned on [h_cls, h_unit, h_tile] + 4-dir coverage
        self.dir_ctx = nn.Linear(d * 3, d)
        self.dir_feat_proj = nn.Linear(self.cfg.dir_feat_dim, d)
        self.dir_score = nn.Linear(d, 1)

        # 4) Multi-pool Value head over [h_cls, mean(h_tile), mean(h_unit), mean(h_enemy)]
        self.value_head = nn.Sequential(
            nn.Linear(d * 4, d),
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
        # Small initial STOP negative bias so early rollouts actually explore deploying units
        nn.init.orthogonal_(self.stop_head.weight, gain=0.15)
        nn.init.constant_(self.stop_head.bias, -0.6)
        # Mild positive prior on new danger coverage (col 1) & heal ally coverage (col 3)
        nn.init.orthogonal_(self.pair_gate.weight, gain=0.15)
        with torch.no_grad():
            self.pair_gate.bias.zero_()
            if self.cfg.pair_tile_dim >= 4:
                self.pair_gate.bias[0] = 0.25
                self.pair_gate.bias[1] = 0.60
                self.pair_gate.bias[2] = 0.15
                self.pair_gate.bias[3] = 0.35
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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(h_cls, h_tile, h_unit, h_ctx, value)`."""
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

        dist = (
            _build_spatial_distances(tiles, tile_valid, units, unit_valid, ne)
            if self.cfg.spatial_bias
            else None
        )
        for blk in self.blocks:
            seq = blk(seq, full_valid, dist)
        seq = self.out_norm(seq)

        out_cls = seq[:, 0, :]
        out_tile = seq[:, 1 : 1 + nt, :]
        out_unit = seq[:, 1 + nt : 1 + nt + nu, :]
        out_enemy = seq[:, 1 + nt + nu :, :]

        pool_tile = _masked_mean(out_tile, tile_valid)
        pool_unit = _masked_mean(out_unit, unit_valid)
        pool_enemy = _masked_mean(out_enemy, enemy_valid)

        h_ctx = torch.cat([out_cls, pool_enemy], dim=-1)  # (B, 2d)
        val_in = torch.cat([out_cls, pool_tile, pool_unit, pool_enemy], dim=-1)  # (B, 4d)
        value = self.value_head(val_in).squeeze(-1)
        return out_cls, out_tile, out_unit, h_ctx, value

    def unit_logits(self, h_ctx: torch.Tensor, h_unit: torch.Tensor) -> torch.Tensor:
        """Return `(B, Nu + 1)` logits where index `Nu` is STOP."""
        q = self.unit_q(h_ctx)  # (B, d)
        k = self.unit_k(h_unit)  # (B, Nu, d)
        scores = torch.einsum("bd,bnd->bn", q, k) * self.scale
        stop_score = self.stop_head(h_ctx)  # (B, 1)
        return torch.cat([scores, stop_score], dim=-1)

    def tile_logits(
        self,
        h_cls: torch.Tensor,            # (B, d)
        h_unit_sel: torch.Tensor,       # (B, d)
        h_tile: torch.Tensor,           # (B, Nt, d)
        tile_pair_feats: torch.Tensor,  # (B, Nt, PAIR_TILE_FEAT_DIM)
    ) -> torch.Tensor:
        """Return `(B, Nt)` pointer logits + unit-gated exact range-coverage residual."""
        q = self.tile_q(torch.cat([h_cls, h_unit_sel], dim=-1))
        k = self.tile_k(h_tile)
        ptr = torch.einsum("bd,btd->bt", q, k) * self.scale
        pair_w = self.pair_gate(h_unit_sel)  # (B, Fp)
        pair_bias = torch.einsum("bf,btf->bt", pair_w, tile_pair_feats)
        return ptr + pair_bias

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
    def act_batch(
        self,
        obs_list: list[dict[str, torch.Tensor]],
        pair_feat_fns: list[Callable[[int], torch.Tensor]],
        dir_feat_fns: list[Callable[[int, int], torch.Tensor]],
        *,
        deterministic: bool = False,
    ) -> list[tuple[int, int, int, float, float, torch.Tensor, torch.Tensor]]:
        """Select actions for a batch of `B` active environments in one encoder forward pass.

        Returns per-env `(unit_idx, tile_idx, dir_idx, log_prob, value, tile_pair_feats[Nt,Fp], dir_feats[4,Fd])`.
        """
        bsz = len(obs_list)
        meta = torch.stack([o["meta"] for o in obs_list])
        tiles = torch.stack([o["tiles"] for o in obs_list])
        tile_valid = torch.stack([o["tile_valid"] for o in obs_list])
        units = torch.stack([o["units"] for o in obs_list])
        unit_valid = torch.stack([o["unit_valid"] for o in obs_list])
        enemies = torch.stack([o["enemies"] for o in obs_list])
        enemy_valid = torch.stack([o["enemy_valid"] for o in obs_list])
        u_mask = torch.stack([o["unit_action_mask"] for o in obs_list])

        nt = tiles.size(1)
        nu = units.size(1)
        h_cls, h_tile, h_unit, h_ctx, values = self.encode(
            meta, tiles, tile_valid, units, unit_valid, enemies, enemy_valid
        )

        u_logits = self.unit_logits(h_ctx, h_unit)
        u_dist = _safe_categorical(u_logits, u_mask)
        if deterministic:
            u_t = _masked_logits(u_logits, u_mask).argmax(dim=-1)
        else:
            u_t = u_dist.sample()
        lp = u_dist.log_prob(u_t)

        u_list = u_t.tolist()
        lp_list = lp.tolist()
        val_list = values.tolist()

        zero_pf = torch.zeros((nt, self.cfg.pair_tile_dim), dtype=torch.float32)
        zero_df = torch.zeros((NUM_DIRS, self.cfg.dir_feat_dim), dtype=torch.float32)
        results: list[tuple[int, int, int, float, float, torch.Tensor, torch.Tensor]] = [
            (u_list[i], 0, 0, float(lp_list[i]), float(val_list[i]), zero_pf, zero_df)
            for i in range(bsz)
        ]

        dep_indices = [i for i, ui in enumerate(u_list) if ui < nu]
        if not dep_indices:
            return results

        dep_t = torch.tensor(dep_indices, dtype=torch.long)
        sel_u = torch.tensor([u_list[i] for i in dep_indices], dtype=torch.long)
        h_cls_d = h_cls[dep_t]
        h_tile_d = h_tile[dep_t]
        h_u_d = h_unit[dep_t, sel_u]
        t_mask_d = torch.stack([obs_list[i]["tile_action_mask"][u_list[i]] for i in dep_indices])
        pf_list = [pair_feat_fns[i](u_list[i]) for i in dep_indices]
        pf_d = torch.stack(pf_list)

        t_logits = self.tile_logits(h_cls_d, h_u_d, h_tile_d, pf_d)
        t_dist = _safe_categorical(t_logits, t_mask_d)
        if deterministic:
            t_t = _masked_logits(t_logits, t_mask_d).argmax(dim=-1)
        else:
            t_t = t_dist.sample()
        t_lp = t_dist.log_prob(t_t).tolist()
        t_list = t_t.tolist()

        df_list = [dir_feat_fns[env_i](u_list[env_i], ti) for env_i, ti in zip(dep_indices, t_list)]
        df_d = torch.stack(df_list)
        h_t_d = h_tile_d[torch.arange(len(dep_indices)), t_t]
        d_logits = self.dir_logits(h_cls_d, h_u_d, h_t_d, df_d)
        d_dist = torch.distributions.Categorical(logits=d_logits)
        if deterministic:
            d_t = d_logits.argmax(dim=-1)
        else:
            d_t = d_dist.sample()
        d_lp = d_dist.log_prob(d_t).tolist()
        d_list = d_t.tolist()

        for k, env_i in enumerate(dep_indices):
            total_lp = float(lp_list[env_i]) + float(t_lp[k]) + float(d_lp[k])
            results[env_i] = (
                u_list[env_i],
                int(t_list[k]),
                int(d_list[k]),
                total_lp,
                float(val_list[env_i]),
                pf_list[k],
                df_list[k],
            )
        return results

    @torch.inference_mode()
    def act(
        self,
        obs: dict[str, torch.Tensor],
        pair_feat_fn: Callable[[int], torch.Tensor],
        dir_feat_fn: Callable[[int, int], torch.Tensor],
        *,
        deterministic: bool = False,
    ) -> tuple[int, int, int, float, float, torch.Tensor, torch.Tensor]:
        """Single-environment convenience wrapper over `act_batch`."""
        return self.act_batch([obs], [pair_feat_fn], [dir_feat_fn], deterministic=deterministic)[0]

    def evaluate_actions(
        self,
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute `(log_prob, entropy, value)` for a padded minibatch of rollout transitions."""
        h_cls, h_tile, h_unit, h_ctx, value = self.encode(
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

        u_logits = self.unit_logits(h_ctx, h_unit)
        u_dist = _safe_categorical(u_logits, batch["unit_action_mask"])
        log_prob = u_dist.log_prob(u_act)
        entropy = u_dist.entropy()

        if bool(is_deploy.any().item()):
            safe_u = u_act.clamp(max=max(0, nu - 1))
            h_u = h_unit[b_idx, safe_u]
            t_mask = batch["tile_action_mask"]
            fallback = torch.zeros_like(t_mask)
            fallback[:, 0] = True
            safe_t_mask = torch.where(is_deploy.unsqueeze(-1), t_mask, fallback)

            t_logits = self.tile_logits(h_cls, h_u, h_tile, batch["tile_pair_feats"])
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
            "format": "stonefish-rl-transformer-v2",
            "config": asdict(self.cfg),
            "state_dict": self.state_dict(),
        }
        if extra:
            payload["extra"] = extra
        torch.save(payload, path)

    @classmethod
    def load_checkpoint(cls, path: Path) -> tuple["TacticalTransformer", dict[str, Any]]:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        fmt = ckpt.get("format", "")
        if fmt != "stonefish-rl-transformer-v2":
            raise ValueError(
                f"Incompatible checkpoint format '{fmt}' (expected 'stonefish-rl-transformer-v2'). Retrain with the revised model."
            )
        cfg = TransformerConfig(**ckpt["config"])
        model = cls(cfg)
        model.load_state_dict(ckpt["state_dict"])
        return model, dict(ckpt.get("extra") or {})
