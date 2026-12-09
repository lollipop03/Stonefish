"""Lightweight Real-Time Spatial-Bias Tactical Transformer (v3) for Arknights RL.

Decides live timing for ALL core Arknights player controls with ZERO operator-ID embeddings
(generalizing flexibly across arbitrary limited `<= 4★` rosters, unseen maps, and future 5–6★ fine-tuning):
  - **Primary factorized action (`3 * Nu + 2` masked logits):**
      - `[0 .. Nu)`        : `DEPLOY(u)` (initial deploy OR redeploy after respawn cooldown) -> `tile` -> `dir`
      - `[Nu .. 2*Nu)`     : `SKILL(u)`  (activate manual skill RIGHT NOW when SP is full)
      - `[2*Nu .. 3*Nu)`   : `RETREAT(u)` (voluntary tactical retreat: DP refund + save 3★ from ally death!)
      - `3 * Nu`           : `WAIT`      (advance live battle to the next tactical event/window)
      - `3 * Nu + 1`       : `HOLD`      (hands-free AFK finish to battle end)
  - **SpatialEncoderBlock**: Pre-Norm `RMSNorm` + fused-QKV PyTorch SDPA + **2D ALiBi distance bias**
    (`-softplus(slope_h) * dist(i, j)` over normalized map `(row, col)` of tiles and deployed units),
    supporting both `gelu` and `swiglu` FFNs.
  - **Dual Critic (`V(s)` + auxiliary `P(3★ | s)` head)** to strongly sharpen encoder representations
    around preserving 0-leak / 0-death 3★ clears.

Presets:
  - `nano` : d=32, heads=2, layers=1, ff=64
  - `micro`: d=40, heads=4, layers=2, ff=80
  - `tiny` : d=48, heads=4, layers=2, ff=96  [default]
  - `small`: d=64, heads=4, layers=2, ff=128
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

META_DIM = 30             # 12 static + 12 live C++ meta_dyn + 4 coverage/progress + 2 DP-regen flags
TILE_DIM = 26             # 13 static + 11 live C++ tile_dyn + 2 early-arrival / early-30s rush urgency
UNIT_STATIC_DIM = 24
UNIT_DYN_DIM = 20
UNIT_DIM = UNIT_STATIC_DIM + UNIT_DYN_DIM  # 44
ENEMY_DIM = 22            # 12 static + 4 live C++ enemy_dyn + 4 wave timing/lane + 2 live ETA/surge
PAIR_TILE_FEAT_DIM = 12   # +4 hard-map role-match: (dmg_match, anti_air_match, elite_cov, sustain_tile)
DIR_FEAT_DIM = 9          # +3 hard-map role-match: (dmg_match, anti_air_match, elite_cov)

# Canonical column indices inside UNIT token (avoid magic numbers across env/model)
UNIT_COL_DP_GEN = 15
UNIT_COL_IS_INF = 20
UNIT_COL_REFUND_RATIO = 23
UNIT_COL_IS_READY = UNIT_STATIC_DIM + 0
UNIT_COL_IS_DEPLOYED = UNIT_STATIC_DIM + 1
UNIT_COL_IS_COOLDOWN = UNIT_STATIC_DIM + 2
UNIT_COL_HP_RATIO = UNIT_STATIC_DIM + 6
UNIT_COL_RECENT_DMG = UNIT_STATIC_DIM + 7
UNIT_COL_SKILL_READY = UNIT_STATIC_DIM + 9
UNIT_COL_ENEMIES_IN_RNG = UNIT_STATIC_DIM + 12
UNIT_COL_HP_IN_RNG = UNIT_STATIC_DIM + 13
UNIT_COL_INJURED_IN_RNG = UNIT_STATIC_DIM + 14
UNIT_COL_DEP_ROW = UNIT_STATIC_DIM + 15
UNIT_COL_DEP_COL = UNIT_STATIC_DIM + 16
UNIT_COL_DEP_DIR = UNIT_STATIC_DIM + 17
UNIT_COL_DEP_COUNT = UNIT_STATIC_DIM + 18
UNIT_COL_TIME_ON_FIELD = UNIT_STATIC_DIM + 19

META_COL_ACTIVE_FRAC = 12 + 6  # active_deploy_used / char_limit

NUM_SEGMENTS = 4  # 0=CLS, 1=TILE, 2=UNIT, 3=ENEMY
NUM_DIRS = 4
CHECKPOINT_FORMAT = "stonefish-rl-transformer-v3"

MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "nano": {"d_model": 32, "n_heads": 2, "n_layers": 1, "dim_ff": 64},
    "micro": {"d_model": 40, "n_heads": 4, "n_layers": 2, "dim_ff": 80},
    "tiny": {"d_model": 48, "n_heads": 4, "n_layers": 2, "dim_ff": 96},
    "small": {"d_model": 64, "n_heads": 4, "n_layers": 2, "dim_ff": 128},
    "medium": {"d_model": 80, "n_heads": 4, "n_layers": 3, "dim_ff": 160},
    "large": {"d_model": 96, "n_heads": 6, "n_layers": 3, "dim_ff": 192},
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
    enemy_spatial_bias: bool = False  # If True, assign enemy tokens their spawn (row, col) in 2D ALiBi
    ffn_type: str = "gelu"  # "gelu" | "swiglu"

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
    """Lightweight Root-Mean-Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * inv_rms * self.weight


class SpatialEncoderBlock(nn.Module):
    """Pre-Norm bidirectional Transformer block with fused QKV, SDPA & 2D ALiBi distance bias."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dim_ff: int,
        *,
        use_spatial_bias: bool = True,
        ffn_type: str = "gelu",
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_spatial_bias = use_spatial_bias
        self.ffn_type = ffn_type

        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        if use_spatial_bias:
            self.raw_slopes = nn.Parameter(torch.linspace(-1.5, 1.0, n_heads))
        else:
            self.register_parameter("raw_slopes", None)

        self.norm2 = RMSNorm(d_model)
        if ffn_type == "swiglu":
            # Keep param count comparable to standard 2-matrix GELU FFN (~2/3 width)
            hid = max(16, int(round(dim_ff * 2.0 / 3.0 / 8.0)) * 8)
            self.ff1 = nn.Linear(d_model, hid * 2, bias=False)
            self.ff2 = nn.Linear(hid, d_model, bias=False)
        else:
            self.ff1 = nn.Linear(d_model, dim_ff, bias=False)
            self.ff2 = nn.Linear(dim_ff, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,                 # (B, L) bool
        dist_matrix: torch.Tensor | None = None,  # (B, L, L) float >= 0
    ) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if self.use_spatial_bias and self.raw_slopes is not None and dist_matrix is not None:
            slopes = F.softplus(self.raw_slopes).view(1, self.n_heads, 1, 1)
            attn_bias = (-slopes) * dist_matrix.unsqueeze(1)
            attn_bias = attn_bias.masked_fill(~valid_mask[:, None, None, :], -1e9)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, dropout_p=0.0)
        else:
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=valid_mask[:, None, None, :], dropout_p=0.0
            )

        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        x = x + self.out_proj(out)

        nh = self.norm2(x)
        if self.ffn_type == "swiglu":
            a, b = self.ff1(nh).chunk(2, dim=-1)
            x = x + self.ff2(F.silu(a) * b)
        else:
            x = x + self.ff2(F.gelu(self.ff1(nh)))
        return x


FastEncoderBlock = SpatialEncoderBlock


def _masked_logits(logits: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    return logits.masked_fill(~valid_mask, -1e9)


def _safe_categorical(
    logits: torch.Tensor, valid_mask: torch.Tensor, temperature: float = 1.0
) -> torch.distributions.Categorical:
    scaled = logits if temperature == 1.0 else (logits / max(0.05, temperature))
    return torch.distributions.Categorical(logits=_masked_logits(scaled, valid_mask))


def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mf = mask.float().unsqueeze(-1)
    return (x * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)


def _build_spatial_distances(
    tiles: torch.Tensor,       # (B, Nt, TILE_DIM) — cols 0,1 are (row_norm, col_norm)
    tile_valid: torch.Tensor,  # (B, Nt) bool
    units: torch.Tensor,       # (B, Nu, UNIT_DIM)
    unit_valid: torch.Tensor,  # (B, Nu) bool
    num_enemies: int,
    *,
    enemies: torch.Tensor | None = None,
    enemy_valid: torch.Tensor | None = None,
    enemy_spatial_bias: bool = False,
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

    dep_mask = unit_valid & (units[:, :, UNIT_COL_IS_DEPLOYED] > 0.5)
    coords[:, 1 + nt : 1 + nt + nu, 0] = units[:, :, UNIT_COL_DEP_ROW]
    coords[:, 1 + nt : 1 + nt + nu, 1] = units[:, :, UNIT_COL_DEP_COL]
    has_pos[:, 1 + nt : 1 + nt + nu] = dep_mask

    if enemy_spatial_bias and enemies is not None and enemy_valid is not None and enemies.size(-1) >= 20:
        coords[:, 1 + nt + nu :, 0] = enemies[:, :, 18]
        coords[:, 1 + nt + nu :, 1] = enemies[:, :, 19]
        has_pos[:, 1 + nt + nu :] = enemy_valid

    dist = torch.cdist(coords, coords, p=2.0)
    pair_spatial = has_pos.unsqueeze(2) & has_pos.unsqueeze(1)
    return dist.masked_fill(~pair_spatial, 0.0)


class TacticalTransformer(nn.Module):
    """Real-time interactive spatial-bias pointer-attention Actor-Critic Transformer (v3)."""

    def __init__(self, cfg: TransformerConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or TransformerConfig()
        d = self.cfg.d_model
        self.scale = 1.0 / math.sqrt(d)

        # Role-specific projections + segment embedding
        self.meta_proj = nn.Linear(self.cfg.meta_dim, d)
        self.tile_proj = nn.Linear(self.cfg.tile_dim, d)
        self.unit_proj = nn.Linear(self.cfg.unit_dim, d)
        self.enemy_proj = nn.Linear(self.cfg.enemy_dim, d)
        self.segment_emb = nn.Embedding(NUM_SEGMENTS, d)
        self.in_norm = RMSNorm(d)

        # Bidirectional spatial encoder
        self.blocks = nn.ModuleList(
            [
                SpatialEncoderBlock(
                    d,
                    self.cfg.n_heads,
                    self.cfg.dim_ff,
                    use_spatial_bias=self.cfg.spatial_bias,
                    ffn_type=self.cfg.ffn_type,
                )
                for _ in range(self.cfg.n_layers)
            ]
        )
        self.out_norm = RMSNorm(d)

        # 1) Unified primary interactive action heads -> [DEPLOY(0..Nu), SKILL(0..Nu), RETREAT(0..Nu), WAIT, HOLD]
        self.deploy_q = nn.Linear(d * 2, d, bias=False)
        self.deploy_k = nn.Linear(d, d, bias=False)
        self.deploy_bias = nn.Parameter(torch.tensor(0.25))

        self.skill_q = nn.Linear(d * 2, d, bias=False)
        self.skill_k = nn.Linear(d, d, bias=False)
        self.skill_feat_w = nn.Linear(6, 1)  # [enemies_in_rng, hp_in_rng, injured_in_rng, hp_ratio, dp_gen, is_inf]

        self.retreat_q = nn.Linear(d * 2, d, bias=False)
        self.retreat_k = nn.Linear(d, d, bias=False)
        self.retreat_feat_w = nn.Linear(6, 1)  # [low_hp, recent_dmg, idle, time_on_field, refund_ratio, active_full]

        self.wait_head = nn.Linear(d * 2, 1)
        self.hold_head = nn.Linear(d * 2, 1)

        # 2) Tile pointer head + unit-gated exact pairwise range-coverage residual (for DEPLOY/REDEPLOY)
        self.tile_q = nn.Linear(d * 2, d, bias=False)
        self.tile_k = nn.Linear(d, d, bias=False)
        self.pair_gate = nn.Linear(d, self.cfg.pair_tile_dim)

        # 3) Facing direction head (4 dirs) conditioned on [h_cls, h_unit, h_tile] + exact 6-dim dir coverage
        self.dir_ctx = nn.Linear(d * 3, d)
        self.dir_feat_proj = nn.Linear(self.cfg.dir_feat_dim, d)
        self.dir_score = nn.Linear(d, 1)

        # 4) Multi-pool Value head + auxiliary P(3★ | s) classifier head
        self.val_trunk = nn.Sequential(
            nn.Linear(d * 4, d),
            nn.GELU(),
        )
        self.value_out = nn.Linear(d, 1)
        self.star3_out = nn.Linear(d, 1)

        self._init_weights()

    def _init_weights(self) -> None:
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.orthogonal_(mod.weight, gain=math.sqrt(2.0) * 0.6)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)

        # Sensible mild tactical priors (easily overridden by PPO/BC)
        nn.init.orthogonal_(self.wait_head.weight, gain=0.15)
        nn.init.constant_(self.wait_head.bias, -0.20)
        nn.init.orthogonal_(self.hold_head.weight, gain=0.15)
        nn.init.constant_(self.hold_head.bias, -1.60)

        with torch.no_grad():
            # Skill prior: prefer firing when enemies/injured allies are in range, DP skill, or infinite skill
            self.skill_feat_w.weight.copy_(torch.tensor([[0.65, 0.35, 0.85, -0.25, 0.80, 0.70]]))
            self.skill_feat_w.bias.fill_(-0.25)
            # Retreat prior: avoid pointless retreats on healthy units, gently favor saving critical-HP allies
            self.retreat_feat_w.weight.copy_(torch.tensor([[1.40, 0.80, 0.10, 0.05, 0.15, 0.15]]))
            self.retreat_feat_w.bias.fill_(-2.30)

        nn.init.orthogonal_(self.pair_gate.weight, gain=0.15)
        with torch.no_grad():
            self.pair_gate.bias.zero_()
            if self.cfg.pair_tile_dim >= 12:
                # (st_dng, new_st_dng, st_rt, heal_ally, exposure, ground_rt, live_cov, up_cov,
                #  dmg_match, anti_air_match, elite_cov, sustain_tile)
                self.pair_gate.bias[:12].copy_(
                    torch.tensor([0.25, 0.55, 0.15, 0.40, -0.10, 0.10, 0.45, 0.30, 0.40, 0.45, 0.25, 0.25])
                )
            elif self.cfg.pair_tile_dim >= 8:
                # (st_dng, new_st_dng, st_rt, heal_ally, exposure, ground_rt, live_cov, up_cov)
                self.pair_gate.bias[:8].copy_(torch.tensor([0.25, 0.55, 0.15, 0.40, -0.10, 0.10, 0.45, 0.30]))

        nn.init.orthogonal_(self.value_out.weight, gain=0.1)
        nn.init.zeros_(self.value_out.bias)
        nn.init.orthogonal_(self.star3_out.weight, gain=0.1)
        nn.init.zeros_(self.star3_out.bias)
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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(h_cls, h_tile, h_unit, h_ctx, value, star3_logit)`."""
        bsz = meta.size(0)
        nt = tiles.size(1)
        nu = units.size(1)
        ne = enemies.size(1)
        seg = self.segment_emb.weight

        h_cls = self.meta_proj(meta).unsqueeze(1) + seg[0]
        h_tile = self.tile_proj(tiles) + seg[1]
        h_unit = self.unit_proj(units) + seg[2]
        h_enemy = self.enemy_proj(enemies) + seg[3]

        seq = self.in_norm(torch.cat([h_cls, h_tile, h_unit, h_enemy], dim=1))
        cls_valid = torch.ones((bsz, 1), dtype=torch.bool, device=meta.device)
        full_valid = torch.cat([cls_valid, tile_valid, unit_valid, enemy_valid], dim=1)

        dist = (
            _build_spatial_distances(
                tiles,
                tile_valid,
                units,
                unit_valid,
                ne,
                enemies=enemies,
                enemy_valid=enemy_valid,
                enemy_spatial_bias=self.cfg.enemy_spatial_bias,
            )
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

        h_ctx = torch.cat([out_cls, pool_enemy], dim=-1)
        vh = self.val_trunk(torch.cat([out_cls, pool_tile, pool_unit, pool_enemy], dim=-1))
        value = self.value_out(vh).squeeze(-1)
        star3_logit = self.star3_out(vh).squeeze(-1)
        return out_cls, out_tile, out_unit, h_ctx, value, star3_logit

    def primary_logits(
        self,
        h_ctx: torch.Tensor,   # (B, 2d)
        h_unit: torch.Tensor,  # (B, Nu, d)
        meta: torch.Tensor,    # (B, META_DIM)
        units: torch.Tensor,   # (B, Nu, UNIT_DIM)
    ) -> torch.Tensor:
        """Return `(B, 3*Nu + 2)` logits: `[DEPLOY(0..Nu), SKILL(0..Nu), RETREAT(0..Nu), WAIT, HOLD]`."""
        dep_sc = torch.einsum("bd,bnd->bn", self.deploy_q(h_ctx), self.deploy_k(h_unit)) * self.scale
        dep_sc = dep_sc + self.deploy_bias

        sk_f = torch.stack(
            [
                units[:, :, UNIT_COL_ENEMIES_IN_RNG],
                units[:, :, UNIT_COL_HP_IN_RNG],
                units[:, :, UNIT_COL_INJURED_IN_RNG],
                units[:, :, UNIT_COL_HP_RATIO],
                units[:, :, UNIT_COL_DP_GEN],
                units[:, :, UNIT_COL_IS_INF],
            ],
            dim=-1,
        )
        sk_sc = (
            torch.einsum("bd,bnd->bn", self.skill_q(h_ctx), self.skill_k(h_unit)) * self.scale
            + self.skill_feat_w(sk_f).squeeze(-1)
        )

        nu = units.size(1)
        active_full = meta[:, META_COL_ACTIVE_FRAC : META_COL_ACTIVE_FRAC + 1].expand(-1, nu)
        low_hp = (1.0 - units[:, :, UNIT_COL_HP_RATIO]).clamp(0.0, 1.0)
        idle = (1.0 - units[:, :, UNIT_COL_ENEMIES_IN_RNG].clamp(0.0, 1.0))
        ret_f = torch.stack(
            [
                low_hp,
                units[:, :, UNIT_COL_RECENT_DMG],
                idle,
                units[:, :, UNIT_COL_TIME_ON_FIELD],
                units[:, :, UNIT_COL_REFUND_RATIO],
                active_full,
            ],
            dim=-1,
        )
        ret_sc = (
            torch.einsum("bd,bnd->bn", self.retreat_q(h_ctx), self.retreat_k(h_unit)) * self.scale
            + self.retreat_feat_w(ret_f).squeeze(-1)
        )

        wait_sc = self.wait_head(h_ctx)  # (B, 1)
        hold_sc = self.hold_head(h_ctx)  # (B, 1)
        return torch.cat([dep_sc, sk_sc, ret_sc, wait_sc, hold_sc], dim=-1)

    def tile_logits(
        self,
        h_cls: torch.Tensor,            # (B, d)
        h_unit_sel: torch.Tensor,       # (B, d)
        h_tile: torch.Tensor,           # (B, Nt, d)
        tile_pair_feats: torch.Tensor,  # (B, Nt, PAIR_TILE_FEAT_DIM)
    ) -> torch.Tensor:
        q = self.tile_q(torch.cat([h_cls, h_unit_sel], dim=-1))
        k = self.tile_k(h_tile)
        ptr = torch.einsum("bd,btd->bt", q, k) * self.scale
        pair_w = self.pair_gate(h_unit_sel)
        return ptr + torch.einsum("bf,btf->bt", pair_w, tile_pair_feats)

    def dir_logits(
        self,
        h_cls: torch.Tensor,
        h_unit_sel: torch.Tensor,
        h_tile_sel: torch.Tensor,
        dir_feats: torch.Tensor,  # (B, 4, DIR_FEAT_DIM)
    ) -> torch.Tensor:
        ctx = self.dir_ctx(torch.cat([h_cls, h_unit_sel, h_tile_sel], dim=-1)).unsqueeze(1)
        return self.dir_score(F.gelu(ctx + self.dir_feat_proj(dir_feats))).squeeze(-1)

    @torch.inference_mode()
    def act_batch(
        self,
        obs_list: list[dict[str, torch.Tensor]],
        pair_feat_fns: list[Callable[[int], torch.Tensor]],
        dir_feat_fns: list[Callable[[int, int], torch.Tensor]],
        *,
        deterministic: bool = False,
        temperature: float = 1.0,
    ) -> list[tuple[int, int, int, float, float, torch.Tensor, torch.Tensor]]:
        """Select interactive actions for `B` active envs in one batched forward pass.

        Returns per-env `(act_id, tile_idx, dir_idx, log_prob, value, tile_pair_feats[Nt,Fp], dir_feats[4,Fd])`.
        `act_id` lies in `[0 .. 3*Nu + 1]`:
          - `< Nu`            : DEPLOY(u = act_id) at `(tile_idx, dir_idx)`
          - `[Nu, 2*Nu)`      : SKILL(u = act_id - Nu)
          - `[2*Nu, 3*Nu)`    : RETREAT(u = act_id - 2*Nu)
          - `3*Nu`            : WAIT
          - `3*Nu + 1`        : HOLD
        """
        bsz = len(obs_list)
        meta = torch.stack([o["meta"] for o in obs_list])
        tiles = torch.stack([o["tiles"] for o in obs_list])
        tile_valid = torch.stack([o["tile_valid"] for o in obs_list])
        units = torch.stack([o["units"] for o in obs_list])
        unit_valid = torch.stack([o["unit_valid"] for o in obs_list])
        enemies = torch.stack([o["enemies"] for o in obs_list])
        enemy_valid = torch.stack([o["enemy_valid"] for o in obs_list])
        act_mask = torch.stack([o["action_mask"] for o in obs_list])

        nt = tiles.size(1)
        nu = units.size(1)
        h_cls, h_tile, h_unit, h_ctx, values, _ = self.encode(
            meta, tiles, tile_valid, units, unit_valid, enemies, enemy_valid
        )

        p_logits = self.primary_logits(h_ctx, h_unit, meta, units)
        p_dist_eval = _safe_categorical(p_logits, act_mask, temperature=1.0)
        if deterministic:
            a_t = _masked_logits(p_logits, act_mask).argmax(dim=-1)
        elif temperature != 1.0:
            a_t = _safe_categorical(p_logits, act_mask, temperature=temperature).sample()
        else:
            a_t = p_dist_eval.sample()
        lp = p_dist_eval.log_prob(a_t)

        a_list = a_t.tolist()
        lp_list = lp.tolist()
        val_list = values.tolist()

        zero_pf = torch.zeros((nt, self.cfg.pair_tile_dim), dtype=torch.float32)
        zero_df = torch.zeros((NUM_DIRS, self.cfg.dir_feat_dim), dtype=torch.float32)
        results: list[tuple[int, int, int, float, float, torch.Tensor, torch.Tensor]] = [
            (a_list[i], 0, 0, float(lp_list[i]), float(val_list[i]), zero_pf, zero_df)
            for i in range(bsz)
        ]

        dep_indices = [i for i, ai in enumerate(a_list) if ai < nu]
        if not dep_indices:
            return results

        dep_t = torch.tensor(dep_indices, dtype=torch.long)
        sel_u = torch.tensor([a_list[i] for i in dep_indices], dtype=torch.long)
        h_cls_d = h_cls[dep_t]
        h_tile_d = h_tile[dep_t]
        h_u_d = h_unit[dep_t, sel_u]
        t_mask_d = torch.stack([obs_list[i]["tile_action_mask"][a_list[i]] for i in dep_indices])
        pf_list = [pair_feat_fns[i](a_list[i]) for i in dep_indices]
        pf_d = torch.stack(pf_list)

        t_logits = self.tile_logits(h_cls_d, h_u_d, h_tile_d, pf_d)
        t_dist_eval = _safe_categorical(t_logits, t_mask_d, temperature=1.0)
        if deterministic:
            t_t = _masked_logits(t_logits, t_mask_d).argmax(dim=-1)
        elif temperature != 1.0:
            t_t = _safe_categorical(t_logits, t_mask_d, temperature=temperature).sample()
        else:
            t_t = t_dist_eval.sample()
        t_lp = t_dist_eval.log_prob(t_t).tolist()
        t_list = t_t.tolist()

        df_list = [dir_feat_fns[env_i](a_list[env_i], ti) for env_i, ti in zip(dep_indices, t_list)]
        df_d = torch.stack(df_list)
        h_t_d = h_tile_d[torch.arange(len(dep_indices)), t_t]
        d_logits = self.dir_logits(h_cls_d, h_u_d, h_t_d, df_d)
        d_dist_eval = torch.distributions.Categorical(logits=d_logits)
        if deterministic:
            d_t = d_logits.argmax(dim=-1)
        elif temperature != 1.0:
            d_t = torch.distributions.Categorical(logits=d_logits / max(0.05, temperature)).sample()
        else:
            d_t = d_dist_eval.sample()
        d_lp = d_dist_eval.log_prob(d_t).tolist()
        d_list = d_t.tolist()

        for k, env_i in enumerate(dep_indices):
            results[env_i] = (
                int(a_list[env_i]),
                int(t_list[k]),
                int(d_list[k]),
                float(lp_list[env_i]) + float(t_lp[k]) + float(d_lp[k]),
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
        temperature: float = 1.0,
    ) -> tuple[int, int, int, float, float, torch.Tensor, torch.Tensor]:
        return self.act_batch(
            [obs], [pair_feat_fn], [dir_feat_fn], deterministic=deterministic, temperature=temperature
        )[0]

    def evaluate_actions(
        self,
        batch: dict[str, torch.Tensor],
        *,
        return_star3_logit: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        """Compute `(log_prob, entropy, value)` (plus `star3_logit` if requested) for a padded minibatch."""
        h_cls, h_tile, h_unit, h_ctx, value, star3_logit = self.encode(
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

        act_id = batch["act_id"]  # (B,) in [0 .. 3*Nu + 1]
        t_act = batch["t_act"]
        d_act = batch["d_act"]
        is_deploy = act_id < nu

        p_logits = self.primary_logits(h_ctx, h_unit, batch["meta"], batch["units"])
        p_dist = _safe_categorical(p_logits, batch["action_mask"])
        log_prob = p_dist.log_prob(act_id)
        entropy = p_dist.entropy()

        if bool(is_deploy.any().item()):
            safe_u = act_id.clamp(max=max(0, nu - 1))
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

        if return_star3_logit:
            return log_prob, entropy, value, star3_logit
        return log_prob, entropy, value

    def save_checkpoint(self, path: Path, extra: dict[str, Any] | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "format": CHECKPOINT_FORMAT,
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
        if fmt != CHECKPOINT_FORMAT:
            raise ValueError(
                f"Incompatible checkpoint format '{fmt}' (expected '{CHECKPOINT_FORMAT}'). Retrain with the v3 model."
            )
        raw_cfg = dict(ckpt["config"])
        state = dict(ckpt["state_dict"])
        saved_md = int(raw_cfg.get("meta_dim", META_DIM))
        if 1 <= saved_md < META_DIM and "meta_proj.weight" in state:
            ow = state["meta_proj.weight"]
            if ow.ndim == 2 and ow.shape[1] == saved_md:
                pw = torch.zeros((ow.shape[0], META_DIM - saved_md), dtype=ow.dtype, device=ow.device)
                state["meta_proj.weight"] = torch.cat([ow, pw], dim=1)
                raw_cfg["meta_dim"] = META_DIM
        saved_td = int(raw_cfg.get("tile_dim", TILE_DIM))
        if 1 <= saved_td < TILE_DIM and "tile_proj.weight" in state:
            ow = state["tile_proj.weight"]
            if ow.ndim == 2 and ow.shape[1] == saved_td:
                pw = torch.zeros((ow.shape[0], TILE_DIM - saved_td), dtype=ow.dtype, device=ow.device)
                state["tile_proj.weight"] = torch.cat([ow, pw], dim=1)
                raw_cfg["tile_dim"] = TILE_DIM
        saved_ed = int(raw_cfg.get("enemy_dim", ENEMY_DIM))
        if 1 <= saved_ed < ENEMY_DIM and "enemy_proj.weight" in state:
            old_w = state["enemy_proj.weight"]
            if old_w.ndim == 2 and old_w.shape[1] == saved_ed:
                pad_w = torch.zeros((old_w.shape[0], ENEMY_DIM - saved_ed), dtype=old_w.dtype, device=old_w.device)
                state["enemy_proj.weight"] = torch.cat([old_w, pad_w], dim=1)
                raw_cfg["enemy_dim"] = ENEMY_DIM
        saved_pd = int(raw_cfg.get("pair_tile_dim", PAIR_TILE_FEAT_DIM))
        if 1 <= saved_pd < PAIR_TILE_FEAT_DIM and "pair_gate.weight" in state:
            ow = state["pair_gate.weight"]
            if ow.ndim == 2 and ow.shape[0] == saved_pd:
                pw = torch.zeros((PAIR_TILE_FEAT_DIM - saved_pd, ow.shape[1]), dtype=ow.dtype, device=ow.device)
                state["pair_gate.weight"] = torch.cat([ow, pw], dim=0)
                if "pair_gate.bias" in state and state["pair_gate.bias"].shape[0] == saved_pd:
                    pb = torch.zeros((PAIR_TILE_FEAT_DIM - saved_pd,), dtype=ow.dtype, device=ow.device)
                    state["pair_gate.bias"] = torch.cat([state["pair_gate.bias"], pb], dim=0)
                raw_cfg["pair_tile_dim"] = PAIR_TILE_FEAT_DIM
        saved_dd = int(raw_cfg.get("dir_feat_dim", DIR_FEAT_DIM))
        if 1 <= saved_dd < DIR_FEAT_DIM and "dir_feat_proj.weight" in state:
            ow = state["dir_feat_proj.weight"]
            if ow.ndim == 2 and ow.shape[1] == saved_dd:
                pw = torch.zeros((ow.shape[0], DIR_FEAT_DIM - saved_dd), dtype=ow.dtype, device=ow.device)
                state["dir_feat_proj.weight"] = torch.cat([ow, pw], dim=1)
                raw_cfg["dir_feat_dim"] = DIR_FEAT_DIM
        cfg = TransformerConfig(**raw_cfg)
        model = cls(cfg)
        model.load_state_dict(state)
        return model, dict(ckpt.get("extra") or {})
