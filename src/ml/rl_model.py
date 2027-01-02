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
  - `nano` : d=32, heads=4, layers=2, ff=64
  - `micro`: d=40, heads=4, layers=2, ff=80
  - `tiny` : d=48, heads=4, layers=2, ff=96  [default]
  - `small`: d=64, heads=4, layers=2, ff=128
  - `medium`: d=80, heads=4, layers=3, ff=160
  - `large`: d=96, heads=6, layers=3, ff=192

Port note: this module comes from the fork model lab (`lollipop03/Stonefish`,
`main@5470581`, tag `lab-2026-12-21`, originally `src/rl_model.py`). It is import-clean
(torch + stdlib only) and deliberately keeps class names, attribute names and `state_dict`
keys identical to the lab, so existing `v8_*.pt` checkpoints load unchanged
(`tests/fixtures/port/rl_model_signatures.json` pins the signature).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

META_DIM = 32             # 12 static + 12 live C++ meta_dyn + 4 coverage/progress + 2 DP-regen flags + 2 stage (phase, level)
TILE_DIM = 26             # 13 static + 11 live C++ tile_dyn + 2 early-arrival / early-30s rush urgency
UNIT_STATIC_DIM = 24
UNIT_DYN_DIM = 20
UNIT_DIM = UNIT_STATIC_DIM + UNIT_DYN_DIM  # 44
ENEMY_DIM = 22            # 12 static + 4 live C++ enemy_dyn + 4 wave timing/lane + 2 live ETA/surge
PAIR_TILE_FEAT_DIM = 12   # +4 hard-map role-match: (dmg_match, anti_air_match, elite_cov, sustain_tile)
DIR_FEAT_DIM = 9          # +3 hard-map role-match: (dmg_match, anti_air_match, elite_cov)
GRID_H = 12               # Fixed 2D map height (covers 100% of real stages: max rows=11)
GRID_W = 16               # Fixed 2D map width  (covers 100% of real stages: max cols=15)
GRID_STATIC_C = 9         # valid, walkable, melee, ranged, spawn, goal, sustain/hazard, threat, early30
GRID_DYN_C = 5            # live_enemy, upcoming_enemy, ally_cells, dmg_cov, heal_cov
GRID_C = GRID_STATIC_C + GRID_DYN_C  # 14
MAX_LANES = 8             # Physical route/lane clusters per stage
LANE_STATIC_DIM = 10      # centroid(2), spawn(2), goal(2), is_fly, threat_share, armor_share, first_arr
LANE_DYN_DIM = 6          # live_sum, up_sum, dmg_cov, blocker_sum, uncovered_alarm, early_pressure
LANE_DIM = LANE_STATIC_DIM + LANE_DYN_DIM  # 16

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
    "nano": {"d_model": 32, "n_heads": 4, "n_layers": 2, "dim_ff": 64},
    "micro": {"d_model": 40, "n_heads": 4, "n_layers": 2, "dim_ff": 80},
    "tiny": {"d_model": 48, "n_heads": 4, "n_layers": 2, "dim_ff": 96},
    "small": {"d_model": 64, "n_heads": 4, "n_layers": 2, "dim_ff": 128},
    "medium": {"d_model": 80, "n_heads": 4, "n_layers": 3, "dim_ff": 160},
    "large": {"d_model": 96, "n_heads": 6, "n_layers": 3, "dim_ff": 192},
}


VALID_ARCHS: tuple[str, ...] = (
    "transformer",
    "mlp_fast",
    "deepsets",
    "gnn",
    "gnn_spatial",
    "hybrid_gnn_attn",
    "spatial_joint",
)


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
    arch: str = "transformer"  # transformer | mlp_fast | deepsets | gnn | gnn_spatial | hybrid_gnn_attn | spatial_joint
    temporal_wave: bool = False  # If True, run sorted-by-arrival GRU over enemy wave tokens
    use_grid_cnn: bool = False   # If True (or arch=='spatial_joint'), fuse 2D full-map GridConvEncoder
    use_lanes: bool = False      # If True (or arch=='spatial_joint'), append physical Lane/Route tokens + tile-lane bias
    joint_unit_tile: bool = False  # If True (or arch=='spatial_joint'), joint (Unit x Tile) scoring + LogSumExp into DEPLOY(u)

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
        use_lane_bias: bool = False,
        ffn_type: str = "gelu",
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_spatial_bias = use_spatial_bias
        self.use_lane_bias = use_lane_bias
        self.ffn_type = ffn_type

        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        if use_spatial_bias:
            self.raw_slopes = nn.Parameter(torch.linspace(-1.5, 1.0, n_heads))
        else:
            self.register_parameter("raw_slopes", None)
        if use_lane_bias:
            self.raw_lane_slopes = nn.Parameter(torch.linspace(-0.5, 0.8, n_heads))
        else:
            self.register_parameter("raw_lane_slopes", None)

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
        lane_inc_matrix: torch.Tensor | None = None,  # (B, L, L) float >= 0 (tile <-> lane incidence)
    ) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_bias: torch.Tensor | None = None
        if self.use_spatial_bias and self.raw_slopes is not None and dist_matrix is not None:
            slopes = F.softplus(self.raw_slopes).view(1, self.n_heads, 1, 1)
            attn_bias = (-slopes) * dist_matrix.unsqueeze(1)
        if self.use_lane_bias and self.raw_lane_slopes is not None and lane_inc_matrix is not None:
            l_slopes = F.softplus(self.raw_lane_slopes).view(1, self.n_heads, 1, 1)
            l_term = l_slopes * lane_inc_matrix.unsqueeze(1)
            attn_bias = l_term if attn_bias is None else (attn_bias + l_term)

        if attn_bias is not None:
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


def _masked_max(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if x.size(1) == 0:
        return x.new_zeros((x.size(0), x.size(2)))
    any_v = mask.any(dim=1, keepdim=True)
    filled = x.masked_fill(~mask.unsqueeze(-1), -1e4)
    return torch.where(any_v, filled.max(dim=1).values, torch.zeros_like(filled[:, 0, :]))


def _make_ffn(d_model: int, dim_ff: int, ffn_type: str) -> tuple[nn.Linear, nn.Linear]:
    if ffn_type == "swiglu":
        hid = max(16, int(round(dim_ff * 2.0 / 3.0 / 8.0)) * 8)
        return nn.Linear(d_model, hid * 2, bias=False), nn.Linear(hid, d_model, bias=False)
    return nn.Linear(d_model, dim_ff, bias=False), nn.Linear(dim_ff, d_model, bias=False)


def _apply_ffn(h: torch.Tensor, ff1: nn.Linear, ff2: nn.Linear, ffn_type: str) -> torch.Tensor:
    if ffn_type == "swiglu":
        a, b = ff1(h).chunk(2, dim=-1)
        return ff2(F.silu(a) * b)
    return ff2(F.gelu(ff1(h)))


def _rbf_row_norm(
    pos_q: torch.Tensor,      # (B, Nq, 2)
    valid_q: torch.Tensor,    # (B, Nq) bool
    pos_k: torch.Tensor,      # (B, Nk, 2)
    valid_k: torch.Tensor,    # (B, Nk) bool
    raw_gamma: torch.Tensor,  # scalar parameter
    *,
    drop_diag: bool = False,
) -> torch.Tensor:
    d2 = torch.cdist(pos_q, pos_k, p=2.0).pow(2)
    gamma = F.softplus(raw_gamma) * 6.0 + 0.25
    w = torch.exp((-gamma) * d2)
    mask = valid_q.unsqueeze(2) & valid_k.unsqueeze(1)
    if drop_diag and pos_q.size(1) == pos_k.size(1):
        eye = torch.eye(pos_q.size(1), dtype=torch.bool, device=pos_q.device).unsqueeze(0)
        mask = mask & (~eye)
    w = w.masked_fill(~mask, 0.0)
    return w / w.sum(dim=-1, keepdim=True).clamp(min=1e-6)


class MLPFastBlock(nn.Module):
    """Minimal O(N) factorized residual MLP with shared global mean pooling (no self-attention)."""

    def __init__(self, d_model: int, dim_ff: int, *, ffn_type: str = "gelu") -> None:
        super().__init__()
        self.ffn_type = ffn_type
        self.norm1 = RMSNorm(d_model)
        self.ctx_proj = nn.Linear(d_model * 4, d_model, bias=False)
        self.tok_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.ff1, self.ff2 = _make_ffn(d_model, max(16, dim_ff), ffn_type)

    def forward(
        self,
        h_cls: torch.Tensor,
        h_tile: torch.Tensor,
        h_unit: torch.Tensor,
        h_enemy: torch.Tensor,
        tile_valid: torch.Tensor,
        unit_valid: torch.Tensor,
        enemy_valid: torch.Tensor,
        **_unused: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        nt_len, nu_len, ne_len = h_tile.size(1), h_unit.size(1), h_enemy.size(1)
        x = torch.cat([h_cls, h_tile, h_unit, h_enemy], dim=1)
        nx = self.norm1(x)
        nc, nt, nu, ne = nx.split([1, nt_len, nu_len, ne_len], dim=1)
        g = self.ctx_proj(
            torch.cat(
                [nc.squeeze(1), _masked_mean(nt, tile_valid), _masked_mean(nu, unit_valid), _masked_mean(ne, enemy_valid)],
                dim=-1,
            )
        ).unsqueeze(1)
        x = x + F.gelu(self.tok_proj(nx) + g)
        x = x + _apply_ffn(self.norm2(x), self.ff1, self.ff2, self.ffn_type)
        return x.split([1, nt_len, nu_len, ne_len], dim=1)


class DeepSetsBlock(nn.Module):
    """O(N) zero-attention FiLM-gated DeepSets block using masked mean + max segment pools."""

    def __init__(self, d_model: int, dim_ff: int, *, ffn_type: str = "swiglu") -> None:
        super().__init__()
        self.ffn_type = ffn_type
        self.norm1 = RMSNorm(d_model)
        # Global summary: cls (d) + mean/max of tile, unit, enemy (6d) = 7d -> bottleneck d
        self.pool_fuse = nn.Linear(d_model * 7, d_model, bias=False)
        self.film_all = nn.Linear(d_model, d_model * 8)  # scale+shift for cls, tile, unit, enemy
        self.tok_mix = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.ff1, self.ff2 = _make_ffn(d_model, dim_ff, ffn_type)

    def forward(
        self,
        h_cls: torch.Tensor,
        h_tile: torch.Tensor,
        h_unit: torch.Tensor,
        h_enemy: torch.Tensor,
        tile_valid: torch.Tensor,
        unit_valid: torch.Tensor,
        enemy_valid: torch.Tensor,
        **_unused: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        nt_len, nu_len, ne_len = h_tile.size(1), h_unit.size(1), h_enemy.size(1)
        x = torch.cat([h_cls, h_tile, h_unit, h_enemy], dim=1)
        nx = self.norm1(x)
        nc, nt, nu, ne = nx.split([1, nt_len, nu_len, ne_len], dim=1)
        g_raw = torch.cat(
            [
                nc.squeeze(1),
                _masked_mean(nt, tile_valid),
                _masked_max(nt, tile_valid),
                _masked_mean(nu, unit_valid),
                _masked_max(nu, unit_valid),
                _masked_mean(ne, enemy_valid),
                _masked_max(ne, enemy_valid),
            ],
            dim=-1,
        )
        g = F.silu(self.pool_fuse(g_raw))
        sc, bc, st, bt, su, bu, se, be = self.film_all(g).chunk(8, dim=-1)
        mod = torch.cat(
            [
                nc * (1.0 + 0.5 * torch.tanh(sc).unsqueeze(1)) + bc.unsqueeze(1),
                nt * (1.0 + 0.5 * torch.tanh(st).unsqueeze(1)) + bt.unsqueeze(1),
                nu * (1.0 + 0.5 * torch.tanh(su).unsqueeze(1)) + bu.unsqueeze(1),
                ne * (1.0 + 0.5 * torch.tanh(se).unsqueeze(1)) + be.unsqueeze(1),
            ],
            dim=1,
        )
        x = x + self.tok_mix(mod)
        x = x + _apply_ffn(self.norm2(x), self.ff1, self.ff2, self.ffn_type)
        return x.split([1, nt_len, nu_len, ne_len], dim=1)


class SpatialGNNBlock(nn.Module):
    """Heterogeneous tower-defense message passing over Dijkstra route-flow & spatial RBF graphs."""

    def __init__(
        self,
        d_model: int,
        dim_ff: int,
        *,
        use_route_graph: bool = True,
        ffn_type: str = "swiglu",
    ) -> None:
        super().__init__()
        self.use_route_graph = bool(use_route_graph)
        self.ffn_type = ffn_type
        self.norm1 = RMSNorm(d_model)
        self.w_t_loc = nn.Linear(d_model, d_model, bias=False)
        if self.use_route_graph:
            self.w_t_up = nn.Linear(d_model, d_model, bias=False)
            self.w_t_dn = nn.Linear(d_model, d_model, bias=False)
        self.w_u2t = nn.Linear(d_model, d_model, bias=False)
        self.w_e2t = nn.Linear(d_model, d_model, bias=False)
        self.w_t2u = nn.Linear(d_model, d_model, bias=False)
        self.w_t2e = nn.Linear(d_model, d_model, bias=False)
        self.w_glob = nn.Linear(d_model * 4, d_model, bias=False)
        self.gamma_tt = nn.Parameter(torch.tensor(1.2))
        self.gamma_ut = nn.Parameter(torch.tensor(1.0))
        self.gamma_et = nn.Parameter(torch.tensor(0.4))
        self.norm2 = RMSNorm(d_model)
        self.ff1, self.ff2 = _make_ffn(d_model, dim_ff, ffn_type)

    def forward(
        self,
        h_cls: torch.Tensor,
        h_tile: torch.Tensor,
        h_unit: torch.Tensor,
        h_enemy: torch.Tensor,
        tile_valid: torch.Tensor,
        unit_valid: torch.Tensor,
        enemy_valid: torch.Tensor,
        tile_pos: torch.Tensor,
        unit_pos: torch.Tensor,
        unit_dep: torch.Tensor,
        enemy_pos: torch.Tensor,
        tile_adj_up: torch.Tensor | None = None,
        tile_adj_dn: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        nc, nt, nu, ne = self.norm1(h_cls), self.norm1(h_tile), self.norm1(h_unit), self.norm1(h_enemy)
        pm_t = _masked_mean(nt, tile_valid)
        pm_u = _masked_mean(nu, unit_valid)
        pm_e = _masked_mean(ne, enemy_valid)
        g = self.w_glob(torch.cat([nc.squeeze(1), pm_t, pm_u, pm_e], dim=-1)).unsqueeze(1)

        a_tt = _rbf_row_norm(tile_pos, tile_valid, tile_pos, tile_valid, self.gamma_tt, drop_diag=True)
        a_tu = _rbf_row_norm(tile_pos, tile_valid, unit_pos, unit_dep, self.gamma_ut)
        a_te = _rbf_row_norm(tile_pos, tile_valid, enemy_pos, enemy_valid, self.gamma_et)
        msg_t = torch.bmm(a_tt, self.w_t_loc(nt)) + torch.bmm(a_tu, self.w_u2t(nu)) + torch.bmm(a_te, self.w_e2t(ne)) + g
        if self.use_route_graph and tile_adj_up is not None and tile_adj_dn is not None:
            msg_t = msg_t + torch.bmm(tile_adj_up, self.w_t_up(nt)) + torch.bmm(tile_adj_dn, self.w_t_dn(nt))

        a_ut = _rbf_row_norm(unit_pos, unit_dep, tile_pos, tile_valid, self.gamma_ut)
        loc_u = torch.bmm(a_ut, self.w_t2u(nt))
        ready_u = self.w_t2u(pm_t).unsqueeze(1)
        msg_u = torch.where(unit_dep.unsqueeze(-1), loc_u, ready_u) + g

        a_et = _rbf_row_norm(enemy_pos, enemy_valid, tile_pos, tile_valid, self.gamma_et)
        msg_e = torch.bmm(a_et, self.w_t2e(nt)) + g

        nt_len, nu_len, ne_len = h_tile.size(1), h_unit.size(1), h_enemy.size(1)
        x = torch.cat([h_cls, h_tile, h_unit, h_enemy], dim=1)
        msg = torch.cat([g, msg_t, msg_u, msg_e], dim=1)
        x = x + F.silu(msg)
        x = x + _apply_ffn(self.norm2(x), self.ff1, self.ff2, self.ffn_type)
        return x.split([1, nt_len, nu_len, ne_len], dim=1)


class WaveTimelineGRU(nn.Module):
    """Order enemy wave tokens by earliest spawn time (`col 16`) and enrich with a lightweight GRU."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.gru = nn.GRU(d_model, d_model, batch_first=True)
        self.gate = nn.Parameter(torch.tensor(0.25))

    def forward(self, h_enemy: torch.Tensor, enemies: torch.Tensor, enemy_valid: torch.Tensor) -> torch.Tensor:
        if h_enemy.size(1) <= 1 or enemies.size(-1) < 17:
            return h_enemy
        t_first = enemies[:, :, 16].masked_fill(~enemy_valid, 1e6)
        order = torch.argsort(t_first, dim=1)
        inv_order = torch.argsort(order, dim=1)
        idx_exp = order.unsqueeze(-1).expand_as(h_enemy)
        sorted_h = torch.gather(self.norm(h_enemy), 1, idx_exp)
        out_s, _ = self.gru(sorted_h)
        out = torch.gather(out_s, 1, inv_order.unsqueeze(-1).expand_as(h_enemy))
        out = out.masked_fill(~enemy_valid.unsqueeze(-1), 0.0)
        return h_enemy + self.gate * out


class GridConvEncoder(nn.Module):
    """Lightweight residual 2D CNN over full `(12, 16)` Arknights map (static terrain + live C++ grids)."""

    def __init__(self, in_ch: int, d_model: int) -> None:
        super().__init__()
        c_mid = max(24, min(48, int(d_model)))
        gn_g = 8 if (c_mid % 8 == 0) else (4 if (c_mid % 4 == 0) else 2)
        self.stem = nn.Conv2d(in_ch, c_mid, kernel_size=3, padding=1, bias=False)
        self.gn0 = nn.GroupNorm(gn_g, c_mid)
        self.dw1 = nn.Conv2d(c_mid, c_mid, kernel_size=3, padding=1, groups=c_mid, bias=False)
        self.pw1 = nn.Conv2d(c_mid, c_mid, kernel_size=1, bias=False)
        self.gn1 = nn.GroupNorm(gn_g, c_mid)
        # Dilated 3x3 (dilation=2 -> 7x7 effective RF spanning spawn -> choke -> high-ground -> goal)
        self.dw2 = nn.Conv2d(c_mid, c_mid, kernel_size=3, padding=2, dilation=2, groups=c_mid, bias=False)
        self.pw2 = nn.Conv2d(c_mid, c_mid, kernel_size=1, bias=False)
        self.gn2 = nn.GroupNorm(gn_g, c_mid)
        self.out_proj = nn.Conv2d(c_mid, d_model, kernel_size=1, bias=False)
        self.cls_proj = nn.Linear(d_model * 2, d_model, bias=False)
        self.gate_tile = nn.Parameter(torch.tensor(0.35))
        self.gate_unit = nn.Parameter(torch.tensor(0.30))
        self.gate_cls = nn.Parameter(torch.tensor(0.30))

    def forward(
        self,
        grid_static: torch.Tensor,  # (B, 9, 12, 16)
        grid_dyn: torch.Tensor,     # (B, 5, 12, 16)
        tile_rc: torch.Tensor,      # (B, Nt, 2) int
        tile_valid: torch.Tensor,   # (B, Nt) bool
        units: torch.Tensor,        # (B, Nu, UNIT_DIM)
        unit_valid: torch.Tensor,   # (B, Nu) bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = grid_static.size(0)
        x = torch.cat([grid_static, grid_dyn], dim=1)
        h = F.silu(self.gn0(self.stem(x)))
        h = h + F.silu(self.gn1(self.pw1(self.dw1(h))))
        h = h + F.silu(self.gn2(self.pw2(self.dw2(h))))
        gf = self.out_proj(h)  # (B, d, H, W)

        vm = grid_static[:, 0:1, :, :] > 0.5  # (B, 1, H, W)
        vf = vm.float()
        denom = vf.sum(dim=(2, 3)).clamp(min=1.0)
        g_mean = (gf * vf).sum(dim=(2, 3)) / denom
        any_v = vm.any(dim=3).any(dim=2)  # (B, 1)
        g_max_raw = gf.masked_fill(~vm, -1e4).amax(dim=(2, 3))
        g_max = torch.where(any_v, g_max_raw, torch.zeros_like(g_max_raw))
        cls_delta = self.gate_cls * self.cls_proj(torch.cat([g_mean, g_max], dim=-1)).unsqueeze(1)

        gf_hw = gf.permute(0, 2, 3, 1)  # (B, H, W, d)
        b_idx = torch.arange(bsz, device=gf.device).unsqueeze(1)
        tr = tile_rc[:, :, 0].long().clamp(0, GRID_H - 1)
        tc = tile_rc[:, :, 1].long().clamp(0, GRID_W - 1)
        tile_delta = self.gate_tile * gf_hw[b_idx, tr, tc] * tile_valid.float().unsqueeze(-1)

        rows_b = (grid_static[:, 0, :, 0] > 0.5).float().sum(dim=-1).clamp(min=1.0)
        cols_b = (grid_static[:, 0, 0, :] > 0.5).float().sum(dim=-1).clamp(min=1.0)
        dep_mask = unit_valid & (units[:, :, UNIT_COL_IS_DEPLOYED] > 0.5)
        ur = (units[:, :, UNIT_COL_DEP_ROW] * (rows_b.unsqueeze(1) - 1.0)).round().long().clamp(0, GRID_H - 1)
        uc = (units[:, :, UNIT_COL_DEP_COL] * (cols_b.unsqueeze(1) - 1.0)).round().long().clamp(0, GRID_W - 1)
        unit_delta = self.gate_unit * gf_hw[b_idx, ur, uc] * dep_mask.float().unsqueeze(-1)
        return cls_delta, tile_delta, unit_delta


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
    lanes: torch.Tensor | None = None,
    lane_valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute pairwise normalized Euclidean distance `(B, L, L)` for spatial tokens only."""
    bsz, nt, _ = tiles.shape
    nu = units.shape[1]
    nl = lanes.shape[1] if (lanes is not None and lane_valid is not None) else 0
    seq_len = 1 + nt + nu + num_enemies + nl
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

    e_off = 1 + nt + nu
    if enemy_spatial_bias and enemies is not None and enemy_valid is not None and enemies.size(-1) >= 20:
        coords[:, e_off : e_off + num_enemies, 0] = enemies[:, :, 18]
        coords[:, e_off : e_off + num_enemies, 1] = enemies[:, :, 19]
        has_pos[:, e_off : e_off + num_enemies] = enemy_valid

    if nl > 0 and lanes is not None and lane_valid is not None:
        l_off = e_off + num_enemies
        coords[:, l_off : l_off + nl, :] = lanes[:, :, :2]
        has_pos[:, l_off : l_off + nl] = lane_valid

    dist = torch.cdist(coords, coords, p=2.0)
    pair_spatial = has_pos.unsqueeze(2) & has_pos.unsqueeze(1)
    return dist.masked_fill(~pair_spatial, 0.0)


def _build_lane_incidence_matrix(
    nt: int,
    nu: int,
    ne: int,
    tile_valid: torch.Tensor,      # (B, Nt)
    lane_valid: torch.Tensor,      # (B, Nl)
    tile_lane_inc: torch.Tensor,   # (B, Nt, Nl)
) -> torch.Tensor:
    """Embed `(B, Nt, Nl)` tile-to-lane incidence symmetrically into `(B, L, L)` attention bias."""
    bsz = tile_valid.size(0)
    nl = lane_valid.size(1)
    seq_len = 1 + nt + nu + ne + nl
    mat = tile_lane_inc.new_zeros((bsz, seq_len, seq_len))
    inc = tile_lane_inc[:, :nt, :nl] * (tile_valid.unsqueeze(2) & lane_valid.unsqueeze(1)).float()
    l_off = 1 + nt + nu + ne
    mat[:, 1 : 1 + nt, l_off : l_off + nl] = inc
    mat[:, l_off : l_off + nl, 1 : 1 + nt] = inc.transpose(1, 2)
    return mat


class TacticalTransformer(nn.Module):
    """Real-time interactive spatial-bias pointer-attention Actor-Critic Transformer (v3)."""

    def __init__(self, cfg: TransformerConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or TransformerConfig()
        d = self.cfg.d_model
        self.scale = 1.0 / math.sqrt(d)

        self.arch = str(self.cfg.arch or "transformer")
        if self.arch not in VALID_ARCHS:
            raise ValueError(f"Unknown arch '{self.arch}'. Choose from {VALID_ARCHS}.")
        is_sj = self.arch == "spatial_joint"
        self.use_grid_cnn: bool = bool(self.cfg.use_grid_cnn or is_sj)
        self.use_lanes: bool = bool(self.cfg.use_lanes or is_sj)
        self.joint_unit_tile: bool = bool(self.cfg.joint_unit_tile or is_sj)

        # Role-specific projections + segment embedding
        self.meta_proj = nn.Linear(self.cfg.meta_dim, d)
        self.tile_proj = nn.Linear(self.cfg.tile_dim, d)
        self.unit_proj = nn.Linear(self.cfg.unit_dim, d)
        self.enemy_proj = nn.Linear(self.cfg.enemy_dim, d)
        self.lane_proj: nn.Linear | None = nn.Linear(LANE_DIM, d) if self.use_lanes else None
        self.lane_ctx_gate: nn.Parameter | None = nn.Parameter(torch.tensor(0.5)) if self.use_lanes else None
        self.grid_cnn: GridConvEncoder | None = GridConvEncoder(GRID_C, d) if self.use_grid_cnn else None
        self.segment_emb = nn.Embedding(NUM_SEGMENTS + (1 if self.use_lanes else 0), d)
        self.in_norm = RMSNorm(d)

        self.wave_gru: WaveTimelineGRU | None = WaveTimelineGRU(d) if self.cfg.temporal_wave else None

        # Role-specific backbone blocks sharing identical input projections & actor-critic heads
        blocks: list[nn.Module] = []
        for li in range(self.cfg.n_layers):
            if self.arch in ("transformer", "spatial_joint"):
                blocks.append(
                    SpatialEncoderBlock(
                        d,
                        self.cfg.n_heads,
                        self.cfg.dim_ff,
                        use_spatial_bias=self.cfg.spatial_bias,
                        use_lane_bias=self.use_lanes,
                        ffn_type=self.cfg.ffn_type,
                    )
                )
            elif self.arch == "mlp_fast":
                blocks.append(MLPFastBlock(d, self.cfg.dim_ff, ffn_type=self.cfg.ffn_type))
            elif self.arch == "deepsets":
                blocks.append(DeepSetsBlock(d, self.cfg.dim_ff, ffn_type=self.cfg.ffn_type))
            elif self.arch in ("gnn", "gnn_spatial"):
                blocks.append(
                    SpatialGNNBlock(
                        d,
                        self.cfg.dim_ff,
                        use_route_graph=(self.arch == "gnn"),
                        ffn_type=self.cfg.ffn_type,
                    )
                )
            else:  # hybrid_gnn_attn: route-GNN local layers + final global spatial attention layer
                if li < max(1, self.cfg.n_layers - 1):
                    blocks.append(SpatialGNNBlock(d, self.cfg.dim_ff, use_route_graph=True, ffn_type=self.cfg.ffn_type))
                else:
                    blocks.append(
                        SpatialEncoderBlock(
                            d,
                            self.cfg.n_heads,
                            self.cfg.dim_ff,
                            use_spatial_bias=self.cfg.spatial_bias,
                            ffn_type=self.cfg.ffn_type,
                        )
                    )
        self.blocks = nn.ModuleList(blocks)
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
        if self.joint_unit_tile:
            # Context FiLM gate + role-geometry residual + LogSumExp coupling into DEPLOY(u)
            self.joint_ctx_gate: nn.Linear | None = nn.Linear(d * 2, d)
            self.joint_role_w: nn.Linear | None = nn.Linear(7, 8, bias=False)
            self.joint_lse_scale: nn.Parameter | None = nn.Parameter(torch.tensor(0.85))
        else:
            self.joint_ctx_gate = None
            self.joint_role_w = None
            self.register_parameter("joint_lse_scale", None)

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
        if self.joint_ctx_gate is not None:
            nn.init.zeros_(self.joint_ctx_gate.weight)
            nn.init.zeros_(self.joint_ctx_gate.bias)
        if self.joint_role_w is not None:
            nn.init.orthogonal_(self.joint_role_w.weight, gain=0.25)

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
        *,
        tile_adj_up: torch.Tensor | None = None,
        tile_adj_dn: torch.Tensor | None = None,
        grid_static: torch.Tensor | None = None,
        grid_dyn: torch.Tensor | None = None,
        tile_rc: torch.Tensor | None = None,
        lanes: torch.Tensor | None = None,
        lane_valid: torch.Tensor | None = None,
        tile_lane_inc: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(h_cls, h_tile, h_unit, h_ctx, value, star3_logit)`."""
        bsz = meta.size(0)
        nt = tiles.size(1)
        nu = units.size(1)
        ne = enemies.size(1)
        seg = self.segment_emb.weight

        h_cls = self.in_norm(self.meta_proj(meta).unsqueeze(1) + seg[0])
        h_tile = self.in_norm(self.tile_proj(tiles) + seg[1])
        h_unit = self.in_norm(self.unit_proj(units) + seg[2])
        h_enemy = self.in_norm(self.enemy_proj(enemies) + seg[3])

        if (
            self.grid_cnn is not None
            and grid_static is not None
            and grid_dyn is not None
            and tile_rc is not None
        ):
            c_d, t_d, u_d = self.grid_cnn(grid_static, grid_dyn, tile_rc, tile_valid, units, unit_valid)
            h_cls = h_cls + c_d
            h_tile = h_tile + t_d
            h_unit = h_unit + u_d

        if self.wave_gru is not None:
            h_enemy = self.wave_gru(h_enemy, enemies, enemy_valid)

        has_lanes = bool(
            self.use_lanes
            and self.lane_proj is not None
            and lanes is not None
            and lane_valid is not None
        )
        out_lane: torch.Tensor | None = None

        if self.arch in ("transformer", "spatial_joint"):
            cls_valid = torch.ones((bsz, 1), dtype=torch.bool, device=meta.device)
            if has_lanes and self.lane_proj is not None and lanes is not None and lane_valid is not None:
                nl = lanes.size(1)
                h_lane = self.in_norm(self.lane_proj(lanes) + seg[4])
                seq = torch.cat([h_cls, h_tile, h_unit, h_enemy, h_lane], dim=1)
                full_valid = torch.cat([cls_valid, tile_valid, unit_valid, enemy_valid, lane_valid], dim=1)
                lane_inc_mat = (
                    _build_lane_incidence_matrix(nt, nu, ne, tile_valid, lane_valid, tile_lane_inc)
                    if tile_lane_inc is not None
                    else None
                )
            else:
                nl = 0
                seq = torch.cat([h_cls, h_tile, h_unit, h_enemy], dim=1)
                full_valid = torch.cat([cls_valid, tile_valid, unit_valid, enemy_valid], dim=1)
                lane_inc_mat = None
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
                    lanes=(lanes if has_lanes else None),
                    lane_valid=(lane_valid if has_lanes else None),
                )
                if self.cfg.spatial_bias
                else None
            )
            for blk in self.blocks:
                seq = blk(seq, full_valid, dist, lane_inc_mat)
            seq = self.out_norm(seq)
            out_cls = seq[:, 0, :]
            out_tile = seq[:, 1 : 1 + nt, :]
            out_unit = seq[:, 1 + nt : 1 + nt + nu, :]
            out_enemy = seq[:, 1 + nt + nu : 1 + nt + nu + ne, :]
            if nl > 0:
                out_lane = seq[:, 1 + nt + nu + ne :, :]
        else:
            needs_pos = self.arch in ("gnn", "gnn_spatial", "hybrid_gnn_attn")
            tile_pos = tiles[:, :, :2] if needs_pos else None
            unit_dep = (unit_valid & (units[:, :, UNIT_COL_IS_DEPLOYED] > 0.5)) if needs_pos else None
            unit_pos = (
                torch.stack([units[:, :, UNIT_COL_DEP_ROW], units[:, :, UNIT_COL_DEP_COL]], dim=-1)
                if needs_pos
                else None
            )
            if needs_pos and enemies.size(-1) >= 20:
                enemy_pos = enemies[:, :, 18:20]
            elif needs_pos:
                enemy_pos = enemies.new_zeros((bsz, ne, 2))
            else:
                enemy_pos = None
            adj_u = tile_adj_up[:, :nt, :nt] if (tile_adj_up is not None and tile_adj_up.size(1) >= nt) else None
            adj_d = tile_adj_dn[:, :nt, :nt] if (tile_adj_dn is not None and tile_adj_dn.size(1) >= nt) else None
            full_valid_hyb = None
            dist_hyb = None
            for blk in self.blocks:
                if isinstance(blk, SpatialEncoderBlock):
                    if full_valid_hyb is None:
                        cls_valid = torch.ones((bsz, 1), dtype=torch.bool, device=meta.device)
                        full_valid_hyb = torch.cat([cls_valid, tile_valid, unit_valid, enemy_valid], dim=1)
                        dist_hyb = (
                            _build_spatial_distances(
                                tiles, tile_valid, units, unit_valid, ne,
                                enemies=enemies, enemy_valid=enemy_valid,
                                enemy_spatial_bias=self.cfg.enemy_spatial_bias,
                            )
                            if self.cfg.spatial_bias
                            else None
                        )
                    seq = blk(torch.cat([h_cls, h_tile, h_unit, h_enemy], dim=1), full_valid_hyb, dist_hyb)
                    h_cls = seq[:, 0:1, :]
                    h_tile = seq[:, 1 : 1 + nt, :]
                    h_unit = seq[:, 1 + nt : 1 + nt + nu, :]
                    h_enemy = seq[:, 1 + nt + nu :, :]
                elif isinstance(blk, SpatialGNNBlock):
                    h_cls, h_tile, h_unit, h_enemy = blk(
                        h_cls, h_tile, h_unit, h_enemy,
                        tile_valid, unit_valid, enemy_valid,
                        tile_pos=tile_pos, unit_pos=unit_pos, unit_dep=unit_dep, enemy_pos=enemy_pos,
                        tile_adj_up=adj_u, tile_adj_dn=adj_d,
                    )
                else:
                    h_cls, h_tile, h_unit, h_enemy = blk(
                        h_cls, h_tile, h_unit, h_enemy, tile_valid, unit_valid, enemy_valid
                    )
            out_cls = self.out_norm(h_cls).squeeze(1)
            out_tile = self.out_norm(h_tile)
            out_unit = self.out_norm(h_unit)
            out_enemy = self.out_norm(h_enemy)

        pool_tile = _masked_mean(out_tile, tile_valid)
        pool_unit = _masked_mean(out_unit, unit_valid)
        pool_enemy = _masked_mean(out_enemy, enemy_valid)
        if out_lane is not None and lane_valid is not None and self.lane_ctx_gate is not None:
            pool_lane = _masked_mean(out_lane, lane_valid)
            threat_pool = pool_enemy + self.lane_ctx_gate * pool_lane
        else:
            threat_pool = pool_enemy

        h_ctx = torch.cat([out_cls, threat_pool], dim=-1)
        vh = self.val_trunk(torch.cat([out_cls, pool_tile, pool_unit, threat_pool], dim=-1))
        value = self.value_out(vh).squeeze(-1)
        star3_logit = self.star3_out(vh).squeeze(-1)
        return out_cls, out_tile, out_unit, h_ctx, value, star3_logit

    def compute_joint_ut(
        self,
        h_cls: torch.Tensor,   # (B, d)
        h_ctx: torch.Tensor,   # (B, 2d)
        h_tile: torch.Tensor,  # (B, Nt, d)
        h_unit: torch.Tensor,  # (B, Nu, d)
        tiles: torch.Tensor,   # (B, Nt, TILE_DIM)
        units: torch.Tensor,   # (B, Nu, UNIT_DIM)
    ) -> torch.Tensor:
        """Compute all-pairs `(B, Nu, Nt)` joint `(Unit x Tile)` deployment compatibility scores."""
        nu = h_unit.size(1)
        u_in = torch.cat([h_cls.unsqueeze(1).expand(-1, nu, -1), h_unit], dim=-1)
        q = self.tile_q(u_in)  # (B, Nu, d)
        if self.joint_ctx_gate is not None:
            q = q * (1.0 + 0.5 * torch.tanh(self.joint_ctx_gate(h_ctx)).unsqueeze(1))
        k = self.tile_k(h_tile)  # (B, Nt, d)
        s_ut = torch.einsum("bud,btd->but", q, k) * self.scale
        if self.joint_role_w is not None and tiles.size(-1) >= 26 and units.size(-1) >= 16:
            u_role = units[:, :, [6, 8, 9, 10, 11, 12, 15]]
            t_role = tiles[:, :, [2, 3, 5, 6, 7, 12, 24, 25]]
            s_ut = s_ut + torch.einsum("buk,btk->but", self.joint_role_w(u_role), t_role) * 0.25
        return s_ut

    @staticmethod
    def _infer_tile_mask_all(
        tiles: torch.Tensor,
        tile_valid: torch.Tensor,
        units: torch.Tensor,
        action_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Fallback `(B, Nu, Nt)` legal tile mask when `tile_mask_all` is absent from legacy batches."""
        free = tile_valid & (tiles[:, :, 13] < 0.5)
        is_ranged_u = units[:, :, 8] > 0.5  # (B, Nu)
        t_melee = tiles[:, :, 2] > 0.5      # (B, Nt)
        t_ranged = tiles[:, :, 3] > 0.5     # (B, Nt)
        compat = torch.where(is_ranged_u.unsqueeze(-1), t_ranged.unsqueeze(1), t_melee.unsqueeze(1))
        mask = compat & free.unsqueeze(1)
        if action_mask is not None:
            nu = units.size(1)
            mask = mask & action_mask[:, :nu].unsqueeze(-1)
        return mask

    def primary_logits(
        self,
        h_ctx: torch.Tensor,   # (B, 2d)
        h_unit: torch.Tensor,  # (B, Nu, d)
        meta: torch.Tensor,    # (B, META_DIM)
        units: torch.Tensor,   # (B, Nu, UNIT_DIM)
        *,
        tile_mask_all: torch.Tensor | None = None,
        joint_ut: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return `(B, 3*Nu + 2)` logits: `[DEPLOY(0..Nu), SKILL(0..Nu), RETREAT(0..Nu), WAIT, HOLD]`."""
        dep_sc = torch.einsum("bd,bnd->bn", self.deploy_q(h_ctx), self.deploy_k(h_unit)) * self.scale
        dep_sc = dep_sc + self.deploy_bias
        if self.joint_unit_tile and joint_ut is not None and self.joint_lse_scale is not None:
            if tile_mask_all is not None:
                has_t = tile_mask_all.any(dim=-1)
                s_masked = joint_ut.masked_fill(~tile_mask_all, -1e9)
                lse_u = torch.where(has_t, torch.logsumexp(s_masked, dim=-1), torch.zeros_like(dep_sc))
            else:
                lse_u = torch.logsumexp(joint_ut, dim=-1)
            dep_sc = dep_sc + self.joint_lse_scale * lse_u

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
        *,
        joint_scores_sel: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if joint_scores_sel is not None:
            ptr = joint_scores_sel
        else:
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

    @staticmethod
    def _stack_pad_axis(
        tensors: list[torch.Tensor],
        axis: int,
        target_len: int | None = None,
        pad_value: float | bool = 0.0,
    ) -> torch.Tensor:
        """Stack tensors that may differ along `axis` (e.g., variable active tile count `Nt`)."""
        max_len = max(int(t.size(axis)) for t in tensors) if target_len is None else int(target_len)
        if all(int(t.size(axis)) == max_len for t in tensors):
            return torch.stack(tensors)
        t0 = tensors[0]
        shape = list(t0.shape)
        shape[axis] = max_len
        out = t0.new_full((len(tensors), *shape), pad_value)
        for i, t in enumerate(tensors):
            n = int(t.size(axis))
            if axis == 0:
                out[i, :n] = t
            elif axis == 1:
                out[i, :, :n] = t
            else:
                sl = [slice(None)] * (t.ndim + 1)
                sl[0] = i
                sl[axis + 1] = slice(0, n)
                out[tuple(sl)] = t
        return out

    @torch.inference_mode()
    def act_batch(
        self,
        obs_list: list[dict[str, torch.Tensor]],
        pair_feat_fns: list[Callable[[int], torch.Tensor]],
        dir_feat_fns: list[Callable[[int, int], torch.Tensor]],
        *,
        deterministic: bool = False,
        temperature: float = 1.0,
        hierarchical_argmax: bool = False,
    ) -> list[tuple[int, int, int, float, float, torch.Tensor, torch.Tensor]]:
        """Select interactive actions for `B` active envs in one batched forward pass.

        Supports heterogeneous active tile counts `Nt` across `obs_list` via dynamic right-padding.

        Returns per-env `(act_id, tile_idx, dir_idx, log_prob, value, tile_pair_feats[Nt_i,Fp], dir_feats[4,Fd])`.
        `act_id` lies in `[0 .. 3*Nu + 1]`:
          - `< Nu`            : DEPLOY(u = act_id) at `(tile_idx, dir_idx)`
          - `[Nu, 2*Nu)`      : SKILL(u = act_id - Nu)
          - `[2*Nu, 3*Nu)`    : RETREAT(u = act_id - 2*Nu)
          - `3*Nu`            : WAIT
          - `3*Nu + 1`        : HOLD
        """
        bsz = len(obs_list)
        env_nts = [int(o["tiles"].size(0)) for o in obs_list]
        nt = max(env_nts)
        meta = torch.stack([o["meta"] for o in obs_list])
        tiles = self._stack_pad_axis([o["tiles"] for o in obs_list], axis=0, target_len=nt, pad_value=0.0)
        tile_valid = self._stack_pad_axis([o["tile_valid"] for o in obs_list], axis=0, target_len=nt, pad_value=False)
        units = torch.stack([o["units"] for o in obs_list])
        unit_valid = torch.stack([o["unit_valid"] for o in obs_list])
        enemies = torch.stack([o["enemies"] for o in obs_list])
        enemy_valid = torch.stack([o["enemy_valid"] for o in obs_list])
        act_mask = torch.stack([o["action_mask"] for o in obs_list])

        nu = units.size(1)
        o0 = obs_list[0]
        need_adj = self.arch in ("gnn", "hybrid_gnn_attn") and ("tile_adj_up" in o0)
        adj_up = torch.stack([o["tile_adj_up"] for o in obs_list]) if need_adj else None
        adj_dn = torch.stack([o["tile_adj_dn"] for o in obs_list]) if need_adj else None
        need_grid = self.use_grid_cnn and ("grid_static" in o0) and ("grid_dyn" in o0) and ("tile_rc" in o0)
        g_static = torch.stack([o["grid_static"] for o in obs_list]) if need_grid else None
        g_dyn = torch.stack([o["grid_dyn"] for o in obs_list]) if need_grid else None
        t_rc = self._stack_pad_axis([o["tile_rc"] for o in obs_list], axis=0, target_len=nt, pad_value=0) if need_grid else None
        need_lanes = self.use_lanes and ("lanes" in o0) and ("lane_valid" in o0)
        lanes = torch.stack([o["lanes"] for o in obs_list]) if need_lanes else None
        lane_valid = torch.stack([o["lane_valid"] for o in obs_list]) if need_lanes else None
        t_lane_inc = (
            self._stack_pad_axis([o["tile_lane_inc"] for o in obs_list], axis=0, target_len=nt, pad_value=0.0)
            if (need_lanes and "tile_lane_inc" in o0)
            else None
        )
        h_cls, h_tile, h_unit, h_ctx, values, _ = self.encode(
            meta, tiles, tile_valid, units, unit_valid, enemies, enemy_valid,
            tile_adj_up=adj_up, tile_adj_dn=adj_dn,
            grid_static=g_static, grid_dyn=g_dyn, tile_rc=t_rc,
            lanes=lanes, lane_valid=lane_valid, tile_lane_inc=t_lane_inc,
        )

        tile_mask_all = (
            self._stack_pad_axis([o["tile_action_mask"] for o in obs_list], axis=1, target_len=nt, pad_value=False)
            if self.joint_unit_tile
            else None
        )
        joint_ut = (
            self.compute_joint_ut(h_cls, h_ctx, h_tile, h_unit, tiles, units)
            if self.joint_unit_tile
            else None
        )
        p_logits = self.primary_logits(
            h_ctx, h_unit, meta, units, tile_mask_all=tile_mask_all, joint_ut=joint_ut
        )
        p_dist_eval = _safe_categorical(p_logits, act_mask, temperature=1.0)
        if deterministic:
            if hierarchical_argmax:
                probs = p_dist_eval.probs
                masked_l = _masked_logits(p_logits, act_mask)
                dep_m = act_mask[:, :nu].any(dim=-1)
                skl_m = act_mask[:, nu : 2 * nu].any(dim=-1)
                ret_m = act_mask[:, 2 * nu : 3 * nu].any(dim=-1)
                wait_m = act_mask[:, 3 * nu]
                hold_m = act_mask[:, 3 * nu + 1]
                cat_mass = torch.stack(
                    [
                        torch.where(dep_m, probs[:, :nu].sum(dim=-1), torch.full_like(probs[:, 0], -1.0)),
                        torch.where(skl_m, probs[:, nu : 2 * nu].sum(dim=-1), torch.full_like(probs[:, 0], -1.0)),
                        torch.where(ret_m, probs[:, 2 * nu : 3 * nu].sum(dim=-1), torch.full_like(probs[:, 0], -1.0)),
                        torch.where(wait_m, probs[:, 3 * nu], torch.full_like(probs[:, 0], -1.0)),
                        torch.where(hold_m, probs[:, 3 * nu + 1], torch.full_like(probs[:, 0], -1.0)),
                    ],
                    dim=-1,
                )
                best_cat = cat_mass.argmax(dim=-1)
                dep_best = masked_l[:, :nu].argmax(dim=-1)
                skl_best = nu + masked_l[:, nu : 2 * nu].argmax(dim=-1)
                ret_best = 2 * nu + masked_l[:, 2 * nu : 3 * nu].argmax(dim=-1)
                wait_idx = torch.full_like(dep_best, 3 * nu)
                hold_idx = torch.full_like(dep_best, 3 * nu + 1)
                cat_actions = torch.stack([dep_best, skl_best, ret_best, wait_idx, hold_idx], dim=-1)
                a_t = cat_actions.gather(1, best_cat.unsqueeze(1)).squeeze(1)
            else:
                a_t = _masked_logits(p_logits, act_mask).argmax(dim=-1)
        elif temperature != 1.0:
            a_t = _safe_categorical(p_logits, act_mask, temperature=temperature).sample()
        else:
            a_t = p_dist_eval.sample()
        lp = p_dist_eval.log_prob(a_t)

        a_list = a_t.tolist()
        lp_list = lp.tolist()
        val_list = values.tolist()

        zero_df = torch.zeros((NUM_DIRS, self.cfg.dir_feat_dim), dtype=torch.float32)
        zero_pf_cache: dict[int, torch.Tensor] = {}
        results: list[tuple[int, int, int, float, float, torch.Tensor, torch.Tensor]] = []
        for i in range(bsz):
            nti = env_nts[i]
            zpf = zero_pf_cache.get(nti)
            if zpf is None:
                zpf = torch.zeros((nti, self.cfg.pair_tile_dim), dtype=torch.float32)
                zero_pf_cache[nti] = zpf
            results.append((a_list[i], 0, 0, float(lp_list[i]), float(val_list[i]), zpf, zero_df))

        dep_indices = [i for i, ai in enumerate(a_list) if ai < nu]
        if not dep_indices:
            return results

        dep_t = torch.tensor(dep_indices, dtype=torch.long)
        sel_u = torch.tensor([a_list[i] for i in dep_indices], dtype=torch.long)
        h_cls_d = h_cls[dep_t]
        h_tile_d = h_tile[dep_t]
        h_u_d = h_unit[dep_t, sel_u]
        t_mask_d = self._stack_pad_axis(
            [obs_list[i]["tile_action_mask"][a_list[i]] for i in dep_indices],
            axis=0,
            target_len=nt,
            pad_value=False,
        )
        pf_list = [pair_feat_fns[i](a_list[i]) for i in dep_indices]
        pf_d = self._stack_pad_axis(pf_list, axis=0, target_len=nt, pad_value=0.0)
        js_d = joint_ut[dep_t, sel_u] if joint_ut is not None else None

        t_logits = self.tile_logits(h_cls_d, h_u_d, h_tile_d, pf_d, joint_scores_sel=js_d)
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
        d_masks = None
        if all("direction_action_mask" in obs_list[i] for i in dep_indices):
            d_masks = torch.stack(
                [obs_list[i]["direction_action_mask"][a_list[i], t_list[k]] for k, i in enumerate(dep_indices)]
            )
        if d_masks is None:
            d_dist_eval = torch.distributions.Categorical(logits=d_logits)
            if deterministic:
                d_t = d_logits.argmax(dim=-1)
            elif temperature != 1.0:
                d_t = torch.distributions.Categorical(
                    logits=d_logits / max(0.05, temperature)
                ).sample()
            else:
                d_t = d_dist_eval.sample()
        else:
            d_dist_eval = _safe_categorical(d_logits, d_masks, temperature=1.0)
            if deterministic:
                d_t = _masked_logits(d_logits, d_masks).argmax(dim=-1)
            elif temperature != 1.0:
                d_t = _safe_categorical(d_logits, d_masks, temperature=temperature).sample()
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
        hierarchical_argmax: bool = False,
    ) -> tuple[int, int, int, float, float, torch.Tensor, torch.Tensor]:
        return self.act_batch(
            [obs],
            [pair_feat_fn],
            [dir_feat_fn],
            deterministic=deterministic,
            temperature=temperature,
            hierarchical_argmax=hierarchical_argmax,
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
            tile_adj_up=batch.get("tile_adj_up"),
            tile_adj_dn=batch.get("tile_adj_dn"),
            grid_static=batch.get("grid_static"),
            grid_dyn=batch.get("grid_dyn"),
            tile_rc=batch.get("tile_rc"),
            lanes=batch.get("lanes"),
            lane_valid=batch.get("lane_valid"),
            tile_lane_inc=batch.get("tile_lane_inc"),
        )
        bsz = h_cls.size(0)
        nu = h_unit.size(1)
        b_idx = torch.arange(bsz, device=h_cls.device)

        act_id = batch["act_id"]  # (B,) in [0 .. 3*Nu + 1]
        t_act = batch["t_act"]
        d_act = batch["d_act"]
        is_deploy = act_id < nu

        if self.joint_unit_tile:
            joint_ut: torch.Tensor | None = self.compute_joint_ut(
                h_cls, h_ctx, h_tile, h_unit, batch["tiles"], batch["units"]
            )
            t_mask_all = batch.get("tile_mask_all")
            if t_mask_all is None:
                t_mask_all = self._infer_tile_mask_all(
                    batch["tiles"], batch["tile_valid"], batch["units"], batch["action_mask"]
                )
        else:
            joint_ut = None
            t_mask_all = None

        p_logits = self.primary_logits(
            h_ctx, h_unit, batch["meta"], batch["units"], tile_mask_all=t_mask_all, joint_ut=joint_ut
        )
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
            js_sel = joint_ut[b_idx, safe_u] if joint_ut is not None else None

            t_logits = self.tile_logits(
                h_cls, h_u, h_tile, batch["tile_pair_feats"], joint_scores_sel=js_sel
            )
            t_dist = _safe_categorical(t_logits, safe_t_mask)
            h_t = h_tile[b_idx, t_act]
            d_logits = self.dir_logits(h_cls, h_u, h_t, batch["dir_feats"])
            d_mask = batch.get("direction_action_mask")
            if d_mask is not None:
                fallback_d = torch.zeros_like(d_mask)
                fallback_d[:, 0] = True
                safe_d_mask = torch.where(is_deploy.unsqueeze(-1), d_mask, fallback_d)
                d_dist = _safe_categorical(d_logits, safe_d_mask)
            else:
                safe_d_mask = None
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
        raw_cfg.setdefault("arch", "transformer")
        raw_cfg.setdefault("temporal_wave", False)
        raw_cfg.setdefault("use_grid_cnn", False)
        raw_cfg.setdefault("use_lanes", False)
        raw_cfg.setdefault("joint_unit_tile", False)
        cfg = TransformerConfig(**raw_cfg)
        model = cls(cfg)
        model.load_state_dict(state)
        return model, dict(ckpt.get("extra") or {})
