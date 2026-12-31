"""Virtual Operator Prototype Inference & Compositional (1-Op / 2-Op Union) Recommender.

Instead of directly classifying among 400+ operator IDs, this module:
  1. Uses a DETR-style Multi-Slot Transformer (`VirtualOpSlotTransformer`) conditioned on
     stage enemies + 3x3/4x3 VQ patterns + Track B (2/3/n-tile) + Track C (global topology)
     to infer `K` latent **Virtual Operator Spec Prototypes** `{v_1, ..., v_K}` in an
     interpretable 20-dimensional space:
       - `0..11`: 12-axis stage-conditioned combat capabilities (`CAP_AXIS_NAMES`)
       - `12..19`: 8-dim range & displacement geometry (`OP_GEO_DIM`)
     Training uses exact bipartite (Hungarian) matching against actual cleared squad members
     so slots naturally specialize without mode collapse.
  2. Reconstructs each virtual operator from the user's available `UserRoster` via
     **One-Sided Coverage** with **Union (`max`) on qualitative/geometric/threshold axes**
     and **Sum (`sum`) on throughput axes**, penalized by deployment slot & DP cost:
       - Recommends the best single operator when 1 unit reproduces the virtual spec.
       - Automatically discovers complementary **2-operator union combinations** when
         no single available operator covers the required spec (or key 6★ units are unowned).

Headless-safe: pure PyTorch + NumPy, zero PyQt5 dependency.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.core.config import RECORDS_DIR
from src.core.roster import EffectiveOperatorSpec, UserRoster, resolve_operator_spec, roster_from_clear_squad
from src.ml.clear_records import ClearRecord
from src.ml.squad_transformer import (
    CAP_AXIS_KR,
    CAP_AXIS_NAMES,
    CAP_DIM,
    STAGE_TOKEN_DIM,
    build_stage_physics_context,
    compute_loadout_stage_capabilities,
)
from src.ml.synergy_transformer import PATTERN_TOKEN_DIM, build_pattern_tokens
from src.operators.loadout import LoadoutSimilarityEngine, OperatorLoadout
from src.sim.map_patterns import MapPatternCodebook, MapPatternReconstruction
from src.sim.relational_patterns import (
    GLOBAL_TOPO_DIM,
    OP_GEO_DIM,
    REL_PATTERN_TOKEN_DIM,
    OperatorGeoProfile,
    build_global_topology_token,
    build_relational_pattern_tokens,
    extract_operator_geo_profile,
    extract_stage_relational_summary,
)
from src.sim.stage import StageProfile

VIRTUAL_OP_MODEL_FILE = RECORDS_DIR / "virtual_op_recommender.pt"

VIRTUAL_OP_DIM = CAP_DIM + OP_GEO_DIM  # 20
DEFAULT_NUM_SLOTS = 6

GEO_AXIS_NAMES: tuple[str, ...] = (
    "is_global_range",
    "max_forward_reach",
    "range_area",
    "straight_line_ratio",
    "lateral_width",
    "is_puller",
    "is_pusher",
    "is_ranged_deploy",
)
GEO_AXIS_KR: dict[str, str] = {
    "is_global_range": "글로벌 사거리",
    "max_forward_reach": "장거리 전방 사거리",
    "range_area": "광역 사거리 면적",
    "straight_line_ratio": "직선 특화 사거리",
    "lateral_width": "측면 커버 폭",
    "is_puller": "당기기 강제이동",
    "is_pusher": "밀기 강제이동",
    "is_ranged_deploy": "고지대 원거리 배치",
}

# Indices of throughput axes that combine additively (SUM) when using 2+ operators:
# single_dps(0), multi_dps(1), block_cap(5), heal_sustain(7), dp_tempo(8)
ADDITIVE_AXIS_INDICES: tuple[int, ...] = (0, 1, 5, 7, 8)
_ADDITIVE_MASK = np.zeros(VIRTUAL_OP_DIM, dtype=bool)
_ADDITIVE_MASK[list(ADDITIVE_AXIS_INDICES)] = True

# Per-axis importance weights for one-sided coverage matching
_COVERAGE_WEIGHTS = np.array(
    [
        # 12 combat axes: single, multi, burst, pierce, air, block, tank, heal, dp, cc, gimm, flex
        1.15, 1.15, 1.05, 1.10, 1.20, 1.10, 1.05, 1.20, 1.00, 0.85, 1.15, 0.70,
        # 8 geo/range axes: global, fwd, area, straight, lat, pull, push, ranged
        1.60, 0.85, 0.70, 1.25, 0.55, 1.65, 1.65, 1.10,
    ],
    dtype=np.float32,
)


@dataclass(frozen=True)
class VirtualOpMatch:
    """One 1-operator or 2-operator union match reproducing a virtual operator prototype."""

    loadouts: tuple[OperatorLoadout, ...]
    coverage: float  # One-sided requirement coverage in [0, 1]
    score: float  # coverage - slot_penalty - dp_penalty
    total_dp_cost: int
    is_combo: bool
    reproduced_axes_kr: list[str]
    gap_axes_kr: list[str]


@dataclass(frozen=True)
class VirtualOperatorSlot:
    """One inferred virtual operator prototype for a stage, with 1-op and 2-op union matches."""

    slot_idx: int
    active_prob: float
    spec_vec: np.ndarray  # shape (VIRTUAL_OP_DIM,) float32
    role_summary_kr: str
    top_requirements_kr: list[str]
    best_singles: list[VirtualOpMatch] = field(default_factory=list)
    best_pairs: list[VirtualOpMatch] = field(default_factory=list)


@dataclass(frozen=True)
class VirtualSquadRecommendation:
    """Full stage-level virtual operator slot inference and roster reconstruction."""

    stage_id: str
    stage_code: str
    slots: list[VirtualOperatorSlot]


@dataclass(frozen=True)
class VirtualOpTrainingSummary:
    """Summary returned after Hungarian-matched training on cleared records."""

    epochs: int
    records_used: int
    final_loss: float
    mean_matched_cosine: float
    mean_top5_slot_recall: float
    model_path: str


def build_loadout_virtual_vec(
    loadout: OperatorLoadout,
    stage: StageProfile,
    spec: EffectiveOperatorSpec | None = None,
    geo: OperatorGeoProfile | None = None,
) -> np.ndarray:
    """Compute the 20-dim `[12 combat cap, 8 range/geo]` vector for one loadout on `stage`."""
    cap = compute_loadout_stage_capabilities(loadout, stage, spec)
    # Soft-squash unbounded combat capabilities into a smooth ~[0, 3] scale for stable matching
    cap_scaled = np.log1p(np.maximum(0.0, cap)).astype(np.float32)
    g = geo if geo is not None else extract_operator_geo_profile(loadout)
    return np.concatenate([cap_scaled, g.geo_vec.astype(np.float32)], axis=0)


def combine_operator_specs(vecs: Sequence[np.ndarray]) -> np.ndarray:
    """Combine 1+ operator spec vectors via SUM on throughput axes and UNION (MAX) on all others."""
    if not vecs:
        return np.zeros(VIRTUAL_OP_DIM, dtype=np.float32)
    if len(vecs) == 1:
        return vecs[0].astype(np.float32, copy=True)
    stacked = np.stack(vecs, axis=0).astype(np.float32)
    out = np.max(stacked, axis=0)
    out[_ADDITIVE_MASK] = np.sum(stacked[:, _ADDITIVE_MASK], axis=0)
    return out


def one_sided_coverage(
    combined_vec: np.ndarray,
    target_vec: np.ndarray,
    *,
    weights: np.ndarray = _COVERAGE_WEIGHTS,
) -> float:
    """Compute one-sided requirement coverage in [0, 1] (overshoot incurs zero penalty)."""
    tgt = np.maximum(0.0, target_vec.astype(np.float32))
    denom = float(np.sum(weights * tgt))
    if denom <= 1e-6:
        return 1.0
    covered = np.minimum(np.maximum(0.0, combined_vec.astype(np.float32)), tgt)
    return float(np.clip(np.sum(weights * covered) / denom, 0.0, 1.0))


def describe_virtual_spec_kr(spec_vec: np.ndarray) -> tuple[str, list[str]]:
    """Generate a concise Korean role label and top requirement tags for a 20-dim virtual spec."""
    cap = spec_vec[:CAP_DIM]
    geo = spec_vec[CAP_DIM:]

    tags: list[str] = []
    if geo[0] >= 0.45:
        tags.append("글로벌 사거리")
    if geo[5] >= 0.45:
        tags.append("당기기 강제이동")
    if geo[6] >= 0.45:
        tags.append("밀기 강제이동")
    if geo[3] >= 0.65 and geo[1] >= 0.55 and geo[7] >= 0.5:
        tags.append("직선 장거리 화력")
    tags.append("고지대 원거리" if geo[7] >= 0.5 else "지상 근거리")

    # Top 3 combat capability axes
    top_cap_idx = np.argsort(-cap)[:3]
    for idx in top_cap_idx:
        if float(cap[int(idx)]) >= 0.25:
            tags.append(CAP_AXIS_KR[CAP_AXIS_NAMES[int(idx)]])

    # Build role summary
    if geo[5] >= 0.45:
        role = "당기기 강제이동 특화"
    elif geo[6] >= 0.45:
        role = "밀기 강제이동 특화"
    elif geo[0] >= 0.45:
        role = "글로벌 원거리 화력/지원"
    elif float(cap[7]) >= max(float(cap[0]), float(cap[1]), float(cap[6])) and float(cap[7]) >= 0.45:
        role = "아군 치유/유지 메딕"
    elif float(cap[8]) >= 0.55 and geo[7] < 0.5:
        role = "초반 코스트/전개 뱅가드"
    elif float(cap[5]) >= 0.55 and float(cap[6]) >= 0.55 and geo[7] < 0.5:
        role = "핵심 라인 저지 탱커"
    elif geo[7] >= 0.5:
        role = "고지대 핵심 딜러"
    else:
        role = "지상 화력/저지 가드"

    return role, tags[:5]


def _axis_diagnostics(combined: np.ndarray, target: np.ndarray) -> tuple[list[str], list[str]]:
    all_names = [CAP_AXIS_KR[k] for k in CAP_AXIS_NAMES] + [GEO_AXIS_KR[k] for k in GEO_AXIS_NAMES]
    reproduced: list[tuple[float, str]] = []
    gaps: list[tuple[float, str]] = []
    for i, nm in enumerate(all_names):
        t = float(target[i])
        if t < 0.25:
            continue
        c = float(combined[i])
        ratio = c / max(1e-6, t)
        if ratio >= 0.80:
            reproduced.append((t * float(_COVERAGE_WEIGHTS[i]), nm))
        elif ratio <= 0.55:
            gaps.append(((t - c) * float(_COVERAGE_WEIGHTS[i]), nm))
    reproduced.sort(reverse=True)
    gaps.sort(reverse=True)
    return [nm for _, nm in reproduced[:3]], [nm for _, nm in gaps[:2]]


def match_virtual_operator(
    target_vec: np.ndarray,
    candidates: Sequence[tuple[OperatorLoadout, np.ndarray]],
    *,
    top_single: int = 3,
    top_pair: int = 2,
    slot_penalty: float = 0.08,
    dp_penalty_per_cost: float = 0.0015,
    pair_shortlist: int = 24,
) -> tuple[list[VirtualOpMatch], list[VirtualOpMatch]]:
    """Find best 1-operator and 2-operator union matches reproducing `target_vec`."""
    if not candidates:
        return [], []

    # 1) Score all single candidates
    single_scored: list[tuple[float, float, int, OperatorLoadout, np.ndarray]] = []
    for lo, vec in candidates:
        cov = one_sided_coverage(vec, target_vec)
        cost = int(lo.operator.cost)
        sc = cov - dp_penalty_per_cost * cost
        single_scored.append((sc, cov, cost, lo, vec))

    single_scored.sort(key=lambda x: (-x[0], -x[1]))

    best_singles: list[VirtualOpMatch] = []
    seen_single_chars: set[str] = set()
    for sc, cov, cost, lo, vec in single_scored:
        if lo.operator.char_id in seen_single_chars:
            continue
        seen_single_chars.add(lo.operator.char_id)
        rep, gap = _axis_diagnostics(vec, target_vec)
        best_singles.append(
            VirtualOpMatch(
                loadouts=(lo,),
                coverage=round(cov, 4),
                score=round(sc, 4),
                total_dp_cost=cost,
                is_combo=False,
                reproduced_axes_kr=rep,
                gap_axes_kr=gap,
            )
        )
        if len(best_singles) >= top_single:
            break

    if top_pair <= 0 or len(candidates) < 2:
        return best_singles, []

    # 2) Fast complementary shortlist for 2-operator union combinations:
    # Take top-N by overall single coverage PLUS top complementary units covering residuals of top anchors
    anchors: list[tuple[OperatorLoadout, np.ndarray, int]] = []
    seen_a: set[str] = set()
    for _sc, _cov, cost, lo, vec in single_scored:
        if lo.operator.char_id in seen_a:
            continue
        seen_a.add(lo.operator.char_id)
        anchors.append((lo, vec, cost))
        if len(anchors) >= min(pair_shortlist, len(candidates)):
            break

    # Also collect specialists that cover strong individual axes of target_vec
    comp_pool: dict[str, tuple[OperatorLoadout, np.ndarray, int]] = {
        lo.operator.char_id: (lo, vec, cost) for lo, vec, cost in anchors
    }
    important_axes = [
        i for i in range(VIRTUAL_OP_DIM) if float(target_vec[i]) >= 0.35
    ]
    for ax in important_axes:
        best_for_ax = max(candidates, key=lambda item: float(item[1][ax]))
        cid = best_for_ax[0].operator.char_id
        if cid not in comp_pool:
            comp_pool[cid] = (best_for_ax[0], best_for_ax[1], int(best_for_ax[0].operator.cost))

    pool_list = list(comp_pool.values())
    pair_scored: list[tuple[float, float, int, OperatorLoadout, OperatorLoadout, np.ndarray]] = []
    for i in range(len(anchors)):
        lo1, v1, c1 = anchors[i]
        for j in range(len(pool_list)):
            lo2, v2, c2 = pool_list[j]
            if lo1.operator.char_id == lo2.operator.char_id:
                continue
            if lo1.operator.char_id > lo2.operator.char_id and lo2.operator.char_id in seen_a:
                continue
            comb = combine_operator_specs((v1, v2))
            cov = one_sided_coverage(comb, target_vec)
            tot_cost = c1 + c2
            sc = cov - slot_penalty - dp_penalty_per_cost * tot_cost
            pair_scored.append((sc, cov, tot_cost, lo1, lo2, comb))

    pair_scored.sort(key=lambda x: (-x[0], -x[1]))
    best_pairs: list[VirtualOpMatch] = []
    seen_pairs: set[frozenset[str]] = set()
    for sc, cov, tot_cost, lo1, lo2, comb in pair_scored:
        pkey = frozenset((lo1.operator.char_id, lo2.operator.char_id))
        if pkey in seen_pairs:
            continue
        seen_pairs.add(pkey)
        rep, gap = _axis_diagnostics(comb, target_vec)
        best_pairs.append(
            VirtualOpMatch(
                loadouts=(lo1, lo2),
                coverage=round(cov, 4),
                score=round(sc, 4),
                total_dp_cost=tot_cost,
                is_combo=True,
                reproduced_axes_kr=rep,
                gap_axes_kr=gap,
            )
        )
        if len(best_pairs) >= top_pair:
            break

    return best_singles, best_pairs


def _hungarian_match(cost_matrix: np.ndarray) -> list[tuple[int, int]]:
    """Exact minimum-cost bipartite matching for small `(K, M)` cost matrices (pure NumPy)."""
    n_rows, n_cols = cost_matrix.shape
    if n_rows == 0 or n_cols == 0:
        return []
    transposed = False
    mat = cost_matrix.astype(np.float64)
    if n_rows > n_cols:
        mat = mat.T
        n_rows, n_cols = mat.shape
        transposed = True

    # Classic O(n^2 m) Jonker-Volgenant / Hungarian shortest augmenting path
    u = np.zeros(n_rows + 1, dtype=np.float64)
    v = np.zeros(n_cols + 1, dtype=np.float64)
    p = np.zeros(n_cols + 1, dtype=np.int64)
    way = np.zeros(n_cols + 1, dtype=np.int64)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n_cols + 1, np.inf, dtype=np.float64)
        used = np.zeros(n_cols + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = np.inf
            j1 = 0
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = mat[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    pairs: list[tuple[int, int]] = []
    for j in range(1, n_cols + 1):
        if p[j] > 0:
            r, c = int(p[j] - 1), int(j - 1)
            pairs.append((c, r) if transposed else (r, c))
    pairs.sort()
    return pairs


class VirtualOpSlotTransformer(nn.Module):
    """DETR-style Multi-Slot Stage -> Virtual Operator Prototype Transformer."""

    def __init__(
        self,
        *,
        num_slots: int = DEFAULT_NUM_SLOTS,
        d_model: int = 64,
        n_heads: int = 4,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.num_slots = int(num_slots)
        self.d_model = int(d_model)

        self.enemy_in = nn.Sequential(nn.Linear(STAGE_TOKEN_DIM, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.pat_in = nn.Sequential(nn.Linear(PATTERN_TOKEN_DIM, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.rel_in = nn.Sequential(nn.Linear(REL_PATTERN_TOKEN_DIM, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.topo_in = nn.Sequential(nn.Linear(GLOBAL_TOPO_DIM, d_model), nn.LayerNorm(d_model), nn.GELU())

        self.slot_queries = nn.Parameter(torch.randn(1, num_slots, d_model) * 0.08)

        # Cross-attention: K slot queries attend over stage enemies + 3x3/4x3 + Track B + Track C
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.cross_norm = nn.LayerNorm(d_model)

        # Slot self-attention: K virtual operator slots coordinate so they specialize cleanly
        self.slot_self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.slot_norm1 = nn.LayerNorm(d_model)
        self.slot_ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.slot_norm2 = nn.LayerNorm(d_model)

        # Heads: 12 combat axes (non-negative via softplus) + 8 geo/range axes (bounded [0, 1] via sigmoid)
        self.cap_head = nn.Linear(d_model, CAP_DIM)
        self.geo_head = nn.Linear(d_model, OP_GEO_DIM)
        self.active_head = nn.Linear(d_model, 1)

    def forward(
        self,
        enemy_tokens: torch.Tensor,      # (B, E, 14)
        enemy_mask: torch.Tensor,        # (B, E)
        pat_tokens: torch.Tensor,        # (B, P, 16)
        pat_mask: torch.Tensor,          # (B, P)
        rel_tokens: torch.Tensor,        # (B, R, 16)
        rel_mask: torch.Tensor,          # (B, R)
        topo_token: torch.Tensor,        # (B, 1, 12)
        topo_mask: torch.Tensor,         # (B, 1)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = enemy_tokens.size(0)
        ctx = torch.cat(
            [
                self.enemy_in(enemy_tokens),
                self.pat_in(pat_tokens),
                self.rel_in(rel_tokens),
                self.topo_in(topo_token),
            ],
            dim=1,
        )
        ctx_mask = torch.cat([enemy_mask, pat_mask, rel_mask, topo_mask], dim=1)

        q = self.slot_queries.expand(bsz, -1, -1)
        ca, _ = self.cross_attn(q, ctx, ctx, key_padding_mask=ctx_mask, need_weights=False)
        h = self.cross_norm(q + ca)

        sa, _ = self.slot_self_attn(h, h, h, need_weights=False)
        h = self.slot_norm1(h + sa)
        h = self.slot_norm2(h + self.slot_ffn(h))

        pred_cap = F.softplus(self.cap_head(h))  # (B, K, 12) >= 0
        pred_geo = torch.sigmoid(self.geo_head(h))  # (B, K, 8) in (0, 1)
        pred_specs = torch.cat([pred_cap, pred_geo], dim=-1)  # (B, K, 20)
        active_logits = self.active_head(h).squeeze(-1)  # (B, K)
        return pred_specs, active_logits


class VirtualOpRecommender:
    """High-level trainer and inference engine for Virtual Operator inference + Union retrieval."""

    def __init__(
        self,
        loadout_engine: LoadoutSimilarityEngine,
        *,
        num_slots: int = DEFAULT_NUM_SLOTS,
        model_path: Path = VIRTUAL_OP_MODEL_FILE,
    ) -> None:
        self.loadout_engine = loadout_engine
        self.model_path = Path(model_path)
        self.model = VirtualOpSlotTransformer(num_slots=num_slots)
        self.trained_records: int = 0
        self._by_loadout_id: dict[str, OperatorLoadout] = {
            lo.loadout_id: lo for lo in loadout_engine.bundle.loadouts
        }
        self._geo_profiles: dict[str, OperatorGeoProfile] = {
            lo.loadout_id: extract_operator_geo_profile(lo) for lo in loadout_engine.bundle.loadouts
        }
        self.load_if_exists()

    def save(self) -> None:
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "num_slots": self.model.num_slots,
                "d_model": self.model.d_model,
                "trained_records": self.trained_records,
            },
            self.model_path,
        )

    def load_if_exists(self) -> bool:
        if not self.model_path.exists():
            return False
        try:
            ckpt = torch.load(self.model_path, map_location="cpu", weights_only=True)
            if int(ckpt.get("num_slots", self.model.num_slots)) != self.model.num_slots:
                self.model = VirtualOpSlotTransformer(
                    num_slots=int(ckpt["num_slots"]),
                    d_model=int(ckpt.get("d_model", 64)),
                )
            self.model.load_state_dict(ckpt["state_dict"], strict=False)
            self.trained_records = int(ckpt.get("trained_records", 0))
            return True
        except Exception:
            return False

    @staticmethod
    def _encode_stage_inputs(
        stage: StageProfile,
        codebook: MapPatternCodebook | None,
    ) -> dict[str, torch.Tensor]:
        ctx = build_stage_physics_context(stage)
        recon: MapPatternReconstruction | None = (
            codebook.reconstruct_map(stage) if codebook is not None else None
        )
        pat_tok, pat_mask = build_pattern_tokens(recon)
        rel_sum = extract_stage_relational_summary(stage)
        rel_tok, rel_mask = build_relational_pattern_tokens(rel_sum)
        topo_tok, topo_mask = build_global_topology_token(rel_sum)
        return {
            "en_tok": torch.from_numpy(ctx.stage_tokens).unsqueeze(0),
            "en_mask": torch.from_numpy(ctx.token_mask).unsqueeze(0),
            "pat_tok": torch.from_numpy(pat_tok).unsqueeze(0),
            "pat_mask": torch.from_numpy(pat_mask).unsqueeze(0),
            "rel_tok": torch.from_numpy(rel_tok).unsqueeze(0),
            "rel_mask": torch.from_numpy(rel_mask).unsqueeze(0),
            "topo_tok": torch.from_numpy(topo_tok).unsqueeze(0),
            "topo_mask": torch.from_numpy(topo_mask).unsqueeze(0),
        }

    def train_from_records(
        self,
        records: Sequence[ClearRecord],
        stage_lookup: Mapping[str, StageProfile],
        *,
        codebook: MapPatternCodebook | None = None,
        epochs: int = 20,
        lr: float = 2e-3,
        seed: int = 42,
        save: bool = True,
    ) -> VirtualOpTrainingSummary:
        """Train DETR-style K virtual operator slots with Hungarian matching against cleared squads."""
        rng = np.random.default_rng(seed)
        stage_enc_cache: dict[str, dict[str, torch.Tensor]] = {}
        vec_cache: dict[tuple[str, str, int, int, int, int, str, int], np.ndarray] = {}
        samples: list[dict] = []

        for rec in records:
            if not rec.cleared or not rec.squad:
                continue
            st = stage_lookup.get(rec.stage_id) or stage_lookup.get(rec.stage_code.lower())
            if st is None:
                continue
            squad_pairs = [
                (m, self._by_loadout_id[m.loadout_id])
                for m in rec.squad
                if m.loadout_id in self._by_loadout_id
            ]
            if not squad_pairs:
                continue
            if st.stage_id not in stage_enc_cache:
                stage_enc_cache[st.stage_id] = self._encode_stage_inputs(st, codebook)

            rec_roster = roster_from_clear_squad(rec.squad)
            target_vecs = []
            for m, lo in squad_pairs:
                vkey = (
                    st.stage_id,
                    lo.loadout_id,
                    int(m.phase),
                    int(m.level),
                    int(m.favor_percent),
                    int(m.potential_rank),
                    str(m.equip_id or ""),
                    int(m.equip_level),
                )
                v = vec_cache.get(vkey)
                if v is None:
                    sp = resolve_operator_spec(lo.operator, rec_roster)
                    v = build_loadout_virtual_vec(lo, st, sp, self._geo_profiles.get(lo.loadout_id))
                    vec_cache[vkey] = v
                target_vecs.append(v)
            samples.append(
                {
                    "enc": stage_enc_cache[st.stage_id],
                    "targets": torch.from_numpy(np.stack(target_vecs, axis=0)),  # (M, 20)
                    "weight": float(rec.quality_weight()),
                }
            )

        if not samples:
            return VirtualOpTrainingSummary(
                epochs=0,
                records_used=0,
                final_loss=0.0,
                mean_matched_cosine=0.0,
                mean_top5_slot_recall=0.0,
                model_path=str(self.model_path),
            )

        torch.manual_seed(seed)
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-2)
        w_t = torch.from_numpy(_COVERAGE_WEIGHTS)
        final_loss = 0.0

        self.model.train()
        for _ep in range(max(1, epochs)):
            perm = rng.permutation(len(samples))
            ep_loss = 0.0
            for idx in perm:
                smp = samples[int(idx)]
                enc = smp["enc"]
                targets = smp["targets"]  # (M, 20)
                opt.zero_grad()

                pred_specs, active_logits = self.model(
                    enc["en_tok"], enc["en_mask"],
                    enc["pat_tok"], enc["pat_mask"],
                    enc["rel_tok"], enc["rel_mask"],
                    enc["topo_tok"], enc["topo_mask"],
                )
                pred_s = pred_specs.squeeze(0)  # (K, 20)
                act_l = active_logits.squeeze(0)  # (K,)

                # Hungarian matching in detached numpy space
                with torch.no_grad():
                    diff = pred_s.unsqueeze(1) - targets.unsqueeze(0)  # (K, M, 20)
                    cost_mat = (diff.abs() * w_t[None, None, :]).mean(dim=-1).numpy()
                    pairs = _hungarian_match(cost_mat)

                matched_slots = [r for r, _c in pairs]
                matched_tgts = [c for _r, c in pairs]

                p_m = pred_s[matched_slots]
                t_m = targets[matched_tgts]
                reg_loss = (F.smooth_l1_loss(p_m, t_m, reduction="none") * w_t[None, :]).mean()
                cos_loss = (1.0 - F.cosine_similarity(p_m, t_m, dim=-1)).mean()

                act_target = torch.zeros_like(act_l)
                act_target[matched_slots] = 1.0
                act_loss = F.binary_cross_entropy_with_logits(act_l, act_target)

                loss = (reg_loss + 0.55 * cos_loss + 0.25 * act_loss) * smp["weight"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.5)
                opt.step()
                ep_loss += float(loss.item())
            final_loss = ep_loss / len(samples)

        # Compute training matched cosine quality
        self.model.eval()
        cos_scores: list[float] = []
        with torch.no_grad():
            for smp in samples:
                enc = smp["enc"]
                targets = smp["targets"]
                pred_specs, _ = self.model(
                    enc["en_tok"], enc["en_mask"],
                    enc["pat_tok"], enc["pat_mask"],
                    enc["rel_tok"], enc["rel_mask"],
                    enc["topo_tok"], enc["topo_mask"],
                )
                pred_s = pred_specs.squeeze(0)
                diff = pred_s.unsqueeze(1) - targets.unsqueeze(0)
                cost_mat = (diff.abs() * w_t[None, None, :]).mean(dim=-1).numpy()
                pairs = _hungarian_match(cost_mat)
                for r, c in pairs:
                    cos_v = float(F.cosine_similarity(pred_s[r : r + 1], targets[c : c + 1]).item())
                    cos_scores.append(cos_v)

        self.trained_records = len(samples)
        if save:
            self.save()

        return VirtualOpTrainingSummary(
            epochs=max(1, epochs),
            records_used=len(samples),
            final_loss=round(final_loss, 4),
            mean_matched_cosine=round(float(np.mean(cos_scores)) if cos_scores else 0.0, 4),
            mean_top5_slot_recall=0.0,
            model_path=str(self.model_path),
        )

    def recommend_for_stage(
        self,
        stage: StageProfile,
        *,
        codebook: MapPatternCodebook | None = None,
        roster: UserRoster | None = None,
        top_single: int = 3,
        top_pair: int = 2,
        active_threshold: float = 0.25,
        slot_penalty: float = 0.08,
    ) -> VirtualSquadRecommendation:
        """Infer virtual operator prototypes for `stage` and reconstruct them from `roster`."""
        active_roster = roster or UserRoster()
        enc = self._encode_stage_inputs(stage, codebook)

        self.model.eval()
        with torch.no_grad():
            pred_specs, active_logits = self.model(
                enc["en_tok"], enc["en_mask"],
                enc["pat_tok"], enc["pat_mask"],
                enc["rel_tok"], enc["rel_mask"],
                enc["topo_tok"], enc["topo_mask"],
            )
            specs_np = pred_specs.squeeze(0).numpy()  # (K, 20)
            probs_np = torch.sigmoid(active_logits.squeeze(0)).numpy()  # (K,)

        # Precompute 20-dim spec vectors for all available loadouts in user's roster
        spec_cache: dict[str, EffectiveOperatorSpec] = {}
        candidates: list[tuple[OperatorLoadout, np.ndarray]] = []
        for lo in self.loadout_engine.bundle.loadouts:
            cid = lo.operator.char_id
            sp = spec_cache.get(cid)
            if sp is None:
                sp = resolve_operator_spec(lo.operator, active_roster)
                spec_cache[cid] = sp
            if not sp.available:
                continue
            v = build_loadout_virtual_vec(lo, stage, sp, self._geo_profiles.get(lo.loadout_id))
            candidates.append((lo, v))

        slots: list[VirtualOperatorSlot] = []
        order = np.argsort(-probs_np)
        for slot_i_np in order:
            slot_i = int(slot_i_np)
            prob = float(probs_np[slot_i])
            if prob < active_threshold and len(slots) >= 2:
                continue
            vec = specs_np[slot_i]
            role_kr, tags_kr = describe_virtual_spec_kr(vec)
            singles, pairs = match_virtual_operator(
                vec,
                candidates,
                top_single=top_single,
                top_pair=top_pair,
                slot_penalty=slot_penalty,
            )
            slots.append(
                VirtualOperatorSlot(
                    slot_idx=slot_i,
                    active_prob=round(prob, 4),
                    spec_vec=vec,
                    role_summary_kr=role_kr,
                    top_requirements_kr=tags_kr,
                    best_singles=singles,
                    best_pairs=pairs,
                )
            )

        return VirtualSquadRecommendation(
            stage_id=stage.stage_id,
            stage_code=stage.code,
            slots=slots,
        )

    @staticmethod
    def build_evolution_seed_and_pool(
        rec: VirtualSquadRecommendation,
        *,
        squad_size: int = 6,
        pool_size: int = 24,
    ) -> tuple[list[OperatorLoadout], list[OperatorLoadout]]:
        """Assemble `(seed_squad, candidate_pool)` from inferred virtual slots for squad evolution.

        - `seed_squad`: top-1 unique operator per inferred virtual slot (up to `squad_size`).
        - `candidate_pool`: `seed_squad` + top singles & 2-op union members across all slots
          (up to `pool_size`), giving `evolution_mode="squad"` a compact, role-diverse search space.
        """
        seed_squad: list[OperatorLoadout] = []
        seen_seed: set[str] = set()
        for sl in rec.slots:
            for m in sl.best_singles:
                lo = m.loadouts[0]
                if lo.operator.char_id not in seen_seed:
                    seen_seed.add(lo.operator.char_id)
                    seed_squad.append(lo)
                    break
            if len(seed_squad) >= squad_size:
                break
        if len(seed_squad) < squad_size:
            for sl in rec.slots:
                for m in sl.best_singles[1:]:
                    lo = m.loadouts[0]
                    if lo.operator.char_id not in seen_seed:
                        seen_seed.add(lo.operator.char_id)
                        seed_squad.append(lo)
                        if len(seed_squad) >= squad_size:
                            break
                if len(seed_squad) >= squad_size:
                    break

        pool: list[OperatorLoadout] = list(seed_squad)
        seen_lids: set[str] = {lo.loadout_id for lo in pool}

        def _add(lo: OperatorLoadout) -> bool:
            if lo.loadout_id in seen_lids or len(pool) >= pool_size:
                return False
            seen_lids.add(lo.loadout_id)
            pool.append(lo)
            return True

        # Round-robin across slots: singles first, then 2-op union members
        max_s = max((len(sl.best_singles) for sl in rec.slots), default=0)
        for rank_i in range(max_s):
            for sl in rec.slots:
                if rank_i < len(sl.best_singles):
                    _add(sl.best_singles[rank_i].loadouts[0])
                    if len(pool) >= pool_size:
                        return seed_squad, pool

        max_p = max((len(sl.best_pairs) for sl in rec.slots), default=0)
        for rank_i in range(max_p):
            for sl in rec.slots:
                if rank_i < len(sl.best_pairs):
                    for lo in sl.best_pairs[rank_i].loadouts:
                        _add(lo)
                        if len(pool) >= pool_size:
                            return seed_squad, pool

        return seed_squad, pool

    def evolve_squad_for_stage(
        self,
        stage: StageProfile,
        *,
        codebook: MapPatternCodebook | None = None,
        level_json: dict | None = None,
        stage_repo: object | None = None,
        roster: UserRoster | None = None,
        squad_size: int = 6,
        pool_size: int = 24,
        population_size: int = 48,
        elite_count: int = 8,
        offspring_per_elite: int = 5,
        max_generations: int = 6,
        seed: int = 42,
        **evo_kwargs: object,
    ) -> tuple[VirtualSquadRecommendation, object]:
        """Neuro-Evolutionary search: VirtualOp Transformer narrows the search space,
        then `tactic_evolution` (`evolution_mode='squad'`) discovers a simulator-verified clear."""
        from src.sim.tactic_evolution import evolve_placements_with_simulator

        rec = self.recommend_for_stage(
            stage,
            codebook=codebook,
            roster=roster,
            top_single=max(4, pool_size // max(1, self.model.num_slots)),
            top_pair=3,
        )
        seed_squad, cand_pool = self.build_evolution_seed_and_pool(
            rec, squad_size=squad_size, pool_size=pool_size
        )
        evo_res = evolve_placements_with_simulator(
            stage,
            seed_squad,
            level_json=level_json,
            stage_repo=stage_repo,
            roster=roster,
            population_size=population_size,
            elite_count=elite_count,
            offspring_per_elite=offspring_per_elite,
            max_generations=max_generations,
            evolution_mode="squad",
            candidate_loadouts=cand_pool,
            seed=seed,
            **evo_kwargs,
        )
        return rec, evo_res
