"""Physics-Anchored Placement Policy & Value Transformer for Arknights tactical tile recommendation.

Architecture:
  1. 2D Relative-Position Map Encoder (`RelPos2DTransformerLayer` x 2):
     Encodes every tactically active tile `(row, col)` (deployable tiles, enemy routes,
     portals, holes, hazard/buff tiles, gimmick devices, Danger Zone threat & exposure)
     using Multi-Head Self-Attention with learnable 2D relative spatial bias.
  2. Squad Set Encoder (2-layer Pre-LN Transformer):
     Encodes all `K` squad members jointly so each operator is aware of the full squad's
     role mix, block capacity, healing presence, and range profiles.
  3. Autoregressive Cross-Attention Placement Policy (Pointer + Direction Residual Head):
     At each placement step `t = 0..K-1`, updates a live per-tile board occupancy/coverage
     tensor, cross-attends the active operator query against the updated map tokens, and
     predicts a bounded residual `delta(tile, dir) in (-4.0, +4.0)` added on top of the
     verified physics + Danger Zone prior score:

         logit(tile, dir) = physics_prior(tile, dir) + delta_transformer(tile, dir)

     Because the residual projection layer is ZERO-initialized, cold start (`trained_samples == 0`)
     reproduces the exact verified physics & Danger Zone placement with 0% regression, while
     illegal tiles receive `-inf` hard action masking.
  4. Surrogate Value Head:
     Scores any complete placement layout to predict 3★ clear probability and expected
     simulation quality score (`stars + speed_bonus`), enabling fast Beam Search and
     pre-screening inside `optimize_placements_with_simulator`.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.core.config import PLACEMENT_DATASET_FILE, PLACEMENT_MODEL_FILE
from src.ml.d4_augment import (
    D4_NON_IDENTITY,
    augment_examples_d4,
    d4_base_stage_id,
    d4_stage_is_mirrored,
    mirror_range_offsets,
)
from src.sim.danger_zone import CAMOUFLAGE_TILES, StageDangerMap, compute_stage_danger_map
from src.core.geometry import DIR_VECTORS, route_passes_cell
from src.operators.loadout import OperatorLoadout
from src.core.ranges import get_loadout_range_offsets, project_range_to_grid, resolve_token_deploy_spec
from src.sim.stage import (
    BUFF_TILE_KEYS,
    HAZARD_TILE_KEYS,
    StageProfile,
    StageRepository,
    infer_ground_routes_from_grid,
)

if TYPE_CHECKING:
    from src.ml.active_learner import RecommendedSquadMember, TilePlacementHint
    from src.operators.loadout import LoadoutSimilarityEngine
    from src.core.roster import UserRoster

ROLE_VOCAB: tuple[str, ...] = (
    "탱커",
    "강제이동",
    "뱅가드",
    "근거리/딜러",
    "대공/원딜",
    "원거리/마딜",
    "힐러",
)
ROLE_TO_IDX: dict[str, int] = {r: i for i, r in enumerate(ROLE_VOCAB)}

TILE_FEAT_DIM = 20
OP_FEAT_DIM = 18
BOARD_STATE_DIM = 6
ACTION_FEAT_DIM = 10
REL_PAIR_DIM = 6
NUM_DIRS = 4
MAX_RESIDUAL_DELTA = 12.0

# Parameter-name prefixes introduced by the compact v2.5 hidden-only stack
# (not present in the 92-key legacy checkpoints).
V2_HIDDEN_PARAM_PREFIXES: tuple[str, ...] = (
    "map_spatial_refiner.",
    "squad_map_film.",
    "policy_ctx_refiner.",
    "value_ctx_refiner.",
    "structure_refiner.",
)


@dataclass
class StagePlacementMapContext:
    """Precomputed map tile tokens, geometry tables, and Danger Zone fields for one stage."""

    stage: StageProfile
    danger_map: StageDangerMap
    rows: int
    cols: int
    ground_hits: np.ndarray  # (rows, cols)
    fly_hits: np.ndarray  # (rows, cols)
    goal_cells: list[tuple[int, int]]
    spawn_cells: list[tuple[int, int]]
    hole_cells: list[tuple[int, int]]
    hole_set: set[tuple[int, int]]
    has_fly_routes: bool
    mirror_ranges: bool
    upstream_of_tile: dict[tuple[int, int], set[tuple[int, int]]]
    tactical_tiles: list[tuple[int, int]]  # length N_tiles
    tile_to_idx: dict[tuple[int, int], int]
    tile_features: np.ndarray  # (N_tiles, TILE_FEAT_DIM) float32
    tile_coords: np.ndarray  # (N_tiles, 2) int64
    tile_coords_norm: np.ndarray  # (N_tiles, 2) float32


@dataclass(frozen=True)
class CandidateAction:
    """One legal `(row, col, direction)` candidate with exact range cells, physics prior, and action features."""

    row: int
    col: int
    tile_idx: int
    direction: int
    physics_score: float
    action_feats: np.ndarray  # (ACTION_FEAT_DIM,) float32
    base_cells: tuple[tuple[int, int], ...]
    skill_cells: tuple[tuple[int, int], ...]
    reason: str


@dataclass(frozen=True)
class PlacementSampleUnit:
    """Serialized operator placement entry inside a `PlacementExample`."""

    char_id: str
    skill_slot: int
    phase: int
    level: int
    role_tag: str
    row: int
    col: int
    direction: int
    pre_deployed: bool = False


@dataclass(frozen=True)
class PlacementExample:
    """One supervised / distilled `(Stage, Squad -> Placement, Sim Outcome)` training example."""

    stage_id: str
    stage_code: str
    units: tuple[PlacementSampleUnit, ...]
    cleared: bool
    stars: int
    leaks: int
    total_score: float
    source: str = "sim_distill"

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage_id": self.stage_id,
            "stage_code": self.stage_code,
            "units": [
                {
                    "char_id": u.char_id,
                    "skill_slot": u.skill_slot,
                    "phase": u.phase,
                    "level": u.level,
                    "role_tag": u.role_tag,
                    "row": u.row,
                    "col": u.col,
                    "direction": u.direction,
                    "pre_deployed": u.pre_deployed,
                }
                for u in self.units
            ],
            "cleared": self.cleared,
            "stars": self.stars,
            "leaks": self.leaks,
            "total_score": round(float(self.total_score), 3),
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> PlacementExample:
        units = tuple(
            PlacementSampleUnit(
                char_id=str(u["char_id"]),
                skill_slot=int(u["skill_slot"]),
                phase=int(u.get("phase", 2)),
                level=int(u.get("level", 90)),
                role_tag=str(u.get("role_tag", "근거리/딜러")),
                row=int(u["row"]),
                col=int(u["col"]),
                direction=int(u["direction"]) % 4,
                pre_deployed=bool(u.get("pre_deployed", False)),
            )
            for u in raw.get("units", ())
        )
        return cls(
            stage_id=str(raw["stage_id"]),
            stage_code=str(raw.get("stage_code", raw["stage_id"])),
            units=units,
            cleared=bool(raw.get("cleared", False)),
            stars=int(raw.get("stars", 0)),
            leaks=int(raw.get("leaks", 0)),
            total_score=float(raw.get("total_score", 0.0)),
            source=str(raw.get("source", "sim_distill")),
        )


@dataclass(frozen=True)
class PlacementTrainingSummary:
    """Summary returned after training the Placement Policy & Value Transformer."""

    epochs: int
    total_examples: int
    expert_examples: int
    initial_loss: float
    final_loss: float
    policy_top1_acc: float
    value_mae: float
    model_path: str
    elapsed_sec: float = 0.0
    objective: str = "legacy"
    policy_loss: float = 0.0
    value_loss: float = 0.0
    unlikelihood_loss: float = 0.0
    rank_loss: float = 0.0


@dataclass(frozen=True)
class PlacementRollout:
    """One stochastic sequential placement rollout with policy log-probabilities (for RL)."""

    hints: list[Any]
    logprob_sum: float
    step_logprobs: tuple[float, ...]
    fallback_steps: int = 0
    temperature: float = 1.0


@dataclass(frozen=True)
class ScoredPlacementBeam:
    """One complete beam-search candidate placement with policy log-prob and surrogate value."""

    hints: list[TilePlacementHint]
    policy_score: float
    predicted_clear_prob: float
    predicted_sim_score: float
    combined_rank_score: float


def placement_member_priority(role_tag: str) -> int:
    """Canonical sequential ordering: Frontline/Shift -> Melee -> Ranged DPS -> Healers."""
    if role_tag in ("탱커", "강제이동"):
        return 0
    if role_tag in ("뱅가드", "근거리/딜러"):
        return 1
    if role_tag in ("대공/원딜", "원거리/마딜"):
        return 2
    return 3


def _min_manhattan(r: int, c: int, targets: Sequence[tuple[int, int]]) -> float:
    if not targets:
        return 4.0
    return float(min(abs(r - tr) + abs(c - tc) for tr, tc in targets))


def extract_stage_map_context(
    stage: StageProfile,
    danger_map: StageDangerMap | None = None,
) -> StagePlacementMapContext:
    """Extract normalized 2D tile tokens, route traffic, Danger Zone fields, and upstream engagement map."""
    grid = stage.tile_grid
    rows = len(grid)
    cols = len(grid[0]) if rows else 0
    dmap = danger_map if danger_map is not None else compute_stage_danger_map(stage)
    routes = stage.routes_preview or infer_ground_routes_from_grid(grid)
    ground_routes = [rt for rt in routes if rt.motion_mode != "FLY"]
    fly_routes = [rt for rt in routes if rt.motion_mode == "FLY"]

    ground_hits = np.zeros((rows, cols), dtype=np.float32)
    fly_hits = np.zeros((rows, cols), dtype=np.float32)
    goal_cells: list[tuple[int, int]] = []
    spawn_cells: list[tuple[int, int]] = []
    hole_cells: list[tuple[int, int]] = []

    device_cells: set[tuple[int, int]] = {
        (d.row, d.col)
        for d in stage.predefined_devices
        if (not d.is_card) and 0 <= d.row < rows and 0 <= d.col < cols
    }

    for r in range(rows):
        for c in range(cols):
            tk = grid[r][c].tile_key
            if tk in ("tile_end", "tile_end_cooperate", "tile_act6fun_end"):
                goal_cells.append((r, c))
            elif tk in ("tile_start", "tile_ftstart", "tile_flystart", "tile_start_cooperate"):
                spawn_cells.append((r, c))
            elif tk == "tile_hole":
                hole_cells.append((r, c))
            for rt in ground_routes:
                if route_passes_cell(rt, c, r):
                    ground_hits[r, c] += 1.0
            for rt in fly_routes:
                if route_passes_cell(rt, c, r):
                    fly_hits[r, c] += 1.0

    # Map each ground tile -> upstream incoming tile(s) where hitbox-blocked enemies physically halt
    upstream_of_tile: dict[tuple[int, int], set[tuple[int, int]]] = {}
    for rt in ground_routes:
        pts_rt = rt.points
        if len(pts_rt) < 2:
            continue
        for i_pt in range(len(pts_rt) - 1):
            c0, r0 = int(round(pts_rt[i_pt][0])), int(round(pts_rt[i_pt][1]))
            c1, r1 = int(round(pts_rt[i_pt + 1][0])), int(round(pts_rt[i_pt + 1][1]))
            steps = max(abs(c1 - c0), abs(r1 - r0))
            if steps <= 0:
                continue
            prev_rc = (r0, c0)
            for s_k in range(1, steps + 1):
                frac = s_k / float(steps)
                cur_rc_pt = (int(round(r0 + (r1 - r0) * frac)), int(round(c0 + (c1 - c0) * frac)))
                if cur_rc_pt != prev_rc:
                    upstream_of_tile.setdefault(cur_rc_pt, set()).add(prev_rc)
                    prev_rc = cur_rc_pt

    max_g = max(1.0, float(ground_hits.max())) if ground_hits.size else 1.0
    max_f = max(1.0, float(fly_hits.max())) if fly_hits.size else 1.0
    max_span = max(1.0, float(rows + cols - 2))

    tactical_tiles: list[tuple[int, int]] = []
    tile_to_idx: dict[tuple[int, int], int] = {}
    feat_rows: list[list[float]] = []
    coord_rows: list[tuple[int, int]] = []
    coord_norm_rows: list[tuple[float, float]] = []

    spawn_set = set(spawn_cells)
    goal_set = set(goal_cells)
    hole_set = set(hole_cells)

    for r in range(rows):
        for c in range(cols):
            cell = grid[r][c]
            bt = cell.buildable_type
            tk = cell.tile_key
            gh = float(ground_hits[r, c])
            fh = float(fly_hits[r, c])
            is_sp = (r, c) in spawn_set
            is_gl = (r, c) in goal_set
            is_hl = (r, c) in hole_set
            has_dev = (r, c) in device_cells
            # Include all deployable, path, portal, hole, or gimmick-device tiles
            if bt == "NONE" and gh <= 0.0 and fh <= 0.0 and not (is_sp or is_gl or is_hl or has_dev):
                continue

            tile_to_idx[(r, c)] = len(tactical_tiles)
            tactical_tiles.append((r, c))
            coord_rows.append((r, c))
            coord_norm_rows.append(
                (r / max(1.0, float(rows - 1)), c / max(1.0, float(cols - 1)))
            )

            dg = _min_manhattan(r, c, goal_cells) / max_span
            ds = _min_manhattan(r, c, spawn_cells) / max_span

            feat_rows.append(
                [
                    1.0 if bt in ("MELEE", "ALL") else 0.0,
                    1.0 if bt in ("RANGED", "ALL") else 0.0,
                    1.0 if bt == "ALL" else 0.0,
                    1.0 if cell.passable_mask == "ALL" else 0.0,
                    1.0 if tk in HAZARD_TILE_KEYS else 0.0,
                    1.0 if tk in BUFF_TILE_KEYS else 0.0,
                    1.0 if tk == "tile_defup" else 0.0,
                    1.0 if tk == "tile_healing" else 0.0,
                    1.0 if tk == "tile_gazebo" else 0.0,
                    1.0 if tk in CAMOUFLAGE_TILES else 0.0,
                    1.0 if is_hl else 0.0,
                    1.0 if is_sp else 0.0,
                    1.0 if is_gl else 0.0,
                    1.0 if has_dev else 0.0,
                    gh / max_g,
                    fh / max_f,
                    dmap.threat_at(r, c),
                    dmap.exposure_at(r, c),
                    min(1.0, dg),
                    min(1.0, ds),
                ]
            )

    if not tactical_tiles and rows > 0 and cols > 0:
        tactical_tiles = [(0, 0)]
        tile_to_idx = {(0, 0): 0}
        feat_rows = [[0.0] * TILE_FEAT_DIM]
        coord_rows = [(0, 0)]
        coord_norm_rows = [(0.0, 0.0)]

    return StagePlacementMapContext(
        stage=stage,
        danger_map=dmap,
        rows=rows,
        cols=cols,
        ground_hits=ground_hits,
        fly_hits=fly_hits,
        goal_cells=goal_cells,
        spawn_cells=spawn_cells,
        hole_cells=hole_cells,
        hole_set=hole_set,
        has_fly_routes=bool(fly_routes),
        upstream_of_tile=upstream_of_tile,
        tactical_tiles=tactical_tiles,
        tile_to_idx=tile_to_idx,
        mirror_ranges=d4_stage_is_mirrored(stage.stage_id),
        tile_features=np.asarray(feat_rows, dtype=np.float32),
        tile_coords=np.asarray(coord_rows, dtype=np.int64),
        tile_coords_norm=np.asarray(coord_norm_rows, dtype=np.float32),
    )


def extract_operator_feature_vector(
    loadout: OperatorLoadout,
    role_tag: str,
    phase: int = 2,
) -> np.ndarray:
    """Compute the 18-dim static feature vector for one operator in the squad."""
    f = loadout.features
    op = loadout.operator
    base_offs, skill_offs, _, _ = get_loadout_range_offsets(loadout, phase=phase)
    role_oh = [0.0] * len(ROLE_VOCAB)
    r_idx = ROLE_TO_IDX.get(role_tag, ROLE_TO_IDX["근거리/딜러"])
    role_oh[r_idx] = 1.0

    is_ranged = 1.0 if f.get("is_ranged", 0.0) >= 0.5 else 0.0
    can_high = 1.0 if f.get("high_ground_melee", 0.0) >= 0.5 else 0.0
    is_heal = 1.0 if (role_tag == "힐러" or f.get("active_is_heal", 0.0) >= 0.5) else 0.0
    is_shift = 1.0 if role_tag == "강제이동" else 0.0
    is_tanky = (
        1.0
        if (
            role_tag == "탱커"
            or op.sub_profession_id == "unyield"
            or (op.max_hp >= 3000 and op.defense >= 480)
        )
        else 0.0
    )
    has_summon = 1.0 if resolve_token_deploy_spec(loadout) is not None else 0.0

    cost_norm = min(1.0, max(0.0, float(op.cost)) / 36.0)
    block_norm = min(1.0, max(0.0, float(op.block_cnt)) / 4.0)
    rng_norm = min(1.0, len(base_offs) / 16.0)
    sk_expand = min(1.0, max(0.0, float(len(set(skill_offs) - set(base_offs)))) / 12.0)
    dps_norm = min(1.0, max(0.0, float(f.get("combined_cycle_dps", 0.0))) / 2500.0)

    return np.asarray(
        [
            *role_oh,
            is_ranged,
            can_high,
            is_heal,
            is_shift,
            is_tanky,
            has_summon,
            cost_norm,
            block_norm,
            rng_norm,
            sk_expand,
            dps_norm,
        ],
        dtype=np.float32,
    )


def enumerate_operator_candidates(
    map_ctx: StagePlacementMapContext,
    loadout: OperatorLoadout,
    role_tag: str,
    phase: int,
    *,
    used_tiles: set[tuple[int, int]],
    melee_placed: set[tuple[int, int]],
    ranged_placed: set[tuple[int, int]],
    melee_engage_tiles: set[tuple[int, int]],
    all_placed: set[tuple[int, int]],
) -> tuple[list[CandidateAction], str, str]:
    """Enumerate all legal `(row, col, direction)` placements with exact physics priors & action features."""
    grid = map_ctx.stage.tile_grid
    rows, cols = map_ctx.rows, map_ctx.cols
    dmap = map_ctx.danger_map
    ground_hits = map_ctx.ground_hits
    fly_hits = map_ctx.fly_hits
    goal_cells = map_ctx.goal_cells
    spawn_cells = map_ctx.spawn_cells
    hole_cells = map_ctx.hole_cells
    hole_set = map_ctx.hole_set

    f = loadout.features
    op = loadout.operator
    is_ranged = f["is_ranged"] >= 0.5
    can_high_melee = f["high_ground_melee"] >= 0.5
    is_heal = role_tag == "힐러"
    is_air = role_tag == "대공/원딜"
    is_shift = role_tag == "강제이동"
    is_tanky = (
        role_tag == "탱커"
        or op.sub_profession_id == "unyield"
        or (op.max_hp >= 3000 and op.defense >= 480)
    )

    base_offs, skill_offs, base_rid, skill_lbl = get_loadout_range_offsets(loadout, phase=phase)
    if getattr(map_ctx, "mirror_ranges", False):
        base_offs = mirror_range_offsets(base_offs)
        skill_offs = mirror_range_offsets(skill_offs)
    has_distinct_skill = set(skill_offs) != set(base_offs)
    tok_spec = resolve_token_deploy_spec(loadout)
    needs_in_range_summon_tile = bool(tok_spec is not None and tok_spec.must_be_in_owner_range)

    candidates: list[CandidateAction] = []
    for r in range(rows):
        for c in range(cols):
            if (r, c) in used_tiles:
                continue
            cell = grid[r][c]
            bt = cell.buildable_type
            if bt == "NONE":
                continue
            if is_ranged and bt not in ("RANGED", "ALL"):
                continue
            if not is_ranged and bt not in ("MELEE", "ALL") and not (can_high_melee and bt == "RANGED"):
                continue

            tile_idx = map_ctx.tile_to_idx.get((r, c))
            if tile_idx is None:
                continue

            tk = cell.tile_key
            tile_base_sc = 0.0
            if tk in HAZARD_TILE_KEYS:
                tile_base_sc -= 3.5
            if tk == "tile_healing":
                tile_base_sc += 1.2
            elif tk == "tile_defup" and not is_ranged:
                tile_base_sc += 1.6
            elif tk == "tile_gazebo" and is_air:
                tile_base_sc += 2.4
            elif tk in ("tile_grass", "tile_reed", "tile_reedw", "tile_smog"):
                tile_base_sc += 0.9

            exp_here = dmap.exposure_at(r, c)
            threat_here = dmap.threat_at(r, c)
            if is_heal:
                tile_base_sc -= exp_here * 2.8
            elif is_ranged:
                tile_base_sc -= exp_here * 2.0
                if exp_here >= 0.45 and any(abs(r - rr) + abs(c - rc) <= 1 for rr, rc in ranged_placed):
                    tile_base_sc -= 1.25
            elif not is_tanky:
                tile_base_sc -= exp_here * 1.0
            else:
                tile_base_sc += threat_here * 1.25 - exp_here * 0.20

            near_allies_cnt = sum(1 for ar, ac in all_placed if abs(r - ar) + abs(c - ac) <= 1)

            for d_idx in range(4):
                b_cells = project_range_to_grid(r, c, d_idx, base_offs, rows, cols)
                s_cells = (
                    project_range_to_grid(r, c, d_idx, skill_offs, rows, cols)
                    if has_distinct_skill
                    else b_cells
                )
                b_set = set(b_cells)
                s_extra = [pt for pt in s_cells if pt not in b_set]
                vx, vy = DIR_VECTORS[d_idx]

                sc = tile_base_sc
                reason = ""

                if spawn_cells:
                    sr = sum(p[0] for p in spawn_cells) / len(spawn_cells)
                    sc_x = sum(p[1] for p in spawn_cells) / len(spawn_cells)
                    sc += 0.04 * (vx * (sc_x - c) + vy * (sr - r))

                g_base = sum(float(ground_hits[nr, nc]) for nr, nc in b_cells)
                g_sk = sum(float(ground_hits[nr, nc]) for nr, nc in s_extra)
                a_base = sum(float(fly_hits[nr, nc]) for nr, nc in b_cells)
                a_sk = sum(float(fly_hits[nr, nc]) for nr, nc in s_extra)
                dz_base = sum(dmap.threat_at(nr, nc) for nr, nc in b_cells)
                dz_sk = sum(dmap.threat_at(nr, nc) for nr, nc in s_extra)
                eng_cov = sum(1.0 for pt in b_cells if pt in melee_engage_tiles)
                ally_cov = sum(1.0 for pt in b_cells if pt in all_placed)

                if is_shift and hole_set:
                    dh = _min_manhattan(r, c, hole_cells)
                    hits_hole = sum(1 for pt in b_cells if pt in hole_set)
                    if dh <= 1.1:
                        sc += 4.2 + hits_hole * 2.2 + g_base * 0.9
                        reason = f"구멍 인접 낙사 포인트 (사거리 {len(b_cells)}칸)"
                    else:
                        sc += hits_hole * 1.5 + g_base * 0.7 - dh * 0.35
                        reason = "적 이동 경로 강제이동 교란"
                elif not is_ranged:
                    gh = float(ground_hits[r, c])
                    dg = _min_manhattan(r, c, goal_cells)
                    choke_bonus = max(0.0, 2.2 - abs(dg - 2.3) * 0.55)
                    adj_high = sum(
                        1
                        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1))
                        if 0 <= r + dr < rows
                        and 0 <= c + dc < cols
                        and grid[r + dr][c + dc].buildable_type in ("RANGED", "ALL")
                    )
                    spread_pen = sum(1.2 for mr, mc in melee_placed if abs(r - mr) + abs(c - mc) <= 1)
                    rng_ground = sum(float(ground_hits[nr, nc]) for nr, nc in b_cells if (nr, nc) != (r, c))
                    ally_sk = (
                        sum(1.6 for pt in s_cells if pt in all_placed)
                        if (f["hybrid_healer"] >= 0.5 or f["active_is_heal"] >= 0.5)
                        else 0.0
                    )
                    sc += (
                        gh * 2.4
                        + choke_bonus
                        + adj_high * 0.35
                        + rng_ground * 0.55
                        + g_sk * 0.28
                        + dz_base * 0.65
                        + dz_sk * 0.30
                        + ally_sk
                        - spread_pen * 0.5
                    )
                    if tk == "tile_defup":
                        reason = f"방어 룬 위 핵심 저지 ({base_rid})"
                    elif is_tanky and threat_here >= 0.60:
                        reason = f"위험 영역 요충지 선제 저지 ({base_rid})"
                    elif gh >= 2.0:
                        reason = f"적 경로 {int(gh)}개 교차 요충지 저지 ({base_rid})"
                    elif gh >= 1.0:
                        reason = f"지상 적 이동 경로 차단 ({base_rid})"
                    else:
                        reason = f"전선 측면 사거리({base_rid}) 지원"
                elif is_heal:
                    cov_m_base = sum(3.2 for pt in b_cells if pt in melee_placed)
                    cov_a_base = sum(1.3 for pt in b_cells if pt in all_placed)
                    cov_m_skill = sum(1.4 for pt in s_extra if pt in melee_placed)
                    cov_a_skill = sum(0.6 for pt in s_extra if pt in all_placed)
                    sc += cov_m_base + cov_a_base + cov_m_skill + cov_a_skill + (0.6 if tk in BUFF_TILE_KEYS else 0.0)
                    covered_n = sum(1 for pt in set(b_cells) | set(s_cells) if pt in all_placed)
                    safe_tag = " · 위험 회피" if exp_here <= 0.35 else ""
                    reason = (
                        f"사거리({base_rid}) 내 아군 {covered_n}명 치유 커버{safe_tag}"
                        if covered_n > 0
                        else f"중앙 고지대 치유 전개 ({base_rid})"
                    )
                else:
                    blk_base = (
                        sum(1.7 for pt in b_cells if pt in melee_engage_tiles)
                        + sum(0.45 for pt in b_cells if pt in melee_placed)
                    )
                    blk_sk = (
                        sum(0.75 for pt in s_extra if pt in melee_engage_tiles)
                        + sum(0.20 for pt in s_extra if pt in melee_placed)
                    )
                    if is_air and map_ctx.has_fly_routes:
                        sc += a_base * 2.4 + a_sk * 0.9 + g_base * 0.75 + g_sk * 0.30 + blk_base * 0.6 + dz_base * 0.70 + dz_sk * 0.30
                        reason = (
                            f"대공 룬·사거리({base_rid}) 비행 화력 집중"
                            if tk == "tile_gazebo"
                            else f"사거리({base_rid}) 비행 경로 대공 커버"
                        )
                    else:
                        sc += g_base * 1.15 + g_sk * 0.45 + a_base * 0.85 + a_sk * 0.35 + blk_base + blk_sk + dz_base * 0.95 + dz_sk * 0.42
                        sk_tag = f"→{skill_lbl}" if has_distinct_skill else ""
                        if dz_base >= 1.2:
                            safe_prefix = "안전 지대→" if exp_here <= 0.35 else ""
                            reason = f"{safe_prefix}위험 영역 선제 화력 집중 ({base_rid}{sk_tag})"
                        else:
                            reason = (
                                f"사거리({base_rid}{sk_tag}) 저지선 집중 화력"
                                if blk_base > 0
                                else f"사거리({base_rid}{sk_tag}) 경로 커버"
                            )

                if needs_in_range_summon_tile and tok_spec is not None:
                    t_pos = tok_spec.token.position
                    valid_bt = (
                        ("MELEE", "ALL")
                        if t_pos == "MELEE"
                        else (("RANGED", "ALL") if t_pos == "RANGED" else ("MELEE", "RANGED", "ALL"))
                    )
                    summon_spot_best = max(
                        (
                            float(ground_hits[nr, nc]) * 1.4 + 0.5
                            for nr, nc in b_cells
                            if (nr, nc) != (r, c)
                            and (nr, nc) not in used_tiles
                            and grid[nr][nc].buildable_type in valid_bt
                        ),
                        default=0.0,
                    )
                    sc += summon_spot_best * 0.9

                act_feats = np.asarray(
                    [
                        min(2.0, g_base / 6.0),
                        min(2.0, g_sk / 6.0),
                        min(2.0, a_base / 4.0),
                        min(2.0, a_sk / 4.0),
                        min(2.0, dz_base / 3.0),
                        min(2.0, dz_sk / 3.0),
                        exp_here,
                        min(2.0, eng_cov / 2.0),
                        min(2.0, ally_cov / 3.0),
                        min(1.5, near_allies_cnt / 3.0),
                    ],
                    dtype=np.float32,
                )

                candidates.append(
                    CandidateAction(
                        row=r,
                        col=c,
                        tile_idx=tile_idx,
                        direction=d_idx,
                        physics_score=float(sc),
                        action_feats=act_feats,
                        base_cells=tuple(b_cells),
                        skill_cells=tuple(s_cells),
                        reason=reason,
                    )
                )

    return candidates, base_rid, skill_lbl


def update_board_state_inplace(
    board_state: np.ndarray,
    map_ctx: StagePlacementMapContext,
    *,
    tile_idx: int,
    row: int,
    col: int,
    is_ranged: bool,
    is_heal: bool,
    base_cells: Sequence[tuple[int, int]],
) -> None:
    """Update dynamic `(N_tiles, BOARD_STATE_DIM)` occupancy & coverage channels after placing one operator."""
    if 0 <= tile_idx < board_state.shape[0]:
        if is_heal:
            board_state[tile_idx, 2] = 1.0
        elif is_ranged:
            board_state[tile_idx, 1] = 1.0
        else:
            board_state[tile_idx, 0] = 1.0

    if not is_ranged:
        up_set = map_ctx.upstream_of_tile.get((row, col))
        eng_targets = up_set if up_set else {(row, col)}
        for erc in eng_targets:
            e_idx = map_ctx.tile_to_idx.get(erc)
            if e_idx is not None:
                board_state[e_idx, 3] = 1.0

    cov_col = 5 if is_heal else 4
    for rc in base_cells:
        c_idx = map_ctx.tile_to_idx.get(rc)
        if c_idx is not None:
            board_state[c_idx, cov_col] = min(2.0, board_state[c_idx, cov_col] + 0.35)


# ------------------------------------------------------------------ Neural Architecture
class RelPos2DTransformerLayer(nn.Module):
    """Pre-LN Multi-Head Self-Attention layer with 2D relative geometric attention bias."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.10):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,  # (B, N, D)
        rel_bias: torch.Tensor,  # (B, H, N, N)
        key_padding_mask: torch.Tensor | None = None,  # (B, N) True=pad
    ) -> torch.Tensor:
        bsz, n_tok, dim = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, n_tok, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each (B, N, H, Dh)
        q = q.transpose(1, 2)  # (B, H, N, Dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale + rel_bias
        if key_padding_mask is not None:
            scores = scores.masked_fill(key_padding_mask[:, None, None, :], -1e9)
        attn = self.attn_drop(torch.softmax(scores, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, n_tok, dim)
        x = x + self.resid_drop(self.proj(out))
        x = x + self.ffn(self.norm2(x))
        return x


class RMSNorm(nn.Module):
    """Lightweight Root-Mean-Square Layer Normalization (ported from lab rl_model.py)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * inv_rms * self.weight


class SwiGLUFFN(nn.Module):
    """Compact gated SwiGLU feed-forward block."""

    def __init__(self, d_model: int, hidden_dim: int | None = None, dropout: float = 0.10):
        super().__init__()
        if hidden_dim is None:
            raw = int(round((d_model * 4.0 / 3.0) / 8.0)) * 8
            hidden = max(16, raw)
        else:
            hidden = int(hidden_dim)
        self.w12 = nn.Linear(d_model, hidden * 2, bias=False)
        self.w3 = nn.Linear(hidden, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.drop(self.w3(F.silu(a) * b))


def _masked_pool_mean_max(
    x: torch.Tensor, mask: torch.Tensor | None = None
) -> torch.Tensor:
    """Masked concat(mean, max) pool over dim=1 -> `(B, 2*D)`."""
    if mask is None:
        return torch.cat([x.mean(dim=1), x.amax(dim=1)], dim=-1)
    valid = (~mask.bool()).unsqueeze(-1)
    mf = valid.to(x.dtype)
    denom = mf.sum(dim=1).clamp(min=1.0)
    mean = (x * mf).sum(dim=1) / denom
    any_v = valid.any(dim=1)
    max_raw = x.masked_fill(~valid, -1e4).amax(dim=1)
    max_v = torch.where(any_v, max_raw, torch.zeros_like(max_raw))
    return torch.cat([mean, max_v], dim=-1)


class RouteSpatialGNNRefiner(nn.Module):
    """Compact 2D RBF + directional route-flow GNN refiner with single zero-init LayerScale gate."""

    def __init__(self, d_model: int, dropout: float = 0.10, rank: int = 24) -> None:
        super().__init__()
        r = max(16, min(d_model, int(rank)))
        self.norm1 = RMSNorm(d_model)
        self.down = nn.Linear(d_model, r, bias=False)
        self.w_loc = nn.Linear(r, r, bias=False)
        self.w_up = nn.Linear(r, r, bias=False)
        self.w_dn = nn.Linear(r, r, bias=False)
        self.up = nn.Linear(r, d_model, bias=False)
        self.drop = nn.Dropout(dropout)
        self.gamma_loc = nn.Parameter(torch.tensor(0.8))
        # Single zero-init gate: exact legacy output at step 0, immediate gradient on step 1.
        self.gate = nn.Parameter(torch.zeros(d_model))

    def forward(
        self,
        h: torch.Tensor,  # (B, N, D)
        tile_coords: torch.Tensor,  # (B, N, 2)
        tile_feats: torch.Tensor,  # (B, N, TILE_FEAT_DIM)
        tile_mask: torch.Tensor | None = None,  # (B, N) bool True=pad
    ) -> torch.Tensor:
        bsz, n_tok, _ = h.shape
        if n_tok <= 1:
            return h
        dev = h.device
        if tile_mask is None:
            valid = torch.ones((bsz, n_tok), dtype=torch.bool, device=dev)
        else:
            valid = ~tile_mask.bool()
        c = tile_coords.float()
        dr = c[:, :, None, 0] - c[:, None, :, 0]
        dc = c[:, :, None, 1] - c[:, None, :, 1]
        manh = dr.abs() + dc.abs()
        euclid = torch.sqrt(dr.pow(2) + dc.pow(2) + 1e-6)
        eye = torch.eye(n_tok, dtype=torch.bool, device=dev).unsqueeze(0)
        key_valid = valid[:, None, :] & (~eye)

        # 1) Local 2D RBF spatial affinity
        slope = F.softplus(self.gamma_loc)
        loc_logits = (-slope * euclid).masked_fill(~key_valid, -1e9)
        a_loc = torch.softmax(loc_logits, dim=-1) * valid[:, :, None].to(h.dtype)
        a_loc = a_loc * key_valid.to(h.dtype)

        # 2) Directional route-flow affinity (upstream: dg_j > dg_i; downstream: dg_j < dg_i)
        # Keep non-route high-ground tiles connected via small base weight so ranged tiles aren't starved.
        dg = tile_feats[:, :, 18]  # normalized distance to goal
        traffic = (tile_feats[:, :, 14] + tile_feats[:, :, 15]).clamp_min(0.0)  # ground + fly hits
        near = (manh <= 2.01) & key_valid
        up_mask = near & (dg[:, None, :] > dg[:, :, None] + 1e-4)
        dn_mask = near & (dg[:, None, :] < dg[:, :, None] - 1e-4)
        w_src = (traffic[:, None, :] + 0.15) / (1.0 + euclid)
        up_w = w_src * up_mask.to(h.dtype)
        dn_w = w_src * dn_mask.to(h.dtype)
        a_up = up_w / up_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        a_dn = dn_w / dn_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        nh = self.down(self.norm1(h))
        msg = (
            torch.bmm(a_loc, self.w_loc(nh))
            + torch.bmm(a_up, self.w_up(nh))
            + torch.bmm(a_dn, self.w_dn(nh))
        )
        delta = self.drop(self.up(F.silu(msg)))
        delta = delta * valid.unsqueeze(-1).to(h.dtype)
        return h + self.gate.view(1, 1, -1) * delta


class SquadMapFiLMRefiner(nn.Module):
    """O(N+K) bidirectional masked mean+max FiLM conditioning (inspired by lab DeepSetsBlock)."""

    def __init__(self, d_model: int, bottleneck: int = 24) -> None:
        super().__init__()
        b = max(16, min(d_model, int(bottleneck)))
        self.norm_t = RMSNorm(d_model)
        self.norm_s = RMSNorm(d_model)
        self.tile_pool_proj = nn.Linear(d_model * 2, b, bias=False)
        self.squad_pool_proj = nn.Linear(d_model * 2, b, bias=False)
        self.tile_to_squad_film = nn.Linear(b, d_model * 2)
        self.squad_to_tile_film = nn.Linear(b, d_model * 2)
        self.gate_t = nn.Parameter(torch.zeros(d_model))
        self.gate_s = nn.Parameter(torch.zeros(d_model))

    def forward(
        self,
        h_tile: torch.Tensor,  # (B, N, D)
        h_squad: torch.Tensor,  # (B, K, D)
        op_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        nt = self.norm_t(h_tile)
        ns = self.norm_s(h_squad)
        t_ctx = F.silu(self.tile_pool_proj(_masked_pool_mean_max(nt, None)))
        s_ctx = F.silu(self.squad_pool_proj(_masked_pool_mean_max(ns, op_mask)))
        st, bt = self.squad_to_tile_film(s_ctx).chunk(2, dim=-1)
        ss, bs = self.tile_to_squad_film(t_ctx).chunk(2, dim=-1)
        mod_t = nt * (0.5 * torch.tanh(st).unsqueeze(1)) + bt.unsqueeze(1)
        mod_s = ns * (0.5 * torch.tanh(ss).unsqueeze(1)) + bs.unsqueeze(1)
        ht_out = h_tile + self.gate_t.view(1, 1, -1) * mod_t
        hs_out = h_squad + self.gate_s.view(1, 1, -1) * mod_s
        if op_mask is not None:
            hs_out = torch.where(op_mask.bool().unsqueeze(-1), h_squad, hs_out)
        return ht_out, hs_out


class PolicyContextRefiner(nn.Module):
    """Fuses remaining-squad summary + global board coverage into candidate hidden features."""

    def __init__(self, d_model: int, dropout: float = 0.10, bottleneck: int = 32) -> None:
        super().__init__()
        b = max(16, min(d_model, int(bottleneck)))
        self.norm = RMSNorm(d_model * 3 + 1)
        self.fc1 = nn.Linear(d_model * 3 + 1, b, bias=False)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(b, d_model, bias=False)
        self.gate = nn.Parameter(torch.zeros(d_model))

    def forward(
        self,
        legacy_h: torch.Tensor,  # (C, D)
        h_c: torch.Tensor,  # (C, D)
        h_dyn: torch.Tensor,  # (N, D)
        board_state: torch.Tensor,  # (N, BOARD_STATE_DIM)
        h_squad_all: torch.Tensor | None,
        op_idx: int | None,
    ) -> torch.Tensor:
        n_cand, d_model = legacy_h.shape
        if h_squad_all is not None and h_squad_all.shape[0] > 0 and op_idx is not None:
            k_total = h_squad_all.shape[0]
            placed_frac = float(max(0, min(k_total, int(op_idx)))) / max(1.0, float(k_total))
            if int(op_idx) + 1 < k_total:
                rem_vec = h_squad_all[int(op_idx) + 1 :].mean(dim=0)
            else:
                rem_vec = h_c.new_zeros(d_model)
        else:
            placed_frac = 0.0
            rem_vec = h_c.new_zeros(d_model)

        occ_w = board_state[:, :3].sum(dim=-1).clamp(0.0, 1.0)
        uncov_w = (1.0 - board_state[:, 4].clamp(0.0, 1.0)) * (1.0 - occ_w)
        occ_pool = (h_dyn * occ_w.unsqueeze(-1)).sum(dim=0) / occ_w.sum().clamp_min(1.0)
        uncov_pool = (h_dyn * uncov_w.unsqueeze(-1)).sum(dim=0) / uncov_w.sum().clamp_min(1.0)
        board_ctx = occ_pool - uncov_pool

        rem_inter = h_c * rem_vec.unsqueeze(0)
        brd_inter = h_c * board_ctx.unsqueeze(0)
        pf_col = h_c.new_full((n_cand, 1), placed_frac)
        feat = torch.cat([legacy_h, rem_inter, brd_inter, pf_col], dim=-1)
        delta = self.fc2(self.drop(F.silu(self.fc1(self.norm(feat)))))
        return legacy_h + self.gate.view(1, -1) * delta


class ValueCoverageRefiner(nn.Module):
    """Explicit route/heal/exposure coverage-deficit + layout spread refiner before value_head."""

    SCALAR_DIM = 8

    def __init__(self, d_model: int, dropout: float = 0.10, bottleneck: int = 32) -> None:
        super().__init__()
        b = max(16, min(d_model, int(bottleneck)))
        self.scalar_proj = nn.Linear(self.SCALAR_DIM, b)
        self.norm = RMSNorm(d_model * 4 + b)
        self.fc1 = nn.Linear(d_model * 4 + b, b, bias=False)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(b, d_model * 3, bias=False)
        self.gate = nn.Parameter(torch.zeros(d_model * 3))

    def forward(
        self,
        map_vec: torch.Tensor,  # (D,)
        pl_mean: torch.Tensor,  # (D,)
        pl_max: torch.Tensor,  # (D,)
        pl_std: torch.Tensor,  # (D,)
        final_board_state: torch.Tensor,  # (N, BOARD_STATE_DIM)
        tile_route_weights: torch.Tensor | None = None,  # (N, 2) [gh, fh]
        tile_threat: torch.Tensor | None = None,  # (N,)
        tile_exposure: torch.Tensor | None = None,  # (N,)
    ) -> torch.Tensor:
        bs = final_board_state
        n_tiles = max(1.0, float(bs.shape[0]))
        dmg_cov = (bs[:, 4] / 0.35).clamp(0.0, 1.0)
        heal_cov = (bs[:, 5] / 0.35).clamp(0.0, 1.0)
        melee_occ = bs[:, 0].clamp(0.0, 1.0)
        ranged_occ = bs[:, 1].clamp(0.0, 1.0)
        healer_occ = bs[:, 2].clamp(0.0, 1.0)
        any_occ = (melee_occ + ranged_occ + healer_occ).clamp(0.0, 1.0)

        if tile_route_weights is not None and tile_route_weights.shape[0] == bs.shape[0]:
            gw = tile_route_weights[:, 0].clamp_min(0.0)
            fw = tile_route_weights[:, 1].clamp_min(0.0)
            g_cov_ratio = (gw * dmg_cov).sum() / gw.sum().clamp_min(1e-6)
            f_cov_ratio = ((fw * dmg_cov).sum() / fw.sum().clamp_min(1e-6)) if fw.sum() > 1e-4 else g_cov_ratio
        else:
            g_cov_ratio = dmg_cov.mean()
            f_cov_ratio = dmg_cov.mean()

        if tile_threat is not None and tile_threat.shape[0] == bs.shape[0]:
            tw = tile_threat.clamp_min(0.0)
            t_cov_ratio = ((tw * dmg_cov).sum() / tw.sum().clamp_min(1e-6)) if tw.sum() > 1e-4 else dmg_cov.mean()
        else:
            t_cov_ratio = dmg_cov.mean()

        melee_healed = (
            (melee_occ * heal_cov).sum() / melee_occ.sum().clamp_min(1e-6)
            if melee_occ.sum() > 1e-4
            else bs.new_tensor(0.0)
        )
        occ_frac = any_occ.mean()
        placed_cnt_norm = (any_occ.sum() / 12.0).clamp(0.0, 1.5)

        cov_mass = bs[:, 4].clamp_min(0.0)
        if cov_mass.sum() > 1e-5:
            p = cov_mass / cov_mass.sum()
            ent = -(p * p.clamp_min(1e-8).log()).sum() / math.log(max(2.0, n_tiles))
        else:
            ent = bs.new_tensor(0.0)

        rh_occ = (ranged_occ + healer_occ).clamp(0.0, 1.0)
        if tile_exposure is not None and tile_exposure.shape[0] == bs.shape[0] and rh_occ.sum() > 1e-4:
            mean_rh_exp = (rh_occ * tile_exposure.clamp(0.0, 1.0)).sum() / rh_occ.sum().clamp_min(1e-6)
        else:
            mean_rh_exp = bs.new_tensor(0.0)

        scalars = torch.stack(
            [
                g_cov_ratio,
                f_cov_ratio,
                t_cov_ratio,
                melee_healed,
                occ_frac,
                placed_cnt_norm,
                ent,
                mean_rh_exp,
            ]
        )
        cov_emb = F.silu(self.scalar_proj(scalars))
        base = torch.cat([map_vec, pl_mean, pl_max], dim=-1)
        feat = torch.cat([base, cov_emb, pl_std], dim=-1)
        delta = self.fc2(self.drop(F.silu(self.fc1(self.norm(feat)))))
        return base + self.gate * delta


class DirSkillSeqPolicyRefiner(nn.Module):
    """Structure-aware hidden refiner: 2D local map x 4-way facing + 1D skill + sequential step."""

    def __init__(self, d_model: int, dropout: float = 0.10, rank: int = 16, bottleneck: int = 32) -> None:
        super().__init__()
        r = max(8, min(d_model, int(rank)))
        b = max(16, min(d_model, int(bottleneck)))
        self.d_model = d_model
        self.rank = r
        self.skill_embed = nn.Embedding(4, d_model)
        self.skill_gate = nn.Parameter(torch.zeros(d_model))
        self.seq_embed = nn.Embedding(16, d_model)
        self.seq_gate = nn.Parameter(torch.zeros(d_model))
        self.local_down = nn.Linear(d_model, r, bias=False)
        in_dim = d_model + 6 * 4 + r * 4 + d_model
        self.norm = RMSNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, b, bias=False)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(b, d_model, bias=False)
        self.gate = nn.Parameter(torch.zeros(d_model))

    def attach_squad_context(
        self,
        h_squad: torch.Tensor,
        skill_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Inject 1D skill-slot and sequential squad-position embeddings (large-squad gate).

        Only active for squads with K >= 10 deployable members so tutorial/small-squad
        behavior remains exactly the legacy model when the adapter is trained on
        multi-operator real stages.
        """
        k_len = h_squad.shape[0] if h_squad.dim() == 2 else h_squad.shape[1]
        if k_len < 10:
            return h_squad
        if h_squad.dim() == 2:
            k = h_squad.shape[0]
            pos = torch.arange(k, device=h_squad.device).clamp(max=15)
            h = h_squad + self.seq_gate.view(1, -1) * self.seq_embed(pos)
            if skill_ids is not None:
                s = skill_ids.long().clamp(0, 3)
                h = h + self.skill_gate.view(1, -1) * self.skill_embed(s)
            return h
        bsz, k, _ = h_squad.shape
        pos = torch.arange(k, device=h_squad.device).clamp(max=15).unsqueeze(0).expand(bsz, k)
        h = h_squad + self.seq_gate.view(1, 1, -1) * self.seq_embed(pos)
        if skill_ids is not None:
            s = skill_ids.long().clamp(0, 3)
            if s.dim() == 1:
                s = s.unsqueeze(0).expand(bsz, -1)
            h = h + self.skill_gate.view(1, 1, -1) * self.skill_embed(s)
        return h

    def refine(
        self,
        refined_h: torch.Tensor,  # (C, D)
        h_dyn: torch.Tensor,  # (N, D)
        board_state: torch.Tensor,  # (N, 6)
        cand_tile_indices: torch.Tensor,  # (C,)
        cand_dirs: torch.Tensor,  # (C,)
        tile_coords: torch.Tensor | None = None,  # (N, 2) row,col
        op_idx: int | None = None,
        squad_len: int | None = None,
    ) -> torch.Tensor:
        if squad_len is None or squad_len < 10:
            return refined_h
        n_cand, d_model = refined_h.shape
        dev = refined_h.device
        local_dim = 6 * 4 + self.rank * 4
        if tile_coords is not None and tile_coords.numel() >= h_dyn.shape[0] * 2:
            coords = tile_coords.long().to(dev)
            while coords.dim() > 2:
                coords = coords[0]
            if coords.shape[0] != h_dyn.shape[0]:
                coords = coords[: h_dyn.shape[0]]
            if coords.shape[0] == h_dyn.shape[0]:
                c_rc = coords[cand_tile_indices.long()].float()
                all_rc = coords.float()
                dr = all_rc[:, 0].unsqueeze(0) - c_rc[:, 0].unsqueeze(1)  # (C, N) row
                dc = all_rc[:, 1].unsqueeze(0) - c_rc[:, 1].unsqueeze(1)  # (C, N) col
                dirs = cand_dirs.long().clamp(0, 3)
                dx_tab = refined_h.new_tensor([1.0, 0.0, -1.0, 0.0])
                dy_tab = refined_h.new_tensor([0.0, 1.0, 0.0, -1.0])
                fx = dx_tab[dirs].unsqueeze(1)
                fy = dy_tab[dirs].unsqueeze(1)
                forward = dc * fx + dr * fy
                lateral = -dc * fy + dr * fx
                masks = [
                    (forward.abs() <= 1.0) & (lateral.abs() <= 1.0),
                    (forward >= 1.0) & (forward <= 2.0) & (lateral.abs() <= 1.0),
                    (forward <= -1.0) & (forward >= -2.0) & (lateral.abs() <= 1.0),
                    (lateral.abs() >= 1.0) & (lateral.abs() <= 2.0) & (forward.abs() <= 1.0),
                ]
                bs = board_state.float()
                board_pools = []
                hd_r = self.local_down(h_dyn)
                h_pools = []
                for m in masks:
                    mf = m.to(refined_h.dtype)
                    den = mf.sum(dim=1, keepdim=True).clamp_min(1.0)
                    board_pools.append(torch.matmul(mf, bs) / den)
                    h_pools.append(torch.matmul(mf, hd_r) / den)
                local_vec = torch.cat(board_pools + h_pools, dim=-1)
            else:
                local_vec = refined_h.new_zeros((n_cand, local_dim))
        else:
            local_vec = refined_h.new_zeros((n_cand, local_dim))
        if op_idx is not None:
            sidx = max(0, min(15, int(op_idx)))
            seq_ctx = self.seq_embed(torch.tensor(sidx, device=dev)).unsqueeze(0).expand(n_cand, -1)
        else:
            seq_ctx = refined_h.new_zeros((n_cand, d_model))
        feat = torch.cat([refined_h, local_vec, seq_ctx], dim=-1)
        delta = self.fc2(self.drop(F.silu(self.fc1(self.norm(feat)))))
        return refined_h + self.gate.view(1, -1) * delta


class PlacementPolicyValueTransformer(nn.Module):
    """Physics-Anchored Placement Policy & Value Transformer with hidden-only refiners.

    Input/output modules (`tile_in`, `op_in`, `board_proj`, `action_proj`, `dir_embed`,
    `policy_out`, `value_head`) keep the exact legacy names and shapes. New hidden-only
    modules implement spatial/route GNN refinement, squad<->map FiLM conditioning,
    policy/value context refiners, and a 2D-local x 4-way facing + 1D skill + sequential
    step refiner. All attach through zero-initialized LayerScale gates, so loading a
    legacy checkpoint reproduces its initial predictions exactly while training can
    grow the new capacity.
    """

    def __init__(
        self,
        *,
        d_model: int = 48,
        n_heads: int = 4,
        n_map_layers: int = 2,
        n_squad_layers: int = 2,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads

        # 1) Map Tile Encoder with 2D Relative Position Bias
        self.tile_in = nn.Sequential(
            nn.Linear(TILE_FEAT_DIM + 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.rel_bias_mlp = nn.Sequential(
            nn.Linear(REL_PAIR_DIM, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, n_heads),
        )
        self.map_layers = nn.ModuleList(
            [RelPos2DTransformerLayer(d_model, n_heads, dropout=dropout) for _ in range(n_map_layers)]
        )
        self.map_out_norm = nn.LayerNorm(d_model)

        # 2) Squad Set Encoder (Self-Attention over all K squad members)
        self.op_in = nn.Sequential(
            nn.Linear(OP_FEAT_DIM, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        squad_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.squad_encoder = nn.TransformerEncoder(
            squad_layer, num_layers=n_squad_layers, enable_nested_tensor=False
        )

        # 3) Dynamic Board-State Projection & Cross-Attention Placement Step
        self.board_proj = nn.Linear(BOARD_STATE_DIM, d_model)
        self.tile_dyn_norm = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.cross_norm = nn.LayerNorm(d_model)

        self.dir_embed = nn.Embedding(NUM_DIRS, d_model)
        self.action_proj = nn.Sequential(
            nn.Linear(ACTION_FEAT_DIM, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        # Policy Residual Scorer: ZERO-initialized output guarantees exact physics prior at cold start!
        self.policy_mlp = nn.Sequential(
            nn.Linear(d_model * 4, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
        )
        self.policy_out = nn.Linear(d_model, 1)
        nn.init.zeros_(self.policy_out.weight)
        nn.init.zeros_(self.policy_out.bias)

        # 4) Auxiliary Surrogate Value Head (fast placement quality estimator)
        self.value_map_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.04)
        self.value_map_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.value_head = nn.Sequential(
            nn.Linear(d_model * 3, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, 2),  # [clear_3star_logit, norm_score_logit]
        )

        # ------------------------------------------------------------------
        # v2.5 compact hidden-only modules (legacy 92 keys & all 7 I/O modules unchanged).
        # Each module attaches via a SINGLE zero-initialized LayerScale gate so loading
        # a legacy checkpoint reproduces legacy predictions exactly while allowing clean
        # step-1 gradients without chained double-zero-init vanishing.
        # ------------------------------------------------------------------
        self.map_spatial_refiner = RouteSpatialGNNRefiner(d_model, dropout=dropout)
        self.squad_map_film = SquadMapFiLMRefiner(d_model)
        self.policy_ctx_refiner = PolicyContextRefiner(d_model, dropout=dropout)
        self.value_ctx_refiner = ValueCoverageRefiner(d_model, dropout=dropout)
        self.structure_refiner = DirSkillSeqPolicyRefiner(d_model, dropout=dropout)

    def _compute_rel_bias(self, tile_coords: torch.Tensor) -> torch.Tensor:
        """Compute `(B, H, N, N)` 2D relative geometric attention bias."""
        # tile_coords: (B, N, 2) float or int
        c = tile_coords.float()
        dr = c[:, :, None, 0] - c[:, None, :, 0]  # (B, N, N)
        dc = c[:, :, None, 1] - c[:, None, :, 1]
        manh = dr.abs() + dc.abs()
        euclid = torch.sqrt(dr.pow(2) + dc.pow(2) + 1e-6)
        is_adj = (manh <= 1.01).float() * (manh >= 0.5).float()
        same_axis = ((dr.abs() < 0.1) | (dc.abs() < 0.1)).float()
        pair = torch.stack(
            [
                dr / 10.0,
                dc / 10.0,
                manh / 16.0,
                is_adj,
                same_axis,
                euclid / 12.0,
            ],
            dim=-1,
        )  # (B, N, N, 6)
        bias = self.rel_bias_mlp(pair)  # (B, N, N, H)
        return bias.permute(0, 3, 1, 2).contiguous()  # (B, H, N, N)

    def encode_map_with_aux(
        self,
        tile_feats: torch.Tensor,  # (B, N, TILE_FEAT_DIM)
        tile_coords_norm: torch.Tensor,  # (B, N, 2)
        tile_coords: torch.Tensor,  # (B, N, 2)
        tile_mask: torch.Tensor | None = None,  # (B, N) bool True=pad
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Legacy map encoder + compact RouteSpatialGNNRefiner (single zero-init gate)."""
        x = self.tile_in(torch.cat([tile_feats, tile_coords_norm], dim=-1))
        rel_bias = self._compute_rel_bias(tile_coords)
        for layer in self.map_layers:
            x = layer(x, rel_bias, key_padding_mask=tile_mask)
        h = self.map_out_norm(x)
        h = self.map_spatial_refiner(h, tile_coords, tile_feats, tile_mask=tile_mask)
        aux = {
            "tile_route_weights": tile_feats[:, :, 14:16].clamp_min(0.0),
            "tile_threat": tile_feats[:, :, 16].clamp_min(0.0),
            "tile_exposure": tile_feats[:, :, 17].clamp(0.0, 1.0),
        }
        return h, aux

    def encode_map(
        self,
        tile_feats: torch.Tensor,  # (B, N, TILE_FEAT_DIM)
        tile_coords_norm: torch.Tensor,  # (B, N, 2)
        tile_coords: torch.Tensor,  # (B, N, 2)
        tile_mask: torch.Tensor | None = None,  # (B, N) bool True=pad
    ) -> torch.Tensor:
        h, _ = self.encode_map_with_aux(tile_feats, tile_coords_norm, tile_coords, tile_mask)
        return h

    def encode_squad(
        self,
        op_feats: torch.Tensor,  # (B, K, OP_FEAT_DIM)
        op_mask: torch.Tensor | None = None,  # (B, K) bool True=pad
        skill_ids: torch.Tensor | None = None,  # (K,) or (B, K), 0..3
    ) -> torch.Tensor:
        h = self.op_in(op_feats)
        h = self.squad_encoder(h, src_key_padding_mask=op_mask)
        return self.structure_refiner.attach_squad_context(h, skill_ids=skill_ids)

    def fuse_squad_map(
        self,
        h_tile: torch.Tensor,
        h_squad: torch.Tensor,
        op_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """O(N+K) bidirectional squad<->map FiLM conditioning (single zero-init gates)."""
        squeeze = h_tile.dim() == 2
        ht = h_tile.unsqueeze(0) if squeeze else h_tile
        hs = h_squad.unsqueeze(0) if squeeze else h_squad
        if op_mask is not None and op_mask.dim() == 1:
            op_mask = op_mask.unsqueeze(0)
        ht, hs = self.squad_map_film(ht, hs, op_mask=op_mask)
        if squeeze:
            return ht.squeeze(0), hs.squeeze(0)
        return ht, hs

    def score_step_candidates(
        self,
        h_tile: torch.Tensor,  # (N, D)
        h_op_k: torch.Tensor,  # (D,)
        board_state: torch.Tensor,  # (N, BOARD_STATE_DIM)
        cand_tile_indices: torch.Tensor,  # (C,) long
        cand_dirs: torch.Tensor,  # (C,) long
        cand_action_feats: torch.Tensor,  # (C, ACTION_FEAT_DIM)
        cand_physics_priors: torch.Tensor,  # (C,)
        *,
        tile_coords: torch.Tensor | None = None,  # kept for caller compatibility
        h_squad_all: torch.Tensor | None = None,  # (K, D)
        op_idx: int | None = None,
        grid_global: torch.Tensor | None = None,  # kept for caller compatibility
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `(logits[C], delta[C])` for all legal `(tile, dir)` actions of operator `k`."""
        del grid_global
        h_dyn = self.tile_dyn_norm(h_tile + self.board_proj(board_state))  # (N, D)
        q = h_op_k.view(1, 1, -1)
        kv = h_dyn.unsqueeze(0)
        attn_out, _ = self.cross_attn(q, kv, kv, need_weights=False)
        q_ctx = self.cross_norm(q + attn_out).squeeze(0).squeeze(0)  # (D,)

        n_cand = cand_tile_indices.shape[0]
        h_c = h_dyn[cand_tile_indices] + self.dir_embed(cand_dirs)  # (C, D)
        q_exp = q_ctx.unsqueeze(0).expand(n_cand, -1)  # (C, D)
        act_emb = self.action_proj(cand_action_feats)  # (C, D)

        fused = torch.cat([h_c, q_exp, h_c * q_exp, act_emb], dim=-1)  # (C, 4D)
        legacy_h = self.policy_mlp(fused)  # (C, D)
        refined_h = self.policy_ctx_refiner(legacy_h, h_c, h_dyn, board_state, h_squad_all, op_idx)
        refined_h = self.structure_refiner.refine(
            refined_h,
            h_dyn,
            board_state,
            cand_tile_indices,
            cand_dirs,
            tile_coords=tile_coords,
            op_idx=op_idx,
            squad_len=int(h_squad_all.shape[0]) if h_squad_all is not None else None,
        )
        raw_delta = self.policy_out(refined_h).squeeze(-1)  # (C,)
        delta = torch.tanh(raw_delta) * MAX_RESIDUAL_DELTA
        logits = cand_physics_priors + delta
        return logits, delta

    def predict_layout_value(
        self,
        h_tile: torch.Tensor,  # (N, D)
        h_squad: torch.Tensor,  # (K, D)
        final_board_state: torch.Tensor,  # (N, BOARD_STATE_DIM)
        placed_tile_indices: torch.Tensor,  # (K_p,) long
        placed_dirs: torch.Tensor,  # (K_p,) long
        placed_op_indices: torch.Tensor | None = None,  # (K_p,) long
        *,
        tile_coords: torch.Tensor | None = None,  # kept for caller compatibility
        grid_global: torch.Tensor | None = None,  # kept for caller compatibility
        map_aux: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict `(clear_3star_logit, norm_score_01)` for a completed placement layout."""
        del tile_coords, grid_global
        h_dyn = self.tile_dyn_norm(h_tile + self.board_proj(final_board_state)).unsqueeze(0)  # (1, N, D)
        map_pool, _ = self.value_map_attn(self.value_map_query, h_dyn, h_dyn, need_weights=False)
        map_vec = map_pool.squeeze(0).squeeze(0)  # (D,)

        if placed_tile_indices.numel() > 0:
            op_sel = h_squad[placed_op_indices] if placed_op_indices is not None else h_squad[: placed_tile_indices.numel()]
            h_pl = op_sel + h_dyn.squeeze(0)[placed_tile_indices] + self.dir_embed(placed_dirs)
            pl_mean = h_pl.mean(dim=0)
            pl_max = h_pl.max(dim=0).values
            pl_std = h_pl.std(dim=0, unbiased=False) if h_pl.shape[0] > 1 else torch.zeros_like(pl_mean)
        else:
            pl_mean = torch.zeros_like(map_vec)
            pl_max = torch.zeros_like(map_vec)
            pl_std = torch.zeros_like(map_vec)

        aux = map_aux or {}
        val_in = self.value_ctx_refiner(
            map_vec,
            pl_mean,
            pl_max,
            pl_std,
            final_board_state,
            tile_route_weights=aux.get("tile_route_weights"),
            tile_threat=aux.get("tile_threat"),
            tile_exposure=aux.get("tile_exposure"),
        )
        out = self.value_head(val_in)
        clear_logit = out[0]
        norm_score = torch.sigmoid(out[1])
        return clear_logit, norm_score


# ------------------------------------------------------------------ Manager & Inference
class PlacementModelManager:
    """Manages checkpoint persistence, Beam Search inference, Value scoring, and distillation training."""

    def __init__(self, model_path: Path = PLACEMENT_MODEL_FILE, large_model_path: Path | None = None):
        self.model_path = Path(model_path)
        self.large_model_path: Path | None = (
            Path(large_model_path)
            if large_model_path is not None
            else self.model_path.with_name(self.model_path.stem + "_large" + self.model_path.suffix)
        )
        self.device = torch.device("cpu")
        self.model = PlacementPolicyValueTransformer().to(self.device)
        self.large_model: PlacementPolicyValueTransformer | None = None
        self.trained_examples: int = 0
        self.expert_examples: int = 0
        self.trained_stage_ids: set[str] = set()
        self.last_loss: float = 0.0
        self.last_top1_acc: float = 0.0
        self.load_if_exists()

    @property
    def is_trained(self) -> bool:
        return self.trained_examples > 0

    def is_stage_supported(self, stage_id: str) -> bool:
        """True when this stage was seen during training or the model has broad multi-stage coverage."""
        return self.is_trained and (stage_id in self.trained_stage_ids or len(self.trained_stage_ids) >= 30)

    def effective_residual_weight(self, stage_id: str, base_weight: float = 1.0) -> float:
        """Bayesian OOD shrinkage: full residual on trained stages, conservative damping on unseen stages until corpus is diverse."""
        if base_weight <= 0.0 or not self.is_trained:
            return 0.0
        if stage_id in self.trained_stage_ids:
            return float(base_weight)
        n_stages = len(self.trained_stage_ids)
        if n_stages == 0:
            # Legacy checkpoint without stage metadata: treat cautiously on unseen stages
            return float(base_weight) * 0.10
        if n_stages < 30:
            return float(base_weight) * (0.12 * (n_stages / 30.0))
        return float(base_weight) * min(0.75, 0.12 + 0.63 * ((n_stages - 30) / 120.0))

    def load_if_exists(self) -> bool:
        if not self.model_path.exists():
            return False
        try:
            ckpt = torch.load(self.model_path, map_location=self.device, weights_only=True)
            state_dict = ckpt["state_dict"]
            # Backward-compatible loader: legacy 92-key checkpoints load every matching
            # (I/O + hidden) tensor and keep the new compact v2.5 adapters at zero.
            model_sd = self.model.state_dict()
            compatible = {
                k: v
                for k, v in state_dict.items()
                if k in model_sd and tuple(model_sd[k].shape) == tuple(v.shape)
            }
            self.model.load_state_dict(compatible, strict=False)
            self.trained_examples = int(ckpt.get("trained_examples", 0))
            self.expert_examples = int(ckpt.get("expert_examples", 0))
            self.trained_stage_ids = set(ckpt.get("trained_stage_ids", []))
            self.last_loss = float(ckpt.get("last_loss", 0.0))
            self.last_top1_acc = float(ckpt.get("last_top1_acc", 0.0))
            self.model.eval()
            self.large_model = None
            if (
                self.large_model_path is not None
                and self.large_model_path.exists()
                and self.large_model_path.resolve() != self.model_path.resolve()
            ):
                try:
                    ck_large = torch.load(self.large_model_path, map_location=self.device, weights_only=True)
                    lm = PlacementPolicyValueTransformer().to(self.device)
                    lm_sd = lm.state_dict()
                    l_ck = ck_large.get("state_dict", ck_large)
                    l_compat = {
                        k: v for k, v in l_ck.items()
                        if k in lm_sd and tuple(lm_sd[k].shape) == tuple(v.shape)
                    }
                    lm.load_state_dict(l_compat, strict=False)
                    lm.eval()
                    self.large_model = lm
                except Exception:
                    self.large_model = None
            return True
        except Exception:
            return False

    def save(self) -> None:
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "model_arch": "placement_v2_5",
                "trained_examples": self.trained_examples,
                "expert_examples": self.expert_examples,
                "trained_stage_ids": sorted(self.trained_stage_ids),
                "last_loss": self.last_loss,
                "last_top1_acc": self.last_top1_acc,
            },
            self.model_path,
        )

    def reset_to_physics_prior(self) -> None:
        self.model = PlacementPolicyValueTransformer().to(self.device)
        self.large_model = None
        self.trained_examples = 0
        self.expert_examples = 0
        self.trained_stage_ids = set()
        self.last_loss = 0.0
        self.last_top1_acc = 0.0
        if self.model_path.exists():
            self.model_path.unlink(missing_ok=True)
        if self.large_model_path is not None and self.large_model_path.exists():
            self.large_model_path.unlink(missing_ok=True)

    def _select_model_for_squad_size(self, squad_size: int) -> PlacementPolicyValueTransformer:
        """Route large-squad (K >= 10) real-stage formations to the domain specialist checkpoint."""
        if self.large_model is not None and squad_size >= 10:
            return self.large_model
        return self.model

    @torch.no_grad()
    def _encode_stage_and_squad(
        self,
        map_ctx: StagePlacementMapContext,
        ordered_members: Sequence[RecommendedSquadMember],
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
        model = self._select_model_for_squad_size(len(ordered_members))
        model.eval()
        tf = torch.from_numpy(map_ctx.tile_features[None, :, :]).to(self.device)
        tcn = torch.from_numpy(map_ctx.tile_coords_norm[None, :, :]).to(self.device)
        tc = torch.from_numpy(map_ctx.tile_coords[None, :, :]).to(self.device)
        h_tile_base, aux = model.encode_map_with_aux(tf, tcn, tc)
        h_tile_base = h_tile_base.squeeze(0)  # (N, D)

        op_mat = np.stack(
            [extract_operator_feature_vector(m.loadout, m.role_tag, phase=m.phase) for m in ordered_members],
            axis=0,
        )
        skill_ids_t = torch.tensor(
            [int(m.loadout.skill_slot) for m in ordered_members], dtype=torch.long, device=self.device
        )
        h_squad_base = model.encode_squad(
            torch.from_numpy(op_mat[None, :, :]).to(self.device), skill_ids=skill_ids_t
        ).squeeze(0)  # (K, D)
        h_tile, h_squad = model.fuse_squad_map(h_tile_base, h_squad_base)
        map_aux = {
            k: (v.squeeze(0) if v.dim() >= 2 and v.shape[0] == 1 else v)
            for k, v in aux.items()
        }
        tile_coords_t = torch.from_numpy(map_ctx.tile_coords).to(device=self.device, dtype=torch.long)
        return h_tile, h_squad, map_aux, tile_coords_t

    def _fallback_bench_hint(
        self,
        map_ctx: StagePlacementMapContext,
        mem: RecommendedSquadMember,
    ) -> TilePlacementHint | None:
        from src.ml.active_learner import TilePlacementHint

        grid = map_ctx.stage.tile_grid
        rows, cols = map_ctx.rows, map_ctx.cols
        lo = mem.loadout
        f = lo.features
        is_ranged = f["is_ranged"] >= 0.5
        can_high_melee = f["high_ground_melee"] >= 0.5
        base_offs, skill_offs, base_rid, skill_lbl = get_loadout_range_offsets(lo, phase=mem.phase)
        if getattr(map_ctx, "mirror_ranges", False):
            base_offs = mirror_range_offsets(base_offs)
            skill_offs = mirror_range_offsets(skill_offs)
        has_distinct_skill = set(skill_offs) != set(base_offs)

        best_choice: tuple[int, int, int, list[tuple[int, int]], list[tuple[int, int]]] | None = None
        fb_score = -1e9
        for r in range(rows):
            for c in range(cols):
                bt = grid[r][c].buildable_type
                if bt == "NONE":
                    continue
                if is_ranged and bt not in ("RANGED", "ALL"):
                    continue
                if not is_ranged and bt not in ("MELEE", "ALL") and not (can_high_melee and bt == "RANGED"):
                    continue
                for d_idx in range(4):
                    b_cells = project_range_to_grid(r, c, d_idx, base_offs, rows, cols)
                    s_cells = project_range_to_grid(r, c, d_idx, skill_offs, rows, cols) if has_distinct_skill else b_cells
                    sc_fb = sum(float(map_ctx.ground_hits[nr, nc]) + float(map_ctx.fly_hits[nr, nc]) for nr, nc in b_cells)
                    if sc_fb > fb_score:
                        fb_score = sc_fb
                        best_choice = (r, c, d_idx, b_cells, s_cells)
        if best_choice is None:
            return None
        br, bc, facing, b_cells, s_cells = best_choice
        return TilePlacementHint(
            row=br,
            col=bc,
            direction=facing,
            loadout=lo,
            role_tag=mem.role_tag,
            reason="교대 대기 (배치상한/타일 교대)",
            base_range_cells=tuple(b_cells),
            skill_range_cells=tuple(s_cells),
            base_range_id=base_rid,
            skill_range_label=skill_lbl,
            is_token=False,
            uses_deploy_limit=True,
        )

    @torch.no_grad()
    def generate_beam_operator_placements(
        self,
        stage: StageProfile,
        members: Sequence[RecommendedSquadMember],
        *,
        danger_map: StageDangerMap | None = None,
        beam_width: int = 1,
        temperature: float = 1.0,
        residual_weight: float = 1.0,
        pre_placed_hints: Sequence[TilePlacementHint] | None = None,
    ) -> list[ScoredPlacementBeam]:
        """Generate top-`beam_width` operator placements (Pass 1) via Autoregressive Cross-Attention Beam Search."""
        from src.ml.active_learner import TilePlacementHint

        if not members or not stage.tile_grid or not stage.tile_grid[0]:
            return []

        map_ctx = extract_stage_map_context(stage, danger_map=danger_map)
        ordered = sorted(members, key=lambda m: placement_member_priority(m.role_tag))
        model = self._select_model_for_squad_size(len(ordered))
        h_tile, h_squad, map_aux, tile_coords_t = self._encode_stage_and_squad(map_ctx, ordered)

        n_tiles = len(map_ctx.tactical_tiles)
        eff_beam = max(1, int(beam_width))
        eff_res_weight = self.effective_residual_weight(stage.stage_id, residual_weight)
        use_neural_delta = eff_res_weight > 0.0

        # Optional D4 motif-slot human placement prior (active whenever trained weights are active)
        stage_motif_idx = None
        pat_prior_tbl = None
        if use_neural_delta:
            try:
                from src.ml.pattern_placement_prior import (
                    get_default_pattern_placement_prior,
                    index_stage_motif_slots,
                )
                from src.sim.map_patterns import MapPatternCodebook

                pat_prior_tbl = get_default_pattern_placement_prior()
                if pat_prior_tbl is not None and pat_prior_tbl.is_populated:
                    cb = MapPatternCodebook.load()
                    if cb is not None:
                        stage_motif_idx = index_stage_motif_slots(cb, stage)
            except Exception:
                stage_motif_idx = None
                pat_prior_tbl = None

        init_used: set[tuple[int, int]] = set()
        init_melee: set[tuple[int, int]] = set()
        init_ranged: set[tuple[int, int]] = set()
        init_engage: set[tuple[int, int]] = set()
        init_all: set[tuple[int, int]] = set()
        init_bs = np.zeros((n_tiles, BOARD_STATE_DIM), dtype=np.float32)

        for ph in (pre_placed_hints or ()):
            if ph.is_token:
                continue
            rc_p = (ph.row, ph.col)
            init_used.add(rc_p)
            init_all.add(rc_p)
            is_rng_p = ph.loadout.features.get("is_ranged", 0.0) >= 0.5
            is_hl_p = (ph.role_tag == "힐러") or (ph.loadout.features.get("active_is_heal", 0.0) >= 0.5)
            if not is_rng_p:
                init_melee.add(rc_p)
                up_p = map_ctx.upstream_of_tile.get(rc_p)
                if up_p:
                    init_engage.update(up_p)
                else:
                    init_engage.add(rc_p)
            else:
                init_ranged.add(rc_p)
            t_idx_p = map_ctx.tile_to_idx.get(rc_p)
            if t_idx_p is not None:
                update_board_state_inplace(
                    init_bs,
                    map_ctx,
                    tile_idx=t_idx_p,
                    row=ph.row,
                    col=ph.col,
                    is_ranged=is_rng_p,
                    is_heal=is_hl_p,
                    base_cells=ph.base_range_cells,
                )

        @dataclass
        class _BeamState:
            cum_score: float
            used_tiles: set[tuple[int, int]]
            melee_placed: set[tuple[int, int]]
            ranged_placed: set[tuple[int, int]]
            melee_engage_tiles: set[tuple[int, int]]
            all_placed: set[tuple[int, int]]
            board_state: np.ndarray
            hints: list[TilePlacementHint]
            placed_tile_indices: list[int]
            placed_dirs: list[int]
            placed_op_indices: list[int]

        beams: list[_BeamState] = [
            _BeamState(
                cum_score=0.0,
                used_tiles=set(init_used),
                melee_placed=set(init_melee),
                ranged_placed=set(init_ranged),
                melee_engage_tiles=set(init_engage),
                all_placed=set(init_all),
                board_state=init_bs.copy(),
                hints=[],
                placed_tile_indices=[],
                placed_dirs=[],
                placed_op_indices=[],
            )
        ]

        for k_idx, mem in enumerate(ordered):
            lo = mem.loadout
            is_ranged = lo.features["is_ranged"] >= 0.5
            is_heal = mem.role_tag == "힐러"
            next_beams: list[_BeamState] = []
            h_op_k = h_squad[k_idx]

            for b in beams:
                cands, base_rid, skill_lbl = enumerate_operator_candidates(
                    map_ctx,
                    lo,
                    mem.role_tag,
                    mem.phase,
                    used_tiles=b.used_tiles,
                    melee_placed=b.melee_placed,
                    ranged_placed=b.ranged_placed,
                    melee_engage_tiles=b.melee_engage_tiles,
                    all_placed=b.all_placed,
                )
                if not cands:
                    fb_hint = self._fallback_bench_hint(map_ctx, mem)
                    new_hints = list(b.hints)
                    if fb_hint is not None:
                        new_hints.append(fb_hint)
                    next_beams.append(
                        _BeamState(
                            cum_score=b.cum_score,
                            used_tiles=set(b.used_tiles),
                            melee_placed=set(b.melee_placed),
                            ranged_placed=set(b.ranged_placed),
                            melee_engage_tiles=set(b.melee_engage_tiles),
                            all_placed=set(b.all_placed),
                            board_state=b.board_state.copy(),
                            hints=new_hints,
                            placed_tile_indices=list(b.placed_tile_indices),
                            placed_dirs=list(b.placed_dirs),
                            placed_op_indices=list(b.placed_op_indices),
                        )
                    )
                    continue

                if use_neural_delta:
                    t_idx_t = torch.tensor([c.tile_idx for c in cands], dtype=torch.long, device=self.device)
                    dir_t = torch.tensor([c.direction for c in cands], dtype=torch.long, device=self.device)
                    af_t = torch.from_numpy(np.stack([c.action_feats for c in cands], axis=0)).to(self.device)
                    pr_t = torch.tensor([c.physics_score for c in cands], dtype=torch.float32, device=self.device)
                    bs_t = torch.from_numpy(b.board_state).to(self.device)
                    _, delta_t = model.score_step_candidates(
                        h_tile,
                        h_op_k,
                        bs_t,
                        t_idx_t,
                        dir_t,
                        af_t,
                        pr_t,
                        tile_coords=tile_coords_t,
                        h_squad_all=h_squad,
                        op_idx=k_idx,
                        grid_global=map_aux.get("grid_global"),
                    )
                    priors_f64 = np.asarray([c.physics_score for c in cands], dtype=np.float64)
                    step_scores = priors_f64 + delta_t.double().cpu().numpy() * float(eff_res_weight)
                    if pat_prior_tbl is not None and stage_motif_idx is not None:
                        motif_bonus = pat_prior_tbl.score_candidates_for_placement(
                            lo, stage_motif_idx, cands
                        )
                        step_scores = step_scores + motif_bonus * (2.2 * float(eff_res_weight))
                else:
                    step_scores = np.asarray([c.physics_score for c in cands], dtype=np.float64)

                # Stable descending sort preserves exact (row, col, dir) tie-breaking parity at cold start
                order_idx = np.argsort(-step_scores, kind="stable")
                chosen_indices: list[int] = []
                if eff_beam == 1:
                    chosen_indices.append(int(order_idx[0]))
                else:
                    seen_rc: set[tuple[int, int]] = set()
                    branch_limit = min(len(order_idx), max(2, eff_beam))
                    for ci in order_idx:
                        ci_int = int(ci)
                        rc = (cands[ci_int].row, cands[ci_int].col)
                        if rc in seen_rc and len(chosen_indices) >= 1:
                            continue
                        seen_rc.add(rc)
                        chosen_indices.append(ci_int)
                        if len(chosen_indices) >= branch_limit:
                            break
                    # Fallback if only 1 distinct tile existed
                    if len(chosen_indices) < min(eff_beam, len(order_idx)):
                        for ci in order_idx:
                            ci_int = int(ci)
                            if ci_int not in chosen_indices:
                                chosen_indices.append(ci_int)
                                if len(chosen_indices) >= min(eff_beam, len(order_idx)):
                                    break

                # Compute log-softmax probabilities when branching so beams compare fairly across steps
                if eff_beam > 1:
                    # Fix: sort by scaled score (or keep temperature strictly inside beam log-prob).
                    # For exploration arm (temperature > 1.01), sample top-K? No — deterministic
                    # diversity in beam uses step_scores / temperature with soft tie-break jitter
                    # only in portfolio; here use exact temperature scaling of policy log-prob.
                    scaled = step_scores / max(0.25, float(temperature))
                    m_sc = float(np.max(scaled))
                    lse = m_sc + math.log(float(np.sum(np.exp(scaled - m_sc))) + 1e-12)
                else:
                    lse = 0.0

                for ci_int in chosen_indices:
                    cand = cands[ci_int]
                    step_inc = (float(step_scores[ci_int]) / max(0.25, float(temperature)) - lse) if eff_beam > 1 else float(step_scores[ci_int])

                    new_used = set(b.used_tiles)
                    new_used.add((cand.row, cand.col))
                    new_all = set(b.all_placed)
                    new_all.add((cand.row, cand.col))
                    new_melee = set(b.melee_placed)
                    new_ranged = set(b.ranged_placed)
                    new_engage = set(b.melee_engage_tiles)
                    if not is_ranged:
                        new_melee.add((cand.row, cand.col))
                        up_set = map_ctx.upstream_of_tile.get((cand.row, cand.col))
                        if up_set:
                            new_engage.update(up_set)
                        else:
                            new_engage.add((cand.row, cand.col))
                    else:
                        new_ranged.add((cand.row, cand.col))

                    new_bs = b.board_state.copy()
                    update_board_state_inplace(
                        new_bs,
                        map_ctx,
                        tile_idx=cand.tile_idx,
                        row=cand.row,
                        col=cand.col,
                        is_ranged=is_ranged,
                        is_heal=is_heal,
                        base_cells=cand.base_cells,
                    )

                    new_hint = TilePlacementHint(
                        row=cand.row,
                        col=cand.col,
                        direction=cand.direction,
                        loadout=lo,
                        role_tag=mem.role_tag,
                        reason=cand.reason,
                        base_range_cells=cand.base_cells,
                        skill_range_cells=cand.skill_cells,
                        base_range_id=base_rid,
                        skill_range_label=skill_lbl,
                        is_token=False,
                        uses_deploy_limit=True,
                    )
                    next_beams.append(
                        _BeamState(
                            cum_score=b.cum_score + step_inc,
                            used_tiles=new_used,
                            melee_placed=new_melee,
                            ranged_placed=new_ranged,
                            melee_engage_tiles=new_engage,
                            all_placed=new_all,
                            board_state=new_bs,
                            hints=[*b.hints, new_hint],
                            placed_tile_indices=[*b.placed_tile_indices, cand.tile_idx],
                            placed_dirs=[*b.placed_dirs, cand.direction],
                            placed_op_indices=[*b.placed_op_indices, k_idx],
                        )
                    )

            # Deduplicate identical placement sets at this step & prune to top `eff_beam`
            next_beams.sort(key=lambda st: st.cum_score, reverse=True)
            deduped: list[_BeamState] = []
            seen_sigs: set[tuple[tuple[str, int, int, int], ...]] = set()
            for nb in next_beams:
                sig = tuple((h.loadout.operator.char_id, h.row, h.col, h.direction) for h in nb.hints)
                if sig in seen_sigs:
                    continue
                seen_sigs.add(sig)
                deduped.append(nb)
                if len(deduped) >= eff_beam:
                    break
            beams = deduped

        # Score each completed beam with the Surrogate Value Head
        results: list[ScoredPlacementBeam] = []
        for b in beams:
            bs_t = torch.from_numpy(b.board_state).to(self.device)
            pt_t = torch.tensor(b.placed_tile_indices, dtype=torch.long, device=self.device)
            pd_t = torch.tensor(b.placed_dirs, dtype=torch.long, device=self.device)
            po_t = torch.tensor(b.placed_op_indices, dtype=torch.long, device=self.device)
            clear_logit, norm_sc = model.predict_layout_value(
                h_tile,
                h_squad,
                bs_t,
                pt_t,
                pd_t,
                po_t,
                tile_coords=tile_coords_t,
                map_aux=map_aux,
            )
            c_prob = float(torch.sigmoid(clear_logit).item())
            pred_sc = float(norm_sc.item()) * 130.0
            # Blend policy score with value prediction on trained stages (or once corpus is broad); otherwise trust policy
            use_val_rank = self.is_trained and (
                stage.stage_id in self.trained_stage_ids or len(self.trained_stage_ids) >= 30
            )
            rank_sc = (b.cum_score + 0.03 * pred_sc + 1.2 * c_prob) if use_val_rank else b.cum_score
            results.append(
                ScoredPlacementBeam(
                    hints=b.hints,
                    policy_score=round(b.cum_score, 4),
                    predicted_clear_prob=round(c_prob, 4),
                    predicted_sim_score=round(pred_sc, 2),
                    combined_rank_score=round(rank_sc, 4),
                )
            )
        results.sort(key=lambda x: x.combined_rank_score, reverse=True)
        return results

    @torch.no_grad()
    def score_layout_detailed(
        self,
        stage: StageProfile,
        placements: Sequence[TilePlacementHint],
        *,
        members: Sequence[RecommendedSquadMember] | None = None,
        danger_map: StageDangerMap | None = None,
        map_ctx: StagePlacementMapContext | None = None,
        pre_placed_hints: Sequence[TilePlacementHint] | None = None,
        residual_weight: float = 1.0,
        temperature: float = 1.0,
        policy_weight: float = 1.0,
        pred_score_weight: float = 0.03,
        clear_prob_weight: float = 1.2,
    ) -> ScoredPlacementBeam | None:
        """Canonical policy log-prob + value score for an arbitrary layout (outside-model reranker)."""
        ops = [h for h in placements if not h.is_token]
        if not ops:
            return None
        mctx = map_ctx if map_ctx is not None else extract_stage_map_context(stage, danger_map=danger_map)
        ordered_members = (
            sorted(members, key=lambda m: placement_member_priority(m.role_tag)) if members is not None else None
        )
        mem_by_key: dict[tuple[str, int], RecommendedSquadMember] = {}
        if ordered_members is not None:
            mem_by_key = {
                (m.loadout.operator.char_id, int(m.loadout.skill_slot)): m for m in ordered_members
            }
            order_index = {
                (m.loadout.operator.char_id, int(m.loadout.skill_slot)): idx
                for idx, m in enumerate(ordered_members)
            }
            ops = sorted(
                ops,
                key=lambda h: order_index.get(
                    (h.loadout.operator.char_id, int(h.loadout.skill_slot)), 10**6
                ),
            )
        else:
            ops = sorted(ops, key=lambda h: placement_member_priority(h.role_tag))

        model = self._select_model_for_squad_size(len(ops))
        model.eval()
        tf = torch.from_numpy(mctx.tile_features[None, :, :]).to(self.device)
        tcn = torch.from_numpy(mctx.tile_coords_norm[None, :, :]).to(self.device)
        tc = torch.from_numpy(mctx.tile_coords[None, :, :]).to(self.device)
        h_tile_base, aux_raw = model.encode_map_with_aux(tf, tcn, tc)
        h_tile_base = h_tile_base.squeeze(0)
        map_aux = {
            k: (v.squeeze(0) if v.dim() >= 2 and v.shape[0] == 1 else v)
            for k, v in aux_raw.items()
        }
        tile_coords_t = torch.from_numpy(mctx.tile_coords).to(device=self.device, dtype=torch.long)

        op_feats_list: list[np.ndarray] = []
        skill_ids_list: list[int] = []
        for h in ops:
            mem = mem_by_key.get((h.loadout.operator.char_id, int(h.loadout.skill_slot)))
            phase = int(mem.phase) if mem is not None else 2
            role = h.role_tag or (mem.role_tag if mem is not None else "근거리/딜러")
            op_feats_list.append(extract_operator_feature_vector(h.loadout, role, phase=phase))
            skill_ids_list.append(int(h.loadout.skill_slot))
        op_mat = np.stack(op_feats_list, axis=0)
        skill_ids_t = torch.tensor(skill_ids_list, dtype=torch.long, device=self.device)
        h_squad_base = model.encode_squad(
            torch.from_numpy(op_mat[None, :, :]).to(self.device), skill_ids=skill_ids_t
        ).squeeze(0)
        h_tile, h_squad = model.fuse_squad_map(h_tile_base, h_squad_base)

        n_tiles = len(mctx.tactical_tiles)
        used_tiles: set[tuple[int, int]] = set()
        melee_placed: set[tuple[int, int]] = set()
        ranged_placed: set[tuple[int, int]] = set()
        melee_engage: set[tuple[int, int]] = set()
        all_placed: set[tuple[int, int]] = set()
        board_state = np.zeros((n_tiles, BOARD_STATE_DIM), dtype=np.float32)
        for ph in (pre_placed_hints or ()):
            if ph.is_token:
                continue
            rc_p = (ph.row, ph.col)
            used_tiles.add(rc_p)
            all_placed.add(rc_p)
            is_rng_p = ph.loadout.features.get("is_ranged", 0.0) >= 0.5
            is_hl_p = (ph.role_tag == "힐러") or (ph.loadout.features.get("active_is_heal", 0.0) >= 0.5)
            if not is_rng_p:
                melee_placed.add(rc_p)
                up_p = mctx.upstream_of_tile.get(rc_p)
                if up_p:
                    melee_engage.update(up_p)
                else:
                    melee_engage.add(rc_p)
            else:
                ranged_placed.add(rc_p)
            t_idx_p = mctx.tile_to_idx.get(rc_p)
            if t_idx_p is not None:
                update_board_state_inplace(
                    board_state,
                    mctx,
                    tile_idx=t_idx_p,
                    row=ph.row,
                    col=ph.col,
                    is_ranged=is_rng_p,
                    is_heal=is_hl_p,
                    base_cells=ph.base_range_cells,
                )

        eff_res_w = self.effective_residual_weight(stage.stage_id, residual_weight)
        pat_prior_tbl = None
        stage_motif_idx = None
        if eff_res_w > 0.0:
            try:
                from src.ml.pattern_placement_prior import (
                    get_default_pattern_placement_prior,
                    index_stage_motif_slots,
                )
                from src.sim.map_patterns import MapPatternCodebook

                pat_prior_tbl = get_default_pattern_placement_prior()
                if pat_prior_tbl is not None and pat_prior_tbl.is_populated:
                    cb = MapPatternCodebook.load()
                    if cb is not None:
                        stage_motif_idx = index_stage_motif_slots(cb, stage)
                else:
                    pat_prior_tbl = None
            except Exception:
                pat_prior_tbl = None
                stage_motif_idx = None

        policy_score = 0.0
        placed_tidx: list[int] = []
        placed_dirs: list[int] = []
        placed_oidx: list[int] = []
        for k_idx, h in enumerate(ops):
            mem = mem_by_key.get((h.loadout.operator.char_id, int(h.loadout.skill_slot)))
            phase = int(mem.phase) if mem is not None else 2
            role = h.role_tag or (mem.role_tag if mem is not None else "근거리/딜러")
            is_ranged = h.loadout.features.get("is_ranged", 0.0) >= 0.5
            is_heal = (role == "힐러") or (h.loadout.features.get("active_is_heal", 0.0) >= 0.5)
            cands, _, _ = enumerate_operator_candidates(
                mctx,
                h.loadout,
                role,
                phase,
                used_tiles=used_tiles,
                melee_placed=melee_placed,
                ranged_placed=ranged_placed,
                melee_engage_tiles=melee_engage,
                all_placed=all_placed,
            )
            target_idx = -1
            for ci, c in enumerate(cands):
                if c.row == h.row and c.col == h.col and c.direction == (int(h.direction) % 4):
                    target_idx = ci
                    break
            if target_idx < 0:
                return None
            cand = cands[target_idx]
            t_idx_t = torch.tensor([c.tile_idx for c in cands], dtype=torch.long, device=self.device)
            dir_t = torch.tensor([c.direction for c in cands], dtype=torch.long, device=self.device)
            af_t = torch.from_numpy(np.stack([c.action_feats for c in cands], axis=0)).to(self.device)
            pr_t = torch.tensor([c.physics_score for c in cands], dtype=torch.float32, device=self.device)
            bs_t = torch.from_numpy(board_state).to(self.device)
            _, delta_t = model.score_step_candidates(
                h_tile,
                h_squad[k_idx],
                bs_t,
                t_idx_t,
                dir_t,
                af_t,
                pr_t,
                tile_coords=tile_coords_t,
                h_squad_all=h_squad,
                op_idx=k_idx,
            )
            scores = np.asarray([c.physics_score for c in cands], dtype=np.float64) + (
                delta_t.double().cpu().numpy() * float(eff_res_w)
            )
            if pat_prior_tbl is not None and stage_motif_idx is not None:
                motif_bonus = pat_prior_tbl.score_candidates_for_placement(h.loadout, stage_motif_idx, cands)
                scores = scores + motif_bonus * (2.2 * float(eff_res_w))
            scaled = scores / max(0.05, float(temperature))
            m_sc = float(np.max(scaled))
            lse = m_sc + math.log(float(np.sum(np.exp(scaled - m_sc))) + 1e-12)
            policy_score += float(scaled[target_idx]) - lse

            used_tiles.add((cand.row, cand.col))
            all_placed.add((cand.row, cand.col))
            if not is_ranged:
                melee_placed.add((cand.row, cand.col))
                up_set = mctx.upstream_of_tile.get((cand.row, cand.col))
                if up_set:
                    melee_engage.update(up_set)
                else:
                    melee_engage.add((cand.row, cand.col))
            else:
                ranged_placed.add((cand.row, cand.col))
            update_board_state_inplace(
                board_state,
                mctx,
                tile_idx=cand.tile_idx,
                row=cand.row,
                col=cand.col,
                is_ranged=is_ranged,
                is_heal=is_heal,
                base_cells=cand.base_cells,
            )
            placed_tidx.append(cand.tile_idx)
            placed_dirs.append(cand.direction % 4)
            placed_oidx.append(k_idx)

        clear_logit, norm_sc = model.predict_layout_value(
            h_tile,
            h_squad,
            torch.from_numpy(board_state).to(self.device),
            torch.tensor(placed_tidx, dtype=torch.long, device=self.device),
            torch.tensor(placed_dirs, dtype=torch.long, device=self.device),
            torch.tensor(placed_oidx, dtype=torch.long, device=self.device),
            tile_coords=tile_coords_t,
            map_aux=map_aux,
        )
        c_prob = float(torch.sigmoid(clear_logit).item())
        pred_sc = float(norm_sc.item()) * 130.0
        rank_sc = policy_weight * policy_score + pred_score_weight * pred_sc + clear_prob_weight * c_prob
        c_prob = float(torch.sigmoid(clear_logit).item())
        pred_sc = float(norm_sc.item()) * 130.0
        rank_sc = policy_weight * policy_score + pred_score_weight * pred_sc + clear_prob_weight * c_prob
        return ScoredPlacementBeam(
            hints=list(ops),
            policy_score=round(policy_score, 4),
            predicted_clear_prob=round(c_prob, 4),
            predicted_sim_score=round(pred_sc, 2),
            combined_rank_score=round(rank_sc, 4),
        )

    @torch.no_grad()
    def generate_portfolio_operator_placements(
        self,
        stage: StageProfile,
        members: Sequence[RecommendedSquadMember],
        *,
        danger_map: StageDangerMap | None = None,
        beam_width: int = 4,
        arms: Sequence[tuple[float, int] | tuple[float, int, float]] | None = None,
        pre_placed_hints: Sequence[TilePlacementHint] | None = None,
        max_candidates: int | None = None,
        policy_weight: float = 1.0,
        pred_score_weight: float = 0.03,
        clear_prob_weight: float = 1.2,
    ) -> list[ScoredPlacementBeam]:
        """Outside-model portfolio decode: complementary residual-scale/temperature arms + canonical rerank.

        Returns at most `max_candidates` (defaults to `beam_width`) canonically scored diverse layouts.
        """
        if not members or not stage.tile_grid or not stage.tile_grid[0]:
            return []
        bw = max(1, int(beam_width))
        out_limit = max(1, int(bw if max_candidates is None else max_candidates))
        pool_limit = max(out_limit * 2, 8)
        # Notice: sorting `-step_scores` is invariant to positive temperature scaling, so
        # for exploration arms in portfolio decoding we use stochastic top-k sampling.
        arms_use_sample = False
        if arms is None:
            half = max(1, bw // 2) if bw > 1 else 1
            arms = ((1.0, bw, 1.0), (0.65, half, 1.0), (1.0, half, 1.35))
            arms_use_sample = True
        candidate_hints: list[list[TilePlacementHint]] = []
        seen_sigs: set[tuple[tuple[str, int, int, int, int], ...]] = set()
        for arm in arms:
            if len(arm) == 3:
                rw, arm_w, temp = arm
            else:
                rw, arm_w = arm
                temp = 1.0
            if arms_use_sample and float(temp) > 1.01:
                sampled = self.sample_operator_placements(
                    stage,
                    members,
                    danger_map=danger_map,
                    n_samples=max(2, int(arm_w) * 2),
                    temperatures=(float(temp),),
                    top_k=max(4, bw + 2),
                    residual_weight=float(rw),
                    pre_placed_hints=pre_placed_hints,
                    seed=42,
                )
                hint_iter = sampled
            else:
                beams = self.generate_beam_operator_placements(
                    stage,
                    members,
                    danger_map=danger_map,
                    beam_width=max(1, int(arm_w)),
                    temperature=float(temp),
                    residual_weight=float(rw),
                    pre_placed_hints=pre_placed_hints,
                )
                hint_iter = [b.hints for b in beams]
            for hints in hint_iter:
                sig = tuple(
                    (
                        h.loadout.operator.char_id,
                        int(h.loadout.skill_slot),
                        int(h.row),
                        int(h.col),
                        int(h.direction) % 4,
                    )
                    for h in hints
                    if not h.is_token
                )
                if not sig or sig in seen_sigs:
                    continue
                seen_sigs.add(sig)
                candidate_hints.append(hints)
                if len(candidate_hints) >= pool_limit:
                    break
            if len(candidate_hints) >= pool_limit:
                break
        ranked: list[ScoredPlacementBeam] = []
        for hints in candidate_hints:
            scored = self.score_layout_detailed(
                stage,
                hints,
                members=members,
                danger_map=danger_map,
                pre_placed_hints=pre_placed_hints,
                residual_weight=1.0,
                policy_weight=policy_weight,
                pred_score_weight=pred_score_weight,
                clear_prob_weight=clear_prob_weight,
            )
            if scored is not None:
                ranked.append(scored)
        ranked.sort(key=lambda x: x.combined_rank_score, reverse=True)
        return ranked[:out_limit]

    @torch.no_grad()
    def sample_operator_placements(
        self,
        stage: StageProfile,
        members: Sequence[RecommendedSquadMember],
        *,
        danger_map: StageDangerMap | None = None,
        n_samples: int = 12,
        temperatures: Sequence[float] = (0.7, 1.2, 1.8, 2.5),
        top_k: int = 8,
        residual_weight: float = 1.0,
        pre_placed_hints: Sequence[TilePlacementHint] | None = None,
        seed: int = 42,
    ) -> list[list[TilePlacementHint]]:
        """Generate diverse self-play operator placement rollouts by stochastically sampling from Transformer logits."""
        from src.ml.active_learner import TilePlacementHint

        if not members or not stage.tile_grid or not stage.tile_grid[0] or n_samples <= 0:
            return []

        map_ctx = extract_stage_map_context(stage, danger_map=danger_map)
        ordered = sorted(members, key=lambda m: placement_member_priority(m.role_tag))
        model = self._select_model_for_squad_size(len(ordered))
        h_tile, h_squad, map_aux, tile_coords_t = self._encode_stage_and_squad(map_ctx, ordered)
        n_tiles = len(map_ctx.tactical_tiles)
        rng = np.random.default_rng(seed)

        # Precompute pre-deployed board state once
        base_used: set[tuple[int, int]] = set()
        base_melee: set[tuple[int, int]] = set()
        base_ranged: set[tuple[int, int]] = set()
        base_engage: set[tuple[int, int]] = set()
        base_all: set[tuple[int, int]] = set()
        base_bs = np.zeros((n_tiles, BOARD_STATE_DIM), dtype=np.float32)

        for ph in (pre_placed_hints or ()):
            if ph.is_token:
                continue
            rc_p = (ph.row, ph.col)
            base_used.add(rc_p)
            base_all.add(rc_p)
            is_rng_p = ph.loadout.features.get("is_ranged", 0.0) >= 0.5
            is_hl_p = (ph.role_tag == "힐러") or (ph.loadout.features.get("active_is_heal", 0.0) >= 0.5)
            if not is_rng_p:
                base_melee.add(rc_p)
                up_p = map_ctx.upstream_of_tile.get(rc_p)
                if up_p:
                    base_engage.update(up_p)
                else:
                    base_engage.add(rc_p)
            else:
                base_ranged.add(rc_p)
            t_idx_p = map_ctx.tile_to_idx.get(rc_p)
            if t_idx_p is not None:
                update_board_state_inplace(
                    base_bs,
                    map_ctx,
                    tile_idx=t_idx_p,
                    row=ph.row,
                    col=ph.col,
                    is_ranged=is_rng_p,
                    is_heal=is_hl_p,
                    base_cells=ph.base_range_cells,
                )

        temps = list(temperatures) if temperatures else [1.2]
        samples_out: list[list[TilePlacementHint]] = []
        seen_sigs: set[tuple[tuple[str, int, int, int], ...]] = set()

        for s_idx in range(n_samples):
            temp = float(temps[s_idx % len(temps)])
            used_tiles = set(base_used)
            melee_placed = set(base_melee)
            ranged_placed = set(base_ranged)
            melee_engage = set(base_engage)
            all_placed = set(base_all)
            bs = base_bs.copy()
            hints: list[TilePlacementHint] = []

            for k_idx, mem in enumerate(ordered):
                lo = mem.loadout
                is_ranged = lo.features["is_ranged"] >= 0.5
                is_heal = mem.role_tag == "힐러"
                cands, base_rid, skill_lbl = enumerate_operator_candidates(
                    map_ctx,
                    lo,
                    mem.role_tag,
                    mem.phase,
                    used_tiles=used_tiles,
                    melee_placed=melee_placed,
                    ranged_placed=ranged_placed,
                    melee_engage_tiles=melee_engage,
                    all_placed=all_placed,
                )
                if not cands:
                    fb_hint = self._fallback_bench_hint(map_ctx, mem)
                    if fb_hint is not None:
                        hints.append(fb_hint)
                    continue

                if residual_weight > 0.0:
                    t_idx_t = torch.tensor([c.tile_idx for c in cands], dtype=torch.long, device=self.device)
                    dir_t = torch.tensor([c.direction for c in cands], dtype=torch.long, device=self.device)
                    af_t = torch.from_numpy(np.stack([c.action_feats for c in cands], axis=0)).to(self.device)
                    pr_t = torch.tensor([c.physics_score for c in cands], dtype=torch.float32, device=self.device)
                    bs_t = torch.from_numpy(bs).to(self.device)
                    _, delta_t = model.score_step_candidates(
                        h_tile,
                        h_squad[k_idx],
                        bs_t,
                        t_idx_t,
                        dir_t,
                        af_t,
                        pr_t,
                        tile_coords=tile_coords_t,
                        h_squad_all=h_squad,
                        op_idx=k_idx,
                    )
                    scores = np.asarray([c.physics_score for c in cands], dtype=np.float64) + (
                        delta_t.double().cpu().numpy() * float(residual_weight)
                    )
                else:
                    scores = np.asarray([c.physics_score for c in cands], dtype=np.float64)

                # Top-K temperature softmax sampling
                k_lim = min(len(scores), max(2, int(top_k)))
                top_idx = np.argsort(-scores, kind="stable")[:k_lim]
                top_sc = scores[top_idx] / max(0.15, temp)
                top_sc = top_sc - float(np.max(top_sc))
                probs = np.exp(top_sc)
                probs = probs / max(1e-12, float(np.sum(probs)))
                chosen_i = int(rng.choice(top_idx, p=probs))
                cand = cands[chosen_i]

                used_tiles.add((cand.row, cand.col))
                all_placed.add((cand.row, cand.col))
                if not is_ranged:
                    melee_placed.add((cand.row, cand.col))
                    up_set = map_ctx.upstream_of_tile.get((cand.row, cand.col))
                    if up_set:
                        melee_engage.update(up_set)
                    else:
                        melee_engage.add((cand.row, cand.col))
                else:
                    ranged_placed.add((cand.row, cand.col))

                update_board_state_inplace(
                    bs,
                    map_ctx,
                    tile_idx=cand.tile_idx,
                    row=cand.row,
                    col=cand.col,
                    is_ranged=is_ranged,
                    is_heal=is_heal,
                    base_cells=cand.base_cells,
                )
                hints.append(
                    TilePlacementHint(
                        row=cand.row,
                        col=cand.col,
                        direction=cand.direction,
                        loadout=lo,
                        role_tag=mem.role_tag,
                        reason=cand.reason,
                        base_range_cells=cand.base_cells,
                        skill_range_cells=cand.skill_cells,
                        base_range_id=base_rid,
                        skill_range_label=skill_lbl,
                        is_token=False,
                        uses_deploy_limit=True,
                    )
                )

            sig = tuple((h.loadout.operator.char_id, h.row, h.col, h.direction) for h in hints)
            if sig and sig not in seen_sigs:
                seen_sigs.add(sig)
                samples_out.append(hints)

        return samples_out

    @torch.no_grad()
    def sample_operator_placements_with_logprobs(
        self,
        stage: StageProfile,
        members: Sequence[RecommendedSquadMember],
        *,
        danger_map: StageDangerMap | None = None,
        n_samples: int = 8,
        temperature: float = 1.0,
        pre_placed_hints: Sequence[TilePlacementHint] | None = None,
        seed: int = 42,
    ) -> list[PlacementRollout]:
        """Sample sequential placements from the transformer softmax policy and keep step log-probs.

        This is the policy-gradient rollout counterpart to `sample_operator_placements`:
        actions are sampled from `softmax(score_step_candidates logits / temperature)` over all
        legal candidates, and the log-probability of every chosen action is recorded for
        REINFORCE / group-relative policy updates.
        """
        from src.ml.active_learner import TilePlacementHint

        if not members or not stage.tile_grid or not stage.tile_grid[0] or n_samples <= 0:
            return []

        map_ctx = extract_stage_map_context(stage, danger_map=danger_map)
        ordered = sorted(members, key=lambda m: placement_member_priority(m.role_tag))
        model = self._select_model_for_squad_size(len(ordered))
        model.eval()
        h_tile, h_squad, map_aux, tile_coords_t = self._encode_stage_and_squad(map_ctx, ordered)
        n_tiles = len(map_ctx.tactical_tiles)
        rng = np.random.default_rng(seed)
        temp = max(0.05, float(temperature))

        base_used: set[tuple[int, int]] = set()
        base_melee: set[tuple[int, int]] = set()
        base_ranged: set[tuple[int, int]] = set()
        base_engage: set[tuple[int, int]] = set()
        base_all: set[tuple[int, int]] = set()
        base_bs = np.zeros((n_tiles, BOARD_STATE_DIM), dtype=np.float32)
        for ph in (pre_placed_hints or ()):
            if ph.is_token:
                continue
            rc_p = (ph.row, ph.col)
            base_used.add(rc_p)
            base_all.add(rc_p)
            is_rng_p = ph.loadout.features.get("is_ranged", 0.0) >= 0.5
            is_hl_p = (ph.role_tag == "힐러") or (ph.loadout.features.get("active_is_heal", 0.0) >= 0.5)
            if not is_rng_p:
                base_melee.add(rc_p)
                up_p = map_ctx.upstream_of_tile.get(rc_p)
                if up_p:
                    base_engage.update(up_p)
                else:
                    base_engage.add(rc_p)
            else:
                base_ranged.add(rc_p)
            t_idx_p = map_ctx.tile_to_idx.get(rc_p)
            if t_idx_p is not None:
                update_board_state_inplace(
                    base_bs, map_ctx, tile_idx=t_idx_p, row=ph.row, col=ph.col,
                    is_ranged=is_rng_p, is_heal=is_hl_p, base_cells=ph.base_range_cells,
                )

        rollouts: list[PlacementRollout] = []
        for _s_idx in range(int(n_samples)):
            used_tiles = set(base_used)
            melee_placed = set(base_melee)
            ranged_placed = set(base_ranged)
            melee_engage = set(base_engage)
            all_placed = set(base_all)
            bs = base_bs.copy()
            hints: list[TilePlacementHint] = []
            step_logprobs: list[float] = []
            fallback_steps = 0

            for k_idx, mem in enumerate(ordered):
                lo = mem.loadout
                is_ranged = lo.features["is_ranged"] >= 0.5
                is_heal = mem.role_tag == "힐러"
                cands, base_rid, skill_lbl = enumerate_operator_candidates(
                    map_ctx, lo, mem.role_tag, mem.phase,
                    used_tiles=used_tiles, melee_placed=melee_placed,
                    ranged_placed=ranged_placed, melee_engage_tiles=melee_engage,
                    all_placed=all_placed,
                )
                if not cands:
                    fb_hint = self._fallback_bench_hint(map_ctx, mem)
                    if fb_hint is not None:
                        hints.append(fb_hint)
                    step_logprobs.append(0.0)
                    fallback_steps += 1
                    continue

                t_idx_t = torch.tensor([c.tile_idx for c in cands], dtype=torch.long, device=self.device)
                dir_t = torch.tensor([c.direction for c in cands], dtype=torch.long, device=self.device)
                af_t = torch.from_numpy(np.stack([c.action_feats for c in cands], axis=0)).to(self.device)
                pr_t = torch.tensor([c.physics_score for c in cands], dtype=torch.float32, device=self.device)
                bs_t = torch.from_numpy(bs).to(self.device)
                logits, _delta = model.score_step_candidates(
                    h_tile, h_squad[k_idx], bs_t, t_idx_t, dir_t, af_t, pr_t,
                    tile_coords=tile_coords_t, h_squad_all=h_squad, op_idx=k_idx,
                    grid_global=map_aux.get("grid_global"),
                )
                log_probs = F.log_softmax(logits / temp, dim=-1)
                probs = log_probs.exp().double().cpu().numpy()
                p_sum = float(probs.sum())
                if not np.isfinite(p_sum) or p_sum <= 0.0:
                    probs = np.ones(len(cands), dtype=np.float64) / float(len(cands))
                else:
                    probs = probs / p_sum
                chosen_i = int(rng.choice(len(cands), p=probs))
                step_logprobs.append(float(log_probs[chosen_i].item()))
                cand = cands[chosen_i]

                used_tiles.add((cand.row, cand.col))
                all_placed.add((cand.row, cand.col))
                if not is_ranged:
                    melee_placed.add((cand.row, cand.col))
                    up_set = map_ctx.upstream_of_tile.get((cand.row, cand.col))
                    if up_set:
                        melee_engage.update(up_set)
                    else:
                        melee_engage.add((cand.row, cand.col))
                else:
                    ranged_placed.add((cand.row, cand.col))
                update_board_state_inplace(
                    bs, map_ctx, tile_idx=cand.tile_idx, row=cand.row, col=cand.col,
                    is_ranged=is_ranged, is_heal=is_heal, base_cells=cand.base_cells,
                )
                hints.append(
                    TilePlacementHint(
                        row=cand.row, col=cand.col, direction=cand.direction,
                        loadout=lo, role_tag=mem.role_tag, reason=cand.reason,
                        base_range_cells=cand.base_cells, skill_range_cells=cand.skill_cells,
                        base_range_id=base_rid, skill_range_label=skill_lbl,
                        is_token=False, uses_deploy_limit=True,
                    )
                )

            rollouts.append(
                PlacementRollout(
                    hints=hints,
                    logprob_sum=float(sum(step_logprobs)),
                    step_logprobs=tuple(step_logprobs),
                    fallback_steps=fallback_steps,
                    temperature=temp,
                )
            )
        return rollouts

    def policy_logprobs_for_layout(
        self,
        stage: StageProfile,
        members: Sequence[RecommendedSquadMember],
        hints: Sequence[TilePlacementHint],
        *,
        temperature: float = 1.0,
        pre_placed_hints: Sequence[TilePlacementHint] | None = None,
        model: PlacementPolicyValueTransformer | None = None,
    ) -> torch.Tensor:
        """Recompute differentiable `sum_t log pi_theta(a_t | s_t)` for one fixed layout.

        Used by the RL fine-tuner: gradients flow through the transformer hidden adapters and
        output projections while legacy I/O keys stay untouched. Caller manages freezing and
        optimizer; this method intentionally does not wrap the forward pass in no_grad.
        """
        from src.ml.active_learner import TilePlacementHint  # noqa: F401

        if not members or not stage.tile_grid or not stage.tile_grid[0]:
            raise ValueError("policy_logprobs_for_layout requires a stage and members")
        ordered = sorted(members, key=lambda m: placement_member_priority(m.role_tag))
        if len(hints) != len(ordered):
            raise ValueError(f"Expected {len(ordered)} member hints, got {len(hints)}")
        map_ctx = extract_stage_map_context(stage)
        lm = model if model is not None else self._select_model_for_squad_size(len(ordered))
        lm.eval()
        tf = torch.from_numpy(map_ctx.tile_features[None, :, :]).to(self.device)
        tcn = torch.from_numpy(map_ctx.tile_coords_norm[None, :, :]).to(self.device)
        tc = torch.from_numpy(map_ctx.tile_coords[None, :, :]).to(self.device)
        h_tile_base, aux = lm.encode_map_with_aux(tf, tcn, tc)
        h_tile_base = h_tile_base.squeeze(0)
        op_mat = np.stack(
            [extract_operator_feature_vector(m.loadout, m.role_tag, phase=m.phase) for m in ordered],
            axis=0,
        )
        skill_ids_t = torch.tensor(
            [int(m.loadout.skill_slot) for m in ordered], dtype=torch.long, device=self.device
        )
        h_squad_base = lm.encode_squad(
            torch.from_numpy(op_mat[None, :, :]).to(self.device), skill_ids=skill_ids_t
        ).squeeze(0)
        h_tile, h_squad = lm.fuse_squad_map(h_tile_base, h_squad_base)
        tile_coords_t = torch.from_numpy(map_ctx.tile_coords).to(device=self.device, dtype=torch.long)

        n_tiles = len(map_ctx.tactical_tiles)
        used_tiles: set[tuple[int, int]] = set()
        melee_placed: set[tuple[int, int]] = set()
        ranged_placed: set[tuple[int, int]] = set()
        melee_engage: set[tuple[int, int]] = set()
        all_placed: set[tuple[int, int]] = set()
        bs = np.zeros((n_tiles, BOARD_STATE_DIM), dtype=np.float32)
        for ph in (pre_placed_hints or ()):
            if ph.is_token:
                continue
            rc_p = (ph.row, ph.col)
            used_tiles.add(rc_p); all_placed.add(rc_p)
            is_rng_p = ph.loadout.features.get("is_ranged", 0.0) >= 0.5
            is_hl_p = (ph.role_tag == "힐러") or (ph.loadout.features.get("active_is_heal", 0.0) >= 0.5)
            if not is_rng_p:
                melee_placed.add(rc_p)
                up_p = map_ctx.upstream_of_tile.get(rc_p)
                if up_p:
                    melee_engage.update(up_p)
                else:
                    melee_engage.add(rc_p)
            else:
                ranged_placed.add(rc_p)
            t_idx_p = map_ctx.tile_to_idx.get(rc_p)
            if t_idx_p is not None:
                update_board_state_inplace(
                    bs, map_ctx, tile_idx=t_idx_p, row=ph.row, col=ph.col,
                    is_ranged=is_rng_p, is_heal=is_hl_p, base_cells=ph.base_range_cells,
                )

        temp = max(0.05, float(temperature))
        logprob_sum: torch.Tensor | None = None
        for k_idx, (mem, hint) in enumerate(zip(ordered, hints)):
            lo = mem.loadout
            is_ranged = lo.features["is_ranged"] >= 0.5
            is_heal = mem.role_tag == "힐러"
            cands, _, _ = enumerate_operator_candidates(
                map_ctx, lo, mem.role_tag, mem.phase,
                used_tiles=used_tiles, melee_placed=melee_placed,
                ranged_placed=ranged_placed, melee_engage_tiles=melee_engage,
                all_placed=all_placed,
            )
            if not cands:
                continue
            target_idx = -1
            for ci, c in enumerate(cands):
                if c.row == int(hint.row) and c.col == int(hint.col) and c.direction == int(hint.direction) % 4:
                    target_idx = ci
                    break
            if target_idx < 0:
                raise ValueError(
                    f"Hint {(hint.row, hint.col, hint.direction)} not in legal candidates for {mem.loadout.operator.char_id}"
                )
            t_idx_t = torch.tensor([c.tile_idx for c in cands], dtype=torch.long, device=self.device)
            dir_t = torch.tensor([c.direction for c in cands], dtype=torch.long, device=self.device)
            af_t = torch.from_numpy(np.stack([c.action_feats for c in cands], axis=0)).to(self.device)
            pr_t = torch.tensor([c.physics_score for c in cands], dtype=torch.float32, device=self.device)
            bs_t = torch.from_numpy(bs).to(self.device)
            logits, _delta = lm.score_step_candidates(
                h_tile, h_squad[k_idx], bs_t, t_idx_t, dir_t, af_t, pr_t,
                tile_coords=tile_coords_t, h_squad_all=h_squad, op_idx=k_idx,
            )
            lp = F.log_softmax(logits / temp, dim=-1)[target_idx]
            logprob_sum = lp if logprob_sum is None else logprob_sum + lp
            cand = cands[target_idx]
            used_tiles.add((cand.row, cand.col)); all_placed.add((cand.row, cand.col))
            if not is_ranged:
                melee_placed.add((cand.row, cand.col))
                up_set = map_ctx.upstream_of_tile.get((cand.row, cand.col))
                if up_set:
                    melee_engage.update(up_set)
                else:
                    melee_engage.add((cand.row, cand.col))
            else:
                ranged_placed.add((cand.row, cand.col))
            update_board_state_inplace(
                bs, map_ctx, tile_idx=cand.tile_idx, row=cand.row, col=cand.col,
                is_ranged=is_ranged, is_heal=is_heal, base_cells=cand.base_cells,
            )
        if logprob_sum is None:
            raise ValueError("No grad-eligible placement steps in layout")
        return logprob_sum

    @torch.no_grad()
    def score_existing_layout(
        self,
        stage: StageProfile,
        placements: Sequence[TilePlacementHint],
        *,
        danger_map: StageDangerMap | None = None,
        map_ctx: StagePlacementMapContext | None = None,
    ) -> tuple[float, float]:
        """Fast surrogate evaluation `(predicted_clear_prob, predicted_sim_score)` of an arbitrary layout."""
        ops = [h for h in placements if not h.is_token]
        if not ops or not stage.tile_grid or not stage.tile_grid[0]:
            return 0.0, 0.0

        mctx = map_ctx if map_ctx is not None else extract_stage_map_context(stage, danger_map=danger_map)
        model = self._select_model_for_squad_size(len(ops))
        model.eval()
        tf = torch.from_numpy(mctx.tile_features[None, :, :]).to(self.device)
        tcn = torch.from_numpy(mctx.tile_coords_norm[None, :, :]).to(self.device)
        tc = torch.from_numpy(mctx.tile_coords[None, :, :]).to(self.device)
        h_tile_base, aux_raw = model.encode_map_with_aux(tf, tcn, tc)
        h_tile_base = h_tile_base.squeeze(0)

        op_mat = np.stack(
            [extract_operator_feature_vector(h.loadout, h.role_tag or "근거리/딜러", phase=2) for h in ops],
            axis=0,
        )
        skill_ids_t = torch.tensor(
            [int(h.loadout.skill_slot) for h in ops], dtype=torch.long, device=self.device
        )
        h_squad_base = model.encode_squad(
            torch.from_numpy(op_mat[None, :, :]).to(self.device), skill_ids=skill_ids_t
        ).squeeze(0)
        h_tile, h_squad = model.fuse_squad_map(h_tile_base, h_squad_base)
        map_aux = {
            k: (v.squeeze(0) if v.dim() >= 2 and v.shape[0] == 1 else v)
            for k, v in aux_raw.items()
        }
        tile_coords_t = torch.from_numpy(mctx.tile_coords).to(device=self.device, dtype=torch.long)

        bs = np.zeros((len(mctx.tactical_tiles), BOARD_STATE_DIM), dtype=np.float32)
        p_tidx: list[int] = []
        p_dirs: list[int] = []
        p_oidx: list[int] = []
        for idx, h in enumerate(ops):
            t_idx = mctx.tile_to_idx.get((h.row, h.col))
            if t_idx is None:
                continue
            is_rng = h.loadout.features.get("is_ranged", 0.0) >= 0.5
            is_hl = (h.role_tag == "힐러") or (h.loadout.features.get("active_is_heal", 0.0) >= 0.5)
            update_board_state_inplace(
                bs,
                mctx,
                tile_idx=t_idx,
                row=h.row,
                col=h.col,
                is_ranged=is_rng,
                is_heal=is_hl,
                base_cells=h.base_range_cells,
            )
            p_tidx.append(t_idx)
            p_dirs.append(int(h.direction) % 4)
            p_oidx.append(idx)

        clear_logit, norm_sc = model.predict_layout_value(
            h_tile,
            h_squad,
            torch.from_numpy(bs).to(self.device),
            torch.tensor(p_tidx, dtype=torch.long, device=self.device),
            torch.tensor(p_dirs, dtype=torch.long, device=self.device),
            torch.tensor(p_oidx, dtype=torch.long, device=self.device),
            tile_coords=tile_coords_t,
            map_aux=map_aux,
        )
        return round(float(torch.sigmoid(clear_logit).item()), 4), round(float(norm_sc.item()) * 130.0, 2)

    # ------------------------------------------------------------------ Training
    def train_from_examples(
        self,
        examples: Sequence[PlacementExample],
        stage_lookup: dict[str, StageProfile],
        loadout_by_id: dict[str, OperatorLoadout],
        *,
        epochs: int = 35,
        lr: float = 4e-3,
        weight_decay: float = 1e-2,
        batch_size: int = 32,
        reset_before_train: bool = True,
        save_checkpoint: bool = True,
        objective: str = "sim_grounded",
        unlikelihood_weight: float = 0.12,
        weak_ce_weight: float = 0.20,
        motif_weight: float = 0.0,
        rank_weight: float = 0.20,
        score_diff_weight: float = 0.80,
        value_lr_multiplier: float = 1.0,
        adapter_lr_multiplier: float = 1.0,
        value_loss_weight: float = 0.55,
        label_smoothing: float = 0.0,
        ema_decay: float = 0.0,
        d4_augment: bool = False,
        freeze_v2_hidden: bool = False,
        freeze_v1_backbone: bool = False,
        trainable_prefix: str = "",
        seed: int = 42,
        stratify_by_stage: bool = True,
    ) -> PlacementTrainingSummary:
        """Train policy + value head with legacy imitation or the calibrated sim-grounded objective.

        `sim_grounded` uses mixed 3★/weak/failed layouts:
          - score-weighted 3★ CE (with optional motif_weight alignment) + residual L2
          - weak CE on 1-2★ clears + residual L2
          - unlikelihood on simulator-rejected layouts SKIPPING moves that appear in
            any verified 3★ layout for the same stage, plus residual L2
          - value loss: BCE(is_3star) + 2*MSE(norm_score)
          - calibration-preserving within-stage pairwise losses:
              * logistic ranking on `clear_logit` ONLY for 3★ vs non-3★ pairs (no logit blow-up)
              * score-difference consistency MSE on `norm_score` for distinct-score pairs
        LayerScale gates (`*.gate`, `*.gate_t`, `*.gate_s`) are excluded from AdamW weight decay.
        """
        t0 = time.perf_counter()
        if objective not in ("legacy", "sim_grounded"):
            raise ValueError(f"Unknown placement training objective: {objective!r}")
        ls = max(0.0, min(0.9, float(label_smoothing)))
        if d4_augment:
            # The 2D grid x 4-way facing problem is D4-symmetric: identity + 7 variants.
            examples, stage_lookup = augment_examples_d4(
                list(examples), stage_lookup, variants=D4_NON_IDENTITY, include_original=True
            )

        @dataclass
        class _PreparedStep:
            op_idx: int
            char_id: str
            target_row: int
            target_col: int
            target_dir: int
            board_state: np.ndarray
            cand_tile_indices: np.ndarray
            cand_dirs: np.ndarray
            cand_action_feats: np.ndarray
            cand_physics_priors: np.ndarray
            motif_bonus: np.ndarray
            target_cand_idx: int

        @dataclass
        class _PreparedExample:
            map_ctx: StagePlacementMapContext
            stage_id: str
            op_feats: np.ndarray  # (K, OP_FEAT_DIM)
            skill_slots: np.ndarray  # (K,) int64
            steps: list[_PreparedStep]
            final_board_state: np.ndarray
            placed_tile_indices: np.ndarray
            placed_dirs: np.ndarray
            placed_op_indices: np.ndarray
            is_expert: bool
            is_cleared: bool
            is_failure: bool
            stars: int
            total_score: float
            clear_label: float
            norm_score_target: float
            policy_weight: float

        map_ctx_cache: dict[str, StagePlacementMapContext] = {}
        prepared: list[_PreparedExample] = []

        pat_prior_tbl = None
        pat_codebook = None
        stage_motif_idx_cache: dict[str, Any] = {}
        if objective == "sim_grounded" and float(motif_weight) > 0.0:
            try:
                from src.ml.pattern_placement_prior import (
                    get_default_pattern_placement_prior,
                    index_stage_motif_slots,
                )
                from src.sim.map_patterns import MapPatternCodebook

                cand_tbl = get_default_pattern_placement_prior()
                if cand_tbl is not None and cand_tbl.is_populated:
                    pat_prior_tbl = cand_tbl
                    pat_codebook = MapPatternCodebook.load()
            except Exception:
                pat_prior_tbl = None
                pat_codebook = None

        for ex in examples:
            st = stage_lookup.get(ex.stage_id) or stage_lookup.get(ex.stage_code.lower())
            if st is None or not ex.units:
                continue
            mctx = map_ctx_cache.get(st.stage_id)
            if mctx is None:
                mctx = extract_stage_map_context(st)
                map_ctx_cache[st.stage_id] = mctx

            # Resolve loadouts & order units by canonical placement priority (deterministic tie-break)
            resolved_units: list[tuple[PlacementSampleUnit, OperatorLoadout]] = []
            for u in ex.units:
                lo = loadout_by_id.get(f"{u.char_id}#S{u.skill_slot}")
                if lo is None:
                    lo = next((v for v in loadout_by_id.values() if v.operator.char_id == u.char_id), None)
                if lo is not None:
                    resolved_units.append((u, lo))
            if not resolved_units:
                continue
            resolved_units.sort(
                key=lambda pair: (
                    0 if pair[0].pre_deployed else 1,
                    placement_member_priority(pair[0].role_tag),
                    pair[0].char_id,
                    int(pair[0].skill_slot),
                )
            )

            op_feats = np.stack(
                [extract_operator_feature_vector(lo, u.role_tag, phase=u.phase) for u, lo in resolved_units],
                axis=0,
            )
            skill_slots = np.asarray([int(u.skill_slot) for u, _ in resolved_units], dtype=np.int64)

            used_tiles: set[tuple[int, int]] = set()
            melee_placed: set[tuple[int, int]] = set()
            ranged_placed: set[tuple[int, int]] = set()
            melee_engage: set[tuple[int, int]] = set()
            all_placed: set[tuple[int, int]] = set()
            board_state = np.zeros((len(mctx.tactical_tiles), BOARD_STATE_DIM), dtype=np.float32)

            steps: list[_PreparedStep] = []
            placed_tidx: list[int] = []
            placed_dirs: list[int] = []
            placed_oidx: list[int] = []

            is_expert = bool(ex.cleared and ex.stars >= 3)
            is_cleared = bool(ex.cleared)

            for k_idx, (u, lo) in enumerate(resolved_units):
                is_ranged = lo.features["is_ranged"] >= 0.5
                is_heal = u.role_tag == "힐러"

                if not u.pre_deployed:
                    cands, _, _ = enumerate_operator_candidates(
                        mctx,
                        lo,
                        u.role_tag,
                        u.phase,
                        used_tiles=used_tiles,
                        melee_placed=melee_placed,
                        ranged_placed=ranged_placed,
                        melee_engage_tiles=melee_engage,
                        all_placed=all_placed,
                    )
                    target_idx = -1
                    matched_cand: CandidateAction | None = None
                    for ci, c in enumerate(cands):
                        if c.row == u.row and c.col == u.col and c.direction == u.direction:
                            target_idx = ci
                            matched_cand = c
                            break
                    if target_idx >= 0 and len(cands) >= 2:
                        motif_bonus = np.zeros(len(cands), dtype=np.float32)
                        if pat_prior_tbl is not None and pat_codebook is not None:
                            try:
                                smi = stage_motif_idx_cache.get(st.stage_id)
                                if smi is None:
                                    smi = index_stage_motif_slots(pat_codebook, st)
                                    stage_motif_idx_cache[st.stage_id] = smi
                                motif_bonus = pat_prior_tbl.score_candidates_for_placement(
                                    lo, smi, cands
                                ).astype(np.float32)
                            except Exception:
                                motif_bonus = np.zeros(len(cands), dtype=np.float32)
                        steps.append(
                            _PreparedStep(
                                op_idx=k_idx,
                                char_id=u.char_id,
                                target_row=int(u.row),
                                target_col=int(u.col),
                                target_dir=int(u.direction) % 4,
                                board_state=board_state.copy(),
                                cand_tile_indices=np.asarray([c.tile_idx for c in cands], dtype=np.int64),
                                cand_dirs=np.asarray([c.direction for c in cands], dtype=np.int64),
                                cand_action_feats=np.stack([c.action_feats for c in cands], axis=0),
                                cand_physics_priors=np.asarray([c.physics_score for c in cands], dtype=np.float32),
                                motif_bonus=motif_bonus,
                                target_cand_idx=target_idx,
                            )
                        )
                    base_cells = matched_cand.base_cells if matched_cand is not None else ()
                else:
                    base_offs, _, _, _ = get_loadout_range_offsets(lo, phase=u.phase)
                    if getattr(mctx, "mirror_ranges", False):
                        base_offs = mirror_range_offsets(base_offs)
                    base_cells = tuple(project_range_to_grid(u.row, u.col, u.direction, base_offs, mctx.rows, mctx.cols))

                t_idx = mctx.tile_to_idx.get((u.row, u.col))
                if t_idx is not None:
                    used_tiles.add((u.row, u.col))
                    all_placed.add((u.row, u.col))
                    if not is_ranged:
                        melee_placed.add((u.row, u.col))
                        up_set = mctx.upstream_of_tile.get((u.row, u.col))
                        if up_set:
                            melee_engage.update(up_set)
                        else:
                            melee_engage.add((u.row, u.col))
                    else:
                        ranged_placed.add((u.row, u.col))

                    update_board_state_inplace(
                        board_state,
                        mctx,
                        tile_idx=t_idx,
                        row=u.row,
                        col=u.col,
                        is_ranged=is_ranged,
                        is_heal=is_heal,
                        base_cells=base_cells,
                    )
                    placed_tidx.append(t_idx)
                    placed_dirs.append(u.direction)
                    placed_oidx.append(k_idx)

            if not placed_tidx:
                continue

            norm_sc = float(np.clip(ex.total_score / 130.0, 0.0, 1.0))
            pol_w = 1.0 + 0.5 * max(0.0, (ex.total_score - 100.0) / 30.0) if is_expert else 0.0
            prepared.append(
                _PreparedExample(
                    map_ctx=mctx,
                    stage_id=st.stage_id,
                    op_feats=op_feats,
                    skill_slots=skill_slots,
                    steps=steps,
                    final_board_state=board_state.copy(),
                    placed_tile_indices=np.asarray(placed_tidx, dtype=np.int64),
                    placed_dirs=np.asarray(placed_dirs, dtype=np.int64),
                    placed_op_indices=np.asarray(placed_oidx, dtype=np.int64),
                    is_expert=is_expert and bool(steps),
                    is_cleared=is_cleared,
                    is_failure=not is_cleared,
                    stars=int(ex.stars),
                    total_score=float(ex.total_score),
                    clear_label=1.0 if (ex.cleared and ex.stars >= 3) else 0.0,
                    norm_score_target=norm_sc,
                    policy_weight=pol_w,
                )
            )

        if not prepared:
            return PlacementTrainingSummary(
                epochs=0,
                total_examples=0,
                expert_examples=0,
                initial_loss=0.0,
                final_loss=0.0,
                policy_top1_acc=0.0,
                value_mae=0.0,
                model_path=str(self.model_path),
                elapsed_sec=round(time.perf_counter() - t0, 3),
            )

        # Protect moves that appear in verified 3★ layouts on the same stage from failed-layout unlikelihood.
        expert_good_moves: set[tuple[str, str, int, int, int]] = set()
        stages_with_3star: set[str] = set()
        for pex in prepared:
            if pex.is_expert:
                stages_with_3star.add(pex.stage_id)
                for stp in pex.steps:
                    expert_good_moves.add(
                        (pex.stage_id, stp.char_id, stp.target_row, stp.target_col, stp.target_dir)
                    )

        torch.manual_seed(int(seed))
        if reset_before_train:
            self.model = PlacementPolicyValueTransformer().to(self.device)
        if freeze_v1_backbone and freeze_v2_hidden:
            raise ValueError("Cannot set both freeze_v1_backbone=True and freeze_v2_hidden=True.")
        if freeze_v2_hidden:
            # Ablation switch: keep v2.5 LayerScale gates at zero (legacy hidden path).
            for name, param in self.model.named_parameters():
                if name.startswith(V2_HIDDEN_PARAM_PREFIXES):
                    param.requires_grad_(False)
        if freeze_v1_backbone:
            # Residual-adapter mode: preserve all 92 pretrained legacy v1 weights byte-for-byte
            # and train ONLY the compact v2.5 hidden adapter tensors.
            for name, param in self.model.named_parameters():
                if not name.startswith(V2_HIDDEN_PARAM_PREFIXES):
                    param.requires_grad_(False)
        if trainable_prefix:
            for name, param in self.model.named_parameters():
                param.requires_grad_(name.startswith(trainable_prefix))

        # Group parameters cleanly: exclude LayerScale gates & norms/biases from weight decay,
        # and apply optional separate LR multipliers for value_head and v2.5 adapter modules.
        grouped: dict[tuple[float, float], list[torch.nn.Parameter]] = {}
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            mult = 1.0
            if name.startswith(V2_HIDDEN_PARAM_PREFIXES):
                mult *= max(0.0, float(adapter_lr_multiplier))
            if name.startswith("value_"):
                mult *= max(0.0, float(value_lr_multiplier))
            is_no_decay = (
                param.ndim <= 1
                or name.endswith(".gate")
                or name.endswith(".gate_t")
                or name.endswith(".gate_s")
                or name.endswith(".bias")
            )
            wd = 0.0 if is_no_decay else float(weight_decay)
            grouped.setdefault((lr * mult, wd), []).append(param)
        param_groups = [{"params": ps, "lr": g_lr, "weight_decay": g_wd} for (g_lr, g_wd), ps in grouped.items()]
        optimizer = torch.optim.AdamW(param_groups, lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(5, epochs), eta_min=lr * 0.1)

        # Exponential moving average of all parameters: a low-cost generalization
        # regularizer for small/noisy stage holdouts and fine-tuning (disabled by
        # default for byte-compatible legacy training recipes).
        ema_decay_f = max(0.0, min(0.9999, float(ema_decay)))
        ema_shadow: dict[str, torch.Tensor] = {}
        ema_steps = 0
        if ema_decay_f > 0.0:
            ema_shadow = {name: p.detach().clone() for name, p in self.model.named_parameters()}

        # Pre-convert tensors once to keep CPU training fast
        cached_map_tensors: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        for sid, mctx in map_ctx_cache.items():
            cached_map_tensors[sid] = (
                torch.from_numpy(mctx.tile_features[None, :, :]).to(self.device),
                torch.from_numpy(mctx.tile_coords_norm[None, :, :]).to(self.device),
                torch.from_numpy(mctx.tile_coords[None, :, :]).to(self.device),
                torch.from_numpy(mctx.tile_coords).to(device=self.device, dtype=torch.long),
            )

        initial_loss = 0.0
        final_loss = 0.0
        n_epochs = max(1, int(epochs))
        eff_bs = max(1, int(batch_size)) if batch_size and batch_size > 0 else len(prepared)
        rng_np = np.random.default_rng(int(seed))
        pol_loss_total = 0.0
        val_loss_total = 0.0
        ul_loss_total = 0.0
        rank_loss_total = 0.0
        loss_items = 0

        # Pre-index items by stage so stratified minibatches keep within-stage pairs together.
        by_stage: dict[str, list[int]] = {}
        for i_ex, pex in enumerate(prepared):
            by_stage.setdefault(pex.stage_id, []).append(i_ex)
        stage_keys = sorted(by_stage.keys())

        self.model.train()
        for ep in range(n_epochs):
            if stratify_by_stage and len(stage_keys) > 1 and len(prepared) > eff_bs:
                st_order = rng_np.permutation(len(stage_keys))
                ordered_idx: list[int] = []
                for si in st_order:
                    idxs = list(by_stage[stage_keys[int(si)]])
                    rng_np.shuffle(idxs)
                    ordered_idx.extend(idxs)
                perm = np.asarray(ordered_idx, dtype=np.int64)
            else:
                perm = rng_np.permutation(len(prepared)) if len(prepared) > eff_bs else np.arange(len(prepared))
            ep_loss_sum = 0.0
            ep_items = 0
            ep_pol = 0.0
            ep_val = 0.0
            ep_ul = 0.0
            ep_rank = 0.0

            for start in range(0, len(prepared), eff_bs):
                batch_indices = perm[start : start + eff_bs]
                batch_items = [prepared[int(bi)] for bi in batch_indices]
                optimizer.zero_grad()

                # Encode only unique stage maps used by this minibatch
                encoded_maps: dict[str, tuple[torch.Tensor, dict[str, torch.Tensor]]] = {}
                for pex in batch_items:
                    sid = pex.map_ctx.stage.stage_id
                    if sid not in encoded_maps:
                        tf, tcn, tc, _ = cached_map_tensors[sid]
                        h_base, aux_raw = self.model.encode_map_with_aux(tf, tcn, tc)
                        aux = {
                            k: (v.squeeze(0) if v.dim() >= 2 and v.shape[0] == 1 else v)
                            for k, v in aux_raw.items()
                        }
                        encoded_maps[sid] = (h_base.squeeze(0), aux)

                batch_loss = torch.tensor(0.0, device=self.device)
                batch_pol = 0.0
                batch_val = 0.0
                batch_ul = 0.0
                batch_rank = 0.0
                rank_preds: list[tuple[str, float, float, torch.Tensor, torch.Tensor]] = []

                for pex in batch_items:
                    h_tile_base, map_aux = encoded_maps[pex.map_ctx.stage.stage_id]
                    h_squad_base = self.model.encode_squad(
                        torch.from_numpy(pex.op_feats[None, :, :]).to(self.device),
                        skill_ids=torch.from_numpy(pex.skill_slots).to(self.device),
                    ).squeeze(0)
                    h_tile, h_squad = self.model.fuse_squad_map(h_tile_base, h_squad_base)
                    coords_t = cached_map_tensors[pex.map_ctx.stage.stage_id][3]

                    # 1) Policy losses: expert CE / weak CE / masked failed-layout unlikelihood.
                    if pex.steps and (
                        (objective == "legacy" and pex.is_expert)
                        or (objective == "sim_grounded" and (pex.is_expert or pex.is_cleared or pex.is_failure))
                    ):
                        step_count = float(len(pex.steps))
                        if pex.is_expert:
                            ce_sum = torch.tensor(0.0, device=self.device)
                            reg_sum = torch.tensor(0.0, device=self.device)
                            for stp in pex.steps:
                                logits, delta = self.model.score_step_candidates(
                                    h_tile,
                                    h_squad[stp.op_idx],
                                    torch.from_numpy(stp.board_state).to(self.device),
                                    torch.from_numpy(stp.cand_tile_indices).to(self.device),
                                    torch.from_numpy(stp.cand_dirs).to(self.device),
                                    torch.from_numpy(stp.cand_action_feats).to(self.device),
                                    torch.from_numpy(stp.cand_physics_priors).to(self.device),
                                    tile_coords=coords_t,
                                    h_squad_all=h_squad,
                                    op_idx=stp.op_idx,
                                )
                                if objective == "sim_grounded" and float(motif_weight) > 0.0:
                                    logits = logits + float(motif_weight) * torch.from_numpy(stp.motif_bonus).to(self.device)
                                tgt = torch.tensor(stp.target_cand_idx, dtype=torch.long, device=self.device)
                                ce_sum = ce_sum + F.cross_entropy(
                                    logits.unsqueeze(0), tgt.unsqueeze(0), label_smoothing=ls
                                )
                                reg_sum = reg_sum + delta.pow(2).mean()
                            pol_term = (ce_sum / step_count) * pex.policy_weight + 0.008 * (reg_sum / step_count)
                            batch_loss = batch_loss + pol_term
                            batch_pol += float(pol_term.detach().item())
                        elif objective == "sim_grounded" and pex.is_cleared:
                            weak_sum = torch.tensor(0.0, device=self.device)
                            reg_sum = torch.tensor(0.0, device=self.device)
                            for stp in pex.steps:
                                logits, delta = self.model.score_step_candidates(
                                    h_tile,
                                    h_squad[stp.op_idx],
                                    torch.from_numpy(stp.board_state).to(self.device),
                                    torch.from_numpy(stp.cand_tile_indices).to(self.device),
                                    torch.from_numpy(stp.cand_dirs).to(self.device),
                                    torch.from_numpy(stp.cand_action_feats).to(self.device),
                                    torch.from_numpy(stp.cand_physics_priors).to(self.device),
                                    tile_coords=coords_t,
                                    h_squad_all=h_squad,
                                    op_idx=stp.op_idx,
                                )
                                if float(motif_weight) > 0.0:
                                    logits = logits + float(motif_weight) * torch.from_numpy(stp.motif_bonus).to(self.device)
                                tgt = torch.tensor(stp.target_cand_idx, dtype=torch.long, device=self.device)
                                weak_sum = weak_sum + F.cross_entropy(
                                    logits.unsqueeze(0), tgt.unsqueeze(0), label_smoothing=ls
                                )
                                reg_sum = reg_sum + delta.pow(2).mean()
                            pol_term = (weak_sum / step_count) * weak_ce_weight + 0.008 * (reg_sum / step_count) * weak_ce_weight
                            batch_loss = batch_loss + pol_term
                            batch_pol += float(pol_term.detach().item())
                        elif (
                            objective == "sim_grounded"
                            and pex.is_failure
                            and float(unlikelihood_weight) > 0.0
                            and pex.stage_id in stages_with_3star
                        ):
                            # Only apply unlikelihood on stages that have verified 3★ anchors,
                            # and skip any step move already present in a 3★ layout.
                            ul_sum = torch.tensor(0.0, device=self.device)
                            reg_sum = torch.tensor(0.0, device=self.device)
                            ul_n = 0
                            for stp in pex.steps:
                                move_key = (pex.stage_id, stp.char_id, stp.target_row, stp.target_col, stp.target_dir)
                                if move_key in expert_good_moves:
                                    continue
                                logits, delta = self.model.score_step_candidates(
                                    h_tile,
                                    h_squad[stp.op_idx],
                                    torch.from_numpy(stp.board_state).to(self.device),
                                    torch.from_numpy(stp.cand_tile_indices).to(self.device),
                                    torch.from_numpy(stp.cand_dirs).to(self.device),
                                    torch.from_numpy(stp.cand_action_feats).to(self.device),
                                    torch.from_numpy(stp.cand_physics_priors).to(self.device),
                                    tile_coords=coords_t,
                                    h_squad_all=h_squad,
                                    op_idx=stp.op_idx,
                                )
                                if float(motif_weight) > 0.0:
                                    logits = logits + float(motif_weight) * torch.from_numpy(stp.motif_bonus).to(self.device)
                                log_probs = F.log_softmax(logits, dim=-1)
                                p_t = torch.exp(log_probs[stp.target_cand_idx])
                                ul_sum = ul_sum + (-torch.log((1.0 - p_t).clamp_min(1e-6)))
                                reg_sum = reg_sum + delta.pow(2).mean()
                                ul_n += 1
                            if ul_n > 0:
                                ul_term = (ul_sum / float(ul_n)) * unlikelihood_weight + 0.008 * (reg_sum / float(ul_n)) * unlikelihood_weight
                                batch_loss = batch_loss + ul_term
                                batch_ul += float(ul_term.detach().item())

                    # 2) Surrogate Value Head Loss (3★ BCE + normalized score MSE; all labels).
                    clear_logit, norm_sc = self.model.predict_layout_value(
                        h_tile,
                        h_squad,
                        torch.from_numpy(pex.final_board_state).to(self.device),
                        torch.from_numpy(pex.placed_tile_indices).to(self.device),
                        torch.from_numpy(pex.placed_dirs).to(self.device),
                        torch.from_numpy(pex.placed_op_indices).to(self.device),
                        tile_coords=coords_t,
                        map_aux=map_aux,
                    )
                    c_tgt = torch.tensor(pex.clear_label, dtype=torch.float32, device=self.device)
                    s_tgt = torch.tensor(pex.norm_score_target, dtype=torch.float32, device=self.device)
                    val_loss = F.binary_cross_entropy_with_logits(clear_logit, c_tgt) + 2.0 * F.mse_loss(norm_sc, s_tgt)
                    batch_loss = batch_loss + float(value_loss_weight) * val_loss
                    batch_val += float(val_loss.detach().item())
                    rank_preds.append((pex.stage_id, pex.clear_label, pex.norm_score_target, clear_logit, norm_sc))

                # 3) Calibration-preserving within-stage pairwise value losses (sim_grounded):
                #    - logistic ranking on clear_logit ONLY for 3★ vs non-3★ pairs (aligned with BCE label)
                #    - score-difference consistency MSE on norm_sc for distinct-score pairs (boosts Pearson)
                if objective == "sim_grounded" and (rank_weight > 0.0 or score_diff_weight > 0.0) and len(rank_preds) >= 2:
                    cls_pair_terms: list[torch.Tensor] = []
                    diff_pair_terms: list[torch.Tensor] = []
                    for i in range(len(rank_preds)):
                        st_i, lbl_i, s_i, cl_i, ns_i = rank_preds[i]
                        for j in range(i + 1, len(rank_preds)):
                            st_j, lbl_j, s_j, cl_j, ns_j = rank_preds[j]
                            if st_i != st_j:
                                continue
                            if rank_weight > 0.0 and lbl_i != lbl_j:
                                margin = (cl_i - cl_j) if lbl_i > lbl_j else (cl_j - cl_i)
                                cls_pair_terms.append(F.softplus(-margin))
                            if score_diff_weight > 0.0 and abs(s_i - s_j) > 0.005:
                                tgt_diff = ns_i.new_tensor(s_i - s_j)
                                diff_pair_terms.append(((ns_i - ns_j) - tgt_diff).pow(2))
                    rank_term = torch.tensor(0.0, device=self.device)
                    if cls_pair_terms:
                        rank_term = rank_term + float(rank_weight) * torch.stack(cls_pair_terms).mean() * float(len(batch_items))
                    if diff_pair_terms:
                        rank_term = rank_term + float(score_diff_weight) * torch.stack(diff_pair_terms).mean() * float(len(batch_items))
                    if cls_pair_terms or diff_pair_terms:
                        batch_loss = batch_loss + rank_term
                        batch_rank += float(rank_term.detach().item())

                mean_b_loss = batch_loss / float(len(batch_items))
                mean_b_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
                optimizer.step()
                if ema_shadow:
                    ema_steps += 1
                    with torch.no_grad():
                        for name, param in self.model.named_parameters():
                            ema_shadow[name].mul_(ema_decay_f).add_(param.detach(), alpha=1.0 - ema_decay_f)

                ep_loss_sum += float(mean_b_loss.item()) * len(batch_items)
                ep_items += len(batch_items)
                ep_pol += batch_pol
                ep_val += batch_val
                ep_ul += batch_ul
                ep_rank += batch_rank

            scheduler.step()
            loss_val = ep_loss_sum / max(1, ep_items)
            if ep == 0:
                initial_loss = loss_val
            final_loss = loss_val
            pol_loss_total = ep_pol
            val_loss_total = ep_val
            ul_loss_total = ep_ul
            rank_loss_total = ep_rank
            loss_items = max(1, ep_items)

        if ema_shadow and ema_steps > 0:
            # Shadow starts from the initial weights, so its coefficients already sum to 1.
            with torch.no_grad():
                for name, param in self.model.named_parameters():
                    param.copy_(ema_shadow[name])

        # Evaluate training metrics
        self.model.eval()
        correct_steps = 0
        total_eval_steps = 0
        abs_score_errs: list[float] = []
        with torch.no_grad():
            eval_maps: dict[str, tuple[torch.Tensor, dict[str, torch.Tensor]]] = {}
            for sid, (tf, tcn, tc, _) in cached_map_tensors.items():
                h_base, aux_raw = self.model.encode_map_with_aux(tf, tcn, tc)
                aux = {
                    k: (v.squeeze(0) if v.dim() >= 2 and v.shape[0] == 1 else v)
                    for k, v in aux_raw.items()
                }
                eval_maps[sid] = (h_base.squeeze(0), aux)
            for pex in prepared:
                h_tile_base, map_aux = eval_maps[pex.map_ctx.stage.stage_id]
                h_squad_base = self.model.encode_squad(
                    torch.from_numpy(pex.op_feats[None, :, :]).to(self.device),
                    skill_ids=torch.from_numpy(pex.skill_slots).to(self.device),
                ).squeeze(0)
                h_tile, h_squad = self.model.fuse_squad_map(h_tile_base, h_squad_base)
                coords_t = cached_map_tensors[pex.map_ctx.stage.stage_id][3]
                if pex.is_expert:
                    for stp in pex.steps:
                        logits, _ = self.model.score_step_candidates(
                            h_tile,
                            h_squad[stp.op_idx],
                            torch.from_numpy(stp.board_state).to(self.device),
                            torch.from_numpy(stp.cand_tile_indices).to(self.device),
                            torch.from_numpy(stp.cand_dirs).to(self.device),
                            torch.from_numpy(stp.cand_action_feats).to(self.device),
                            torch.from_numpy(stp.cand_physics_priors).to(self.device),
                            tile_coords=coords_t,
                            h_squad_all=h_squad,
                            op_idx=stp.op_idx,
                        )
                        pred_i = int(torch.argmax(logits).item())
                        if pred_i == stp.target_cand_idx:
                            correct_steps += 1
                        total_eval_steps += 1
                _, norm_sc = self.model.predict_layout_value(
                    h_tile,
                    h_squad,
                    torch.from_numpy(pex.final_board_state).to(self.device),
                    torch.from_numpy(pex.placed_tile_indices).to(self.device),
                    torch.from_numpy(pex.placed_dirs).to(self.device),
                    torch.from_numpy(pex.placed_op_indices).to(self.device),
                    tile_coords=coords_t,
                    map_aux=map_aux,
                )
                abs_score_errs.append(abs(float(norm_sc.item()) * 130.0 - pex.norm_score_target * 130.0))

        top1_acc = (correct_steps / total_eval_steps) if total_eval_steps > 0 else 0.0
        val_mae = float(np.mean(abs_score_errs)) if abs_score_errs else 0.0
        n_expert = sum(1 for p in prepared if p.is_expert)

        new_stage_ids = {d4_base_stage_id(p.map_ctx.stage.stage_id) for p in prepared}
        if not reset_before_train and self.trained_stage_ids:
            # Warm-start fine-tuning must not shrink the prior checkpoint's broad
            # stage coverage (it controls Bayesian OOD residual damping).
            new_stage_ids = set(self.trained_stage_ids) | new_stage_ids
        self.trained_examples = len(prepared)
        self.expert_examples = n_expert
        self.trained_stage_ids = new_stage_ids
        self.last_loss = round(final_loss, 4)
        self.last_top1_acc = round(top1_acc, 4)
        if save_checkpoint:
            self.save()

        return PlacementTrainingSummary(
            epochs=n_epochs,
            total_examples=len(prepared),
            expert_examples=n_expert,
            initial_loss=round(initial_loss, 4),
            final_loss=round(final_loss, 4),
            policy_top1_acc=round(top1_acc, 4),
            value_mae=round(val_mae, 2),
            model_path=str(self.model_path),
            elapsed_sec=round(time.perf_counter() - t0, 3),
            objective=objective,
            policy_loss=round(pol_loss_total / max(1, loss_items), 4),
            value_loss=round(val_loss_total / max(1, loss_items), 4),
            unlikelihood_loss=round(ul_loss_total / max(1, loss_items), 4),
            rank_loss=round(rank_loss_total / max(1, loss_items), 4),
        )


# ------------------------------------------------------------------ Dataset Persistence & Self-Distillation
def save_placement_examples(
    examples: Sequence[PlacementExample],
    path: Path = PLACEMENT_DATASET_FILE,
    *,
    append: bool = False,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    with path.open(mode, encoding="utf-8") as fh:
        for ex in examples:
            fh.write(json.dumps(ex.to_dict(), ensure_ascii=False) + "\n")
    return path


def load_placement_examples(path: Path = PLACEMENT_DATASET_FILE) -> list[PlacementExample]:
    path = Path(path)
    if not path.exists():
        return []
    out: list[PlacementExample] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(PlacementExample.from_dict(json.loads(line)))
            except Exception:
                continue
    return out


def hints_to_placement_example(
    stage: StageProfile,
    placements: Sequence[TilePlacementHint],
    *,
    cleared: bool,
    stars: int,
    leaks: int,
    total_score: float,
    roster: UserRoster | None = None,
    source: str = "sim_distill",
) -> PlacementExample | None:
    """Convert simulated `TilePlacementHint` list into a serializable `PlacementExample`."""
    units: list[PlacementSampleUnit] = []
    for h in placements:
        if h.is_token:
            continue
        cid = h.loadout.operator.char_id
        phase = 2
        level = 90
        if roster is not None and cid in roster.entries:
            ent = roster.entries[cid]
            phase = int(ent.phase)
            level = int(ent.level)
        units.append(
            PlacementSampleUnit(
                char_id=cid,
                skill_slot=int(h.loadout.skill_slot),
                phase=phase,
                level=level,
                role_tag=h.role_tag or "근거리/딜러",
                row=int(h.row),
                col=int(h.col),
                direction=int(h.direction) % 4,
                pre_deployed=bool(h.pre_deployed),
            )
        )
    if not units:
        return None
    return PlacementExample(
        stage_id=stage.stage_id,
        stage_code=stage.code,
        units=tuple(units),
        cleared=bool(cleared),
        stars=int(stars),
        leaks=int(leaks),
        total_score=float(total_score),
        source=source,
    )


def distill_placement_examples_from_simulator(
    stage_queries: Sequence[str],
    loadout_engine: LoadoutSimilarityEngine,
    stage_repo: StageRepository,
    *,
    max_evals_per_stage: int = 24,
    cost_modes: Sequence[str] = ("comfort_full", "pure_spec"),
    include_initial_negatives: bool = True,
) -> list[PlacementExample]:
    """Run simulator-guided optimization across cached stages to self-distill `(Stage, Squad -> Placement)` data."""
    from src.ml.active_learner import ActiveLearningController, recommend_tile_placements
    from src.sim.battle_sim import (
        apply_predefined_roster_overlay,
        compute_default_deploy_order,
        compute_sim_total_score,
        extract_battle_schedule,
        optimize_placements_with_simulator,
        simulate_stage_battle,
    )

    ctrl = ActiveLearningController(loadout_engine, stage_repo)
    distilled: list[PlacementExample] = []

    for q in stage_queries:
        try:
            st = stage_repo.load_stage(q)
            lvl = stage_repo.load_level_json_for_stage(st.stage_id)
        except Exception:
            continue
        if lvl is None:
            continue

        sched = extract_battle_schedule(st, lvl)
        last_spawn_t = sched.spawns[-1].spawn_time if sched.spawns else 30.0
        eff_roster = apply_predefined_roster_overlay(st, None)

        modes_for_stage = ("predefined",) if (st.is_predefined and st.predefined_units) else tuple(cost_modes)
        for mode in modes_for_stage:
            try:
                if mode == "predefined":
                    rec = ctrl.find_min_spec_squad(st, mc_samples=2, verify_with_sim=False)
                else:
                    rec = ctrl.find_min_spec_squad(
                        st,
                        target_prob=0.82 if mode == "comfort_full" else 0.70,
                        cost_mode=mode,
                        mc_samples=2,
                        fill_deploy_limit=True,
                        verify_with_sim=False,
                    )
            except Exception:
                continue

            if not rec.members:
                continue

            # Baseline physics placement
            init_raw = recommend_tile_placements(st, rec.members, use_transformer=False)
            init_pl = compute_default_deploy_order(st, init_raw, level_json=lvl, roster=eff_roster)
            sim_init = simulate_stage_battle(
                st,
                init_pl,
                level_json=lvl,
                roster=eff_roster,
                respect_input_order=True,
                snapshot_interval=999.0,
                _schedule=sched,
            )
            init_sc = compute_sim_total_score(sim_init, last_spawn_t)

            # Simulator-guided optimized placement
            opt = optimize_placements_with_simulator(
                st,
                init_pl,
                level_json=lvl,
                roster=eff_roster,
                max_evals=max_evals_per_stage,
                use_placement_transformer=False,
            )

            ex_opt = hints_to_placement_example(
                st,
                opt.placements,
                cleared=opt.sim_result.cleared,
                stars=opt.final_stars,
                leaks=opt.final_leaks,
                total_score=opt.total_score,
                roster=eff_roster,
                source=f"sim_distill:{mode}",
            )
            if ex_opt is not None:
                distilled.append(ex_opt)

            # Also record initial layout if distinct (especially valuable as negative/suboptimal contrast for Value Head!)
            if include_initial_negatives:
                sig_init = [(h.loadout.operator.char_id, h.row, h.col, h.direction) for h in init_pl if not h.is_token]
                sig_opt = [(h.loadout.operator.char_id, h.row, h.col, h.direction) for h in opt.placements if not h.is_token]
                if sig_init != sig_opt:
                    ex_init = hints_to_placement_example(
                        st,
                        init_pl,
                        cleared=sim_init.cleared,
                        stars=sim_init.stars,
                        leaks=sim_init.leaked_count,
                        total_score=init_sc,
                        roster=eff_roster,
                        source=f"sim_init:{mode}",
                    )
                    if ex_init is not None:
                        distilled.append(ex_init)

    return distilled


# ------------------------------------------------------------------ Predefined Tutorial Screening & Self-Play
# Curated list of predefined tutorial / fixed-squad stages verified to contain ZERO unimplemented battle_sim gimmicks.
CLEAN_PREDEFINED_TUTORIAL_STAGE_IDS: tuple[str, ...] = (
    "guide_01",
    "tr_01",
    "tr_02",
    "tr_03",
    "tr_04",
    "tr_05",
    "tr_06",
    "tr_07",
    "tr_10",
    "tr_11",
    "tr_12",
    "tr_13",
    "tr_14",
    "tr_15",
    "tr_16",
    "tr_s_1",
    "tr_s_2",
    "main_01-02",
)

# Tiles fully supported by `src/battle_sim.py` (standard tiles + implemented tactical tiles)
_SUPPORTED_SIM_TILES: frozenset[str] = frozenset(
    {
        "tile_road",
        "tile_wall",
        "tile_start",
        "tile_ftstart",
        "tile_flystart",
        "tile_end",
        "tile_forbidden",
        "tile_empty",
        "tile_floor",
        "tile_fence",
        "tile_fence_bound",
        "tile_telin",
        "tile_telout",
        "tile_hole",
        "tile_defup",
        "tile_healing",
        "tile_gazebo",
        "tile_grass",
        "tile_reed",
        "tile_reedf",
        "tile_reedw",
        "tile_smog",
        "tile_bigforce",
        "tile_volcano",
        "tile_volspread",
        "tile_infection",
        "tile_corrosion",
        "tile_corrosion_2",
        "tile_defbreak",
        "tile_icestr",
        "tile_mire",
        "tile_quicksand",
        "tile_toxic",
        "tile_toxichill",
        "tile_toxicroad",
        "tile_toxicwall",
    }
)

# Unimplemented runes/globalBuffs/enemies whose custom stage scripts are not modeled in battle_sim.py
_UNSUPPORTED_RUNE_KEYS: frozenset[str] = frozenset(
    {
        "env_system_new",
        "env_gbuff_new",
        "env_gbuff_new_with_verify",
        "cbuff_max_cost",
        "level_deck_cards_enable",
    }
)
_UNSUPPORTED_ENEMY_GIMMICKS: dict[str, str] = {
    "enemy_3001_upeopl": "우르수스 평민(보호 대상 민간인 미구현)",
    "enemy_1313_wdfmr": "노포트 평민(시야/민간인 판별 미구현)",
    "enemy_1314_wdnjd": "밀정(시야 판별 미구현)",
    "enemy_1367_dseed": "블러드 앰버(제단/선혈 기믹 미구현)",
    "enemy_1369_bmbcar1": "위상 폭탄(선혈/주술 기믹 미구현)",
    "enemy_1370_bmbcar2": "중립 위상 폭탄(미구현)",
    "enemy_1504_cqbw": "보스 W(지뢰/C4 특수 패턴 미구현)",
    "enemy_1508_faust": "보스 파우스트(보라 발리스타 소환/은신 저격 미구현)",
    "enemy_1266_nhapos": "나흐체러르 추종자(유충 포식 기믹 미구현)",
    "enemy_1420_lrmm": "활성 오리지늄 폭풍(14지 특수 기믹 미구현)",
    "enemy_10072_mpprhd": "PRTS 침입 호출(15지 특수 기믹 미구현)",
    "enemy_10211_murad": "누출원(17지 균열 기믹 미구현)",
}


@dataclass(frozen=True)
class PredefinedStageAudit:
    """Audit result checking whether a predefined tutorial stage contains only battle_sim-implemented mechanics."""

    stage_id: str
    stage_code: str
    stage_name: str
    is_clean: bool
    deployable_cards: int
    pre_deployed_count: int
    exclusion_reasons: tuple[str, ...]


@dataclass(frozen=True)
class SelfPlayStageReport:
    """Per-stage summary of multi-rollout Transformer self-play + simulator verification."""

    stage_id: str
    stage_code: str
    stage_name: str
    deployable_cards: int
    pre_deployed_count: int
    total_unique_sims: int
    model_oneshot_stars: int
    model_rollout_best_stars: int
    optimizer_best_stars: int
    best_total_score: float
    clears_3star_found: int
    non_3star_found: int
    examples_kept: int


def audit_predefined_tutorial_stage(
    stage: StageProfile,
    level_json: dict[str, Any] | None,
) -> PredefinedStageAudit:
    """Strictly screen a predefined stage for any in-game gimmick not implemented in `src/battle_sim.py`."""
    reasons: list[str] = []
    cards = [u for u in stage.predefined_units if not u.pre_deployed]
    insts = [u for u in stage.predefined_units if u.pre_deployed]

    if not stage.is_predefined or not stage.predefined_units:
        reasons.append("고정편성 스테이지가 아님")
    if len(cards) < 1:
        reasons.append("직접 배치할 카드가 0장 (전원 선배치 고정)")

    if level_json is None:
        reasons.append("로컬 level JSON 없음")
        return PredefinedStageAudit(
            stage_id=stage.stage_id,
            stage_code=stage.code,
            stage_name=stage.name,
            is_clean=False,
            deployable_cards=len(cards),
            pre_deployed_count=len(insts),
            exclusion_reasons=tuple(reasons),
        )

    pd = level_json.get("predefines") or {}
    tok_cards = [(x.get("inst") or {}).get("characterKey", "") for x in (pd.get("tokenCards") or [])]
    tok_insts = [(x.get("inst") or {}).get("characterKey", "") for x in (pd.get("tokenInsts") or [])]
    if tok_cards:
        reasons.append(f"배치형 특수 장치 카드 미구현: {sorted(set(tok_cards))}")
    if tok_insts:
        reasons.append(f"맵 특수 장치 기믹 제외: {sorted(set(tok_insts))}")

    gbuffs = [str(b.get("prefabKey") or "") for b in (level_json.get("globalBuffs") or []) if b.get("prefabKey")]
    if gbuffs:
        reasons.append(f"전역 특수 버프 미구현: {sorted(set(gbuffs))}")

    bad_runes = sorted(
        {
            str(r.get("key") or "")
            for r in (level_json.get("runes") or [])
            if str(r.get("key") or "") in _UNSUPPORTED_RUNE_KEYS
        }
    )
    if bad_runes:
        reasons.append(f"특수 환경 룬 미구현: {bad_runes}")

    bad_tiles = sorted(
        {
            c.tile_key
            for row in stage.tile_grid
            for c in row
            if c.tile_key and c.tile_key not in _SUPPORTED_SIM_TILES
        }
    )
    if bad_tiles:
        reasons.append(f"미구현 특수 타일: {bad_tiles}")

    for en in stage.enemies.entries:
        if en.enemy_id in _UNSUPPORTED_ENEMY_GIMMICKS:
            reasons.append(_UNSUPPORTED_ENEMY_GIMMICKS[en.enemy_id])

    return PredefinedStageAudit(
        stage_id=stage.stage_id,
        stage_code=stage.code,
        stage_name=stage.name,
        is_clean=(len(reasons) == 0),
        deployable_cards=len(cards),
        pre_deployed_count=len(insts),
        exclusion_reasons=tuple(dict.fromkeys(reasons)),
    )


def _build_predefined_members_and_hints(
    stage: StageProfile,
    loadout_engine: LoadoutSimilarityEngine,
) -> tuple[list[TilePlacementHint], list[RecommendedSquadMember], UserRoster | None]:
    """Build exact fixed-spec `pre_hints` (pre-deployed) + `card_members` (deployable) for a predefined stage."""
    from src.ml.active_learner import (
        RecommendedSquadMember,
        TilePlacementHint,
        _classify_unit_role,
        create_manual_placement_hint,
    )
    from src.sim.battle_sim import build_predefined_roster

    pre_roster = build_predefined_roster(stage)
    by_cid_slot: dict[tuple[str, int], OperatorLoadout] = {
        (lo.operator.char_id, lo.skill_slot): lo for lo in loadout_engine.bundle.loadouts
    }
    by_cid_first: dict[str, OperatorLoadout] = {}
    for lo in loadout_engine.bundle.loadouts:
        by_cid_first.setdefault(lo.operator.char_id, lo)

    pre_hints: list[TilePlacementHint] = []
    card_members: list[RecommendedSquadMember] = []
    for pu in stage.predefined_units:
        lo = by_cid_slot.get((pu.char_id, pu.skill_slot)) or by_cid_first.get(pu.char_id)
        if lo is None:
            continue
        role_tag = _classify_unit_role(lo)
        if pu.pre_deployed and pu.row >= 0 and pu.col >= 0:
            h_raw = create_manual_placement_hint(
                stage,
                lo,
                pu.row,
                pu.col,
                pu.direction,
                roster=pre_roster,
                reason="스테이지 사전 배치 (고정)",
            )
            h_pre = TilePlacementHint(
                row=h_raw.row,
                col=h_raw.col,
                direction=h_raw.direction,
                loadout=h_raw.loadout,
                role_tag=role_tag or h_raw.role_tag,
                reason=h_raw.reason,
                base_range_cells=h_raw.base_range_cells,
                skill_range_cells=h_raw.skill_range_cells,
                base_range_id=h_raw.base_range_id,
                skill_range_label=h_raw.skill_range_label,
                is_token=False,
                uses_deploy_limit=True,
                pre_deployed=True,
            )
            pre_hints.append(h_pre)
        else:
            card_members.append(
                RecommendedSquadMember(
                    loadout=lo,
                    phase=pu.phase,
                    level=pu.level,
                    spec_cost=0.0,
                    primary_gate_idx=0,
                    primary_gate_name="고정편성",
                    synergy_scale=1.0,
                    role_tag=role_tag,
                )
            )
    return pre_hints, card_members, pre_roster


def collect_predefined_selfplay_examples(
    stage_ids: Sequence[str],
    loadout_engine: LoadoutSimilarityEngine,
    stage_repo: StageRepository,
    *,
    placement_model: PlacementModelManager | None = None,
    beam_width: int = 6,
    n_stochastic_rollouts: int = 16,
    optimizer_max_evals: int = 36,
    max_positive_per_stage: int = 6,
    max_negative_per_stage: int = 4,
    seed: int = 42,
) -> tuple[list[PlacementExample], list[PredefinedStageAudit], list[SelfPlayStageReport]]:
    """Screen predefined tutorial stages, run multi-rollout self-play + sim verification, and harvest balanced training data."""
    from src.sim.battle_sim import (
        compute_default_deploy_order,
        compute_sim_total_score,
        extract_battle_schedule,
        optimize_placements_with_simulator,
        simulate_stage_battle,
    )

    pm = placement_model if placement_model is not None else PlacementModelManager()
    audits: list[PredefinedStageAudit] = []
    reports: list[SelfPlayStageReport] = []
    all_examples: list[PlacementExample] = []

    for s_idx, sid in enumerate(stage_ids):
        try:
            st = stage_repo.load_stage(sid)
            lvl = stage_repo.load_level_json_for_stage(st.stage_id)
        except Exception:
            continue

        audit = audit_predefined_tutorial_stage(st, lvl)
        audits.append(audit)
        if not audit.is_clean or lvl is None:
            continue

        pre_hints, card_members, pre_roster = _build_predefined_members_and_hints(st, loadout_engine)
        if not card_members:
            continue

        sched = extract_battle_schedule(st, lvl)
        last_spawn_t = sched.spawns[-1].spawn_time if sched.spawns else 30.0
        dmap = compute_stage_danger_map(st, lvl)

        def _sig_of(pl: Sequence[TilePlacementHint]) -> tuple[tuple[str, int, int, int], ...]:
            return tuple(
                sorted(
                    (h.loadout.operator.char_id, h.row, h.col, h.direction)
                    for h in pl
                    if not h.is_token
                )
            )

        evaluated: dict[
            tuple[tuple[str, int, int, int], ...],
            tuple[list[TilePlacementHint], bool, int, int, float, str],
        ] = {}

        def _eval_and_record(
            card_pl: Sequence[TilePlacementHint],
            source_tag: str,
            *,
            already_ordered: bool = False,
            ret_pols: dict[tuple[int, int], str] | None = None,
            sk_timings: dict[tuple[int, int], str] | None = None,
            redep_targets: dict[tuple[int, int], TilePlacementHint] | None = None,
        ) -> tuple[int, float, list[TilePlacementHint]]:
            full_pl = list(card_pl) if already_ordered else compute_default_deploy_order(
                st, list(pre_hints) + list(card_pl), level_json=lvl, roster=pre_roster
            )
            sig = _sig_of(full_pl)
            if sig in evaluated and ret_pols is None and sk_timings is None and redep_targets is None:
                prev = evaluated[sig]
                return prev[2], prev[4], prev[0]
            res = simulate_stage_battle(
                st,
                full_pl,
                level_json=lvl,
                roster=pre_roster,
                respect_input_order=True,
                retreat_policies=ret_pols,
                skill_timings=sk_timings,
                redeploy_targets=redep_targets,
                dt=0.20,
                snapshot_interval=999.0,
                _schedule=sched,
            )
            sc = compute_sim_total_score(res, last_spawn_t)
            if sig not in evaluated or (res.stars, sc) > (evaluated[sig][2], evaluated[sig][4]):
                evaluated[sig] = (full_pl, bool(res.cleared), int(res.stars), int(res.leaked_count), float(sc), source_tag)
            return int(res.stars), float(sc), full_pl

        # 1) Model 1-shot deterministic placement (beam=1)
        beams_1 = pm.generate_beam_operator_placements(
            st,
            card_members,
            danger_map=dmap,
            beam_width=1,
            pre_placed_hints=pre_hints,
        )
        oneshot_stars = 0
        oneshot_full: list[TilePlacementHint] = []
        if beams_1:
            oneshot_stars, _, oneshot_full = _eval_and_record(beams_1[0].hints, "selfplay:oneshot")

        # 2) Model Beam Search rollouts
        model_best_stars = oneshot_stars
        model_best_full = oneshot_full
        model_best_sc = -1.0
        beams_k = pm.generate_beam_operator_placements(
            st,
            card_members,
            danger_map=dmap,
            beam_width=max(2, int(beam_width)),
            pre_placed_hints=pre_hints,
        )
        for bi, bm in enumerate(beams_k):
            st_b, sc_b, pl_b = _eval_and_record(bm.hints, f"selfplay:beam{bi}")
            if (st_b, sc_b) > (model_best_stars, model_best_sc):
                model_best_stars, model_best_sc, model_best_full = st_b, sc_b, pl_b

        # 3) Stochastic Temperature Self-Play rollouts
        rollouts = pm.sample_operator_placements(
            st,
            card_members,
            danger_map=dmap,
            n_samples=int(n_stochastic_rollouts),
            temperatures=(0.6, 1.0, 1.6, 2.4),
            top_k=8,
            pre_placed_hints=pre_hints,
            seed=seed + s_idx * 101,
        )
        for ri, r_hints in enumerate(rollouts):
            st_r, sc_r, pl_r = _eval_and_record(r_hints, f"selfplay:sample{ri}")
            if (st_r, sc_r) > (model_best_stars, model_best_sc):
                model_best_stars, model_best_sc, model_best_full = st_r, sc_r, pl_r

        # 4) Simulator-guided optimization (seeded from best model rollout) to guarantee discovering 3★ experts
        opt_best_stars = model_best_stars
        if optimizer_max_evals > 0 and model_best_full:
            opt = optimize_placements_with_simulator(
                st,
                model_best_full,
                level_json=lvl,
                roster=pre_roster,
                max_evals=int(optimizer_max_evals),
                use_placement_transformer=False,
            )
            st_o, _, _ = _eval_and_record(
                opt.placements,
                "selfplay:sim_opt",
                already_ordered=True,
                ret_pols=opt.retreat_policies,
                sk_timings=opt.skill_timings,
                redep_targets=opt.redeploy_targets,
            )
            opt_best_stars = max(opt_best_stars, st_o)

        # Select balanced top positive (3★) + diverse negative (<3★) examples for this stage
        pos_items = [v for v in evaluated.values() if v[1] and v[2] >= 3]
        neg_items = [v for v in evaluated.values() if not (v[1] and v[2] >= 3)]
        pos_items.sort(key=lambda x: x[4], reverse=True)
        neg_items.sort(key=lambda x: x[4], reverse=True)

        kept_pos = pos_items[: max(1, int(max_positive_per_stage))]
        # Pick spread of negatives (hard near-misses + clear failures) for strong Value Head calibration
        if len(neg_items) <= max_negative_per_stage:
            kept_neg = neg_items
        else:
            idxs = np.linspace(0, len(neg_items) - 1, max_negative_per_stage, dtype=int)
            kept_neg = [neg_items[int(i)] for i in dict.fromkeys(idxs)]

        stage_kept = 0
        for pl_k, cleared_k, stars_k, leaks_k, sc_k, src_k in [*kept_pos, *kept_neg]:
            ex = hints_to_placement_example(
                st,
                pl_k,
                cleared=cleared_k,
                stars=stars_k,
                leaks=leaks_k,
                total_score=sc_k,
                roster=pre_roster,
                source=src_k,
            )
            if ex is not None:
                all_examples.append(ex)
                stage_kept += 1

        best_sc_stage = max((v[4] for v in evaluated.values()), default=0.0)
        reports.append(
            SelfPlayStageReport(
                stage_id=st.stage_id,
                stage_code=st.code,
                stage_name=st.name,
                deployable_cards=audit.deployable_cards,
                pre_deployed_count=audit.pre_deployed_count,
                total_unique_sims=len(evaluated),
                model_oneshot_stars=oneshot_stars,
                model_rollout_best_stars=model_best_stars,
                optimizer_best_stars=opt_best_stars,
                best_total_score=round(best_sc_stage, 2),
                clears_3star_found=len(pos_items),
                non_3star_found=len(neg_items),
                examples_kept=stage_kept,
            )
        )

    return all_examples, audits, reports


# Singleton lazy loader for seamless default integration
_DEFAULT_PLACEMENT_MANAGER: PlacementModelManager | None = None


def get_default_placement_manager(reload: bool = False) -> PlacementModelManager:
    """Return a cached `PlacementModelManager` backed by `PLACEMENT_MODEL_FILE`."""
    global _DEFAULT_PLACEMENT_MANAGER
    if _DEFAULT_PLACEMENT_MANAGER is None or reload:
        _DEFAULT_PLACEMENT_MANAGER = PlacementModelManager(PLACEMENT_MODEL_FILE)
    return _DEFAULT_PLACEMENT_MANAGER
