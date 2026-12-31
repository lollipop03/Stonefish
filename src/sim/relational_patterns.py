"""Multi-Scale Relational Tile Patterns (Track B: 2/3/n-tile) & Global Topology (Track C).

Complements `src/sim/map_patterns.py` (3x3 + 4x3 dense VQ patches) with two sparse,
orientation-invariant tactical layers empirically validated on zootplus clear records:

  - Track B (Local/Mid-Range Relational Motifs, d <= 4, D4-invariant):
      Explicit 2-tile, 3-tile, and n-tile tactical geometries that ignore irrelevant
      background tiles (e.g. pull pit at fwd=+1 vs push pit at fwd=+2, ranged 4+ straight
      firing lanes, 3-tile ranged-walkable-ranged sandwich killboxes, portal spawn-kill zones,
      buff anchors, hazard sustain zones), cleanly separating true pits (`tile_hole`) from
      water tiles.
  - Track C (Macro / Global-Range Topology, distance-agnostic):
      Captures map-wide multi-front separation (`n_routes`, `n_spawns`, `max_route_sep`,
      `max_spawn_dist`), pit/water/wall barriers, flying route density, and ranged scarcity
      that specifically favor global-range operators (e.g. Goldenglow S3, Ambriel S2, Eyja2 S3).
  - Operator Range & Geometric Profile (`OP_GEO_DIM = 8`):
      Extracts range shape and displacement capabilities directly from `range_table.json`
      and skill metadata (`is_global_range`, `max_forward_reach`, `range_area`,
      `straight_line_ratio`, `lateral_width`, `is_puller`, `is_pusher`, `is_ranged_deploy`)
      for zero-shot generalization to unseen operators.

Headless-safe: pure NumPy + standard library.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from src.core.ranges import get_loadout_range_offsets
from src.operators.loadout import OperatorLoadout
from src.sim.map_patterns import PORTAL_KEYS
from src.sim.stage import (
    BUFF_TILE_KEYS,
    HAZARD_TILE_KEYS,
    StageMapLayout,
    StageProfile,
    StageRoutePreview,
    StageTileCell,
)

# Separate true fall-pits from water tiles so push/pull patterns aren't polluted by shallow water.
PIT_KEYS: frozenset[str] = frozenset({"tile_hole"})
WATER_KEYS: frozenset[str] = frozenset(
    {"tile_deepwater", "tile_deepsea", "tile_shallowwater", "tile_water", "tile_puddle"}
)

RELATIONAL_MOTIF_IDS: tuple[str, ...] = (
    "pit_pull_line",            # 0: 2-tile deployable -> PIT at fwd=+1, lat=0
    "pit_push_line",            # 1: 3-tile deployable -> walkable(fwd=+1) -> PIT(fwd=+2)
    "ranged_straight_lane",     # 2: n-tile R/A facing 4+ walkable/route tiles in straight line
    "melee_straight_lane",      # 3: n-tile M/A facing 4+ walkable/route tiles in straight line
    "ranged_sandwich_killbox",  # 4: 3-tile R/A - Walkable/Route - R/A across a lane
    "portal_spawnkill_zone",    # 5: 2/3-tile deployable facing PORTAL at fwd=1..3, lat<=1
    "buff_tactical_anchor",     # 6: 2-tile BUFF tile on or adjacent to walkable route
    "hazard_sustain_zone",      # 7: 2-tile deployable on or adjacent to HAZARD near route
)
NUM_REL_MOTIFS = len(RELATIONAL_MOTIF_IDS)  # 8

RELATIONAL_MOTIF_LABELS_KR: dict[str, str] = {
    "pit_pull_line": "구멍 인접 당기기 낙사각(2-타일)",
    "pit_push_line": "통로-구멍 직선 밀기 낙사각(3-타일)",
    "ranged_straight_lane": "고지대 직선 4+ 화력 회랑(n-타일)",
    "melee_straight_lane": "지상 직선 4+ 저지 회랑(n-타일)",
    "ranged_sandwich_killbox": "양면 고지대 교차 킬박스(3-타일)",
    "portal_spawnkill_zone": "출현구 전방 스폰킬 거점(2~3-타일)",
    "buff_tactical_anchor": "특수 버프·은신 거점(2-타일)",
    "hazard_sustain_zone": "위험 장판 유지력 교전 구역(2-타일)",
}

# Token & feature dimensions for neural transformer consumption
REL_PATTERN_TOKEN_DIM = 16  # [8 one-hot motif id, count_norm, density_norm, 6 tactical flags]
MAX_REL_PATTERN_TOKENS = 6
GLOBAL_TOPO_DIM = 12
OP_GEO_DIM = 8
REL_GEO_MATCH_DIM = 4

# Tactical descriptor flags per motif: [is_pit, is_straight, is_ranged_focus, is_portal, is_buff_or_haz, mean_reach_norm]
_MOTIF_TACTICAL_FLAGS: dict[str, tuple[float, float, float, float, float, float]] = {
    "pit_pull_line":           (1.0, 0.25, 0.50, 0.0, 0.0, 0.25),
    "pit_push_line":           (1.0, 0.50, 0.35, 0.0, 0.0, 0.50),
    "ranged_straight_lane":    (0.0, 1.00, 1.00, 0.0, 0.0, 1.00),
    "melee_straight_lane":     (0.0, 1.00, 0.00, 0.0, 0.0, 0.85),
    "ranged_sandwich_killbox": (0.0, 0.25, 1.00, 0.0, 0.0, 0.50),
    "portal_spawnkill_zone":   (0.0, 0.35, 0.50, 1.0, 0.0, 0.60),
    "buff_tactical_anchor":    (0.0, 0.00, 0.50, 0.0, 1.0, 0.25),
    "hazard_sustain_zone":     (0.0, 0.00, 0.40, 0.0, 1.0, 0.25),
}

# Direction vectors in (d_row, d_col): 0=RIGHT, 1=DOWN, 2=LEFT, 3=UP
_DIR_RC: tuple[tuple[int, int], ...] = ((0, 1), (1, 0), (0, -1), (-1, 0))

_GLOBAL_RANGE_RE = re.compile(
    r"(전장\s*전체|맵\s*전체|전체\s*범위|범위가\s*전장|전장\s*내\s*모든|global\s*range|entire\s*battlefield)",
    re.IGNORECASE,
)
_PULL_RE = re.compile(r"(끌어당|당겨|당김|\bpull\b)", re.IGNORECASE)
_PUSH_RE = re.compile(r"(밀어내|밀쳐|밀어|\bpush\b)", re.IGNORECASE)


@dataclass(frozen=True)
class RelationalMotifOccurrence:
    """Summary of one Track B relational motif across a stage."""

    motif_key: str
    motif_idx: int
    name_kr: str
    count: int
    density: float  # count / max(1, deployable_tiles)
    anchor_tiles: list[tuple[int, int]] = field(default_factory=list)


@dataclass(frozen=True)
class GlobalTopologyFeatures:
    """Track C macro/global-range stage topology descriptor (distance-agnostic)."""

    n_routes: int
    n_spawns: int
    max_route_sep: float
    max_spawn_dist: float
    uncovered_c2: float
    uncovered_m3: float
    has_pit_barrier: float
    water_barrier_ratio: float
    barrier_ratio: float
    ranged_scarcity: float
    fly_route_ratio: float
    global_favorable_score: float
    feature_vec: np.ndarray  # shape (GLOBAL_TOPO_DIM,) float32


@dataclass(frozen=True)
class StageRelationalSummary:
    """Combined Track B (2/3/n-tile relational motifs) + Track C (global topology) report."""

    stage_id: str
    stage_code: str
    motifs: dict[str, RelationalMotifOccurrence]
    global_topo: GlobalTopologyFeatures
    deployable_count: int


@dataclass(frozen=True)
class OperatorGeoProfile:
    """Range geometry & displacement profile extracted from `range_table.json` + skill metadata."""

    loadout_id: str
    is_global_range: float
    max_forward_reach: float
    range_area: int
    straight_line_ratio: float
    lateral_width: float
    is_puller: float
    is_pusher: float
    is_ranged_deploy: float
    geo_vec: np.ndarray  # shape (OP_GEO_DIM,) float32


def _classify_cell_symbol(cell: StageTileCell) -> str:
    """Classify one tile into a crisp tactical symbol with PIT ('O') separated from WATER ('~')."""
    tk = cell.tile_key
    bt = cell.buildable_type
    pm = cell.passable_mask
    if tk in PORTAL_KEYS:
        return "P"
    if tk in PIT_KEYS:
        return "O"  # True fall pit (tile_hole)
    if tk in WATER_KEYS:
        return "~"  # Water / shallow water
    if tk in HAZARD_TILE_KEYS:
        return "X"
    if tk in BUFF_TILE_KEYS:
        return "B"
    if bt == "ALL":
        return "A"
    if bt == "RANGED":
        return "R"
    if bt == "MELEE":
        return "M"
    if pm == "ALL":
        return "F"
    return "W"


def _rasterize_routes(
    routes: Sequence[StageRoutePreview],
    rows: int,
    cols: int,
) -> tuple[set[tuple[int, int]], list[set[tuple[int, int]]], list[tuple[int, int]], float]:
    """Rasterize route polylines into `(all_tiles, per_route_sets, unique_spawns, fly_ratio)`."""
    all_tiles: set[tuple[int, int]] = set()
    per_route: list[set[tuple[int, int]]] = []
    spawns: set[tuple[int, int]] = set()
    fly_cnt = 0

    for rt in routes:
        pts = rt.points
        if not pts:
            continue
        if str(getattr(rt, "motion_mode", "WALK")).upper() == "FLY":
            fly_cnt += 1
        rset: set[tuple[int, int]] = set()
        spawns.add((int(pts[0][1]), int(pts[0][0])))
        for i in range(len(pts)):
            c1, r1 = int(pts[i][0]), int(pts[i][1])
            if 0 <= r1 < rows and 0 <= c1 < cols:
                rset.add((r1, c1))
            if i + 1 < len(pts):
                c2, r2 = int(pts[i + 1][0]), int(pts[i + 1][1])
                steps = max(abs(r2 - r1), abs(c2 - c1), 1)
                for s in range(1, steps + 1):
                    rr = int(round(r1 + (r2 - r1) * s / steps))
                    cc = int(round(c1 + (c2 - c1) * s / steps))
                    if 0 <= rr < rows and 0 <= cc < cols:
                        rset.add((rr, cc))
        if rset:
            per_route.append(rset)
            all_tiles |= rset

    n_rt = len(routes)
    fly_ratio = float(fly_cnt) / float(n_rt) if n_rt > 0 else 0.0
    return all_tiles, per_route, sorted(spawns), fly_ratio


def extract_stage_relational_summary(
    stage_or_layout: StageProfile | StageMapLayout,
) -> StageRelationalSummary:
    """Extract Track B (2/3/n-tile relational motifs) and Track C (global topology) for any stage."""
    stage_id = stage_or_layout.stage_id
    stage_code = stage_or_layout.code
    grid = stage_or_layout.tile_grid
    routes = getattr(stage_or_layout, "routes_preview", None) or getattr(stage_or_layout, "routes", ()) or ()

    rows = len(grid)
    cols = len(grid[0]) if rows else 0
    if rows == 0 or cols == 0:
        empty_topo = GlobalTopologyFeatures(
            n_routes=0,
            n_spawns=0,
            max_route_sep=0.0,
            max_spawn_dist=0.0,
            uncovered_c2=0.0,
            uncovered_m3=0.0,
            has_pit_barrier=0.0,
            water_barrier_ratio=0.0,
            barrier_ratio=0.0,
            ranged_scarcity=1.0,
            fly_route_ratio=0.0,
            global_favorable_score=0.0,
            feature_vec=np.zeros(GLOBAL_TOPO_DIM, dtype=np.float32),
        )
        return StageRelationalSummary(
            stage_id=stage_id,
            stage_code=stage_code,
            motifs={},
            global_topo=empty_topo,
            deployable_count=0,
        )

    syms = [[_classify_cell_symbol(grid[r][c]) for c in range(cols)] for r in range(rows)]
    route_tiles, per_route, spawns, fly_ratio = _rasterize_routes(routes, rows, cols)

    # Fallback walkable set if route polylines are absent (e.g. custom/minimal maps)
    walk_tiles: set[tuple[int, int]] = set(route_tiles) if route_tiles else {
        (r, c)
        for r in range(rows)
        for c in range(cols)
        if grid[r][c].passable_mask == "ALL" and syms[r][c] not in ("O", "~")
    }

    ranged_tiles: list[tuple[int, int]] = []
    melee_tiles: list[tuple[int, int]] = []
    deployable_tiles: list[tuple[int, int]] = []
    pit_tiles: list[tuple[int, int]] = []
    water_tiles: list[tuple[int, int]] = []
    wall_tiles: list[tuple[int, int]] = []
    portal_tiles: list[tuple[int, int]] = []
    buff_tiles: list[tuple[int, int]] = []
    hazard_tiles: list[tuple[int, int]] = []

    for r in range(rows):
        for c in range(cols):
            cell = grid[r][c]
            sym = syms[r][c]
            bt = cell.buildable_type
            if bt in ("RANGED", "ALL"):
                ranged_tiles.append((r, c))
            if bt in ("MELEE", "ALL"):
                melee_tiles.append((r, c))
            if bt in ("MELEE", "RANGED", "ALL"):
                deployable_tiles.append((r, c))
            if sym == "O":
                pit_tiles.append((r, c))
            elif sym == "~":
                water_tiles.append((r, c))
            elif sym == "W":
                wall_tiles.append((r, c))
            elif sym == "P":
                portal_tiles.append((r, c))
            elif sym == "B":
                buff_tiles.append((r, c))
            elif sym == "X":
                hazard_tiles.append((r, c))

    n_deploy = max(1, len(deployable_tiles))

    # --- Track B: 2-tile / 3-tile / n-tile relational motif detection (D4-invariant over all 4 dirs) ---
    anchors: dict[str, set[tuple[int, int]]] = {k: set() for k in RELATIONAL_MOTIF_IDS}
    counts: dict[str, int] = {k: 0 for k in RELATIONAL_MOTIF_IDS}

    def _is_walkable_cell(rr: int, cc: int) -> bool:
        return (rr, cc) in walk_tiles or syms[rr][cc] in ("M", "F", "A", "B", "X")

    for r, c in deployable_tiles:
        bt = grid[r][c].buildable_type
        sym = syms[r][c]
        is_ranged_slot = bt in ("RANGED", "ALL")
        is_melee_slot = bt in ("MELEE", "ALL")

        # 1) pit_pull_line (2-tile: deployable -> PIT at fwd=+1)
        # 2) pit_push_line (3-tile: deployable -> walkable at fwd=+1 -> PIT at fwd=+2)
        if pit_tiles:
            for dr, dc in _DIR_RC:
                r1, c1 = r + dr, c + dc
                if 0 <= r1 < rows and 0 <= c1 < cols:
                    if syms[r1][c1] == "O":
                        counts["pit_pull_line"] += 1
                        anchors["pit_pull_line"].add((r, c))
                    elif _is_walkable_cell(r1, c1):
                        r2, c2 = r + 2 * dr, c + 2 * dc
                        if 0 <= r2 < rows and 0 <= c2 < cols and syms[r2][c2] == "O":
                            counts["pit_push_line"] += 1
                            anchors["pit_push_line"].add((r, c))

        # 3) ranged_straight_lane & 4) melee_straight_lane (n-tile: 4+ walkable in straight 1..5 line)
        for dr, dc in _DIR_RC:
            w_ahead = 0
            for step in range(1, 6):
                rr, cc = r + dr * step, c + dc * step
                if 0 <= rr < rows and 0 <= cc < cols and _is_walkable_cell(rr, cc):
                    w_ahead += 1
            if w_ahead >= 4:
                if is_ranged_slot:
                    counts["ranged_straight_lane"] += 1
                    anchors["ranged_straight_lane"].add((r, c))
                if is_melee_slot:
                    counts["melee_straight_lane"] += 1
                    anchors["melee_straight_lane"].add((r, c))

        # 5) ranged_sandwich_killbox (3-tile: R/A - Walkable/Route - R/A across lane)
        if is_ranged_slot:
            for dr, dc in _DIR_RC:
                r1, c1 = r + dr, c + dc
                r2, c2 = r + 2 * dr, c + 2 * dc
                if (
                    0 <= r1 < rows
                    and 0 <= c1 < cols
                    and _is_walkable_cell(r1, c1)
                    and 0 <= r2 < rows
                    and 0 <= c2 < cols
                    and grid[r2][c2].buildable_type in ("RANGED", "ALL")
                ):
                    counts["ranged_sandwich_killbox"] += 1
                    anchors["ranged_sandwich_killbox"].add((r, c))

        # 6) portal_spawnkill_zone (2/3-tile: deployable facing PORTAL in fwd=1..3, lat<=1)
        if portal_tiles:
            hit_portal = False
            for pr, pc in portal_tiles:
                md = abs(pr - r) + abs(pc - c)
                if 1 <= md <= 3:
                    hit_portal = True
                    break
            if hit_portal:
                counts["portal_spawnkill_zone"] += 1
                anchors["portal_spawnkill_zone"].add((r, c))

        # 7) buff_tactical_anchor (2-tile: BUFF tile on or adjacent to walkable route)
        if sym == "B":
            if any(
                0 <= r + dr < rows and 0 <= c + dc < cols and _is_walkable_cell(r + dr, c + dc)
                for dr, dc in ((0, 0), *_DIR_RC)
            ):
                counts["buff_tactical_anchor"] += 1
                anchors["buff_tactical_anchor"].add((r, c))

        # 8) hazard_sustain_zone (2-tile: deployable on or adjacent to HAZARD near route)
        if hazard_tiles:
            near_haz = sym == "X" or any(
                0 <= r + dr < rows and 0 <= c + dc < cols and syms[r + dr][c + dc] == "X"
                for dr, dc in _DIR_RC
            )
            if near_haz:
                counts["hazard_sustain_zone"] += 1
                anchors["hazard_sustain_zone"].add((r, c))

    motifs: dict[str, RelationalMotifOccurrence] = {}
    for idx, key in enumerate(RELATIONAL_MOTIF_IDS):
        cnt = counts[key]
        if cnt <= 0:
            continue
        # Use unique anchor count for density so multi-direction symmetry doesn't exceed 1.0
        uniq = sorted(anchors[key])
        motifs[key] = RelationalMotifOccurrence(
            motif_key=key,
            motif_idx=idx,
            name_kr=RELATIONAL_MOTIF_LABELS_KR[key],
            count=cnt,
            density=round(min(1.0, float(len(uniq)) / float(n_deploy)), 4),
            anchor_tiles=uniq,
        )

    # --- Track C: Macro / Global-Range Topology Features ---
    n_routes = len(per_route)
    n_spawns = len(spawns) if spawns else len(
        [p for p in portal_tiles if "start" in grid[p[0]][p[1]].tile_key]
    )

    max_spawn_dist = 0.0
    spawn_pts = spawns if spawns else portal_tiles
    if len(spawn_pts) >= 2:
        for i in range(len(spawn_pts)):
            for j in range(i + 1, len(spawn_pts)):
                d = float(abs(spawn_pts[i][0] - spawn_pts[j][0]) + abs(spawn_pts[i][1] - spawn_pts[j][1]))
                if d > max_spawn_dist:
                    max_spawn_dist = d

    route_centroids = [
        (sum(rr for rr, _ in rs) / len(rs), sum(cc for _, cc in rs) / len(rs))
        for rs in per_route
        if rs
    ]
    max_route_sep = 0.0
    if len(route_centroids) >= 2:
        for i in range(len(route_centroids)):
            for j in range(i + 1, len(route_centroids)):
                d = abs(route_centroids[i][0] - route_centroids[j][0]) + abs(
                    route_centroids[i][1] - route_centroids[j][1]
                )
                if d > max_route_sep:
                    max_route_sep = d

    uncovered_c2 = 0
    uncovered_m3 = 0
    for rr, rc in walk_tiles:
        if not any(max(abs(rr - tr), abs(rc - tc)) <= 2 for tr, tc in ranged_tiles):
            uncovered_c2 += 1
        if not any(abs(rr - tr) + abs(rc - tc) <= 3 for tr, tc in ranged_tiles):
            uncovered_m3 += 1
    n_walk = max(1, len(walk_tiles))
    uncov_c2_ratio = float(uncovered_c2) / float(n_walk)
    uncov_m3_ratio = float(uncovered_m3) / float(n_walk)

    area = float(max(1, rows * cols))
    has_pit_barrier = 1.0 if pit_tiles else 0.0
    water_barrier_ratio = float(len(water_tiles)) / area
    barrier_ratio = float(len(wall_tiles) + len(pit_tiles)) / area
    ranged_scarcity = float(np.clip(1.0 - (len(ranged_tiles) / 16.0), 0.0, 1.0))

    n_routes_norm = float(min(1.0, n_routes / 20.0))
    n_spawns_norm = float(min(1.0, n_spawns / 16.0))
    max_route_sep_norm = float(min(1.0, max_route_sep / 14.0))
    max_spawn_dist_norm = float(min(1.0, max_spawn_dist / 16.0))

    # Empirically grounded composite global-range favorability score (zootplus GG S3 signals):
    # multi-route (1.93x), multi-spawn (1.86x), pit/barrier separation (1.94x), route separation (1.27x)
    global_fav = float(
        np.clip(
            0.32 * n_routes_norm
            + 0.28 * n_spawns_norm
            + 0.18 * max_route_sep_norm
            + 0.10 * has_pit_barrier
            + 0.07 * fly_ratio
            + 0.05 * uncov_c2_ratio,
            0.0,
            1.0,
        )
    )

    topo_vec = np.array(
        [
            n_routes_norm,
            n_spawns_norm,
            max_route_sep_norm,
            max_spawn_dist_norm,
            uncov_c2_ratio,
            uncov_m3_ratio,
            has_pit_barrier,
            water_barrier_ratio,
            barrier_ratio,
            ranged_scarcity,
            fly_ratio,
            global_fav,
        ],
        dtype=np.float32,
    )

    global_topo = GlobalTopologyFeatures(
        n_routes=n_routes,
        n_spawns=n_spawns,
        max_route_sep=round(max_route_sep, 3),
        max_spawn_dist=round(max_spawn_dist, 3),
        uncovered_c2=round(uncov_c2_ratio, 4),
        uncovered_m3=round(uncov_m3_ratio, 4),
        has_pit_barrier=has_pit_barrier,
        water_barrier_ratio=round(water_barrier_ratio, 4),
        barrier_ratio=round(barrier_ratio, 4),
        ranged_scarcity=round(ranged_scarcity, 4),
        fly_route_ratio=round(fly_ratio, 4),
        global_favorable_score=round(global_fav, 4),
        feature_vec=topo_vec,
    )

    return StageRelationalSummary(
        stage_id=stage_id,
        stage_code=stage_code,
        motifs=motifs,
        global_topo=global_topo,
        deployable_count=len(deployable_tiles),
    )


def build_relational_pattern_tokens(
    summary: StageRelationalSummary | None,
    *,
    max_tokens: int = MAX_REL_PATTERN_TOKENS,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert Track B relational motifs into `(tokens[P, 16], mask[P])` for Transformer cross-attention."""
    tokens = np.zeros((max_tokens, REL_PATTERN_TOKEN_DIM), dtype=np.float32)
    mask = np.ones((max_tokens,), dtype=bool)
    if summary is None or not summary.motifs:
        mask[0] = False
        return tokens, mask

    # Prioritize rare/high-specificity motifs (pits, buff, portal, ranged straight) alongside density
    rarity_boost = {
        "pit_pull_line": 1.65,
        "pit_push_line": 1.65,
        "buff_tactical_anchor": 1.35,
        "hazard_sustain_zone": 1.30,
        "ranged_sandwich_killbox": 1.25,
        "portal_spawnkill_zone": 1.15,
        "ranged_straight_lane": 1.10,
        "melee_straight_lane": 0.90,
    }
    ranked = sorted(
        summary.motifs.values(),
        key=lambda m: -(m.density * rarity_boost.get(m.motif_key, 1.0) + 0.08 * min(1.0, m.count / 12.0)),
    )[:max_tokens]

    for i, m in enumerate(ranked):
        tokens[i, m.motif_idx] = 1.0
        tokens[i, NUM_REL_MOTIFS] = float(min(1.0, m.count / 20.0))
        tokens[i, NUM_REL_MOTIFS + 1] = float(m.density)
        flags = _MOTIF_TACTICAL_FLAGS[m.motif_key]
        tokens[i, NUM_REL_MOTIFS + 2 :] = np.array(flags, dtype=np.float32)
        mask[i] = False

    return tokens, mask


def build_global_topology_token(
    summary: StageRelationalSummary | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(token[1, 12], mask[1])` for Track C global-range topology."""
    tok = np.zeros((1, GLOBAL_TOPO_DIM), dtype=np.float32)
    mask = np.zeros((1,), dtype=bool)
    if summary is not None:
        tok[0] = summary.global_topo.feature_vec
    return tok, mask


def extract_operator_geo_profile(loadout: OperatorLoadout) -> OperatorGeoProfile:
    """Extract range geometry & displacement profile directly from `range_table.json` + skill text."""
    op = loadout.operator
    base_off, skill_off, _, _ = get_loadout_range_offsets(loadout)

    # Prefer active skill range when it overrides base range; otherwise union
    active_off = skill_off if (loadout.skill is not None and loadout.skill.range_id) else (
        tuple(set(base_off) | set(skill_off)) if skill_off else base_off
    )
    if not active_off:
        active_off = ((0, 0),)

    # In range_table.json (facing RIGHT): col_off = forward, row_off = lateral
    max_fwd = float(max(0, max(c for _r, c in active_off)))
    max_lat = float(max(0, max(abs(r) for r, _c in active_off)))
    area = len(active_off)
    on_center_line = sum(1 for r, c in active_off if r == 0 and c >= 0)
    straight_ratio = float(on_center_line) / float(max(1, area))

    skill_desc = loadout.skill.description if loadout.skill is not None else ""
    trait_desc = op.trait_description or ""
    combined = f"{skill_desc}\n{trait_desc}"

    is_global = 1.0 if (_GLOBAL_RANGE_RE.search(skill_desc) or area >= 40) else 0.0
    if is_global >= 0.5:
        max_fwd = max(max_fwd, 8.0)

    sub = (op.sub_profession_id or "").lower()
    is_puller = 1.0 if (sub == "hookmaster" or bool(_PULL_RE.search(skill_desc))) else 0.0
    is_pusher = 1.0 if (sub == "pusher" or bool(_PUSH_RE.search(skill_desc))) else 0.0

    is_ranged = 1.0 if (
        loadout.features.get("is_ranged", 0.0) >= 0.5
        or op.position.upper() in ("RANGED", "ALL")
    ) else 0.0

    geo_vec = np.array(
        [
            is_global,
            float(min(1.0, max_fwd / 6.0)),
            float(min(1.0, area / 24.0)),
            float(straight_ratio),
            float(min(1.0, max_lat / 3.0)),
            is_puller,
            is_pusher,
            is_ranged,
        ],
        dtype=np.float32,
    )

    return OperatorGeoProfile(
        loadout_id=loadout.loadout_id,
        is_global_range=is_global,
        max_forward_reach=max_fwd,
        range_area=area,
        straight_line_ratio=round(straight_ratio, 4),
        lateral_width=max_lat,
        is_puller=is_puller,
        is_pusher=is_pusher,
        is_ranged_deploy=is_ranged,
        geo_vec=geo_vec,
    )


def compute_rel_geo_match(
    summary: StageRelationalSummary | None,
    op_geo: OperatorGeoProfile,
) -> tuple[np.ndarray, list[str]]:
    """Compute 4-dim interpretable match vector `[pit_shift, straight_lane, global_topo, ranged_killbox]`."""
    out = np.zeros(REL_GEO_MATCH_DIM, dtype=np.float32)
    reasons: list[str] = []
    if summary is None:
        return out, reasons

    motifs = summary.motifs
    topo = summary.global_topo

    # 0) Pit shift match: puller <-> pit_pull_line, pusher <-> pit_push_line
    pull_m = motifs.get("pit_pull_line")
    push_m = motifs.get("pit_push_line")
    pull_sc = (op_geo.is_puller * min(1.0, (pull_m.count / 6.0))) if pull_m else 0.0
    push_sc = (op_geo.is_pusher * min(1.0, (push_m.count / 6.0))) if push_m else 0.0
    pit_match = max(pull_sc, push_sc)
    out[0] = float(pit_match)
    if pull_sc >= 0.35:
        reasons.append("구멍 인접 당기기 낙사각(2-타일) 특화")
    elif push_sc >= 0.35:
        reasons.append("통로-구멍 직선 밀기 낙사각(3-타일) 특화")

    # 1) Straight lane match: ranged straight-line / long forward reach <-> ranged_straight_lane
    r_lane = motifs.get("ranged_straight_lane")
    m_lane = motifs.get("melee_straight_lane")
    if r_lane and op_geo.is_ranged_deploy >= 0.5 and op_geo.straight_line_ratio >= 0.65 and op_geo.max_forward_reach >= 4.0:
        lane_sc = min(1.0, r_lane.density * 2.2) * op_geo.straight_line_ratio
        out[1] = float(lane_sc)
        if lane_sc >= 0.45:
            reasons.append("고지대 직선 4+ 화력 회랑(n-타일) 적합")
    elif m_lane and op_geo.is_ranged_deploy < 0.5 and op_geo.max_forward_reach >= 2.0:
        lane_sc = min(1.0, m_lane.density * 1.5) * 0.65
        out[1] = float(lane_sc)

    # 2) Global topology match: global-range op <-> multi-route / split-front / pit-barrier stage
    if op_geo.is_global_range >= 0.5:
        glob_sc = float(topo.global_favorable_score)
        out[2] = glob_sc
        if glob_sc >= 0.45:
            reasons.append(
                f"다중 분리 전선(경로 {topo.n_routes}·출현구 {topo.n_spawns}) 글로벌 사거리 우위"
            )
    elif op_geo.max_forward_reach >= 4.0 and op_geo.is_ranged_deploy >= 0.5:
        # Ultra-long-range snipers/fortresses get partial synergy on split/uncovered maps
        out[2] = float(0.45 * topo.global_favorable_score)

    # 3) Ranged sandwich killbox match
    sw = motifs.get("ranged_sandwich_killbox")
    if sw and op_geo.is_ranged_deploy >= 0.5:
        kb_sc = min(1.0, sw.density * 2.0) * min(1.0, op_geo.range_area / 12.0)
        out[3] = float(kb_sc)

    return out, reasons
