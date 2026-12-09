"""Lightweight 0.2s-tick tactical Arknights battle simulator for placement & squad verification.

Simulates real stage waves from `level_*.json` over the obstacle-avoiding tile grid with:
  - Exact DP economy (`initialCost`, `costIncreaseTime`, Vanguard DP generation) & smart auto-deploy
  - Enemy movement along real Dijkstra ground paths & `WAIT_FOR_SECONDS` / `DISAPPEAR`->`APPEAR` teleports
  - Ground blocking (`block_cnt`), enemy ranged aggro (last-deployed taunt + grass/smog camouflage)
  - Exact Arknights Physical / Arts / True damage formulas, healing, and skill SP/duration cycles
  - Summons, Tactician reinforcement points, Traps, Support Devices, and `stage.character_limit`
  - Common mechanics: Stealth + Reveal, Silence vs Death Explosion, Shift into Pits, Boss Phase 2 Revive,
    and Tile Effects (`tile_defup`, `tile_healing`, `tile_gazebo`, `tile_volcano`/`tile_infection`, `tile_corrosion`)
  - Compact `SimFrameSnapshot` timeline for live 3D playback inside `InteractiveMapCanvas`.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Sequence

from src.placement import (
    TilePlacementHint,
    can_place_loadout_on_cell,
    create_manual_placement_hint,
)
from src.combat import evaluate_loadout_cycle
from src.config import DATA_DIR, LOCK_FILE
from src.ranges import get_range_offsets_by_id, project_range_to_grid
from src.roster import RosterEntry, UserRoster, resolve_operator_spec
from src.stage import (
    HAZARD_TILE_KEYS,
    StageEnemyEntry,
    StageProfile,
    StageRepository,
    _find_ground_path,
    extract_predefined_roadblock_cells,
    infer_ground_routes_from_grid,
)

CAMOUFLAGE_TILE_KEYS: frozenset[str] = frozenset(
    {"tile_grass", "tile_reed", "tile_reedf", "tile_reedw", "tile_smog"}
)

# Authentic Arknights Shift (Forced Movement) physics constants (NGA / engine kinematics):
# Friction deceleration a = mu * g = 0.5 * 9.81 = 4.905 tiles/s^2.
# Final Force = clamp(Operator Force Level + tile_bigforce + race_bonus - max(0, Weight - weightless), -3, 3)
# Final Force <= -3 -> immune (0 movement, no unbalance).
SHIFT_FRICTION_ACCEL: float = 4.905
SHIFT_DIR_VECTORS: tuple[tuple[float, float], ...] = (
    (1.0, 0.0),   # 0: RIGHT (+col)
    (0.0, 1.0),   # 1: DOWN  (+row)
    (-1.0, 0.0),  # 2: LEFT  (-col)
    (0.0, -1.0),  # 3: UP    (-row)
)
# Final Force (-2..+3) -> (push_dist_tiles, push_v0_tiles_per_sec, push_duration_sec)
SHIFT_PUSH_TABLE: dict[int, tuple[float, float, float]] = {
    -2: (0.102, 1.00, 0.20),
    -1: (0.406, 2.00, 0.41),
    0: (1.633, 4.00, 0.82),
    1: (2.066, 4.50, 0.92),
    2: (2.866, 5.30, 1.08),
    3: (3.433, 5.80, 1.18),
}
# Final Force (-2..+3) -> (pull_max_dist_or_inf, pull_speed_tiles_per_sec, min_dur_sec)
SHIFT_PULL_TABLE: dict[int, tuple[float, float, float]] = {
    -2: (0.03, 0.30, 0.20),
    -1: (0.35, 1.00, 0.40),
    0: (99.0, 2.60, 0.25),
    1: (99.0, 3.40, 0.25),
    2: (99.0, 4.40, 0.25),
    3: (99.0, 5.40, 0.25),
}

RETREAT_POLICY_OPTIONS: tuple[tuple[str, str], ...] = (
    ("auto", "자동"),
    ("keep", "유지"),
    ("swap_out", "교대퇴각"),
    ("after_skill", "스킬후퇴각"),
    ("lane_clear", "라인종료퇴각"),
)

SKILL_TIMING_OPTIONS: tuple[tuple[str, str], ...] = (
    ("auto", "자동(위협감지)"),
    ("immediate", "즉시발동"),
    ("save_high_threat", "강적대기"),
    ("save_emergency", "위기대응"),
)

# Authentic Arknights continuous tile & blocking hitbox geometry:
# Each tile (row, col) spans [col - 0.5, col + 0.5) x [row - 0.5, row + 0.5) centered at (col, row).
# When a melee operator intercepts an approaching enemy, the enemy is stopped on the operator's
# blocking hitbox boundary (`BLOCK_STOP_OFFSET = 0.55` tiles along the incoming vector), NOT
# snapped to the operator's tile center. On orthogonal approaches (e.g. (4,2) -> (5,2)), the
# blocked enemy rests at (4.45, 2.0) — strictly inside (4,2) and outside (5,2)'s [4.5, 5.5) box —
# so other allies whose range stops at (5,2) without covering (4,2) cannot reach it, while the
# blocking operator itself always strikes enemies it is blocking.
BLOCK_ENGAGE_RADIUS: float = 0.55
BLOCK_STOP_OFFSET: float = 0.55


def _enemy_tile_rc(e: _EnemyUnit) -> tuple[int, int]:
    """Return the exact `(row, col)` tile containing enemy center `(e.col, e.row)`."""
    return (math.floor(e.row + 0.5), math.floor(e.col + 0.5))


def _enemy_in_ally_cells(
    e: _EnemyUnit,
    a: _AllyUnit,
    cells: frozenset[tuple[int, int]],
) -> bool:
    """Authentic Arknights range check: blocker always reaches its blocked targets; others check exact enemy tile."""
    if e.blocked_by_uid == a.uid:
        return True
    return _enemy_tile_rc(e) in cells


def _segment_circle_entry(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    cx: float,
    cy: float,
    radius: float = BLOCK_ENGAGE_RADIUS,
    stop_offset: float = BLOCK_STOP_OFFSET,
) -> tuple[float, float, float] | None:
    """Return `(u_hit, hit_x, hit_y)` if segment `(x0,y0)->(x1,y1)` touches circle `(cx,cy,radius)`.

    Handles both walking into a blocker's hitbox (entry at distance `radius` along approach)
    and drop-in deployment onto an enemy already inside the circle (Arknights Block Offset
    pushing the enemy outward to `stop_offset` along `(enemy - blocker)`).
    """
    sx = x0 - cx
    sy = y0 - cy
    vx = x1 - x0
    vy = y1 - y0
    d0_sq = sx * sx + sy * sy
    r_sq = radius * radius

    if d0_sq <= r_sq + 1e-9:
        d0 = math.sqrt(d0_sq)
        if d0 > 1e-4:
            return (0.0, cx + (sx / d0) * stop_offset, cy + (sy / d0) * stop_offset)
        vlen = math.hypot(vx, vy)
        if vlen > 1e-6:
            return (0.0, cx - (vx / vlen) * stop_offset, cy - (vy / vlen) * stop_offset)
        return (0.0, cx, cy)

    a_q = vx * vx + vy * vy
    if a_q <= 1e-12:
        return None
    b_q = 2.0 * (sx * vx + sy * vy)
    c_q = d0_sq - r_sq
    disc = b_q * b_q - 4.0 * a_q * c_q
    if disc < 0.0:
        return None
    u = (-b_q - math.sqrt(disc)) / (2.0 * a_q)
    if 0.0 <= u <= 1.0:
        hx = x0 + u * vx
        hy = y0 + u * vy
        # Clamp strictly to stop_offset along radial vector to prevent float jitter across .50 borders
        rx = hx - cx
        ry = hy - cy
        rlen = math.hypot(rx, ry)
        if rlen > 1e-6:
            hx = cx + (rx / rlen) * stop_offset
            hy = cy + (ry / rlen) * stop_offset
        return (u, hx, hy)
    return None


@dataclass(frozen=True)
class SimRouteStep:
    col: float
    row: float
    wait_sec: float = 0.0
    teleport_jump: bool = False
    wait_until_play_time: float = 0.0


@dataclass(frozen=True)
class SimRoute:
    motion_mode: str  # "WALK" | "FLY"
    steps: tuple[SimRouteStep, ...]
    cum_dist_from_end: tuple[float, ...] = ()


@dataclass(frozen=True)
class SimWaveSpec:
    wave_idx: int
    pre_delay: float = 0.0
    post_delay: float = 0.0
    max_wait_sec: float = -1.0  # < 0 means wait until all enemies in this wave are cleared


@dataclass(frozen=True)
class SimSpawnEvent:
    spawn_time: float
    enemy: StageEnemyEntry
    route_index: int
    wave_idx: int = 0
    rel_spawn_time: float = 0.0


@dataclass(frozen=True)
class StageRuneModifiers:
    """Stage-wide global modifiers parsed from `level_*.json` `runes` & `globalBuffs`."""

    global_lifepoint: int | None = None
    cost_recovery_mul: float = 1.0
    global_initial_cost_add: float = 0.0
    global_max_cost: float | None = None
    global_placable_delta: int = 0
    char_hp_mul: float = 1.0
    char_atk_mul: float = 1.0
    char_def_mul: float = 1.0
    char_respawn_mul: float = 1.0
    forbid_locations: frozenset[tuple[int, int]] = frozenset()  # top-down (row, col)
    excluded_char_ids: frozenset[str] = frozenset()
    excluded_professions: frozenset[str] = frozenset()
    char_cost_rules: tuple[tuple[str, str, float], ...] = ()  # (prof_mask, buildable_mask, scale)
    char_block_rules: tuple[tuple[str, str, int], ...] = ()  # (prof_mask, buildable_mask, delta)
    enemy_mul: dict[str, dict[str, float]] = field(default_factory=dict)  # enemy_id ("" = all) -> attr -> mul
    enemy_add: dict[str, dict[str, float]] = field(default_factory=dict)  # enemy_id ("" = all) -> attr -> add
    enemy_range_mul: dict[str, float] = field(default_factory=dict)
    enemy_boom_mul: float = 1.0
    # Authentic `globalBuffs` (toxic mist `periodic_damage`, DP-on-kill `kill_to_add_cost`)
    global_periodic_true_dps: float = 0.0
    global_kill_dp_gain: float = 0.0
    disable_natural_dp: bool = False


@dataclass(frozen=True)
class StageBattleSchedule:
    routes: dict[int, SimRoute]
    spawns: list[SimSpawnEvent]
    waves: tuple[SimWaveSpec, ...] = ()
    runes: StageRuneModifiers = field(default_factory=StageRuneModifiers)
    predef_unlock_times: dict[str, float] = field(default_factory=dict)
    branch_spawns: dict[str, list[SimSpawnEvent]] = field(default_factory=dict)


@dataclass(frozen=True)
class SimEvent:
    time_sec: float
    kind: str  # "DEPLOY" | "REDEPLOY" | "RETREAT" | "LEAK" | "ALLY_DOWN" | "BOSS_SPAWN" | "BOSS_KILL" | "PIT_KILL" | "REVIVE"
    actor: str
    pos: tuple[int, int]
    detail: str


@dataclass(frozen=True)
class SimFrameEnemy:
    col: float
    row: float
    hp_ratio: float
    is_fly: bool
    is_boss: bool
    is_stealth: bool
    name: str
    is_reviving: bool = False
    enemy_id: str = ""


@dataclass(frozen=True)
class SimFrameAlly:
    col: int
    row: int
    hp_ratio: float
    skill_active: bool
    is_token: bool
    label: str
    direction: int = 0
    role_tag: str = ""
    deploy_order: int = 0
    owner_rc: tuple[int, int] | None = None
    shield_stacks: int = 0
    barrier_ratio: float = 0.0
    has_skill: bool = False
    sp_ratio: float = 0.0
    sp_ready: bool = False
    skill_ratio: float = 0.0
    ammo_left: int = 0
    ammo_max: int = 0
    is_infinite_active: bool = False
    icon_id: str = ""


@dataclass(frozen=True)
class SimFrameBlast:
    col: float
    row: float
    radius: float
    is_arts: bool
    actor: str


@dataclass(frozen=True)
class SimFrameSnapshot:
    time_sec: float
    dp: float
    life_points: int
    killed: int
    total_enemies: int
    enemies: tuple[SimFrameEnemy, ...]
    allies: tuple[SimFrameAlly, ...]
    deploy_used: int = 0
    deploy_limit: int = 8
    next_deploy_label: str = ""
    next_deploy_cost: int = 0
    retreat_count: int = 0
    blasts: tuple[SimFrameBlast, ...] = ()
    cooldowns: tuple[tuple[str, float], ...] = ()
    # Dynamic per-frame Danger Zone cells: (row, col, threat_norm, exposure_norm)
    danger_cells: tuple[tuple[int, int, float, float], ...] = ()


@dataclass(frozen=True)
class BattleSimResult:
    """Complete outcome, timeline diagnostics, and 3D playback frames of one stage simulation."""

    stage_id: str
    stage_code: str
    cleared: bool
    stars: int  # 3 = 0 leaks & 0 ally deaths, 2 = 0 leaks, 1 = cleared w/ leaks, 0 = failed
    life_points_left: int
    max_life_points: int
    enemies_killed: int
    total_enemies: int
    leaked_count: int
    ally_deaths: int
    duration_sec: float
    peak_dp_wait_sec: float
    events: list[SimEvent]
    bottleneck_summary_kr: str
    frames: list[SimFrameSnapshot]
    retreats: int = 0
    deploy_order_labels: list[str] = field(default_factory=list)


def _compute_route_cum_dist(steps: Sequence[SimRouteStep]) -> tuple[float, ...]:
    """Precompute exact continuous Euclidean remaining path distance from each step to goal."""
    n = len(steps)
    if n == 0:
        return ()
    dists = [0.0] * n
    for i in range(n - 2, -1, -1):
        nxt = steps[i + 1]
        seg = 0.0 if nxt.teleport_jump else math.hypot(nxt.col - steps[i].col, nxt.row - steps[i].row)
        dists[i] = dists[i + 1] + seg
    return tuple(dists)


def _parse_stage_runes(
    level_json: dict[str, Any] | None,
    *,
    challenge_mode: bool = False,
    map_rows: int = 0,
) -> StageRuneModifiers:
    """Parse stage-wide `runes` & `globalBuffs` from `level_*.json` (Normal + optional FOUR_STAR Challenge Mode)."""
    if not level_json:
        return StageRuneModifiers()
    allowed_masks = {"ALL", "NORMAL", "THREE_STAR"}
    if challenge_mode:
        allowed_masks.add("FOUR_STAR")

    g_lp: int | None = None
    cost_mul = 1.0
    init_cost_add = 0.0
    max_cost_ov: float | None = None
    placable_delta = 0
    c_hp = 1.0
    c_atk = 1.0
    c_def = 1.0
    c_respawn = 1.0
    forbid_locs: set[tuple[int, int]] = set()
    excl_cids: set[str] = set()
    excl_profs: set[str] = set()
    cost_rules: list[tuple[str, str, float]] = []
    blk_rules: list[tuple[str, str, int]] = []
    e_mul: dict[str, dict[str, float]] = {}
    e_add: dict[str, dict[str, float]] = {}
    e_rng: dict[str, float] = {}
    e_boom_mul = 1.0

    for r in level_json.get("runes") or []:
        if not isinstance(r, dict):
            continue
        mask = str(r.get("difficultyMask") or "ALL").upper()
        if mask not in allowed_masks:
            continue
        key = str(r.get("key") or "")
        pmask = str(r.get("professionMask") or "ALL").upper()
        if pmask in ("1023", "NONE", ""):
            pmask = "ALL"
        bmask = str(r.get("buildableMask") or "ALL").upper()
        bb_num: dict[str, float] = {}
        bb_str: dict[str, str] = {}
        for item in r.get("blackboard") or []:
            if isinstance(item, dict) and item.get("key") is not None:
                bk = str(item["key"]).lower()
                try:
                    bb_num[bk] = float(item.get("value") or 0.0)
                except (TypeError, ValueError):
                    pass
                if item.get("valueStr"):
                    bb_str[bk] = str(item["valueStr"]).strip()
        target_eid = bb_str.get("enemy", "")

        if key in ("global_lifepoint", "gbuff_lifepoint") and bb_num.get("value", 0.0) > 0.0:
            g_lp = max(1, int(round(bb_num["value"])))
        elif key in ("global_cost_recovery_mul", "cbuff_cost_recovery"):
            sc = bb_num.get("scale", bb_num.get("value", 1.0))
            if sc > 0.05:
                cost_mul *= sc
        elif key == "global_initial_cost_add":
            init_cost_add += bb_num.get("value", 0.0)
        elif key == "cbuff_max_cost" and bb_num.get("value", 0.0) > 0.0:
            max_cost_ov = bb_num["value"]
        elif key in ("global_placable_char_num_add", "gbuff_placable_char_num"):
            placable_delta += int(round(bb_num.get("value", 0.0)))
        elif key == "global_forbid_location":
            loc_str = bb_str.get("location", "")
            for m_rc in re.finditer(r"\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)", loc_str):
                u_r, u_c = int(m_rc.group(1)), int(m_rc.group(2))
                top_r = (map_rows - 1 - u_r) if map_rows > 0 else u_r
                if top_r >= 0 and u_c >= 0:
                    forbid_locs.add((top_r, u_c))
        elif key in ("char_exclude", "cbuff_excluded"):
            ch_s = bb_str.get("char", "")
            if ch_s:
                for cid_x in ch_s.split("|"):
                    if cid_x.strip():
                        excl_cids.add(cid_x.strip())
            elif pmask != "ALL":
                excl_profs.add(pmask)
        elif key in ("char_cost_mul", "cbuff_char_cost"):
            sc = bb_num.get("scale", 1.0)
            if sc > 0.05 and abs(sc - 1.0) > 1e-4:
                cost_rules.append((pmask, bmask, sc))
        elif key == "char_blockcnt_add":
            dv = int(round(bb_num.get("value", 0.0)))
            if dv != 0:
                blk_rules.append((pmask, bmask, dv))
        elif key == "char_respawntime_mul":
            sc = bb_num.get("scale", bb_num.get("value", 1.0))
            if sc > 0.05:
                c_respawn *= sc
        elif key in ("char_attribute_mul", "cbuff_attribute"):
            if bb_num.get("max_hp", 0.0) > 0.0:
                c_hp *= bb_num["max_hp"]
            if bb_num.get("atk", 0.0) > 0.0:
                c_atk *= bb_num["atk"]
            if bb_num.get("def", 0.0) > 0.0:
                c_def *= bb_num["def"]
        elif key in ("enemy_attribute_mul", "ebuff_attribute"):
            bucket = e_mul.setdefault(target_eid, {})
            for attr in ("max_hp", "atk", "def", "magic_resistance", "move_speed", "attack_speed"):
                v = bb_num.get(attr, 0.0)
                if v > 0.0:
                    bucket[attr] = bucket.get(attr, 1.0) * v
        elif key == "enemy_attribute_add":
            bucket = e_add.setdefault(target_eid, {})
            for attr in ("max_hp", "atk", "def", "magic_resistance", "move_speed", "attack_speed"):
                v = bb_num.get(attr, 0.0)
                if v != 0.0:
                    bucket[attr] = bucket.get(attr, 0.0) + v
        elif key in ("enemy_attackradius_mul", "ebuff_attack_radius"):
            sc = bb_num.get("scale", bb_num.get("value", 1.0))
            if sc > 0.1:
                e_rng[target_eid] = e_rng.get(target_eid, 1.0) * sc
        elif key in ("enemy_talent_blackb_mul", "enemy_skill_blackb_mul"):
            for bk, bv in bb_num.items():
                if "boom" in bk and "atk_scale" in bk and bv > 0.1:
                    e_boom_mul *= bv

    # Parse `globalBuffs` (toxic mist `periodic_damage`, DP-on-kill `kill_to_add_cost`)
    g_toxic_dps = 0.0
    g_kill_dp = 0.0
    disable_nat_dp = False
    for gb in level_json.get("globalBuffs") or []:
        if not isinstance(gb, dict):
            continue
        pk = str(gb.get("prefabKey") or "")
        gbb: dict[str, float] = {}
        for it in gb.get("blackboard") or []:
            if isinstance(it, dict) and it.get("key") is not None and it.get("value") is not None:
                try:
                    gbb[str(it["key"]).lower()] = float(it["value"])
                except (TypeError, ValueError):
                    pass
        if pk == "periodic_damage":
            dmg_v = max(0.0, gbb.get("damage", 10.0))
            int_v = max(0.2, gbb.get("interval", 0.5))
            g_toxic_dps += dmg_v / int_v
        elif pk == "kill_to_add_cost":
            g_kill_dp += max(1.0, gbb.get("cost", 2.0))
            disable_nat_dp = True

    return StageRuneModifiers(
        global_lifepoint=g_lp,
        cost_recovery_mul=cost_mul,
        global_initial_cost_add=init_cost_add,
        global_max_cost=max_cost_ov,
        global_placable_delta=placable_delta,
        char_hp_mul=c_hp,
        char_atk_mul=c_atk,
        char_def_mul=c_def,
        char_respawn_mul=c_respawn,
        forbid_locations=frozenset(forbid_locs),
        excluded_char_ids=frozenset(excl_cids),
        excluded_professions=frozenset(excl_profs),
        char_cost_rules=tuple(cost_rules),
        char_block_rules=tuple(blk_rules),
        enemy_mul=e_mul,
        enemy_add=e_add,
        enemy_range_mul=e_rng,
        enemy_boom_mul=e_boom_mul,
        global_periodic_true_dps=g_toxic_dps,
        global_kill_dp_gain=g_kill_dp,
        disable_natural_dp=disable_nat_dp,
    )


def _apply_runes_to_enemy_spec(spec: StageEnemyEntry, runes: StageRuneModifiers) -> StageEnemyEntry:
    """Apply matching global + enemy-specific `runes` attribute modifiers cleanly to a `StageEnemyEntry`."""
    if not (runes.enemy_mul or runes.enemy_add or runes.enemy_range_mul):
        return spec
    updates: dict[str, Any] = {}
    attr_field_map = {
        "max_hp": "max_hp",
        "atk": "atk",
        "def": "defense",
        "magic_resistance": "magic_resistance",
        "move_speed": "move_speed",
        "attack_speed": "attack_speed",
    }
    for scope_key in ("", spec.enemy_id):
        muls = runes.enemy_mul.get(scope_key)
        if muls:
            for ak, fname in attr_field_map.items():
                if ak in muls:
                    cur = float(updates.get(fname, getattr(spec, fname)))
                    updates[fname] = max(0.0, cur * muls[ak])
        adds = runes.enemy_add.get(scope_key)
        if adds:
            for ak, fname in attr_field_map.items():
                if ak in adds:
                    cur = float(updates.get(fname, getattr(spec, fname)))
                    updates[fname] = max(0.0, cur + adds[ak])
        rmul = runes.enemy_range_mul.get(scope_key)
        if rmul and spec.range_radius > 0.0:
            cur_r = float(updates.get("range_radius", spec.range_radius))
            updates["range_radius"] = max(0.0, cur_r * rmul)
    if "magic_resistance" in updates:
        updates["magic_resistance"] = min(100.0, max(0.0, float(updates["magic_resistance"])))
    if "attack_speed" in updates:
        updates["attack_speed"] = max(10.0, float(updates["attack_speed"]))
    if runes.enemy_boom_mul != 1.0 and spec.death_boom_atk_scale > 0.0:
        updates["death_boom_atk_scale"] = max(0.0, spec.death_boom_atk_scale * runes.enemy_boom_mul)
    return spec.model_copy(update=updates) if updates else spec


_CLOCK_WAIT_TYPES: frozenset[str] = frozenset(
    {"WAIT_FOR_PLAY_TIME", "WAIT_CURRENT_WAVE_TIME", "WAIT_CURRENT_FRAGMENT_TIME"}
)
_MAX_CHECKPOINT_WAIT_SEC: float = 600.0


def estimate_schedule_horizon(schedule: StageBattleSchedule) -> float:
    """Return simulation max horizon (sec) covering delayed pre-spawned `WAIT_*` routes."""
    if not schedule.spawns:
        return 120.0
    route_stats: dict[int, tuple[float, float, float]] = {}
    for r_idx, rt in schedule.routes.items():
        wait_sum = 0.0
        max_until = 0.0
        dist = 0.0
        prev: SimRouteStep | None = None
        for st in rt.steps:
            wait_sum += max(0.0, float(st.wait_sec))
            max_until = max(max_until, float(getattr(st, "wait_until_play_time", 0.0) or 0.0))
            if prev is not None and not st.teleport_jump:
                dist += math.hypot(st.col - prev.col, st.row - prev.row)
            prev = st
        route_stats[r_idx] = (wait_sum, max_until, dist)
    last_spawn_t = 0.0
    max_eta = 0.0
    for sp in schedule.spawns:
        st_t = float(sp.spawn_time)
        if st_t > last_spawn_t:
            last_spawn_t = st_t
        w_sum, max_until, dist = route_stats.get(sp.route_index, (0.0, 0.0, 0.0))
        spd = max(0.15, float(sp.enemy.move_speed) * 0.5)
        eta = max(st_t + w_sum, max_until) + dist / spd
        if eta > max_eta:
            max_eta = eta
    return float(min(780.0, max(120.0, last_spawn_t + 200.0, max_eta + 90.0)))


@dataclass(frozen=True)
class StageHelperSpec:
    """Non-hidden stage-owned pre-deployed ally (e.g. `trap_024_npcsld` or guest `char_*`)."""

    char_id: str
    name: str
    row: int
    col: int
    direction: int
    max_hp: float
    atk: float
    defense: float
    res: float
    base_attack_time: float
    block_cnt: int
    damage_type: str  # "PHYSICAL" | "ARTS" | "HEAL"
    is_ranged: bool
    can_hit_air: bool
    air_priority: bool
    range_cells: tuple[tuple[int, int], ...]
    role_tag: str


@dataclass(frozen=True)
class _HelperOp:
    char_id: str
    tokens: tuple[Any, ...] = ()


@dataclass(frozen=True)
class _HelperLoadout:
    operator: _HelperOp
    skill: Any = None
    skill_slot: int = 0
    features: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class _HelperHint:
    """Minimal placement-hint view for stage-owned pre-deployed helpers."""

    row: int
    col: int
    direction: int
    role_tag: str
    base_range_cells: tuple[tuple[int, int], ...]
    skill_range_cells: tuple[tuple[int, int], ...]
    loadout: _HelperLoadout
    pre_deployed: bool = True
    is_token: bool = False
    is_trap: bool = False
    token_name: str = ""
    owner_rc: tuple[int, int] | None = None


_HELPER_CHAR_TABLE_CACHE: dict[str, dict[str, Any]] = {}
_STAGE_HELPER_TOKEN_KEYS: frozenset[str] = frozenset({"trap_024_npcsld"})
_DIR_NAME_TO_IDX: dict[str, int] = {"RIGHT": 0, "DOWN": 1, "LEFT": 2, "UP": 3}


def _load_character_table_cached() -> dict[str, Any]:
    server = "kr"
    try:
        if LOCK_FILE.is_file():
            server = str(json.loads(LOCK_FILE.read_text(encoding="utf-8")).get("server") or "kr")
    except Exception:
        server = "kr"
    cand = DATA_DIR / server / "gamedata" / "excel" / "character_table.json"
    if not cand.is_file():
        found = next(DATA_DIR.glob("*/gamedata/excel/character_table.json"), None)
        if found is None:
            return {}
        cand = found
    key = str(cand)
    cached = _HELPER_CHAR_TABLE_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        data = json.loads(cand.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            _HELPER_CHAR_TABLE_CACHE[key] = data
            return data
    except Exception:
        pass
    return {}


def _parse_inst_phase(raw_phase: Any) -> int:
    if isinstance(raw_phase, int):
        return max(0, min(2, raw_phase))
    s = str(raw_phase or "0").upper()
    if s.startswith("PHASE_"):
        s = s[6:]
    try:
        return max(0, min(2, int(s)))
    except ValueError:
        return 0


def _interp_char_attrs(phase_obj: dict[str, Any], level: int) -> dict[str, float]:
    kfs = phase_obj.get("attributesKeyFrames") or []
    if not kfs:
        return {}
    pts = sorted(
        ((int(k.get("level") or 1), k.get("data") or {}) for k in kfs if isinstance(k, dict)),
        key=lambda x: x[0],
    )
    if level <= pts[0][0] or len(pts) == 1:
        lo_lv, lo_d = pts[0]
        hi_lv, hi_d = pts[0]
    elif level >= pts[-1][0]:
        lo_lv, lo_d = pts[-1]
        hi_lv, hi_d = pts[-1]
    else:
        lo_lv, lo_d = pts[0]
        hi_lv, hi_d = pts[-1]
        for a, b in zip(pts, pts[1:]):
            if a[0] <= level <= b[0]:
                lo_lv, lo_d = a
                hi_lv, hi_d = b
                break
    alpha = 0.0 if hi_lv == lo_lv else float(level - lo_lv) / float(hi_lv - lo_lv)
    out: dict[str, float] = {}
    for field_name in ("maxHp", "atk", "def", "magicResistance", "baseAttackTime", "blockCnt"):
        v0 = float(lo_d.get(field_name) or 0.0)
        v1 = float(hi_d.get(field_name) or v0)
        out[field_name] = v0 + (v1 - v0) * alpha
    return out


def extract_stage_helper_specs(
    stage: StageProfile,
    level_json: dict[str, Any] | None,
) -> tuple[StageHelperSpec, ...]:
    """Extract non-hidden friendly pre-deployed map helpers on non-predefined stages."""
    if not level_json or stage.is_predefined:
        return ()
    pre = level_json.get("predefines")
    if not isinstance(pre, dict):
        return ()
    rows = len(stage.tile_grid)
    cols = len(stage.tile_grid[0]) if rows else 0
    if rows <= 0 or cols <= 0:
        return ()

    raw_entries: list[dict[str, Any]] = []
    for item in pre.get("tokenInsts") or ():
        if not isinstance(item, dict) or bool(item.get("hidden", False)):
            continue
        ck = str((item.get("inst") or {}).get("characterKey") or "")
        if ck in _STAGE_HELPER_TOKEN_KEYS:
            raw_entries.append(item)
    for item in pre.get("characterInsts") or ():
        if not isinstance(item, dict) or bool(item.get("hidden", False)):
            continue
        ck = str((item.get("inst") or {}).get("characterKey") or "")
        if ck.startswith("char_"):
            raw_entries.append(item)
    if not raw_entries:
        return ()

    ctable = _load_character_table_cached()
    if not ctable:
        return ()

    helpers: list[StageHelperSpec] = []
    used_rc: set[tuple[int, int]] = set()
    for item in raw_entries:
        inst = item.get("inst") or {}
        ck = str(inst.get("characterKey") or "")
        pos = item.get("position")
        if not isinstance(pos, dict) or "row" not in pos or "col" not in pos:
            continue
        r_top = (rows - 1) - int(pos["row"])
        c_top = int(pos["col"])
        if not (0 <= r_top < rows and 0 <= c_top < cols) or (r_top, c_top) in used_rc:
            continue
        cdata = ctable.get(ck)
        if not isinstance(cdata, dict):
            continue
        phases = cdata.get("phases") or []
        if not phases:
            continue
        ph_idx = min(_parse_inst_phase(inst.get("phase")), len(phases) - 1)
        level = max(1, int(inst.get("level") or 1))
        phase_obj = phases[ph_idx]
        attrs = _interp_char_attrs(phase_obj, level)
        max_hp = max(1.0, float(attrs.get("maxHp") or 1000.0))
        atk = max(0.0, float(attrs.get("atk") or 0.0))
        defense = max(0.0, float(attrs.get("def") or 0.0))
        res = max(0.0, float(attrs.get("magicResistance") or 0.0))
        bat = max(0.3, float(attrs.get("baseAttackTime") or 1.5))
        block_cnt = max(0, int(round(float(attrs.get("blockCnt") or 0.0))))
        raw_dir = item.get("direction")
        d_idx = int(raw_dir) % 4 if isinstance(raw_dir, int) else _DIR_NAME_TO_IDX.get(str(raw_dir or "RIGHT").upper(), 0)
        rid = phase_obj.get("rangeId")
        offsets = get_range_offsets_by_id(str(rid) if rid else None) or ((0, 0),)
        cells = tuple(project_range_to_grid(r_top, c_top, d_idx, offsets, rows, cols)) or ((r_top, c_top),)
        prof = str(cdata.get("profession") or "").upper()
        subp = str(cdata.get("subProfessionId") or "").lower()
        is_ranged = str(cdata.get("position") or "").upper() == "RANGED"
        if prof == "MEDIC" or subp == "bard":
            dmg_t = "HEAL"
            can_air = False
            air_prio = False
            role = "healer"
        elif prof in ("CASTER", "SUPPORTER"):
            dmg_t = "ARTS"
            can_air = True
            air_prio = False
            role = "caster"
        elif prof == "SNIPER":
            dmg_t = "PHYSICAL"
            can_air = subp != "bombarder"
            air_prio = subp == "fastshot"
            role = "sniper"
        else:
            dmg_t = "PHYSICAL"
            can_air = is_ranged or subp in ("lord", "instructor")
            air_prio = False
            role = "defender" if block_cnt >= 3 else "guard"
        helpers.append(
            StageHelperSpec(
                char_id=ck,
                name=str(cdata.get("name") or ck),
                row=r_top,
                col=c_top,
                direction=d_idx,
                max_hp=max_hp,
                atk=atk,
                defense=defense,
                res=res,
                base_attack_time=bat,
                block_cnt=block_cnt,
                damage_type=dmg_t,
                is_ranged=is_ranged,
                can_hit_air=can_air,
                air_priority=air_prio,
                range_cells=cells,
                role_tag=role,
            )
        )
        used_rc.add((r_top, c_top))
    return tuple(helpers)


# ------------------------------------------------------------------ Schedule Extraction
def extract_battle_schedule(
    stage: StageProfile,
    level_json: dict[str, Any] | None = None,
    *,
    challenge_mode: bool = False,
) -> StageBattleSchedule:
    """Build exact timed enemy spawns, wave gating specs, runes, and pathfinding-resolved routes."""
    grid = stage.tile_grid
    rows = len(grid)
    cols = len(grid[0]) if rows else 0
    runes = _parse_stage_runes(level_json, challenge_mode=challenge_mode, map_rows=rows)
    enemy_by_id = {e.enemy_id: _apply_runes_to_enemy_spec(e, runes) for e in stage.enemies.entries}

    routes: dict[int, SimRoute] = {}
    spawns: list[SimSpawnEvent] = []
    wave_specs: list[SimWaveSpec] = []
    predef_unlock_times: dict[str, float] = {}
    branch_spawns: dict[str, list[SimSpawnEvent]] = {}

    if level_json and rows > 0 and cols > 0:
        roadblock_cells = extract_predefined_roadblock_cells(level_json, rows, cols) or None
        path_memo: dict[tuple[tuple[int, int], tuple[int, int], bool], list[tuple[int, int]]] = {}
        raw_routes = level_json.get("routes") or []
        clock_wait_routes: set[int] = set()

        def _compile_route(
            rt: dict[str, Any],
            *,
            spawn_t: float = 0.0,
            wave_t: float = 0.0,
            frag_t: float = 0.0,
            spd_tps: float = 0.5,
        ) -> SimRoute | None:
            mm = str(rt.get("motionMode") or "")
            if mm in ("E_NUM", ""):
                return None
            is_fly = mm in ("FLY", "E_FLY")
            allow_diag = bool(rt.get("allowDiagonalMove", True))
            eff_spd = max(0.15, float(spd_tps))

            steps: list[SimRouteStep] = []
            sp = rt.get("startPosition")
            cur_xy: tuple[int, int] | None = None
            est_t = float(spawn_t)
            if isinstance(sp, dict) and "col" in sp and "row" in sp:
                cur_xy = (int(sp["col"]), (rows - 1) - int(sp["row"]))
                steps.append(SimRouteStep(float(cur_xy[0]), float(cur_xy[1])))

            def _append_move(target_xy: tuple[int, int], wait_t: float = 0.0) -> None:
                nonlocal cur_xy, est_t
                if cur_xy is None:
                    cur_xy = target_xy
                    steps.append(SimRouteStep(float(target_xy[0]), float(target_xy[1]), wait_sec=wait_t))
                    est_t += wait_t
                    return
                if target_xy == cur_xy:
                    if wait_t > 0.0 and steps:
                        last = steps[-1]
                        steps[-1] = SimRouteStep(
                            last.col, last.row, last.wait_sec + wait_t, last.teleport_jump, last.wait_until_play_time
                        )
                        est_t += wait_t
                    return
                if is_fly:
                    est_t += math.hypot(target_xy[0] - cur_xy[0], target_xy[1] - cur_xy[1]) / eff_spd
                    steps.append(SimRouteStep(float(target_xy[0]), float(target_xy[1]), wait_sec=wait_t))
                else:
                    mkey = (cur_xy, target_xy, allow_diag)
                    sub = path_memo.get(mkey)
                    if sub is None:
                        sub = _find_ground_path(
                            grid, cur_xy, target_xy, allow_diagonal=allow_diag, blocked_cells=roadblock_cells
                        )
                        path_memo[mkey] = sub
                    prev_pt = cur_xy
                    for pt_i, pt in enumerate(sub[1:]):
                        est_t += math.hypot(pt[0] - prev_pt[0], pt[1] - prev_pt[1]) / eff_spd
                        prev_pt = pt
                        w = wait_t if pt_i == len(sub) - 2 else 0.0
                        steps.append(SimRouteStep(float(pt[0]), float(pt[1]), wait_sec=w))
                est_t += wait_t
                cur_xy = target_xy

            disappeared = False
            pending_disappear_wait = 0.0
            for cp in rt.get("checkpoints") or []:
                if not isinstance(cp, dict):
                    continue
                ctype = str(cp.get("type") or "")
                t_val = min(_MAX_CHECKPOINT_WAIT_SEC, max(0.0, float(cp.get("time") or 0.0)))
                if ctype == "WAIT_FOR_SECONDS" or ctype in _CLOCK_WAIT_TYPES:
                    if ctype == "WAIT_FOR_SECONDS":
                        w_sec = t_val
                    elif ctype == "WAIT_CURRENT_WAVE_TIME":
                        w_sec = max(0.0, t_val - (est_t - wave_t))
                    elif ctype == "WAIT_CURRENT_FRAGMENT_TIME":
                        w_sec = max(0.0, t_val - (est_t - frag_t))
                    else:  # WAIT_FOR_PLAY_TIME (resolved into wait_sec for Python/C++ parity)
                        w_sec = max(0.0, t_val - est_t)
                    est_t += w_sec
                    if disappeared:
                        pending_disappear_wait += w_sec
                    elif steps:
                        last = steps[-1]
                        steps[-1] = SimRouteStep(
                            last.col, last.row, last.wait_sec + w_sec, last.teleport_jump, last.wait_until_play_time
                        )
                    continue
                if ctype == "DISAPPEAR":
                    disappeared = True
                    pending_disappear_wait = 0.0
                    continue
                if ctype == "APPEAR_AT_POS":
                    pos = cp.get("position")
                    if isinstance(pos, dict) and "col" in pos and "row" in pos:
                        pt = (int(pos["col"]), (rows - 1) - int(pos["row"]))
                        steps.append(
                            SimRouteStep(
                                float(pt[0]),
                                float(pt[1]),
                                wait_sec=pending_disappear_wait,
                                teleport_jump=True,
                            )
                        )
                        cur_xy = pt
                        disappeared = False
                        pending_disappear_wait = 0.0
                    continue
                if ctype not in ("MOVE", "PATROL_MOVE", ""):
                    continue
                pos = cp.get("position")
                if isinstance(pos, dict) and "col" in pos and "row" in pos:
                    pt = (int(pos["col"]), (rows - 1) - int(pos["row"]))
                    if disappeared:
                        steps.append(
                            SimRouteStep(
                                float(pt[0]),
                                float(pt[1]),
                                wait_sec=pending_disappear_wait,
                                teleport_jump=True,
                            )
                        )
                        cur_xy = pt
                        disappeared = False
                        pending_disappear_wait = 0.0
                    else:
                        _append_move(pt)

            ep = rt.get("endPosition")
            if isinstance(ep, dict) and "col" in ep and "row" in ep:
                ept = (int(ep["col"]), (rows - 1) - int(ep["row"]))
                _append_move(ept)

            if len(steps) >= 2:
                stps_t = tuple(steps)
                return SimRoute(
                    motion_mode="FLY" if is_fly else "WALK",
                    steps=stps_t,
                    cum_dist_from_end=_compute_route_cum_dist(stps_t),
                )
            return None

        for r_idx, rt in enumerate(raw_routes):
            if not isinstance(rt, dict):
                continue
            if any(
                isinstance(cp, dict) and str(cp.get("type") or "") in _CLOCK_WAIT_TYPES
                for cp in (rt.get("checkpoints") or ())
            ):
                clock_wait_routes.add(r_idx)
            compiled = _compile_route(rt)
            if compiled is not None:
                routes[r_idx] = compiled

        next_dyn_ridx = len(raw_routes)
        clock_route_cache: dict[tuple[int, tuple[float, ...]], int] = {}
        clock_base_claimed: set[int] = set()

        # Extract authentic SPAWN timeline across waves -> fragments -> actions
        # (Exact sequential fragment timing without artificial +2/+3s padding + real wave gating specs!)
        est_wave_start = 0.0
        for w_idx, wave in enumerate(level_json.get("waves") or []):
            if not isinstance(wave, dict):
                continue
            w_pre = max(0.0, float(wave.get("preDelay") or 0.0))
            w_post = max(0.0, float(wave.get("postDelay") or 0.0))
            raw_mw = wave.get("maxTimeWaitingForNextWave")
            max_wait = float(raw_mw) if raw_mw is not None else -1.0
            wave_specs.append(
                SimWaveSpec(wave_idx=w_idx, pre_delay=w_pre, post_delay=w_post, max_wait_sec=max_wait)
            )
            est_wave_start += w_pre
            rel_frag_t = 0.0
            for frag in wave.get("fragments") or []:
                if not isinstance(frag, dict):
                    continue
                rel_frag_t += max(0.0, float(frag.get("preDelay") or 0.0))
                frag_start_abs = est_wave_start + rel_frag_t
                frag_end_rel = rel_frag_t
                seen_random_groups: set[str] = set()
                for act in frag.get("actions") or []:
                    if not isinstance(act, dict):
                        continue
                    act_pre = max(0.0, float(act.get("preDelay") or 0.0))
                    act_type = str(act.get("actionType") or "")
                    if act_type in ("ACTIVATE_PREDEFINED", "TRIGGER_PREDEFINED"):
                        ak = str(act.get("key") or "")
                        if ak:
                            t_unl = est_wave_start + rel_frag_t + act_pre
                            if ak not in predef_unlock_times or t_unl < predef_unlock_times[ak]:
                                predef_unlock_times[ak] = t_unl
                        if rel_frag_t + act_pre > frag_end_rel:
                            frag_end_rel = rel_frag_t + act_pre
                        continue
                    if act_type != "SPAWN":
                        # Non-spawn actions (e.g. PREVIEW_CURSOR) still define fragment elapsed span
                        if rel_frag_t + act_pre > frag_end_rel:
                            frag_end_rel = rel_frag_t + act_pre
                        continue
                    if act.get("isUnharmfulAndAlwaysCountAsKilled"):
                        continue
                    rgrp = act.get("randomSpawnGroupKey")
                    if rgrp:
                        rg_str = str(rgrp)
                        if rg_str in seen_random_groups:
                            continue
                        seen_random_groups.add(rg_str)
                    eid = str(act.get("key") or "")
                    ent = enemy_by_id.get(eid)
                    if ent is None:
                        continue
                    cnt = max(0, int(act.get("count") or 0))
                    interval = max(0.1, float(act.get("interval") or 1.0))
                    ridx = int(act.get("routeIndex") or 0)
                    if ridx not in routes and routes:
                        want_m = "FLY" if ent.motion == "FLY" else "WALK"
                        ridx = next((k for k, v in routes.items() if v.motion_mode == want_m), next(iter(routes)))
                    spd_tps = max(0.15, float(ent.move_speed) * 0.5)
                    for i in range(cnt):
                        rel_t = rel_frag_t + act_pre + i * interval
                        abs_t = est_wave_start + rel_t
                        eff_ridx = ridx
                        if ridx in clock_wait_routes and 0 <= ridx < len(raw_routes):
                            resolved = _compile_route(
                                raw_routes[ridx],
                                spawn_t=abs_t,
                                wave_t=est_wave_start,
                                frag_t=frag_start_abs,
                                spd_tps=spd_tps,
                            )
                            if resolved is not None:
                                w_sig = (ridx, tuple(round(s.wait_sec, 2) for s in resolved.steps))
                                cached_idx = clock_route_cache.get(w_sig)
                                if cached_idx is not None:
                                    eff_ridx = cached_idx
                                elif ridx not in clock_base_claimed:
                                    routes[ridx] = resolved
                                    clock_base_claimed.add(ridx)
                                    clock_route_cache[w_sig] = ridx
                                    eff_ridx = ridx
                                else:
                                    eff_ridx = next_dyn_ridx
                                    next_dyn_ridx += 1
                                    routes[eff_ridx] = resolved
                                    clock_route_cache[w_sig] = eff_ridx
                        spawns.append(
                            SimSpawnEvent(
                                spawn_time=abs_t,
                                enemy=ent,
                                route_index=eff_ridx,
                                wave_idx=w_idx,
                                rel_spawn_time=rel_t,
                            )
                        )
                        if rel_t > frag_end_rel:
                            frag_end_rel = rel_t
                # Authentic Arknights fragment chaining: next fragment starts immediately after previous fragment ends
                rel_frag_t = frag_end_rel
            est_wave_start += rel_frag_t + w_post + (max(0.0, min(30.0, max_wait)) if max_wait >= 0.0 else 5.0)

        # Parse dynamic `branches` (boss phase / trigger-linked spawn waves & device activations)
        raw_branches = level_json.get("branches") or {}
        if isinstance(raw_branches, dict):
            for b_key, b_obj in raw_branches.items():
                if not isinstance(b_obj, dict):
                    continue
                b_list: list[SimSpawnEvent] = []
                b_t = 0.0
                for ph_b in b_obj.get("phases") or []:
                    if not isinstance(ph_b, dict):
                        continue
                    b_t += max(0.0, float(ph_b.get("preDelay") or 0.0))
                    for act_b in ph_b.get("actions") or []:
                        if not isinstance(act_b, dict):
                            continue
                        a_pre_b = max(0.0, float(act_b.get("preDelay") or 0.0))
                        if str(act_b.get("actionType") or "") != "SPAWN":
                            continue
                        eid_b = str(act_b.get("key") or "")
                        ent_b = enemy_by_id.get(eid_b) or (
                            _apply_runes_to_enemy_spec(stage.enemies.spawn_pool[eid_b], runes)
                            if eid_b in (stage.enemies.spawn_pool or {})
                            else None
                        )
                        if ent_b is None:
                            continue
                        cnt_b = max(0, int(act_b.get("count") or 0))
                        iv_b = max(0.1, float(act_b.get("interval") or 1.0))
                        ridx_b = int(act_b.get("routeIndex") or 0)
                        if ridx_b not in routes and routes:
                            want_mb = "FLY" if ent_b.motion == "FLY" else "WALK"
                            ridx_b = next((k for k, v in routes.items() if v.motion_mode == want_mb), next(iter(routes)))
                        for bi in range(cnt_b):
                            rt_b = b_t + a_pre_b + bi * iv_b
                            b_list.append(
                                SimSpawnEvent(
                                    spawn_time=rt_b,
                                    enemy=ent_b,
                                    route_index=ridx_b,
                                    wave_idx=-1,
                                    rel_spawn_time=rt_b,
                                )
                            )
                if b_list:
                    branch_spawns[str(b_key)] = b_list

    # Fallback schedule when raw `level_*.json` is unavailable (synthetic / unseen stages)
    if not routes:
        preview_routes = stage.routes_preview or infer_ground_routes_from_grid(grid)
        for idx, rt in enumerate(preview_routes):
            stps = tuple(SimRouteStep(float(c), float(r)) for c, r in rt.points)
            if len(stps) >= 2:
                routes[idx] = SimRoute(
                    motion_mode=rt.motion_mode,
                    steps=stps,
                    cum_dist_from_end=_compute_route_cum_dist(stps),
                )

    if not spawns and routes and stage.enemies.entries:
        cur_t = 3.0
        walk_ids = [k for k, v in routes.items() if v.motion_mode != "FLY"] or list(routes.keys())
        fly_ids = [k for k, v in routes.items() if v.motion_mode == "FLY"] or list(routes.keys())
        for ent in stage.enemies.entries:
            pool = fly_ids if ent.motion == "FLY" else walk_ids
            for i in range(max(1, ent.count)):
                st_t = cur_t + i * 2.2
                spawns.append(
                    SimSpawnEvent(
                        spawn_time=st_t,
                        enemy=ent,
                        route_index=pool[i % len(pool)],
                        wave_idx=0,
                        rel_spawn_time=st_t,
                    )
                )
            cur_t += 6.0

    spawns.sort(key=lambda s: (s.wave_idx, s.rel_spawn_time, s.spawn_time))
    return StageBattleSchedule(
        routes=routes,
        spawns=spawns,
        waves=tuple(wave_specs),
        runes=runes,
        predef_unlock_times=predef_unlock_times,
        branch_spawns=branch_spawns,
    )


# ------------------------------------------------------------------ Internal Mutable Sim Entities
@dataclass
class _AllyUnit:
    uid: int
    hint: TilePlacementHint
    label: str
    is_token: bool
    uses_deploy_limit: bool
    deploy_cost: float
    max_hp: float
    hp: float
    base_atk: float
    active_atk: float
    base_def: float
    active_def: float
    res: float
    base_bat: float
    active_bat: float
    base_block: int
    active_block: int
    base_targets: int
    active_targets: int
    hit_count: int
    damage_type: str  # "PHYSICAL" | "ARTS" | "TRUE" | "HEAL"
    active_damage_type: str
    is_pure_heal: bool
    is_hybrid_heal: bool
    is_ranged: bool
    ground_only: bool
    air_priority: bool
    can_stealth_reveal: bool
    can_silence: bool
    can_shift: bool
    dp_gen_amount: float
    self_hps: float
    respawn_time: float
    taunt: int
    sp_cost: float
    init_sp: float
    duration: float
    is_infinite: bool
    is_power_strike: bool
    is_trap: bool
    trap_stock: int
    base_cells: frozenset[tuple[int, int]]
    skill_cells: frozenset[tuple[int, int]]
    owner_uid: int = -1
    is_ammo_skill: bool = False
    ammo_max: int = 0
    dp_on_hit: float = 0.0
    dp_on_kill: float = 0.0
    retreat_refund_ratio: float = 0.5
    is_fast_redeploy: bool = False
    squad_respawn_mult: float = 1.0
    robot_respawn_mult: float = 1.0
    no_redeploy_cost_inflation: bool = False
    token_respawn_delta: float = 0.0
    retreat_policy: str = "auto"  # "auto" | "keep" | "swap_out" | "after_skill" | "lane_clear"
    skill_timing: str = "auto"  # "auto" | "immediate" | "save_high_threat" | "save_emergency"
    redeploy_hint: TilePlacementHint | None = None
    relocated_once: bool = False
    original_rc: tuple[int, int] = (-1, -1)
    requires_owner_range: bool = False
    is_kaltsit: bool = False
    is_mon3tr: bool = False
    is_wandering_medic: bool = False
    # Authentic SP recovery, sub-profession traits, talent & skill mechanics
    sp_type: str = "INCREASE_WITH_TIME"
    cannot_be_healed_by_allies: bool = False
    lifesteal_flat_per_hit: float = 0.0
    lifesteal_max_targets: int = 1
    berserk_max_aspd: float = 0.0
    berserk_min_hp_ratio: float = 0.3
    lord_ranged_penalty: bool = False
    on_kill_aspd_step: float = 0.0
    on_kill_aspd_max_stacks: int = 0
    shield_init_stacks: int = 0
    shield_max_stacks: int = 0
    shield_interval: float = 0.0
    shield_break_heal_ratio: float = 0.0
    shield_break_sp: float = 0.0
    barrier_on_deploy_ratio: float = 0.0
    barrier_on_kill_ratio: float = 0.0
    barrier_max_ratio: float = 0.0
    barrier_thorns_atk_scale: float = 0.0
    unblocked_regen_hps: float = 0.0
    global_regen_hps: float = 0.0
    sp_aura_bonus: float = 0.0
    dmg_reduction: float = 0.0
    race_dmg_reduction: float = 0.0
    race_dmg_reduction_tag: str = ""
    dodge_prob: float = 0.0
    talent_res_ignore_flat: float = 0.0
    talent_def_ignore_flat: float = 0.0
    talent_crit_mult: float = 1.0
    talent_undying_duration: float = 0.0
    skill_stops_attacking: bool = False
    skill_def_shred_flat: float = 0.0
    skill_def_shred_pct: float = 0.0
    skill_res_shred_flat: float = 0.0
    skill_res_shred_pct: float = 0.0
    skill_regen_hps: float = 0.0
    skill_cast_heal_ratio: float = 0.0
    skill_cast_barrier_ratio: float = 0.0
    skill_dmg_reduction: float = 0.0
    skill_undying: bool = False
    skill_hp_bonus: float = 0.0
    skill_hp_drain_hps: float = 0.0
    skill_zone_dps_ratio: float = 0.0
    skill_invuln_startup: float = 0.0
    # Extended authentic sub-profession, talent & skill combat parameters (all 71 branches!)
    sub_profession_id: str = ""
    profession: str = ""
    # Sub-profession trait flags
    is_liberator: bool = False  # Mlynar/Tequila: 0-block & no-attack off-skill, +200% ATK ramp over 40s
    liberator_skill_trait_mult: float = 1.0  # e.g. Mlynar S3 trait_up = 2.0
    is_phalanx: bool = False  # Lin/Carnelian/Beeswax: no-attack off-skill, +200% DEF & +20 RES off-skill
    is_dollkeeper: bool = False  # Specter Alt/Kazemaru/Bena: swaps to 20s Substitute instead of dying!
    doll_aura_dps_ratio: float = 0.0
    doll_aura_slow_pct: float = 0.0
    is_bard: bool = False  # Skadi Alt/Sora/Heidi: passive range regen (incl. unhealables) + Inspiration ATK/DEF
    bard_passive_regen_ratio: float = 0.10
    bard_skill_regen_ratio: float = 0.0
    bard_insp_atk_ratio: float = 0.0  # e.g. Skadi Alt S2: +60% of Bard's ATK to all allies in range
    bard_insp_def_ratio: float = 0.0
    is_merchant: bool = False  # Jaye/Lee/Swire Alt: -3 DP every 3s
    is_geek: bool = False  # Aak/Spuria: -3% max HP/sec drain
    is_therapist: bool = False  # Lumen/Whisperain: grants Status Resistance (halves Stun/Cold/Freeze)
    is_fortress: bool = False  # Horn/Ashlock: long-range splash when unblocked, melee single when blocked
    is_chain_caster: bool = False  # Passenger/Leizi: jumps 4 targets (-15%/jump) + 0.5s Sluggish
    is_chain_medic: bool = False  # Papyrus: heals 3 allies (-25%/jump)
    is_mystic_caster: bool = False  # Ebenholz/Iris: stores up to 3 attack charges when idle
    mystic_charge_scale: float = 1.0  # e.g. Ebenholz T1 1.35x stored charge dmg
    is_funnel_caster: bool = False  # Goldenglow/Click: drone lock-on damage ramp
    is_spreadshooter: bool = False  # Ch'en Alt/Pinecone: 150% ATK to enemies directly in front
    is_deadeye: bool = False  # Targets lowest-DEF enemy
    is_besieger: bool = False  # Typhon/Rosa: targets heaviest enemy
    ally_splash_radius: float = 0.0  # True spatial AoE splash around primary target (aoesniper/splashcaster/fortress)
    # Ally CC & debuffs applied to enemies
    basic_sluggish_sec: float = 0.0  # Decel Binder (0.8s) / Chain (0.5s) / Gnosis etc.
    skill_sluggish_sec: float = 0.0
    basic_cold_sec: float = 0.0  # Gnosis T1 (1.0s) / Kjera
    skill_cold_sec: float = 0.0
    first_hit_bind_sec: float = 0.0  # Ines T1 (5.0s bind on first hit)
    skill_stun_sec: float = 0.0  # Stun on skill hit (Texas Alt, Ash, Mudrock S2, Typhon, W)
    skill_stun_prob: float = 1.0
    skill_bind_sec: float = 0.0
    skill_levitate_sec: float = 0.0
    shift_push_dist: float = 0.0  # Pusher / Hookmaster route knockback (tiles)
    # Shared enemy debuffs (benefit ALL allies attacking that enemy!)
    range_res_shred_pct: float = 0.0  # Ifrit T1 (-44% RES in range!)
    range_def_shred_flat: float = 0.0
    range_slow_pct: float = 0.0  # Ines T2 (-30%), Saria S3 (-60%)
    skill_range_slow_pct: float = 0.0
    talent_fragile_pct: float = 0.0  # Suzuran T2 (+23% on Sluggish), Gnosis T1 (+27% Cold / +54% Frozen)
    skill_fragile_mult: float = 1.0  # Suzuran S3 (2.0x T2 fragile!)
    skill_arts_fragile_pct: float = 0.0  # Saria S3 (+55% Arts fragile!)
    talent_def_ignore_pct: float = 0.0  # Typhon T1 (up to 50% DEF ignore!), Schwarz
    talent_res_ignore_pct: float = 0.0
    # Ally elemental damage vs enemies (Ritualist Virtuosa / Primal Caster)
    ally_elem_type: str = ""  # "" | "NECROSIS" | "BURN"
    ally_ep_per_hit_ratio: float = 0.0
    ally_ep_aura_ratio: float = 0.0  # Virtuosa T1 (0.10 * ATK/s Necrosis in range!)
    ally_ep_scale: float = 1.0  # Virtuosa T2 (1.22x, S3 2.5x!)
    skill_ep_scale_mult: float = 1.0
    # Ally DoT / bleed / burn on enemies
    skill_enemy_dot_dps: float = 0.0
    skill_enemy_dot_dur: float = 0.0
    # Team & Range Ally Buff Auras (Shining, Nightingale, Suzuran, Horn, Saria)
    range_ally_def_flat: float = 0.0  # Shining T1 (+65 DEF)
    skill_range_ally_def_pct: float = 0.0  # Shining S3 (+100% DEF)
    range_ally_res_flat: float = 0.0  # Nightingale T1 (+17 RES)
    skill_range_ally_res_pct: float = 0.0  # Nightingale S3 (+150% RES)
    skill_range_ally_arts_dodge: float = 0.0  # Nightingale S3 (+25% Arts dodge)
    skill_range_ally_heal_ratio: float = 0.0  # Suzuran S3 (0.20 ATK/s), Saria S3 (0.35 ATK/s)
    squad_prof_atk_pct: float = 0.0  # Horn T1 (+23% ATK to Defenders)
    squad_prof_atk_target: str = ""  # Profession filter (e.g. "TANK")
    squad_prof_sp_aura: float = 0.0  # Suzuran T1 (+0.4 SP/s to Supporters)
    squad_prof_sp_target: str = ""  # e.g. "SUPPORT"
    heal_sp_bonus: float = 0.0  # Saria T2 (+1 SP on heal!)
    # Special talent / passive / on-deploy mechanics
    talent_dmg_threshold: float = 0.0  # Lin T1 glass shield (negates hits <= 200; S3 3x = 600!)
    skill_dmg_threshold_mult: float = 1.0
    talent_reflect_atk_scale: float = 0.0  # Mlynar T2 (0.18 * ATK Arts reflect!)
    talent_revive_once: bool = False  # Horn T2 second-life revive (-50% max HP, +ASPD, +DEF)
    talent_revive_hp_mult: float = 0.5
    talent_revive_aspd: float = 0.0
    talent_revive_def_pct: float = 0.0
    periodic_sp_gain: float = 0.0  # Ifrit T2 (+2 SP every 5.5s!)
    periodic_sp_interval: float = 0.0
    time_stack_interval: float = 0.0  # Saria T1 (+6% ATK / +5% DEF every 20s up to 5)
    time_stack_max: int = 0
    time_stack_atk_pct: float = 0.0
    time_stack_def_pct: float = 0.0
    innate_stealth: bool = False  # Passive stealth/camo
    skill_stealth: bool = False  # Ines S2 / Firewatch S1 stealth during skill
    on_deploy_aoe_atk_scale: float = 0.0  # Texas Alt S2/S3 / Ines S3 instant deploy burst!
    on_deploy_aoe_hits: int = 1
    on_deploy_stun_sec: float = 0.0
    on_deploy_res_shred_pct: float = 0.0
    on_deploy_barrier_ratio: float = 0.0  # Gravel S2 (+250% decaying barrier on deploy)
    on_deploy_def_pct: float = 0.0  # Gravel S1 (+400% decaying DEF on deploy)
    on_deploy_buff_dur: float = 0.0
    free_first_deploy: bool = False  # Ines S3 (0 DP first deploy!)
    # Tile buffs/hazards at placement
    tile_def_mult: float = 1.0
    tile_regen_hps: float = 0.0
    tile_hazard_dps: float = 0.0
    tile_air_atk_mult: float = 1.0
    tile_camouflage: bool = False
    # Live mutable state
    deployed: bool = False
    deploy_order: int = 0
    deploy_count: int = 0
    last_paid_cost: float = 0.0
    deployed_at_sec: float = 0.0
    has_cast_skill: bool = False
    retreat_count: int = 0
    permanently_retired: bool = False
    cooldown_left: float = 0.0
    atk_cd: float = 0.0
    sp: float = 0.0
    skill_left: float = 0.0
    ammo_left: int = 0
    infinite_on: bool = False
    def_debuff_pct: float = 0.0
    def_debuff_left: float = 0.0
    def_debuff_flat: float = 0.0
    def_debuff_flat_left: float = 0.0
    # Elemental damage, Cold/Freeze, ASPD debuff, Burn DoT, & Bind state
    elem_gauge: float = 0.0
    elem_type_active: str = ""
    corrosion_def_loss: float = 0.0
    burn_res_debuff_left: float = 0.0
    necrosis_left: float = 0.0
    cold_left: float = 0.0
    frozen_left: float = 0.0
    aspd_debuff: float = 0.0
    aspd_debuff_left: float = 0.0
    dot_burn_dps: float = 0.0
    dot_burn_left: float = 0.0
    dot_burn_burst: float = 0.0
    bound_by_eid: int = -1
    bind_left: float = 0.0
    bind_dps: float = 0.0
    shield_stacks: int = 0
    shield_timer: float = 0.0
    barrier_hp: float = 0.0
    kill_aspd_stacks: int = 0
    undying_left: float = 0.0
    undying_triggered: bool = False
    skill_invuln_left: float = 0.0
    skill_hp_applied: float = 0.0
    stun_left: float = 0.0
    # Live mutable state for new ally mechanics
    status_res_left: float = 0.0  # Therapist Medic Status Resistance (halves Stun/Cold/Freeze!)
    liberator_charge: float = 0.0  # 0.0 .. 1.0 over 40s off-skill
    doll_left: float = 0.0  # Dollkeeper Substitute active timer (>0 -> 0 block, unhealable, AoE DoT/slow)
    revived_second_life: bool = False  # Horn T2 triggered once per deploy
    mystic_charges: int = 0  # Mystic Caster stored charges (0..3)
    mystic_charge_cd: float = 0.0
    funnel_target_eid: int = -1
    funnel_ramp_hits: int = 0
    merchant_dp_timer: float = 3.0
    periodic_sp_timer: float = 0.0
    time_stacks: int = 0
    time_stack_timer: float = 0.0
    deploy_def_buff_left: float = 0.0
    deploy_def_buff_total: float = 0.0
    first_hit_eids: set[int] = field(default_factory=set)
    is_stage_helper: bool = False
    blocked_enemy_ids: list[int] = field(default_factory=list)
    # Multi-charge, AUTO/MANUAL skill type, remaining 12 sub-professions, tile blackboards & frontswing
    skill_type: str = "MANUAL"  # "MANUAL" | "AUTO" | "PASSIVE"
    max_charges: int = 1
    is_incantation_medic: bool = False  # Deals Arts dmg & heals lowest-HP ally in range for 50% of dmg!
    is_abjurer: bool = False  # blessing: heals on skill + 15% Sanctuary DR for allies <40% HP
    is_duelist: bool = False  # SP only recovers while blocking an enemy
    is_hunter: bool = False  # Ammo-based basic attacks; reloads +1 ammo per BAT when idle
    hunter_ammo_max: int = 8
    hunter_ammo: int = 8
    is_loopshooter: bool = False  # Boomerang travel-time scaling (faster vs close targets)
    is_crusher: bool = False
    is_primal_melee: bool = False  # primprotector / primguard
    is_skywalker: bool = False
    is_soulcaster: bool = False
    is_alchemist: bool = False
    is_craftsman: bool = False
    skill_sleep_sec: float = 0.0
    skill_fear_sec: float = 0.0
    tile_volcano_dmg: float = 0.0
    tile_volcano_cd: float = 0.0
    tile_volcano_timer: float = 0.0
    tile_aspd_bonus: float = 0.0
    tile_atk_mult: float = 1.0
    tile_regen_pct_per_sec: float = 0.0
    frontswing_sec: float = 0.0
    was_engaging: bool = False
    unlock_at_sec: float = 0.0
    # Authentic Arknights Shift (Forced Movement) mechanics
    shift_mode: str = ""  # "" | "PUSH" | "PUSH_RADIAL" | "PULL"
    shift_force_level: int = -99  # Exact Force Level from skill_table blackboard (0..3)
    shift_on_cast_instant: bool = False  # Instant AoE/multi-target shift on skill cast (Shaw S2, Weedy S3, Rope S2...)
    shift_on_deploy: bool = False  # On-deploy radial shift (Phantom S3)
    shift_wall_stun_sec: float = 0.0  # Wall/highland collision stun (Enforcer S1/S2)
    shift_move_true_dmg_per_tile: float = 0.0  # Distance-moved True DMG (Weedy S3: 1200 True / tile)
    shift_move_true_dmg_dur: float = 0.0
    shift_global_weightless: bool = False  # Global -1 enemy weight during skill (Angelina S3)
    tile_force_bonus: int = 0  # +1 Force on `tile_bigforce`
    shift_race_force_bonus: int = 0  # +1 Force vs Infected Creatures (Snowsant T1)

    def current_deploy_cost(self) -> float:
        """Authentic Arknights redeploy cost scaling: 1.0x -> 1.5x -> 2.0x (tokens & no-inflation talents stay flat)."""
        if self.free_first_deploy and self.deploy_count == 0:
            return 0.0
        if self.is_token or self.deploy_count <= 0 or self.no_redeploy_cost_inflation:
            return self.deploy_cost
        if self.deploy_count == 1:
            return float(int(math.floor(self.deploy_cost * 1.5)))
        return float(int(self.deploy_cost * 2.0))

    def retreat_refund_dp(self) -> float:
        """DP refunded on voluntary tactical retreat (50% normal, 100% Charger vanguard)."""
        if self.is_trap or self.last_paid_cost <= 0.0:
            return 0.0
        return float(int(math.floor(self.last_paid_cost * self.retreat_refund_ratio)))


@dataclass
class _EnemyUnit:
    eid: int
    spec: StageEnemyEntry
    route: SimRoute
    col: float
    row: float
    hp: float
    max_hp: float
    wave_idx: int = 0
    step_idx: int = 0
    wait_left: float = 0.0
    wait_until_play_time: float = 0.0
    invisible: bool = False
    alive: bool = True
    leaked: bool = False
    blocked_by_uid: int = -1
    atk_cd: float = 0.0
    revived_once: bool = False
    revive_invuln: float = 0.0
    revive_invuln_total: float = 0.0
    silenced_left: float = 0.0
    slow_left: float = 0.0
    # Authentic Ally-to-Enemy CC, Shared Debuffs, DoT & Elemental Gauge
    stun_left: float = 0.0
    bind_left: float = 0.0
    sluggish_left: float = 0.0  # -80% move speed!
    cold_left: float = 0.0
    frozen_left: float = 0.0  # Stopped + cannot attack + -15 RES!
    levitate_left: float = 0.0
    sleep_left: float = 0.0  # Stopped + cannot attack + wakes on damage (unless sleep_immune)
    fear_left: float = 0.0  # Unblockable retreat/halt (unless feared_immune)
    # Authentic Shift / Unbalance 2D sliding kinematics & Weedy S3 distance-moved True DMG
    unbalance_left: float = 0.0
    shift_vx: float = 0.0
    shift_vy: float = 0.0
    shift_is_pull: bool = False
    shift_rem_dist: float = 0.0
    shift_wall_stun_sec: float = 0.0
    shift_source_label: str = ""
    pit_killed: bool = False
    move_true_dmg_per_tile: float = 0.0
    move_true_dmg_left: float = 0.0
    def_shred_flat: float = 0.0
    def_shred_pct: float = 0.0
    res_shred_flat: float = 0.0
    res_shred_pct: float = 0.0
    shred_left: float = 0.0
    fragile_pct: float = 0.0
    arts_fragile_pct: float = 0.0
    fragile_left: float = 0.0
    dot_dps: float = 0.0
    dot_left: float = 0.0
    elem_gauge: float = 0.0
    elem_type_active: str = ""
    necrosis_left: float = 0.0  # 800 Elemental DPS + -50% enemy ATK for 15s!
    burn_res_debuff_left: float = 0.0  # -20 enemy RES for 10s!
    aoe_skill_cd: float = 0.0
    power_skill_cd: float = 0.0
    dot_skill_cd: float = 0.0
    heal_skill_cd: float = 0.0
    bind_cd: float = 0.0
    summon_cd: float = 0.0
    summon_casts: int = 0
    shield_stacks: int = 0
    shield_refresh_cd: float = 0.0
    firing_halt_left: float = 0.0
    barrier_hp: float = 0.0
    blink_cd: float = 0.0
    stun_cd: float = 0.0
    charge_time: float = 0.0
    is_spawned_child: bool = False

    @property
    def remaining_steps(self) -> float:
        """Exact continuous Euclidean remaining distance along route to defense goal."""
        n = len(self.route.steps)
        if self.step_idx >= n - 1:
            return 0.0
        nxt = self.route.steps[self.step_idx + 1]
        cur_seg = 0.0 if nxt.teleport_jump else math.hypot(nxt.col - self.col, nxt.row - self.row)
        tail = (
            self.route.cum_dist_from_end[self.step_idx + 1]
            if len(self.route.cum_dist_from_end) == n
            else float(max(0, n - 2 - self.step_idx))
        )
        return max(0.0, cur_seg + tail)


@dataclass
class _BattleDevice:
    """Live battlefield gimmick device parsed from `predefines.tokenInsts` (Ballista, Mine, Gramophone, Blizzard, etc.)."""

    device_id: str
    alias: str
    row: int
    col: int
    direction: int  # 0=RIGHT, 1=DOWN, 2=LEFT, 3=UP
    level: int = 1
    active: bool = True
    unlock_at_sec: float = 0.0
    cd_left: float = 0.0
    triggered: bool = False
    charge: float = 0.0
    blackboard: dict[str, float] = field(default_factory=dict)


def _calc_damage(atk: float, dmg_type: str, target_def: float, target_res: float) -> float:
    if dmg_type == "TRUE":
        return max(0.0, atk)
    if dmg_type == "ARTS":
        return max(atk * 0.05, atk * (1.0 - min(95.0, max(0.0, target_res)) / 100.0))
    return max(atk * 0.05, atk - max(0.0, target_def))


# Cached game-table lookups for exact skill level (Lv.1..10), phase talents, potentials, and modules
_SKILL_TABLE_CACHE: dict[str, Any] | None = None
_CHAR_TABLE_CACHE: dict[str, Any] | None = None
_BATTLE_EQUIP_CACHE: dict[str, Any] | None = None


def _load_excel_json_cached(filename: str) -> dict[str, Any]:
    for lang in ("kr", "en", "cn"):
        p = DATA_DIR / lang / "gamedata" / "excel" / filename
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                return data if isinstance(data, dict) else {}
            except Exception:
                return {}
    return {}


def _lookup_skill_level_data(skill_id: str, skill_level: int) -> dict[str, Any] | None:
    """Return exact `levels[skill_level - 1]` dict from `skill_table.json` if available."""
    global _SKILL_TABLE_CACHE
    if _SKILL_TABLE_CACHE is None:
        _SKILL_TABLE_CACHE = _load_excel_json_cached("skill_table.json")
    entry = _SKILL_TABLE_CACHE.get(skill_id)
    if not isinstance(entry, dict):
        return None
    levels = entry.get("levels")
    if not isinstance(levels, list) or not levels:
        return None
    idx = max(0, min(len(levels) - 1, int(skill_level) - 1))
    lv = levels[idx]
    return lv if isinstance(lv, dict) else None


def _lookup_char_table_data(char_id: str) -> dict[str, Any] | None:
    """Return raw `character_table.json` entry for exact phase talents & potential bonuses."""
    global _CHAR_TABLE_CACHE
    if _CHAR_TABLE_CACHE is None:
        _CHAR_TABLE_CACHE = _load_excel_json_cached("character_table.json")
    entry = _CHAR_TABLE_CACHE.get(char_id)
    return entry if isinstance(entry, dict) else None


def _parse_phase_int(val: Any) -> int:
    if isinstance(val, int):
        return max(0, min(2, val))
    s = str(val or "PHASE_0").upper()
    if s.endswith("2"):
        return 2
    if s.endswith("1"):
        return 1
    return 0


def _lookup_potential_bonuses(char_id: str, potential_rank: int) -> dict[str, float]:
    """Sum exact `attributeModifiers` from `potentialRanks[0:potential_rank]` in `character_table.json`."""
    bonuses: dict[str, float] = {}
    if potential_rank <= 0:
        return bonuses
    ct = _lookup_char_table_data(char_id)
    if ct is None:
        return bonuses
    ranks = ct.get("potentialRanks") or []
    for pr in ranks[: max(0, min(5, int(potential_rank)))]:
        if not isinstance(pr, dict):
            continue
        buff = pr.get("buff") or {}
        attrs = buff.get("attributes") or {}
        for mod in attrs.get("attributeModifiers") or []:
            if not isinstance(mod, dict):
                continue
            atype = str(mod.get("attributeType") or "").upper()
            try:
                val = float(mod.get("value") or 0.0)
            except (TypeError, ValueError):
                continue
            if atype and val != 0.0:
                bonuses[atype] = bonuses.get(atype, 0.0) + val
    return bonuses


def _lookup_module_attr_bonuses(equip_id: str, equip_level: int) -> dict[str, float]:
    """Return exact `attributeBlackboard` bonuses for `(equip_id, equip_level)` from `battle_equip_table.json`."""
    global _BATTLE_EQUIP_CACHE
    bonuses: dict[str, float] = {}
    if not equip_id or equip_level <= 0:
        return bonuses
    if _BATTLE_EQUIP_CACHE is None:
        _BATTLE_EQUIP_CACHE = _load_excel_json_cached("battle_equip_table.json")
    eq = _BATTLE_EQUIP_CACHE.get(equip_id)
    if not isinstance(eq, dict):
        return bonuses
    chosen_phase: dict[str, Any] | None = None
    for ph in eq.get("phases") or []:
        if not isinstance(ph, dict):
            continue
        lv = int(ph.get("equipLevel") or 0)
        if lv <= equip_level and (chosen_phase is None or lv > int(chosen_phase.get("equipLevel") or 0)):
            chosen_phase = ph
    if chosen_phase is None:
        return bonuses
    for item in chosen_phase.get("attributeBlackboard") or []:
        if isinstance(item, dict) and item.get("key") is not None and item.get("value") is not None:
            try:
                bonuses[str(item["key"])] = float(item["value"])
            except (TypeError, ValueError):
                pass
    return bonuses


def _resolve_phase_talents(
    op: OperatorStats,
    phase: int,
    level: int,
    potential_rank: int,
) -> list[Any]:
    """Return exact unlocked talent descriptions & blackboards for `(phase, level, potential_rank)`."""
    from src.models import TalentSummary

    ct = _lookup_char_table_data(op.char_id)
    if ct is not None and isinstance(ct.get("talents"), list):
        resolved: list[TalentSummary] = []
        for idx_t, tal in enumerate(ct.get("talents") or []):
            if not isinstance(tal, dict):
                continue
            best_cand: dict[str, Any] | None = None
            best_key = (-1, -1, -1)
            for cand in tal.get("candidates") or []:
                if not isinstance(cand, dict) or cand.get("isHideTalent"):
                    continue
                uc = cand.get("unlockCondition") or {}
                req_p = _parse_phase_int(uc.get("phase"))
                req_lv = int(uc.get("level") or 1)
                req_pot = int(cand.get("requiredPotentialRank") or 0)
                if phase < req_p or (phase == req_p and level < req_lv) or potential_rank < req_pot:
                    continue
                ckey = (req_p, req_lv, req_pot)
                if ckey >= best_key:
                    best_key = ckey
                    best_cand = cand
            if best_cand is None:
                continue
            desc = re.sub(r"<[^>]+>", "", str(best_cand.get("description") or "")).strip()
            bb: dict[str, float] = {}
            for item in best_cand.get("blackboard") or []:
                if isinstance(item, dict) and item.get("key") is not None and item.get("value") is not None:
                    try:
                        bb[str(item["key"])] = float(item["value"])
                    except (TypeError, ValueError):
                        pass
            if not desc and not bb:
                continue
            resolved.append(
                TalentSummary(
                    name=str(best_cand.get("name") or f"재능 {idx_t + 1}"),
                    description=desc,
                    blackboard=bb,
                )
            )
        return resolved
    # Fallback when character_table.json is absent: gate by phase
    if phase >= 1 or (op.max_phase == 0 and (op.rarity <= 1 or level >= 30)):
        return [t for t in op.talents if int(getattr(t, "unlock_phase", 1)) <= phase]
    return []


def _lookup_module_part_overrides(
    equip_id: str,
    equip_level: int,
    phase: int,
    level: int,
    potential_rank: int,
) -> tuple[list[Any], dict[str, float], str]:
    """Extract module `parts` (`TRAIT` & `TALENT` overrides) from `battle_equip_table.json`."""
    from src.models import TalentSummary

    global _BATTLE_EQUIP_CACHE
    extra_talents: list[TalentSummary] = []
    trait_bb_add: dict[str, float] = {}
    trait_desc_add: list[str] = []
    if not equip_id or equip_level <= 0:
        return extra_talents, trait_bb_add, ""
    if _BATTLE_EQUIP_CACHE is None:
        _BATTLE_EQUIP_CACHE = _load_excel_json_cached("battle_equip_table.json")
    eq = _BATTLE_EQUIP_CACHE.get(equip_id)
    if not isinstance(eq, dict):
        return extra_talents, trait_bb_add, ""
    chosen_phase: dict[str, Any] | None = None
    for ph in eq.get("phases") or []:
        if not isinstance(ph, dict):
            continue
        lv = int(ph.get("equipLevel") or 0)
        if lv <= equip_level and (chosen_phase is None or lv > int(chosen_phase.get("equipLevel") or 0)):
            chosen_phase = ph
    if chosen_phase is None:
        return extra_talents, trait_bb_add, ""

    for pt in chosen_phase.get("parts") or []:
        if not isinstance(pt, dict):
            continue
        tr_bundle = pt.get("overrideTraitDataBundle") or {}
        if isinstance(tr_bundle, dict) and tr_bundle.get("candidates"):
            best_c = None
            best_k = (-1, -1, -1)
            for c in tr_bundle["candidates"]:
                if not isinstance(c, dict):
                    continue
                uc = c.get("unlockCondition") or {}
                rp, rlv, rpot = _parse_phase_int(uc.get("phase")), int(uc.get("level") or 1), int(c.get("requiredPotentialRank") or 0)
                if phase < rp or (phase == rp and level < rlv) or potential_rank < rpot:
                    continue
                if (rp, rlv, rpot) >= best_k:
                    best_k = (rp, rlv, rpot)
                    best_c = c
            if best_c is not None:
                add_d = re.sub(r"<[^>]+>", "", str(best_c.get("additionalDescription") or best_c.get("overrideDescripton") or "")).strip()
                if add_d:
                    trait_desc_add.append(add_d)
                for b in best_c.get("blackboard") or []:
                    if isinstance(b, dict) and b.get("key") is not None and b.get("value") is not None:
                        try:
                            trait_bb_add[str(b["key"])] = float(b["value"])
                        except (TypeError, ValueError):
                            pass

        tal_bundle = pt.get("addOrOverrideTalentDataBundle") or {}
        if isinstance(tal_bundle, dict) and tal_bundle.get("candidates"):
            best_c = None
            best_k = (-1, -1, -1)
            for c in tal_bundle["candidates"]:
                if not isinstance(c, dict):
                    continue
                uc = c.get("unlockCondition") or {}
                rp, rlv, rpot = _parse_phase_int(uc.get("phase")), int(uc.get("level") or 1), int(c.get("requiredPotentialRank") or 0)
                if phase < rp or (phase == rp and level < rlv) or potential_rank < rpot:
                    continue
                if (rp, rlv, rpot) >= best_k:
                    best_k = (rp, rlv, rpot)
                    best_c = c
            if best_c is not None:
                udesc = re.sub(r"<[^>]+>", "", str(best_c.get("upgradeDescription") or best_c.get("description") or "")).strip()
                ubb: dict[str, float] = {}
                for b in best_c.get("blackboard") or []:
                    if isinstance(b, dict) and b.get("key") is not None and b.get("value") is not None:
                        try:
                            ubb[str(b["key"])] = float(b["value"])
                        except (TypeError, ValueError):
                            pass
                if udesc or ubb:
                    extra_talents.append(
                        TalentSummary(
                            name=str(best_c.get("name") or f"모듈강화({equip_id})"),
                            description=udesc or " ".join(trait_desc_add),
                            blackboard=ubb,
                        )
                    )
    return extra_talents, trait_bb_add, " ".join(trait_desc_add)


def _build_ally_unit(
    uid: int,
    hint: TilePlacementHint,
    stage: StageProfile,
    roster: UserRoster | None,
) -> _AllyUnit:
    lo = hint.loadout
    op = lo.operator
    f = lo.features
    cell = stage.tile_grid[hint.row][hint.col]
    tk = cell.tile_key
    tbb_cell = cell.blackboard or {}

    # Exact tile blackboard parsing (healing %, volcano periodic damage/CD, corrosion DEF, gazebo ASPD/air ATK, toxic, yinyang, deepsea)
    tile_def_m = 1.25 if tk == "tile_defup" else (
        max(0.25, 1.0 + float(tbb_cell.get("def", -0.25)))
        if tk in ("tile_corrosion", "tile_corrosion_2", "tile_defbreak") and float(tbb_cell.get("def", -0.25)) < 0.0 and abs(float(tbb_cell.get("def", -0.25))) <= 1.0
        else (0.75 if tk in ("tile_corrosion", "tile_corrosion_2", "tile_defbreak") else 1.0)
    )
    tile_regen_pct = float(tbb_cell.get("HP_RECOVERY_PER_SEC_BY_MAX_HP_RATIO", 0.0)) if tk == "tile_healing" else 0.0
    tile_regen = 0.0 if tile_regen_pct > 0.0 else (45.0 if tk == "tile_healing" else 0.0)
    tile_volc_dmg = float(tbb_cell.get("damage", 0.0)) if tk in ("tile_volcano", "tile_volspread") else 0.0
    tile_volc_cd = (
        0.5 * (float(tbb_cell.get("cd_min", 10.0)) + float(tbb_cell.get("cd_max", 10.0)))
        if tile_volc_dmg > 0.0
        else 0.0
    )
    if tk in ("tile_toxic", "tile_toxichill", "tile_toxicroad", "tile_toxicwall"):
        tile_haz = max(15.0, float(tbb_cell.get("damage", 40.0)))
    elif tile_volc_dmg > 0.0:
        tile_haz = 0.0  # Handled via periodic volcanic eruption burst instead of flat DoT!
    elif tk in HAZARD_TILE_KEYS and tk not in ("tile_corrosion", "tile_corrosion_2", "tile_defbreak", "tile_mire", "tile_quicksand"):
        tile_haz = 35.0
    else:
        tile_haz = 0.0
    tile_air_m = (
        max(1.0, float(tbb_cell.get("atk_scale", 1.20)))
        if tk == "tile_gazebo"
        else 1.0
    )
    tile_aspd_b = float(tbb_cell.get("attack_speed", 0.0)) if tk == "tile_gazebo" else (
        -30.0 if tk in ("tile_deepwater", "tile_deepsea") else 0.0
    )
    tile_atk_m = 1.0
    if tk in ("tile_yinyang_road", "tile_yinyang_wall"):
        yy_s = float(tbb_cell.get("buff_yinyang[same].atk_scale", 0.0))
        if yy_s > 0.5:
            tile_atk_m = yy_s
    tile_camo = tk in CAMOUFLAGE_TILE_KEYS

    if hint.is_token:
        tok = op.token_for_skill(lo.skill_slot)
        assert tok is not None
        is_trap = tok.kind == "TRAP"
        is_tactician_tok = op.sub_profession_id == "tactician"
        hp = float(max(200, tok.max_hp)) if not is_trap else 99999.0
        atk = float(tok.atk)
        if is_trap and lo.skill is not None:
            # Trap detonation scales from operator ATK & skill multiplier
            cyc = evaluate_loadout_cycle(op, skill_slot=lo.skill_slot, enemy_def=0.0, enemy_res=0.0)
            atk = max(atk, cyc.active.active_atk_per_hit * 1.15)
        dmg_t = "ARTS" if tok.damage_type == "ARTS" else ("TRUE" if tok.damage_type == "TRUE" else "PHYSICAL")
        is_mon3tr = "mon3tr" in tok.name.lower() or op.char_id == "char_003_kalts"
        can_rev = "촬영" in tok.name or "lens" in tok.token_id.lower()
        tok_cost = 0.0 if is_tactician_tok else float(max(0, tok.cost))
        return _AllyUnit(
            uid=uid,
            hint=hint,
            label=hint.token_name or tok.name,
            is_token=True,
            uses_deploy_limit=hint.uses_deploy_limit,
            deploy_cost=tok_cost,
            max_hp=hp,
            hp=hp,
            base_atk=atk,
            active_atk=atk,
            base_def=float(tok.defense),
            active_def=float(tok.defense),
            res=float(tok.magic_resistance),
            base_bat=max(0.4, float(tok.base_attack_time)),
            active_bat=max(0.4, float(tok.base_attack_time)),
            base_block=int(tok.block_cnt),
            active_block=int(tok.block_cnt),
            base_targets=3 if tok.is_aoe else 1,
            active_targets=3 if tok.is_aoe else 1,
            hit_count=1,
            damage_type=dmg_t,
            active_damage_type=dmg_t,
            is_pure_heal=False,
            is_hybrid_heal=False,
            is_ranged=(tok.position == "RANGED"),
            ground_only=(tok.position == "MELEE" and tok.range_tiles <= 2 and not tok.is_aoe),
            air_priority=False,
            can_stealth_reveal=can_rev,
            can_silence=False,
            can_shift=False,
            dp_gen_amount=0.0,
            self_hps=0.0,
            respawn_time=float(tok.respawn_time) if tok.respawn_time and tok.respawn_time > 0 else (5.0 if is_trap else 20.0),
            taunt=int(tok.taunt_level),
            sp_cost=0.0,
            init_sp=0.0,
            duration=0.0,
            is_infinite=False,
            is_power_strike=False,
            is_trap=is_trap,
            trap_stock=3 if is_trap else 0,
            base_cells=frozenset(hint.base_range_cells or ((hint.row, hint.col),)),
            skill_cells=frozenset(hint.skill_range_cells or hint.base_range_cells or ((hint.row, hint.col),)),
            requires_owner_range=is_mon3tr,
            is_mon3tr=is_mon3tr,
            tile_def_mult=tile_def_m,
            tile_regen_hps=tile_regen,
            tile_hazard_dps=0.0 if is_trap else tile_haz,
            tile_air_atk_mult=tile_air_m,
            tile_camouflage=tile_camo,
        )

    spec = resolve_operator_spec(op, roster)
    cyc = evaluate_loadout_cycle(op, skill_slot=lo.skill_slot, enemy_def=0.0, enemy_res=0.0)
    inact = cyc.inactive
    act = cyc.active
    no_skill_forced = (spec.skill_slot_override == 0)
    sk = None if no_skill_forced else lo.skill

    use_exact_phase_stats = bool(
        op.phases
        and (
            spec.phase < op.max_phase
            or spec.level < op.max_level
            or spec.favor_percent != 100
            or spec.skill_level is not None
            or spec.potential_rank > 0
            or spec.equip_level > 0
            or no_skill_forced
        )
    )
    eff_cost = float(op.cost)
    eff_base_blk = int(round(f["inactive_block"]))
    eff_respawn = max(1.0, float(op.respawn_time))

    if use_exact_phase_stats:
        cur_st = op.stats_at(spec.phase, spec.level, spec.favor_percent)
        # Authentic Arknights Unity Mathf.RoundToInt integer stats (prevents fractional breakpoints like 306.33 vs 306!)
        hp = max(300.0, float(round(float(cur_st["hp"]))))
        b_atk = max(50.0, float(round(float(cur_st["atk"]))))
        b_def = float(round(float(cur_st["defense"])))
        res = float(round(float(cur_st["magic_resistance"])))
        b_bat = max(0.35, float(cur_st["base_attack_time"]))
        eff_cost = float(cur_st["cost"])
        eff_base_blk = int(round(cur_st["block_cnt"]))
        eff_respawn = max(1.0, float(cur_st["respawn_time"]))

        # Apply exact Potential Rank (Pot 2..6) stat modifiers from character_table.json
        pot_aspd = 0.0
        if spec.potential_rank > 0:
            pbon = _lookup_potential_bonuses(op.char_id, spec.potential_rank)
            hp = max(300.0, hp + pbon.get("MAX_HP", 0.0))
            b_atk = max(50.0, b_atk + pbon.get("ATK", 0.0))
            b_def = max(0.0, b_def + pbon.get("DEF", 0.0))
            res = max(0.0, res + pbon.get("MAGIC_RESISTANCE", 0.0))
            eff_cost = max(0.0, eff_cost + pbon.get("COST", 0.0))
            eff_respawn = max(1.0, eff_respawn + pbon.get("RESPAWN_TIME", 0.0))
            pot_aspd += pbon.get("ATTACK_SPEED", 0.0)

        # Apply exact fixed Module (uniEquipIds) attribute bonuses from battle_equip_table.json
        if spec.equip_id and spec.equip_level > 0:
            ebon = _lookup_module_attr_bonuses(spec.equip_id, spec.equip_level)
            hp = max(300.0, hp + ebon.get("max_hp", 0.0))
            b_atk = max(50.0, b_atk + ebon.get("atk", 0.0))
            b_def = max(0.0, b_def + ebon.get("def", 0.0))
            res = max(0.0, res + ebon.get("magic_resistance", 0.0))
            eff_cost = max(0.0, eff_cost + ebon.get("cost", 0.0))
            eff_base_blk = max(0, eff_base_blk + int(round(ebon.get("block_cnt", 0.0))))
            eff_respawn = max(1.0, eff_respawn + ebon.get("respawn_time", 0.0))
            pot_aspd += ebon.get("attack_speed", 0.0)

        if abs(pot_aspd) > 1e-6:
            b_bat = max(0.25, b_bat / max(0.2, 1.0 + pot_aspd / 100.0))

        if no_skill_forced:
            a_atk = b_atk
            a_def = b_def
            a_bat = b_bat
        else:
            atk_ratio = float(act.active_atk_per_hit) / max(1.0, float(inact.inactive_atk))
            def_ratio = float(act.active_def) / max(1.0, float(inact.inactive_def)) if float(inact.inactive_def) > 1.0 else 1.0
            a_atk = max(b_atk * 0.5, b_atk * atk_ratio)
            a_def = b_def * def_ratio
            a_bat = max(0.25, float(act.active_interval) * (b_bat / max(0.35, float(inact.inactive_interval))))
    else:
        hp = max(300.0, float(inact.inactive_hp) * spec.hp_scale)
        b_atk = max(50.0, float(inact.inactive_atk) * spec.atk_scale)
        a_atk = max(b_atk * 0.5, float(act.active_atk_per_hit) * spec.atk_scale)
        b_def = float(inact.inactive_def) * spec.def_scale
        a_def = float(act.active_def) * spec.def_scale
        res = float(max(act.active_res, op.effective_magic_resistance))
        b_bat = max(0.35, float(inact.inactive_interval))
        a_bat = max(0.25, float(act.active_interval))

    b_dmg = op.basic_damage_type
    a_dmg = b_dmg if no_skill_forced else act.damage_type
    is_pure_heal = (b_dmg == "HEAL") and (a_dmg == "HEAL")
    is_hybrid_heal = (not is_pure_heal) and (f["hybrid_healer"] >= 0.5 or a_dmg == "HEAL" or b_dmg == "HEAL")

    # Estimate Vanguard DP generation per skill cast (only when the skill itself actually generates DP!)
    dp_gen = 0.0
    has_dp_skill = False
    if f["cap_dp_gen"] >= 0.5 and sk is not None:
        sdesc_dp = sk.description or ""
        bb = sk.blackboard
        has_dp_skill = (
            op.sub_profession_id == "bearer"
            or "코스트" in sdesc_dp
            or ("cost" in bb and float(bb.get("cost") or 0.0) > 0.0)
        )
        if has_dp_skill:
            dp_gen = float(bb.get("value") or bb.get("cost") or (14.0 if op.sub_profession_id == "bearer" else 9.0))
            dp_gen = max(4.0, min(22.0, dp_gen))

    # Gate talents & blackboards accurately by (phase, level, potential_rank) + merge fixed Module `parts` overrides!
    mod_trait_bb: dict[str, float] = {}
    mod_trait_desc = ""
    if use_exact_phase_stats:
        active_talents = _resolve_phase_talents(op, spec.phase, spec.level, spec.potential_rank)
        if spec.equip_id and spec.equip_level > 0:
            m_tals, mod_trait_bb, mod_trait_desc = _lookup_module_part_overrides(
                spec.equip_id, spec.equip_level, spec.phase, spec.level, spec.potential_rank
            )
            active_talents = active_talents + m_tals
        # Apply unconditional passive stat talents (ATK / HP / DEF / ASPD / RES) for phase-exact units!
        tal_aspd_add = 0.0
        for tal_p in active_talents:
            td_p = tal_p.description or ""
            tbb_p = tal_p.blackboard or {}
            if any(
                kw in td_p
                for kw in (
                    "적", "범위 내", "편성", "배치 후", "스택", "중첩", "처치", "저지", "스킬",
                    "HP가", "초마다", "대역", "확률", "공격 시", "피격", "소환",
                )
            ):
                continue
            if 0.0 < float(tbb_p.get("atk", 0.0)) <= 0.35 and "공격력" in td_p:
                b_atk = round(b_atk * (1.0 + float(tbb_p["atk"])))
                a_atk = round(a_atk * (1.0 + float(tbb_p["atk"])))
            if 0.0 < float(tbb_p.get("max_hp", 0.0)) <= 0.35 and "HP" in td_p:
                hp = round(hp * (1.0 + float(tbb_p["max_hp"])))
            if 0.0 < float(tbb_p.get("def", 0.0)) <= 0.40 and "방어력" in td_p:
                b_def = round(b_def * (1.0 + float(tbb_p["def"])))
                a_def = round(a_def * (1.0 + float(tbb_p["def"])))
            if 0.0 < float(tbb_p.get("attack_speed", 0.0)) <= 30.0 and "공격 속도" in td_p:
                tal_aspd_add += float(tbb_p["attack_speed"])
            if 0.0 < float(tbb_p.get("magic_resistance", 0.0)) <= 30.0 and "마법 저항" in td_p:
                res = min(95.0, res + float(tbb_p["magic_resistance"]))
        if tal_aspd_add > 0.0:
            b_bat = max(0.25, b_bat / (1.0 + tal_aspd_add / 100.0))
            a_bat = max(0.25, a_bat / (1.0 + tal_aspd_add / 100.0))
    else:
        active_talents = list(op.talents)
    kit_txt = (sk.description if sk else "") + " " + " ".join(t.description for t in active_talents) + " " + mod_trait_desc
    can_sil = ("특수 능력 무효화" in kit_txt) or ("침묵" in kit_txt)

    sp_cost = float(sk.sp_cost) if sk is not None else 0.0
    init_sp = float(sk.init_sp) if sk is not None else 0.0
    sp_type = str(sk.sp_type) if sk is not None else "INCREASE_WITH_TIME"
    eff_skill_type = "MANUAL"
    eff_max_charges = 1
    if sk is not None:
        sk_lv_probe = _lookup_skill_level_data(sk.skill_id, spec.skill_level if spec.skill_level is not None else 10)
        if sk_lv_probe is not None:
            st_raw = str(sk_lv_probe.get("skillType") or "MANUAL").upper()
            if st_raw in ("AUTO", "MANUAL", "PASSIVE"):
                eff_skill_type = st_raw
            mct = int((sk_lv_probe.get("spData") or {}).get("maxChargeTime") or 1)
            if mct >= 2:
                eff_max_charges = min(5, mct)
    is_ammo_sk = bool(sk is not None and sk.is_ammo and sk.ammo_count > 0)
    ammo_max = int(sk.ammo_count) if is_ammo_sk and sk is not None else 0
    dur = 0.0 if is_ammo_sk else (float(sk.duration) if sk is not None and sk.duration > 0 else 0.0)
    is_inf = bool(sk and sk.is_infinite and not is_ammo_sk)
    is_ps = (not no_skill_forced) and cyc.archetype == "POWER_STRIKE" and not is_ammo_sk
    eff_base_targets = (
        max(1, eff_base_blk)
        if op.sub_profession_id in ("centurion", "reaper")
        else max(1, int(inact.inactive_max_targets))
    )
    eff_active_targets = eff_base_targets if no_skill_forced else max(1, int(act.max_targets))
    eff_hit_count = 1 if no_skill_forced else max(1, int(act.hit_count))
    bb_lv_override: dict[str, float] | None = None

    # Apply exact `skill_table.json` level override (e.g. Lv.1..7 on predefined tutorial/story stages!)
    if spec.skill_level is not None and sk is not None:
        lv_data = _lookup_skill_level_data(sk.skill_id, spec.skill_level)
        if lv_data is not None:
            sp_d = lv_data.get("spData") or {}
            if "spCost" in sp_d:
                sp_cost = float(sp_d["spCost"])
            if "initSp" in sp_d:
                init_sp = float(sp_d["initSp"])
            lv_dur = float(lv_data.get("duration") or 0.0)
            if not is_ammo_sk:
                dur = lv_dur if lv_dur > 0.0 else 0.0
            bb_lv: dict[str, float] = {}
            for item in lv_data.get("blackboard") or []:
                if isinstance(item, dict) and item.get("key") is not None and item.get("value") is not None:
                    try:
                        bb_lv[str(item["key"])] = float(item["value"])
                    except (TypeError, ValueError):
                        pass
            bb_lv_override = bb_lv
            atk_pct = float(bb_lv.get("atk", 0.0))
            if is_pure_heal:
                heal_sc = float(bb_lv.get("heal_scale", 1.0))
                if heal_sc <= 0.0:
                    heal_sc = 1.0
                elif heal_sc < 1.0:
                    # HoT skills like Gavial S1 store per-second heal_scale (e.g. 0.26/s for 4s) on top of 100% direct heal
                    hot_dur = float(bb_lv.get("duration", 0.0))
                    heal_sc = (1.0 + heal_sc * min(4.0, hot_dur)) if ("초당" in (sk.description or "") and hot_dur > 0.0) else 1.0
                a_atk = max(b_atk * 0.5, b_atk * (1.0 + max(-0.5, atk_pct)) * heal_sc)
            else:
                atk_sc_raw = float(bb_lv.get("attack@atk_scale", 0.0))
                if atk_sc_raw <= 0.0:
                    atk_sc_raw = float(bb_lv.get("atk_scale", 1.0))
                atk_sc = atk_sc_raw if atk_sc_raw > 0.0 else 1.0
                lib_m = (1.0 + 2.0 * max(1.0, float(bb_lv.get("trait_up", 1.0)))) if op.sub_profession_id == "librator" else 1.0
                a_atk = max(b_atk * 0.5, b_atk * lib_m * (1.0 + max(-0.5, atk_pct)) * atk_sc)
            def_pct = float(bb_lv.get("def", 0.0))
            a_def = max(0.0, b_def * (1.0 + max(-0.8, def_pct)))
            aspd_add = float(bb_lv.get("attack_speed", 0.0))
            bat_add = float(bb_lv.get("base_attack_time", 0.0))
            a_bat = max(0.25, (b_bat + bat_add) / max(0.2, 1.0 + aspd_add / 100.0))
            lv_max_t = int(round(float(bb_lv.get("attack@max_target") or bb_lv.get("max_target") or 0.0)))
            if lv_max_t >= 1:
                eff_active_targets = lv_max_t
            lv_hits = int(round(float(bb_lv.get("attack@times") or bb_lv.get("times") or 0.0)))
            if lv_hits >= 1:
                eff_hit_count = lv_hits
            if is_ammo_sk:
                lv_ammo = int(round(float(bb_lv.get("bullet") or bb_lv.get("ammo") or 0.0)))
                if lv_ammo >= 1:
                    ammo_max = lv_ammo
            if has_dp_skill:
                lv_dp = float(bb_lv.get("value") or bb_lv.get("cost") or dp_gen)
                dp_gen = max(4.0, min(22.0, lv_dp))

    # --- Data-driven extraction of Sub-Profession Traits, Talents (blackboard), and Skill Modifiers ---
    subp = op.sub_profession_id or ""
    prof = op.profession or ""
    trait_desc = getattr(op, "trait_description", "") or ""
    cannot_be_healed = (
        subp in ("unyield", "musha", "reaper")
        or ("치료 대상이 되지" in trait_desc)
        or ("아군의 치료를 받지" in trait_desc)
    )
    if subp == "musha":
        lifesteal_flat = 70.0 if spec.phase >= 2 else (50.0 if spec.phase == 1 else 30.0)
    elif subp == "reaper":
        lifesteal_flat = 50.0 if spec.phase >= 1 else 30.0
    else:
        lifesteal_flat = 0.0
    lifesteal_max_t = max(1, eff_base_blk) if subp == "reaper" else 1
    lord_ranged_pen = subp == "lord"

    # Authentic 71-branch sub-profession traits
    is_liberator = subp == "librator"
    lib_sk_trait_mult = 1.0
    is_phalanx = subp == "phalanx"
    is_dollkeeper = subp == "dollkeeper"
    doll_aura_dps = 0.0
    doll_aura_slow = 0.0
    is_bard = subp == "bard"
    bard_passive_reg = 0.10 if is_bard else 0.0
    bard_skill_reg = 0.0
    bard_insp_atk = 0.0
    bard_insp_def = 0.0
    is_merchant = subp == "merchant"
    is_geek = subp == "geek"
    is_therapist = subp == "healer"
    is_fortress = subp == "fortress"
    is_chain_caster = subp == "chain"
    is_chain_medic = subp == "chainhealer"
    is_mystic_caster = subp == "mystic"
    mystic_scale = 1.0
    is_funnel_caster = subp == "funnel"
    is_incantation_medic = subp == "incantationmedic"
    is_abjurer = subp == "blessing"
    is_duelist = subp == "duelist"
    is_hunter = subp == "hunter"
    is_loopshooter = subp == "loopshooter"
    is_crusher = subp == "crusher"
    is_primal_melee = subp in ("primprotector", "primguard")
    is_skywalker = subp == "skywalker"
    is_soulcaster = subp == "soulcaster"
    is_alchemist = subp == "alchemist"
    is_craftsman = subp == "craftsman"
    sk_sleep = 0.0
    sk_fear = 0.0
    frontswing_s = 0.0 if (is_pure_heal or is_bard) else (0.20 if f["is_ranged"] >= 0.5 else 0.22)
    is_spreadshooter = subp == "reaperrange"
    is_deadeye = subp == "longrange"
    is_besieger = subp == "siegesniper"
    ally_splash_r = (
        1.25
        if subp in ("aoesniper", "bombarder")
        else (1.15 if subp in ("splashcaster", "fortress") else 0.0)
    )
    basic_sluggish = 0.8 if subp == "slower" else (0.5 if subp == "chain" else 0.0)
    shift_push = 1.35 if subp in ("pusher", "hookmaster") else 0.0

    # Ambusher (stalker): innate 50% physical & arts dodge + low taunt
    dodge_prob = 0.50 if subp == "stalker" else 0.0
    eff_taunt = int(op.taunt_level)
    if subp == "stalker" and eff_taunt >= 0:
        eff_taunt = -1

    berserk_max_aspd = 0.0
    berserk_min_hp = 0.3
    on_kill_aspd_step = 0.0
    on_kill_aspd_max = 0
    shield_init = 0
    shield_max = 0
    shield_interval = 0.0
    shield_break_heal = 0.0
    shield_break_sp = 0.0
    barrier_deploy = 0.0
    barrier_kill = 0.0
    barrier_max = 0.0
    barrier_thorns = 0.0
    unblocked_regen = 0.0
    global_regen = 0.0
    sp_aura = 0.0
    dmg_red = 0.0
    race_dmg_red = 0.0
    race_dmg_tag = ""
    res_ignore_flat = 0.0
    def_ignore_flat = 0.0
    def_ignore_pct = 0.0
    res_ignore_pct = 0.0
    crit_mult = 1.0
    talent_undying_dur = 0.0
    talent_self_hps = float(f["trait_self_hps"])
    squad_rsp_mult = 1.0
    robot_rsp_mult = 1.0
    no_redep_cost_inc = False
    tok_rsp_delta = 0.0
    basic_cold = 0.0
    first_hit_bind = 0.0
    range_res_shred_p = 0.0
    range_def_shred_f = 0.0
    range_slow_p = 0.0
    tal_fragile = 0.0
    ally_elem_type = "NECROSIS" if subp == "ritualist" else ""
    ally_ep_hit_r = 0.0
    ally_ep_aura_r = 0.0
    ally_ep_scale = 1.0
    range_ally_def_f = 0.0
    range_ally_res_f = 0.0
    sq_prof_atk_p = 0.0
    sq_prof_atk_tgt = ""
    sq_prof_sp_a = 0.0
    sq_prof_sp_tgt = ""
    heal_sp_b = 0.0
    tal_dmg_thresh = 0.0
    tal_reflect_sc = 0.0
    tal_revive_once = False
    tal_revive_hp_m = 0.5
    tal_revive_aspd = 0.0
    tal_revive_def_p = 0.0
    per_sp_gain = 0.0
    per_sp_int = 0.0
    t_stk_int = 0.0
    t_stk_max = 0
    t_stk_atk = 0.0
    t_stk_def = 0.0
    innate_stealth = False

    prof_kr_map = {
        "디펜더": "TANK",
        "가드": "WARRIOR",
        "스나이퍼": "SNIPER",
        "캐스터": "CASTER",
        "메딕": "MEDIC",
        "서포터": "SUPPORT",
        "뱅가드": "PIONEER",
        "스페셜리스트": "SPECIAL",
    }

    for tal in active_talents:
        td = tal.description or ""
        tbb = tal.blackboard or {}

        # 1) Hit-blocking Shield stacks ("실드" — e.g., Mudrock, Nian, Archetto)
        if "실드" in td:
            t_times = int(round(float(tbb.get("times", 0.0))))
            t_max = int(round(float(tbb.get("max_times", 0.0))))
            t_int = float(tbb.get("interval", 0.0))
            if t_int > 0.0 and t_max > 0:
                shield_interval = t_int
                shield_max = max(shield_max, t_max)
                shield_init = max(shield_init, t_times if t_times > 0 else 1)
            elif "배치 즉시" in td:
                cnt = t_times if t_times > 0 else 1
                shield_init = max(shield_init, cnt)
                shield_max = max(shield_max, cnt)
            if "파괴" in td and float(tbb.get("hp_ratio", 0.0)) > 0.0:
                shield_break_heal = max(shield_break_heal, float(tbb["hp_ratio"]))
            if "파괴" in td and float(tbb.get("sp", 0.0)) > 0.0:
                shield_break_sp = max(shield_break_sp, float(tbb["sp"]))

        # 2) Absorb Barrier ("보호막" — e.g., Penance, Humus)
        if "보호막" in td:
            if float(tbb.get("born_hp_ratio", 0.0)) > 0.0:
                barrier_deploy = max(barrier_deploy, float(tbb["born_hp_ratio"]))
            if float(tbb.get("kill_hp_ratio", 0.0)) > 0.0:
                barrier_kill = max(barrier_kill, float(tbb["kill_hp_ratio"]))
            if float(tbb.get("max_hp_ratio", 0.0)) > 0.0:
                barrier_max = max(barrier_max, float(tbb["max_hp_ratio"]))
            if ("공격을 받을 때마다" in td or "피격" in td) and float(tbb.get("atk_scale", 0.0)) > 0.0:
                barrier_thorns = max(barrier_thorns, float(tbb["atk_scale"]))

        # 3) Musha / HP-loss berserk ASPD (e.g., Hellagur)
        if float(tbb.get("min_attack_speed", 0.0)) > 0.0:
            berserk_max_aspd = max(berserk_max_aspd, float(tbb["min_attack_speed"]))
            if float(tbb.get("min_hp_ratio", 0.0)) > 0.0:
                berserk_min_hp = float(tbb["min_hp_ratio"])

        # 4) On-kill ASPD stacking (e.g., La Pluma)
        if ("처치" in td) and float(tbb.get("attack_speed", 0.0)) > 0.0 and int(tbb.get("max_stack_cnt", 0.0)) > 0:
            on_kill_aspd_step = max(on_kill_aspd_step, float(tbb["attack_speed"]))
            on_kill_aspd_max = max(on_kill_aspd_max, int(round(float(tbb["max_stack_cnt"]))))

        # 5) Continuous HP regen (self, unblocked, or global aura)
        hp_rec_ratio = 0.0
        hp_rec_flat = 0.0
        for bk, bv in tbb.items():
            bkl = bk.lower()
            if "hp_recovery_per_sec_by_max_hp_ratio" in bkl and bv > 0.0:
                hp_rec_ratio = max(hp_rec_ratio, float(bv))
            elif bkl.endswith("hp_recovery_per_sec") and bv > 0.0:
                hp_rec_flat = max(hp_rec_flat, float(bv))
        atk_rec_ratio = float(tbb.get("atk_to_hp_recovery_ratio", 0.0))
        if ("모든 아군" in td or "전장" in td) and (hp_rec_flat > 0.0 or hp_rec_ratio > 0.0 or atk_rec_ratio > 0.0):
            global_regen += hp_rec_flat + hp * hp_rec_ratio + b_atk * atk_rec_ratio
        elif ("저지하고 있지 않을 때" in td) and (hp_rec_flat > 0.0 or hp_rec_ratio > 0.0):
            unblocked_regen += hp_rec_flat + hp * hp_rec_ratio
        elif (hp_rec_flat > 0.0 or hp_rec_ratio > 0.0) and ("쓰러지면" not in td):
            talent_self_hps += hp_rec_flat + hp * hp_rec_ratio

        # 6) Global & Class-specific SP recovery aura (Ptilopsis, Suzuran T1, Mostima) + Periodic self SP (Ifrit T2)
        if float(tbb.get("sp_recovery_per_sec", 0.0)) > 0.0:
            sp_v = float(tbb["sp_recovery_per_sec"])
            matched_prof = next((code for kr, code in prof_kr_map.items() if f"[{kr}]" in td), "")
            if matched_prof:
                sq_prof_sp_a = max(sq_prof_sp_a, sp_v)
                sq_prof_sp_tgt = matched_prof
            elif "모든 아군" in td:
                sp_aura = max(sp_aura, sp_v)
        if float(tbb.get("sp", 0.0)) > 0.0 and float(tbb.get("interval", 0.0)) > 0.5 and "실드" not in td:
            per_sp_gain = max(per_sp_gain, float(tbb["sp"]))
            per_sp_int = float(tbb["interval"])
        if ("회복시킬 때마다" in td or "치료할 때마다" in td) and float(tbb.get("sp", 0.0)) > 0.0:
            heal_sp_b = max(heal_sp_b, float(tbb["sp"]))

        # 7) Damage reduction & race-specific resistance (Mudrock T2 vs Sarkaz, Mlynar T1, Texas Alt T2)
        if float(tbb.get("damage_resistance", 0.0)) > 0.0:
            dr_val = min(0.75, float(tbb["damage_resistance"]))
            if "살카즈" in td:
                race_dmg_red = max(race_dmg_red, dr_val)
                race_dmg_tag = "살카즈"
            elif "받는 대미지" in td or "피해" in td or "피격 대미지" in td:
                dmg_red = max(dmg_red, dr_val)

        # 8) Physical/Arts dodge (Hoshiguma, Mountain)
        if ("회피" in td or "저항" in td) and ("물리" in td or "마법" in td) and 0.0 < float(tbb.get("prob", 0.0)) <= 0.75:
            dodge_prob = max(dodge_prob, float(tbb["prob"]))

        # 9) Flat & Percentage RES / DEF penetration (Surtr T1, Goldenglow T2, Typhon T1, Schwarz)
        if float(tbb.get("magic_resist_penetrate_fixed", 0.0)) > 0.0:
            res_ignore_flat += float(tbb["magic_resist_penetrate_fixed"])
        if float(tbb.get("def_penetrate_fixed", 0.0)) > 0.0:
            def_ignore_flat += float(tbb["def_penetrate_fixed"])
        if float(tbb.get("def_penetrate", 0.0)) > 0.0:
            dp_v = float(tbb["def_penetrate"])
            dp_stks = max(1.0, float(tbb.get("max_stack_cnt", 1.0)))
            def_ignore_pct = max(def_ignore_pct, min(0.80, dp_v * min(5.0, dp_stks)))
        if float(tbb.get("magic_resist_penetrate", 0.0)) > 0.0:
            res_ignore_pct = max(res_ignore_pct, min(0.80, float(tbb["magic_resist_penetrate"])))

        # 10) Talent critical strike (Mountain T1) & Mystic stored charge scale (Ebenholz T1)
        if ("공격 시" in td) and 0.0 < float(tbb.get("prob", 0.0)) <= 1.0 and float(tbb.get("atk_scale", 0.0)) > 1.0:
            p_c = float(tbb["prob"])
            s_c = float(tbb["atk_scale"])
            crit_mult *= 1.0 + p_c * (s_c - 1.0)
        if is_mystic_caster and "저장된" in td and float(tbb.get("atk_scale", 0.0)) > 1.0:
            mystic_scale = max(mystic_scale, float(tbb["atk_scale"]))

        # 11) Lethal undying passive (Surtr T2) & Second-Life Revive (Horn T2)
        if ("치명상" in td or "HP 최소 1" in td) and ("퇴각" in td):
            for bk, bv in tbb.items():
                if "interval" in bk.lower() and bv > 0.0:
                    talent_undying_dur = max(talent_undying_dur, float(bv))
        if "쓰러져도 퇴각하지 않으며" in td and float(tbb.get("hp_ratio", 0.0)) >= 0.5:
            tal_revive_once = True
            tal_revive_hp_m = max(0.3, float(tbb.get("max_hp", 0.5)))
            tal_revive_aspd = max(0.0, float(tbb.get("attack_speed", 0.0)))
            tal_revive_def_p = max(0.0, float(tbb.get("def", 0.0)))

        # 12) Redeploy cooldown & cost modifiers
        if "respawn_time" in tbb:
            rv = float(tbb["respawn_time"])
            if -1.0 < rv < 0.0:
                if "모든 아군" in td or "편성 시" in td:
                    squad_rsp_mult = min(squad_rsp_mult, max(0.5, 1.0 + rv))
                else:
                    eff_respawn = max(1.0, eff_respawn * max(0.25, 1.0 + rv))
            elif 0.0 < rv < 1.0:
                if "로봇" in td:
                    robot_rsp_mult = min(robot_rsp_mult, max(0.15, rv))
                else:
                    eff_respawn = max(1.0, eff_respawn * rv)
            elif abs(rv) >= 1.0:
                eff_respawn = max(1.0, eff_respawn + rv)
        if float(tbb.get("not_add_respawn_cost_cnt", 0.0)) >= 0.5:
            no_redep_cost_inc = True
        if "환영의 재배치 시간" in td and "-10" in td:
            tok_rsp_delta = min(tok_rsp_delta, -10.0)

        # 13) Talent Taunt, Glass Shield Threshold (Lin T1), Arts Reflect (Mlynar T2), Innate Stealth
        if float(tbb.get("taunt_level", 0.0)) != 0.0:
            eff_taunt += int(round(float(tbb["taunt_level"])))
        if ("유리 장벽" in td or "대미지를 무효화" in td) and float(tbb.get("value", 0.0)) >= 50.0:
            tal_dmg_thresh = max(tal_dmg_thresh, float(tbb["value"]))
        if ("공격을 받을 때마다" in td or "피격" in td) and ("마법 대미지" in td or "반사" in td) and float(tbb.get("atk_scale", 0.0)) > 0.0 and "보호막" not in td:
            tal_reflect_sc = max(tal_reflect_sc, float(tbb["atk_scale"]))
        if "배치 후" in td and ("위장" in td or "은신" in td) and ("지속" not in td):
            innate_stealth = True

        # 14) Ally-to-Enemy Talent CC, Range Debuffs, Fragile, Elemental & Dollkeeper Substitute Aura
        if float(tbb.get("cold", 0.0)) > 0.0:
            basic_cold = max(basic_cold, float(tbb["cold"]))
        if ("최초로 대미지를 입힐 때마다" in td or "처음" in td) and "속박" in td and float(tbb.get("duration", 0.0)) > 0.0:
            first_hit_bind = max(first_hit_bind, float(tbb["duration"]))
        if "공격 범위 내 적" in td and float(tbb.get("magic_resistance", 0.0)) < 0.0:
            mr_v = abs(float(tbb["magic_resistance"]))
            if mr_v <= 1.0:
                range_res_shred_p = max(range_res_shred_p, mr_v)
        if "공격 범위 내 적" in td and float(tbb.get("def", 0.0)) < 0.0:
            df_v = abs(float(tbb["def"]))
            if df_v > 1.0:
                range_def_shred_f = max(range_def_shred_f, df_v)
        if ("공격 범위 내" in td or "<대역>" in td) and float(tbb.get("move_speed", 0.0)) < 0.0:
            ms_slow = min(0.75, abs(float(tbb["move_speed"])))
            if is_dollkeeper and "<대역>" in td:
                doll_aura_slow = max(doll_aura_slow, ms_slow)
                if float(tbb.get("atk_scale", 0.0)) > 0.0:
                    doll_aura_dps = max(doll_aura_dps, float(tbb["atk_scale"]))
            else:
                range_slow_p = max(range_slow_p, ms_slow)
        if "취약" in td:
            for bk in ("damage_scale", "damage_scale_cold", "weak[limit]"):
                bv = float(tbb.get(bk, 0.0))
                if bv > 1.0:
                    tal_fragile = max(tal_fragile, min(1.0, bv - 1.0))
                elif 0.05 <= bv < 1.0 and bk == "weak[limit]":
                    tal_fragile = max(tal_fragile, bv)
        if float(tbb.get("ep_damage_ratio", 0.0)) > 0.0:
            if "쇠약" in td:
                ally_elem_type = "NECROSIS"
            elif "소각" in td:
                ally_elem_type = "BURN"
            elif not ally_elem_type:
                ally_elem_type = "NECROSIS"
            if "초당" in td or "공격 범위 내 적에게" in td:
                ally_ep_aura_r = max(ally_ep_aura_r, float(tbb["ep_damage_ratio"]))
            else:
                ally_ep_hit_r = max(ally_ep_hit_r, float(tbb["ep_damage_ratio"]))
        if float(tbb.get("ep_damage_scale", 0.0)) > 1.0:
            ally_ep_scale = max(ally_ep_scale, float(tbb["ep_damage_scale"]))

        # 15) Range Ally DEF/RES Aura (Shining T1 +65 DEF, Nightingale T1 +17 RES) & Class Squad ATK Buff (Horn T1)
        if "공격 범위 내 아군" in td:
            if float(tbb.get("def", 0.0)) >= 5.0:
                range_ally_def_f = max(range_ally_def_f, float(tbb["def"]))
            if float(tbb.get("magic_resistance", 0.0)) >= 2.0:
                range_ally_res_f = max(range_ally_res_f, float(tbb["magic_resistance"]))
        if ("모든 [" in td) and float(tbb.get("atk", 0.0)) > 0.0:
            m_prof = next((code for kr, code in prof_kr_map.items() if f"[{kr}]" in td), "")
            if m_prof:
                sq_prof_atk_p = max(sq_prof_atk_p, float(tbb["atk"]))
                sq_prof_atk_tgt = m_prof

        # 16) Time-Stacking Talent (Saria T1: +6% ATK & +5% DEF every 20s up to 5 stacks)
        if "배치 후" in td and float(tbb.get("interval", 0.0)) >= 5.0 and int(tbb.get("max_stack_cnt", 0.0)) >= 2:
            if float(tbb.get("atk", 0.0)) > 0.0 or float(tbb.get("def", 0.0)) > 0.0:
                t_stk_int = float(tbb["interval"])
                t_stk_max = int(round(float(tbb["max_stack_cnt"])))
                t_stk_atk = max(0.0, float(tbb.get("atk", 0.0)))
                t_stk_def = max(0.0, float(tbb.get("def", 0.0)))

    if barrier_deploy > 0.0 or barrier_kill > 0.0:
        barrier_max = max(barrier_max, barrier_deploy, 1.0)

    # Fallback modest self-heal only if no explicit talent regen/shield/barrier/lifesteal was parsed
    if (
        talent_self_hps <= 0.0
        and shield_break_heal <= 0.0
        and barrier_deploy <= 0.0
        and lifesteal_flat <= 0.0
        and f["cap_self_heal"] >= 0.5
    ):
        talent_self_hps = 40.0

    # --- Skill-specific combat modifiers & special effects ---
    sk_stops = bool(sk.modifiers.stops_attacking) if sk is not None else False
    sk_def_flat = float(sk.modifiers.enemy_def_shred_flat) if sk is not None else 0.0
    sk_def_pct = float(sk.modifiers.enemy_def_shred_pct) if sk is not None else 0.0
    sk_res_flat = float(sk.modifiers.enemy_res_shred_flat) if sk is not None else 0.0
    sk_res_pct = float(sk.modifiers.enemy_res_shred_pct) if sk is not None else 0.0
    sk_zone_ratio = float(sk.modifiers.zone_dps_atk_ratio) if sk is not None else 0.0
    sk_hp_bonus = 0.0
    sk_regen_hps = 0.0
    sk_cast_heal = 0.0
    sk_cast_barrier = 0.0
    sk_dmg_red = 0.0
    sk_undying = False
    sk_hp_drain = 0.0
    sk_invuln_start = 0.0
    sk_sluggish = 0.0
    sk_cold = 0.0
    sk_stun = 0.0
    sk_stun_prob = 1.0
    sk_bind = 0.0
    sk_levitate = 0.0
    sk_range_slow = 0.0
    sk_fragile_mult = 1.0
    sk_arts_fragile = 0.0
    sk_ep_scale_m = 1.0
    sk_enemy_dot_dps = 0.0
    sk_enemy_dot_dur = 0.0
    sk_range_ally_def_p = 0.0
    sk_range_ally_res_p = 0.0
    sk_range_ally_arts_d = 0.0
    sk_range_ally_heal_r = 0.0
    sk_dmg_thresh_m = 1.0
    sk_stealth = False
    dep_aoe_sc = 0.0
    dep_aoe_hits = 1
    dep_stun = 0.0
    dep_res_shred = 0.0
    dep_barrier_r = 0.0
    dep_def_p = 0.0
    dep_buff_dur = 0.0
    free_first_dep = False

    if sk is not None:
        sbb = bb_lv_override if bb_lv_override is not None else (sk.blackboard or {})
        sdesc = sk.description or ""
        if bb_lv_override is not None:
            # Override shred modifiers from exact skill level blackboard when present
            if "def" in sbb and float(sbb["def"]) < 0.0 and ("방어력" in sdesc) and ("적" in sdesc or "대상" in sdesc or "목표" in sdesc):
                dv_s = abs(float(sbb["def"]))
                if dv_s > 1.0:
                    sk_def_flat = dv_s
                else:
                    sk_def_pct = min(0.85, dv_s)
            if "magic_resistance" in sbb and float(sbb["magic_resistance"]) < 0.0 and ("마법 저항" in sdesc):
                rv_s = abs(float(sbb["magic_resistance"]))
                if rv_s > 1.0:
                    sk_res_flat = rv_s
                else:
                    sk_res_pct = min(0.85, rv_s)
        if bb_lv_override is not None and float(sbb.get("max_hp", 0.0)) > 0.0:
            mhp_lv = float(sbb["max_hp"])
            sk_hp_bonus += mhp_lv if mhp_lv >= 100.0 else hp * mhp_lv
        elif sk.modifiers.hp_pct > 0.0:
            sk_hp_bonus += hp * float(sk.modifiers.hp_pct)
        elif sk.modifiers.hp_flat > 0.0:
            sk_hp_bonus += float(sk.modifiers.hp_flat)
        elif float(sbb.get("max_hp", 0.0)) >= 100.0:
            sk_hp_bonus += float(sbb["max_hp"])
        if float(sbb.get("hp_recovery_per_sec_by_max_hp_ratio", 0.0)) > 0.0:
            sk_regen_hps += hp * float(sbb["hp_recovery_per_sec_by_max_hp_ratio"])
        if float(sbb.get("hp_recovery_per_sec", 0.0)) > 0.0:
            sk_regen_hps += float(sbb["hp_recovery_per_sec"])
        if ("회복" in sdesc) and float(sbb.get("hp_ratio", 0.0)) > 0.0 and ("감소" not in sdesc):
            sk_cast_heal = float(sbb["hp_ratio"])
        if ("보호막" in sdesc) and float(sbb.get("hp_ratio", 0.0)) > 0.0:
            if "배치 즉시" in sdesc:
                dep_barrier_r = max(dep_barrier_r, float(sbb["hp_ratio"]))
                dep_buff_dur = max(dep_buff_dur, float(sbb.get("duration", 10.0)))
                barrier_max = max(barrier_max, dep_barrier_r, 3.0)
            else:
                sk_cast_barrier = float(sbb["hp_ratio"])
                barrier_max = max(barrier_max, sk_cast_barrier, 3.0)
        if float(sbb.get("damage_resistance", 0.0)) > 0.0:
            sk_dmg_red = min(0.75, float(sbb["damage_resistance"]))
        if "HP가 1 미만으로" in sdesc or "전투 불능 상태가 되지" in sdesc or "HP가 최소 1 유지" in sdesc:
            sk_undying = True
        if ("HP가 점차 감소" in sdesc or "초당 최대 HP의" in sdesc or "초당 HP" in sdesc) and ("감소" in sdesc) and float(sbb.get("hp_ratio", 0.0)) > 0.0:
            sk_hp_drain = (hp + sk_hp_bonus) * min(0.12, float(sbb["hp_ratio"]) * 0.5)
        if ("무적" in sdesc or "공격하지 않으며" in sdesc) and float(sbb.get("sleep", 0.0)) > 0.0:
            sk_invuln_start = float(sbb["sleep"])

        # Liberator S3 trait_up (Mlynar S3 doubles trait ramp!)
        if is_liberator and float(sbb.get("trait_up", 0.0)) > 1.0:
            lib_sk_trait_mult = float(sbb["trait_up"])

        # Bard Inspiration, Skill Regen & Skadi Alter S3 True-Damage Zone
        if is_bard:
            if "격려" in sdesc:
                if float(sbb.get("atk", 0.0)) > 0.0:
                    bard_insp_atk = max(bard_insp_atk, float(sbb["atk"]))
                if float(sbb.get("def", 0.0)) > 0.0:
                    bard_insp_def = max(bard_insp_def, float(sbb["def"]))
            if float(sbb.get("attack@atk_to_hp_recovery_ratio", 0.0)) > 0.0:
                bard_skill_reg = max(bard_skill_reg, float(sbb["attack@atk_to_hp_recovery_ratio"]))
            if "트루 대미지" in sdesc and "초당" in sdesc and float(sbb.get("atk_scale", 0.0)) > 0.0:
                sk_zone_ratio = max(sk_zone_ratio, float(sbb["atk_scale"]))
                a_dmg = "TRUE"

        if "공격 중지" in sdesc:
            sk_stops = True

        # Range Ally Buffs during skill (Shining S3 +100% DEF, Nightingale S3 +150% RES & 25% Arts dodge, Suzuran/Saria S3 heal)
        if "공격 범위 내 모든 아군" in sdesc or "주변 모든 아군" in sdesc or "범위 내 모든 아군" in sdesc:
            if not is_bard:
                if "방어력" in sdesc and float(sbb.get("def", 0.0)) > 0.0:
                    sk_range_ally_def_p = max(sk_range_ally_def_p, float(sbb["def"]))
                if "마법 저항" in sdesc and float(sbb.get("magic_resistance", 0.0)) > 0.0:
                    sk_range_ally_res_p = max(sk_range_ally_res_p, float(sbb["magic_resistance"]))
                if "마법 회피" in sdesc and float(sbb.get("prob", 0.0)) > 0.0:
                    sk_range_ally_arts_d = max(sk_range_ally_arts_d, min(0.60, float(sbb["prob"])))
            if "회복" in sdesc:
                h_r = max(
                    float(sbb.get("attack@atk_to_hp_recovery_ratio", 0.0)),
                    float(sbb.get("attack@heal_scale", 0.0)),
                )
                if 0.05 <= h_r <= 1.5 and "초당" in sdesc:
                    sk_range_ally_heal_r = max(sk_range_ally_heal_r, h_r)

        # Skill CC: Sluggish, Cold, Stun, Bind, Levitate, Range Slow
        for bk in ("sluggish", "attack@sluggish"):
            if float(sbb.get(bk, 0.0)) > 0.0:
                sk_sluggish = max(sk_sluggish, float(sbb[bk]))
        if float(sbb.get("cold", 0.0)) > 0.0:
            sk_cold = max(sk_cold, float(sbb["cold"]))
        for bk in ("stun", "attack@stun", "attack@s3_stun"):
            if float(sbb.get(bk, 0.0)) > 0.0:
                sk_stun = max(sk_stun, min(8.0, float(sbb[bk])))
        if sk_stun > 0.0 and 0.0 < float(sbb.get("attack@prob", sbb.get("prob", 0.0))) < 1.0:
            sk_stun_prob = float(sbb.get("attack@prob", sbb.get("prob", 1.0)))
        if "속박" in sdesc and float(sbb.get("duration", 0.0)) > 0.0 and "배치" not in sdesc:
            sk_bind = max(sk_bind, min(6.0, float(sbb["duration"])))
        if "부양" in sdesc and float(sbb.get("duration", 0.0)) > 0.0:
            sk_levitate = max(sk_levitate, min(6.0, float(sbb["duration"])))
        if "수면" in sdesc and float(sbb.get("sleep", sbb.get("duration", 0.0))) > 0.0 and "무적" not in sdesc:
            sk_sleep = max(sk_sleep, min(8.0, float(sbb.get("sleep", sbb.get("duration", 0.0)))))
        if "공포" in sdesc and float(sbb.get("fear", sbb.get("duration", 0.0))) > 0.0:
            sk_fear = max(sk_fear, min(6.0, float(sbb.get("fear", sbb.get("duration", 0.0)))))
        if is_primal_melee and not ally_elem_type:
            ally_elem_type = "BURN" if "소각" in (sdesc + kit_txt) else "NECROSIS"
            ally_ep_hit_r = max(ally_ep_hit_r, 0.25)
        if mod_trait_desc and ("쇠약 손상" in mod_trait_desc or "소각 손상" in mod_trait_desc):
            if not ally_elem_type:
                ally_elem_type = "BURN" if "소각" in mod_trait_desc else "NECROSIS"
            ally_ep_hit_r = max(ally_ep_hit_r, 0.08)
        for bk, bv in sbb.items():
            if bk.endswith(".move_speed") and bv < 0.0:
                sk_range_slow = max(sk_range_slow, min(0.80, abs(float(bv))))
            if bk.endswith(".damage_scale") and bv > 1.0 and "마법 대미지" in sdesc:
                sk_arts_fragile = max(sk_arts_fragile, min(1.0, float(bv) - 1.0))
        if "범위 내 모든 적에게 정지" in sdesc:
            sk_range_slow = max(sk_range_slow, 0.80)

        # Talent multiplier skills (Suzuran S3 2x fragile, Virtuosa S3 2.5x ep scale, Lin S3 3x glass shield!)
        if float(sbb.get("scale_delta_to_one", 0.0)) > 1.0:
            if tal_fragile > 0.0:
                sk_fragile_mult = max(sk_fragile_mult, float(sbb["scale_delta_to_one"]))
            if ally_ep_scale > 1.0:
                sk_ep_scale_m = max(sk_ep_scale_m, float(sbb["scale_delta_to_one"]))
        if float(sbb.get("talent_scale", 0.0)) > 1.0 and tal_dmg_thresh > 0.0:
            sk_dmg_thresh_m = max(sk_dmg_thresh_m, float(sbb["talent_scale"]))

        # Ally elemental damage on skill (Virtuosa S1/S2, Primal Casters)
        if float(sbb.get("ep_damage_ratio", 0.0)) > 0.0:
            ally_ep_hit_r = max(ally_ep_hit_r, float(sbb["ep_damage_ratio"]))
            if not ally_elem_type:
                ally_elem_type = "BURN" if "소각" in sdesc else "NECROSIS"

        # Skill enemy DoT / bleed / burn (Texas Alt S1, Ifrit S2, Ines S1)
        for bk, bv in sbb.items():
            if bk.endswith(".dot_damage") and bv > 0.0:
                sk_enemy_dot_dps = max(sk_enemy_dot_dps, float(bv))
                sk_enemy_dot_dur = max(sk_enemy_dot_dur, float(sbb.get(bk.replace(".dot_damage", ".duration"), 6.0)))
        if float(sbb.get("bleed_atk_scale", 0.0)) > 0.0:
            sk_enemy_dot_dps = max(sk_enemy_dot_dps, b_atk * float(sbb["bleed_atk_scale"]))
            sk_enemy_dot_dur = max(sk_enemy_dot_dur, float(sbb.get("bleed_duration", 3.0)))
        if float(sbb.get("burn.atk_scale", 0.0)) > 0.0:
            sk_enemy_dot_dps = max(sk_enemy_dot_dps, b_atk * float(sbb["burn.atk_scale"]))
            sk_enemy_dot_dur = max(sk_enemy_dot_dur, float(sbb.get("duration", 3.0)))

        # Skill stealth (Ines S2, Firewatch S1)
        if ("은신 효과 획득" in sdesc or "위장 효과 획득" in sdesc) and "무효화" not in sdesc:
            sk_stealth = True

        # Authentic Arknights Shift (Forced Movement) skill parameters from exact skill-level blackboard
        shift_mode_val = ""
        shift_force_lv = -99
        shift_instant_cast = False
        shift_on_dep = False
        shift_wall_stun = 0.0
        shift_move_tdmg = 0.0
        shift_move_tdur = 0.0
        shift_weightless = "무중력" in sdesc
        for fk in ("force", "attack@force", "base_force_level", "e_force", "p_force", "force_level"):
            if fk in sbb:
                try:
                    shift_force_lv = int(round(float(sbb[fk])))
                    break
                except (TypeError, ValueError):
                    pass
        if shift_force_lv > -99 and any(w in sdesc for w in ("밀어", "밀쳐", "튕겨", "끌어당", "강제 이동")):
            if "끌어당" in sdesc or subp == "hookmaster":
                shift_mode_val = "PULL"
            elif (
                any(k in sdesc for k in ("주변의 적", "주변의 모든 적", "범위 내 목표 외", "튕겨낸"))
                and subp != "pusher"
                and "직선" not in sdesc
            ):
                shift_mode_val = "PUSH_RADIAL"
            else:
                shift_mode_val = "PUSH"
            if "함정 발동" in sdesc:
                # Trapmaster shift (e.g. Robin S2): triggered by deployed traps, NOT by caster's own attack!
                shift_instant_cast = False
                shift_on_dep = False
            elif "배치 즉시" in sdesc:
                shift_on_dep = True
            elif (
                "즉시 " in sdesc
                or "즉시 전방" in sdesc
                or "즉시 범위" in sdesc
                or "즉시 압축" in sdesc
                or "즉시 견인" in sdesc
                or (dur <= 0.0 and eff_skill_type == "MANUAL" and not is_inf and not is_ammo_sk)
                or (dur <= 0.0 and not is_ps and not is_inf and not is_ammo_sk)
            ):
                shift_instant_cast = True
                is_ps = False
            if "고지대에 부딪힐 경우" in sdesc and float(sbb.get("stun", 0.0)) > 0.0:
                shift_wall_stun = float(sbb["stun"])
            if "이동 거리에 비례" in sdesc and float(sbb.get("value", 0.0)) > 0.0:
                shift_move_tdmg = float(sbb["value"]) / max(0.25, float(sbb.get("dist", 1.0)))
                shift_move_tdur = float(sbb.get("duration", 8.0))
                if shift_instant_cast:
                    # Weedy S3 `duration` in JSON is the 8s movement-damage debuff, not an 8s active stance!
                    dur = 0.0

        # On-deploy passive bursts (Texas Alt S2/S3, Gravel S1/S2, Ines S3!)
        if "최초 배치 시 배치 코스트를 소모하지 않" in sdesc:
            free_first_dep = True
        if "배치 즉시" in sdesc:
            if float(sbb.get("appear.atk_scale", 0.0)) > 0.0:
                dep_aoe_sc = max(dep_aoe_sc, float(sbb["appear.atk_scale"]))
                dep_aoe_hits = 2 if "2회" in sdesc else 1
                dep_stun = max(dep_stun, float(sbb.get("appear.stun", 0.0)))
            elif float(sbb.get("atk_scale", 0.0)) >= 1.2 and ("주변의 모든 적" in sdesc or "범위 내 모든 적" in sdesc):
                dep_aoe_sc = max(dep_aoe_sc, float(sbb["atk_scale"]))
                if float(sbb.get("magic_resistance", 0.0)) < 0.0:
                    dep_res_shred = max(dep_res_shred, min(0.80, abs(float(sbb["magic_resistance"]))))
            if "방어력" in sdesc and float(sbb.get("def", 0.0)) >= 1.0:
                dep_def_p = max(dep_def_p, float(sbb["def"]))
                dep_buff_dur = max(dep_buff_dur, float(sbb.get("duration", 12.0)))
    else:
        shift_mode_val = ""
        shift_force_lv = -99
        shift_instant_cast = False
        shift_on_dep = False
        shift_wall_stun = 0.0
        shift_move_tdmg = 0.0
        shift_move_tdur = 0.0
        shift_weightless = False

    tile_force_b = int(round(float(tbb_cell.get("base_force_level", 1.0)))) if tk == "tile_bigforce" else 0
    shift_race_fb = 0
    for tal_sf in active_talents:
        tbb_sf = tal_sf.blackboard or {}
        if float(tbb_sf.get("skill@delta_force", 0.0)) > 0.0:
            shift_race_fb = max(shift_race_fb, int(round(float(tbb_sf["skill@delta_force"]))))

    blk_delta = (
        0
        if no_skill_forced
        else (
            int(round(float(bb_lv_override["block_cnt"])))
            if (bb_lv_override is not None and "block_cnt" in bb_lv_override)
            else (int(round(f["active_block"])) - int(round(f["inactive_block"])))
        )
    )
    eff_active_blk = 0 if sk_stops else max(0, eff_base_blk + blk_delta)
    # Liberator authentic rule: 0 block when skill inactive, normal block (2..3) when skill active!
    if is_liberator:
        eff_active_blk = max(2, eff_base_blk, eff_active_blk)
        eff_base_blk = 0

    return _AllyUnit(
        uid=uid,
        hint=hint,
        label=f"{op.name} S{lo.skill_slot}" if (lo.skill_slot > 0 and not no_skill_forced) else op.name,
        is_token=False,
        uses_deploy_limit=True,
        deploy_cost=eff_cost,
        max_hp=hp,
        hp=hp,
        base_atk=b_atk,
        active_atk=a_atk,
        base_def=b_def,
        active_def=a_def,
        res=res,
        base_bat=b_bat,
        active_bat=a_bat,
        base_block=eff_base_blk,
        active_block=eff_active_blk,
        base_targets=eff_base_targets,
        active_targets=eff_active_targets,
        hit_count=eff_hit_count,
        damage_type=b_dmg,
        active_damage_type=a_dmg,
        is_pure_heal=is_pure_heal,
        is_hybrid_heal=is_hybrid_heal,
        is_ranged=(f["is_ranged"] >= 0.5),
        ground_only=(f["ground_only_attack"] >= 0.5),
        air_priority=(f["air_priority"] >= 0.5 or f["can_takeoff"] >= 0.5),
        can_stealth_reveal=(f["cap_stealth_reveal"] >= 0.5),
        can_silence=can_sil,
        can_shift=(f["cap_shift"] >= 0.5),
        dp_gen_amount=dp_gen,
        self_hps=talent_self_hps,
        respawn_time=eff_respawn,
        taunt=eff_taunt,
        sp_cost=sp_cost,
        init_sp=init_sp,
        duration=dur,
        is_infinite=is_inf,
        is_power_strike=is_ps,
        is_trap=False,
        trap_stock=0,
        base_cells=frozenset(hint.base_range_cells or ((hint.row, hint.col),)),
        skill_cells=frozenset(hint.skill_range_cells or hint.base_range_cells or ((hint.row, hint.col),)),
        is_ammo_skill=is_ammo_sk,
        ammo_max=ammo_max,
        dp_on_hit=1.0 if op.sub_profession_id == "agent" else 0.0,
        dp_on_kill=1.0 if op.sub_profession_id == "charger" else 0.0,
        retreat_refund_ratio=1.0 if op.sub_profession_id == "charger" else 0.5,
        is_fast_redeploy=(op.sub_profession_id == "executor" or eff_respawn <= 22.0),
        squad_respawn_mult=squad_rsp_mult,
        robot_respawn_mult=robot_rsp_mult,
        no_redeploy_cost_inflation=no_redep_cost_inc,
        token_respawn_delta=tok_rsp_delta,
        is_kaltsit=(op.char_id == "char_003_kalts"),
        is_wandering_medic=(op.sub_profession_id == "wandermedic"),
        sp_type=sp_type,
        cannot_be_healed_by_allies=cannot_be_healed,
        lifesteal_flat_per_hit=lifesteal_flat,
        lifesteal_max_targets=lifesteal_max_t,
        berserk_max_aspd=berserk_max_aspd,
        berserk_min_hp_ratio=berserk_min_hp,
        lord_ranged_penalty=lord_ranged_pen,
        on_kill_aspd_step=on_kill_aspd_step,
        on_kill_aspd_max_stacks=on_kill_aspd_max,
        shield_init_stacks=shield_init,
        shield_max_stacks=shield_max,
        shield_interval=shield_interval,
        shield_break_heal_ratio=shield_break_heal,
        shield_break_sp=shield_break_sp,
        barrier_on_deploy_ratio=barrier_deploy,
        barrier_on_kill_ratio=barrier_kill,
        barrier_max_ratio=barrier_max,
        barrier_thorns_atk_scale=barrier_thorns,
        unblocked_regen_hps=unblocked_regen,
        global_regen_hps=global_regen,
        sp_aura_bonus=sp_aura,
        dmg_reduction=dmg_red,
        race_dmg_reduction=race_dmg_red,
        race_dmg_reduction_tag=race_dmg_tag,
        dodge_prob=dodge_prob,
        talent_res_ignore_flat=res_ignore_flat,
        talent_def_ignore_flat=def_ignore_flat,
        talent_crit_mult=crit_mult,
        talent_undying_duration=talent_undying_dur,
        skill_stops_attacking=sk_stops,
        skill_def_shred_flat=sk_def_flat,
        skill_def_shred_pct=sk_def_pct,
        skill_res_shred_flat=sk_res_flat,
        skill_res_shred_pct=sk_res_pct,
        skill_regen_hps=sk_regen_hps,
        skill_cast_heal_ratio=sk_cast_heal,
        skill_cast_barrier_ratio=sk_cast_barrier,
        skill_dmg_reduction=sk_dmg_red,
        skill_undying=sk_undying,
        skill_hp_bonus=sk_hp_bonus,
        skill_hp_drain_hps=sk_hp_drain,
        skill_zone_dps_ratio=sk_zone_ratio,
        skill_invuln_startup=sk_invuln_start,
        sub_profession_id=subp,
        profession=prof,
        is_liberator=is_liberator,
        liberator_skill_trait_mult=lib_sk_trait_mult,
        is_phalanx=is_phalanx,
        is_dollkeeper=is_dollkeeper,
        doll_aura_dps_ratio=doll_aura_dps,
        doll_aura_slow_pct=doll_aura_slow,
        is_bard=is_bard,
        bard_passive_regen_ratio=bard_passive_reg,
        bard_skill_regen_ratio=bard_skill_reg,
        bard_insp_atk_ratio=bard_insp_atk,
        bard_insp_def_ratio=bard_insp_def,
        is_merchant=is_merchant,
        is_geek=is_geek,
        is_therapist=is_therapist,
        is_fortress=is_fortress,
        is_chain_caster=is_chain_caster,
        is_chain_medic=is_chain_medic,
        is_mystic_caster=is_mystic_caster,
        mystic_charge_scale=mystic_scale,
        is_funnel_caster=is_funnel_caster,
        is_spreadshooter=is_spreadshooter,
        is_deadeye=is_deadeye,
        is_besieger=is_besieger,
        ally_splash_radius=ally_splash_r,
        basic_sluggish_sec=basic_sluggish,
        skill_sluggish_sec=sk_sluggish,
        basic_cold_sec=basic_cold,
        skill_cold_sec=sk_cold,
        first_hit_bind_sec=first_hit_bind,
        skill_stun_sec=sk_stun,
        skill_stun_prob=sk_stun_prob,
        skill_bind_sec=sk_bind,
        skill_levitate_sec=sk_levitate,
        shift_push_dist=shift_push,
        range_res_shred_pct=range_res_shred_p,
        range_def_shred_flat=range_def_shred_f,
        range_slow_pct=range_slow_p,
        skill_range_slow_pct=sk_range_slow,
        talent_fragile_pct=tal_fragile,
        skill_fragile_mult=sk_fragile_mult,
        skill_arts_fragile_pct=sk_arts_fragile,
        talent_def_ignore_pct=def_ignore_pct,
        talent_res_ignore_pct=res_ignore_pct,
        ally_elem_type=ally_elem_type,
        ally_ep_per_hit_ratio=ally_ep_hit_r,
        ally_ep_aura_ratio=ally_ep_aura_r,
        ally_ep_scale=ally_ep_scale,
        skill_ep_scale_mult=sk_ep_scale_m,
        skill_enemy_dot_dps=sk_enemy_dot_dps,
        skill_enemy_dot_dur=sk_enemy_dot_dur,
        range_ally_def_flat=range_ally_def_f,
        skill_range_ally_def_pct=sk_range_ally_def_p,
        range_ally_res_flat=range_ally_res_f,
        skill_range_ally_res_pct=sk_range_ally_res_p,
        skill_range_ally_arts_dodge=sk_range_ally_arts_d,
        skill_range_ally_heal_ratio=sk_range_ally_heal_r,
        squad_prof_atk_pct=sq_prof_atk_p,
        squad_prof_atk_target=sq_prof_atk_tgt,
        squad_prof_sp_aura=sq_prof_sp_a,
        squad_prof_sp_target=sq_prof_sp_tgt,
        heal_sp_bonus=heal_sp_b,
        talent_dmg_threshold=tal_dmg_thresh,
        skill_dmg_threshold_mult=sk_dmg_thresh_m,
        talent_reflect_atk_scale=tal_reflect_sc,
        talent_revive_once=tal_revive_once,
        talent_revive_hp_mult=tal_revive_hp_m,
        talent_revive_aspd=tal_revive_aspd,
        talent_revive_def_pct=tal_revive_def_p,
        periodic_sp_gain=per_sp_gain,
        periodic_sp_interval=per_sp_int,
        time_stack_interval=t_stk_int,
        time_stack_max=t_stk_max,
        time_stack_atk_pct=t_stk_atk,
        time_stack_def_pct=t_stk_def,
        innate_stealth=innate_stealth,
        skill_stealth=sk_stealth,
        on_deploy_aoe_atk_scale=dep_aoe_sc,
        on_deploy_aoe_hits=dep_aoe_hits,
        on_deploy_stun_sec=dep_stun,
        on_deploy_res_shred_pct=dep_res_shred,
        on_deploy_barrier_ratio=dep_barrier_r,
        on_deploy_def_pct=dep_def_p,
        on_deploy_buff_dur=dep_buff_dur,
        free_first_deploy=free_first_dep,
        tile_def_mult=tile_def_m,
        tile_regen_hps=tile_regen,
        tile_hazard_dps=tile_haz,
        tile_air_atk_mult=tile_air_m,
        tile_camouflage=tile_camo,
        original_rc=(hint.row, hint.col),
        skill_type=eff_skill_type,
        max_charges=eff_max_charges,
        is_incantation_medic=is_incantation_medic,
        is_abjurer=is_abjurer,
        is_duelist=is_duelist,
        is_hunter=is_hunter,
        is_loopshooter=is_loopshooter,
        is_crusher=is_crusher,
        is_primal_melee=is_primal_melee,
        is_skywalker=is_skywalker,
        is_soulcaster=is_soulcaster,
        is_alchemist=is_alchemist,
        is_craftsman=is_craftsman,
        skill_sleep_sec=sk_sleep,
        skill_fear_sec=sk_fear,
        tile_volcano_dmg=tile_volc_dmg,
        tile_volcano_cd=tile_volc_cd,
        tile_volcano_timer=tile_volc_cd * 0.5 if tile_volc_cd > 0.0 else 0.0,
        tile_aspd_bonus=tile_aspd_b,
        tile_atk_mult=tile_atk_m,
        tile_regen_pct_per_sec=tile_regen_pct,
        frontswing_sec=frontswing_s,
        shift_mode=shift_mode_val,
        shift_force_level=shift_force_lv,
        shift_on_cast_instant=shift_instant_cast,
        shift_on_deploy=shift_on_dep,
        shift_wall_stun_sec=shift_wall_stun,
        shift_move_true_dmg_per_tile=shift_move_tdmg,
        shift_move_true_dmg_dur=shift_move_tdur,
        shift_global_weightless=shift_weightless,
        tile_force_bonus=tile_force_b,
        shift_race_force_bonus=shift_race_fb,
    )


def _relocate_ally_to_hint(a: _AllyUnit, new_hint: TilePlacementHint, stage: StageProfile) -> None:
    """Re-target a retreated/redeploying operator onto a new tile/direction & refresh exact tile blackboard effects."""
    grid = stage.tile_grid
    cell = grid[new_hint.row][new_hint.col]
    tk = cell.tile_key
    tbb = cell.blackboard or {}
    a.hint = new_hint
    a.base_cells = frozenset(new_hint.base_range_cells or ((new_hint.row, new_hint.col),))
    a.skill_cells = frozenset(new_hint.skill_range_cells or new_hint.base_range_cells or ((new_hint.row, new_hint.col),))
    if tk == "tile_defup":
        a.tile_def_mult = 1.0 + float(tbb.get("def", 0.25))
    elif tk in ("tile_corrosion", "tile_corrosion_2", "tile_defbreak"):
        corr_v = abs(float(tbb.get("def", 0.25)))
        a.tile_def_mult = max(0.20, 1.0 - corr_v) if corr_v <= 1.0 else max(0.20, 1.0 - corr_v / max(100.0, a.base_def))
    else:
        a.tile_def_mult = 1.0
    if tk == "tile_healing":
        hv = float(tbb.get("value", 0.0))
        a.tile_regen_hps = (a.max_hp * hv) if (0.0 < hv <= 0.50) else (hv if hv > 1.0 else max(45.0, a.max_hp * 0.03))
    else:
        a.tile_regen_hps = 0.0
    a.tile_volcano_dmg = 0.0
    a.tile_volcano_cd = 0.0
    a.tile_volcano_timer = 0.0
    if tk in ("tile_volcano", "tile_volspread"):
        a.tile_volcano_dmg = float(tbb.get("damage", 800.0))
        cd_lo = float(tbb.get("cd_min", tbb.get("interval", 8.0)))
        cd_hi = float(tbb.get("cd_max", cd_lo))
        a.tile_volcano_cd = max(2.0, 0.5 * (cd_lo + cd_hi))
        a.tile_volcano_timer = a.tile_volcano_cd * 0.5
        a.tile_hazard_dps = 0.0
    elif tk in HAZARD_TILE_KEYS and tk not in ("tile_corrosion", "tile_corrosion_2", "tile_defbreak", "tile_mire", "tile_quicksand", "tile_icestr", "tile_deepsea"):
        dmg_bb = float(tbb.get("damage", 0.0))
        int_bb = max(0.1, float(tbb.get("interval", 1.0)))
        a.tile_hazard_dps = (dmg_bb / int_bb) if dmg_bb > 0.0 else 35.0
    else:
        a.tile_hazard_dps = 0.0
    a.tile_air_atk_mult = float(tbb.get("atk_scale", 1.20)) if tk == "tile_gazebo" else 1.0
    a.tile_aspd_bonus = (
        float(tbb.get("attack_speed", 30.0))
        if tk == "tile_gazebo"
        else (-abs(float(tbb.get("attack_speed", 30.0))) if tk == "tile_deepsea" else 0.0)
    )
    a.tile_force_bonus = int(round(float(tbb.get("base_force_level", 1.0)))) if tk == "tile_bigforce" else 0
    a.tile_camouflage = tk in CAMOUFLAGE_TILE_KEYS


# ------------------------------------------------------------------ Deploy Ordering & Core Simulator
def _estimate_unit_wave_windows(
    allies: Sequence[_AllyUnit],
    schedule: StageBattleSchedule,
) -> tuple[dict[int, float], dict[int, float]]:
    """Estimate earliest enemy arrival & latest enemy presence time inside each ally's coverage."""
    first_t: dict[int, float] = {a.uid: 9999.0 for a in allies}
    last_t: dict[int, float] = {a.uid: 0.0 for a in allies}
    if not schedule.spawns:
        return first_t, last_t

    # Map each route_index -> earliest/latest spawn times and average real move speed
    rt_first_sp: dict[int, float] = {}
    rt_last_sp: dict[int, float] = {}
    rt_spd_sum: dict[int, float] = {}
    rt_spd_cnt: dict[int, int] = {}
    for sp in schedule.spawns:
        r_idx = sp.route_index
        if r_idx not in rt_first_sp or sp.spawn_time < rt_first_sp[r_idx]:
            rt_first_sp[r_idx] = sp.spawn_time
        if r_idx not in rt_last_sp or sp.spawn_time > rt_last_sp[r_idx]:
            rt_last_sp[r_idx] = sp.spawn_time
        rt_spd_sum[r_idx] = rt_spd_sum.get(r_idx, 0.0) + max(0.15, float(sp.enemy.move_speed) * 0.5)
        rt_spd_cnt[r_idx] = rt_spd_cnt.get(r_idx, 0) + 1

    # Precompute route cell arrival offsets (seconds after spawn) per route_index
    route_cell_times: dict[int, list[tuple[int, int, float]]] = {}
    for r_idx, rt in schedule.routes.items():
        avg_spd = rt_spd_sum.get(r_idx, 0.45) / max(1, rt_spd_cnt.get(r_idx, 1))
        pts: list[tuple[int, int, float]] = []
        elapsed = 0.0
        for i, stp in enumerate(rt.steps):
            if i > 0:
                prev = rt.steps[i - 1]
                if not stp.teleport_jump:
                    elapsed += math.hypot(stp.col - prev.col, stp.row - prev.row) / avg_spd
            pts.append((int(round(stp.row)), int(round(stp.col)), elapsed))
            elapsed += stp.wait_sec
        route_cell_times[r_idx] = pts

    for a in allies:
        cov = a.base_cells | a.skill_cells | {(a.hint.row, a.hint.col)}
        for r_idx, pts in route_cell_times.items():
            if r_idx not in rt_first_sp:
                continue
            sp0 = rt_first_sp[r_idx]
            sp1 = rt_last_sp[r_idx]
            for pr, pc, off in pts:
                if (pr, pc) in cov:
                    t0 = sp0 + off
                    t1 = sp1 + off + 8.0
                    if t0 < first_t[a.uid]:
                        first_t[a.uid] = t0
                    if t1 > last_t[a.uid]:
                        last_t[a.uid] = t1

    # Pure healers inherit the earliest/latest combat window of allies they actually cover
    for a in allies:
        if not a.is_pure_heal:
            continue
        h_cov = a.base_cells | a.skill_cells
        cov_firsts = [
            first_t[al.uid]
            for al in allies
            if al.uid != a.uid and (not al.is_trap) and (al.hint.row, al.hint.col) in h_cov and first_t[al.uid] < 9000.0
        ]
        cov_lasts = [
            last_t[al.uid]
            for al in allies
            if al.uid != a.uid and (not al.is_trap) and (al.hint.row, al.hint.col) in h_cov and last_t[al.uid] > 0.0
        ]
        if cov_firsts:
            first_t[a.uid] = min(cov_firsts)
        if cov_lasts:
            last_t[a.uid] = max(cov_lasts)
    return first_t, last_t


def _auto_deploy_sort_key(
    u: _AllyUnit,
    *,
    first_arrival: dict[int, float],
    has_ranged_threat: bool,
    earliest_arrival: float = 0.0,
) -> tuple[int, int, float, float]:
    """Compute tactical auto-deploy order (temporal lane phase -> wave urgency -> ranged aggro)."""
    arr = first_arrival.get(u.uid, 9999.0)
    # Temporally separated late lanes (e.g., Phase-2 lane starting 16s+ after Phase-1) deploy AFTER early-lane ops,
    # except pure DP-generating vanguards (Pioneer/Flagbearer) which always start early!
    is_late_lane = (arr < 9000.0) and (earliest_arrival < 9000.0) and (arr >= earliest_arrival + 16.0)
    wave_phase = 1 if (is_late_lane and u.dp_gen_amount <= 0.0) else 0

    if u.is_token:
        if u.deploy_cost <= 0.1 and not u.is_trap:
            return (wave_phase, 0, arr, 0.0)
        if not u.is_ranged and not u.is_trap and u.base_block >= 1:
            return (wave_phase, 1, arr, u.deploy_cost)
        if not u.is_trap:
            return (wave_phase, 2, arr, u.deploy_cost)
        return (wave_phase, 4, arr, u.deploy_cost)

    if u.hint.role_tag == "뱅가드":
        return (wave_phase, 0, arr, u.deploy_cost)

    if has_ranged_threat:
        # Authentic Arknights ranged-aggro order:
        # urgent early blocker (<22s) -> ranged DPS -> main tank (deployed LATER to absorb ranged hits!) -> healer -> 0-block burst
        if not u.is_ranged and u.base_block >= 1 and arr <= 22.0:
            return (wave_phase, 1, arr, u.deploy_cost)
        if u.hint.role_tag in ("대공/원딜", "원거리/마딜"):
            return (wave_phase, 2, arr, u.deploy_cost)
        if not u.is_ranged and u.base_block >= 2:
            return (wave_phase, 3, arr, u.deploy_cost)
        if not u.is_ranged and u.base_block >= 1:
            return (wave_phase, 3, arr + 5.0, u.deploy_cost)
        if u.is_pure_heal:
            return (wave_phase, 4, arr, u.deploy_cost)
        return (wave_phase, 5, arr, u.deploy_cost)

    if not u.is_ranged and u.base_block >= 2:
        return (wave_phase, 1, arr, u.deploy_cost)
    if not u.is_ranged and u.base_block >= 1:
        return (wave_phase, 2, arr, u.deploy_cost)
    if u.hint.role_tag in ("대공/원딜", "원거리/마딜"):
        return (wave_phase, 2, arr, u.deploy_cost)
    if u.is_pure_heal:
        return (wave_phase, 3, arr, u.deploy_cost)
    return (wave_phase, 4, arr, u.deploy_cost)


def compute_default_deploy_order(
    stage: StageProfile,
    placements: Sequence[TilePlacementHint],
    *,
    level_json: dict[str, Any] | None = None,
    stage_repo: StageRepository | None = None,
    roster: UserRoster | None = None,
) -> list[TilePlacementHint]:
    """Order `placements` into the recommended tactical deployment sequence for UI & simulation."""
    if not placements:
        return []
    if level_json is None and stage_repo is not None:
        level_json = stage_repo.load_level_json_for_stage(stage.stage_id)
    schedule = extract_battle_schedule(stage, level_json)
    allies = [_build_ally_unit(i, h, stage, roster) for i, h in enumerate(placements)]
    first_arr, _ = _estimate_unit_wave_windows(allies, schedule)
    valid_arrs = [v for v in first_arr.values() if v < 9000.0]
    earliest_arr = min(valid_arrs) if valid_arrs else 0.0
    has_ranged_threat = (float(stage.enemies.ranged_enemy_count) / max(1, int(stage.enemies.total_enemies))) >= 0.12
    op_allies = [u for u in allies if not u.is_token]
    tok_allies = [u for u in allies if u.is_token]
    ordered_ops = sorted(
        op_allies,
        key=lambda u: _auto_deploy_sort_key(
            u, first_arrival=first_arr, has_ranged_threat=has_ranged_threat, earliest_arrival=earliest_arr
        ),
    )
    ordered_toks = sorted(
        tok_allies,
        key=lambda u: _auto_deploy_sort_key(
            u, first_arrival=first_arr, has_ranged_threat=has_ranged_threat, earliest_arrival=earliest_arr
        ),
    )
    # Strictly place each summon/trap AFTER its owning operator (never before owner!)
    result: list[TilePlacementHint] = []
    used_tok_uids: set[int] = set()
    for op_u in ordered_ops:
        result.append(op_u.hint)
        op_rc = (op_u.hint.row, op_u.hint.col)
        op_cid = op_u.hint.loadout.operator.char_id
        for tu in ordered_toks:
            if tu.uid in used_tok_uids:
                continue
            if tu.hint.owner_rc == op_rc or tu.hint.loadout.operator.char_id == op_cid:
                used_tok_uids.add(tu.uid)
                if tu.hint.owner_rc != op_rc:
                    result.append(
                        TilePlacementHint(
                            row=tu.hint.row,
                            col=tu.hint.col,
                            direction=tu.hint.direction,
                            loadout=tu.hint.loadout,
                            role_tag=tu.hint.role_tag,
                            reason=tu.hint.reason,
                            base_range_cells=tu.hint.base_range_cells,
                            skill_range_cells=tu.hint.skill_range_cells,
                            base_range_id=tu.hint.base_range_id,
                            skill_range_label=tu.hint.skill_range_label,
                            is_token=True,
                            token_name=tu.hint.token_name,
                            token_index=tu.hint.token_index,
                            token_total=tu.hint.token_total,
                            uses_deploy_limit=tu.hint.uses_deploy_limit,
                            owner_rc=op_rc,
                            pre_deployed=tu.hint.pre_deployed,
                        )
                    )
                else:
                    result.append(tu.hint)
    return result


def build_predefined_roster(stage: StageProfile) -> UserRoster | None:
    """Construct an exact `UserRoster` reflecting fixed `(phase, level, favor_percent, skill_level, potential, module)`."""
    if not stage.predefined_units:
        return None
    # Include ALL predefined units (even `hidden=True` scripted unlocks like TR-5 Durin / 1-11 Adnachiel)
    # so no predefined unit ever silently falls back to E2 Lv90 MAX! Prefer non-hidden if duplicate char_id.
    entries: dict[str, RosterEntry] = {}
    entry_hidden: dict[str, bool] = {}
    for pu in stage.predefined_units:
        prev = entries.get(pu.char_id)
        prev_hid = entry_hidden.get(pu.char_id, True)
        should_set = (
            prev is None
            or (prev_hid and not pu.hidden)
            or (prev_hid == pu.hidden and (pu.phase, pu.level) > (prev.phase, prev.level))
        )
        if should_set:
            entries[pu.char_id] = RosterEntry(
                char_id=pu.char_id,
                owned=True,
                phase=pu.phase,
                level=pu.level,
                favor_percent=pu.favor_percent,
                skill_level=pu.main_skill_lvl,
                potential_rank=pu.potential_rank,
                equip_id=pu.equip_id,
                equip_level=pu.equip_level,
                skill_slot_override=pu.skill_slot,
            )
            entry_hidden[pu.char_id] = pu.hidden
    return UserRoster(restrict_to_owned=bool(stage.is_predefined), entries=entries) if entries else None


def apply_predefined_roster_overlay(
    stage: StageProfile,
    roster: UserRoster | None = None,
) -> UserRoster | None:
    """Enforce exact fixed stage specs on predefined stages & overlay pre-deployed story guests on normal stages."""
    if not stage.predefined_units:
        return roster
    pre_r = build_predefined_roster(stage)
    if pre_r is None:
        return roster
    # On official fixed-squad stages, fixed specs ALWAYS override any caller/user roster!
    if stage.is_predefined:
        return pre_r
    # On normal stages with pre-deployed story guest units (e.g. 14-20 Logos), overlay fixed specs on user roster
    base = roster or UserRoster()
    merged = dict(base.entries)
    merged.update(pre_r.entries)
    return base.model_copy(update={"entries": merged})


def simulate_stage_battle(
    stage: StageProfile,
    placements: Sequence[TilePlacementHint],
    *,
    level_json: dict[str, Any] | None = None,
    stage_repo: StageRepository | None = None,
    roster: UserRoster | None = None,
    challenge_mode: bool = False,
    respect_input_order: bool = False,
    retreat_policies: dict[tuple[int, int], str] | None = None,
    skill_timings: dict[tuple[int, int], str] | None = None,
    redeploy_targets: dict[tuple[int, int], TilePlacementHint] | None = None,
    pre_deployed_rcs: set[tuple[int, int]] | None = None,
    scripted_events: Sequence[dict[str, Any]] | None = None,
    dt: float = 0.20,
    snapshot_interval: float = 0.60,
    _schedule: StageBattleSchedule | None = None,
    _danger_map: Any | None = None,
    _enemy_threat_cache: dict[str, float] | None = None,
) -> BattleSimResult:
    """Run a 0.2s-tick tactical battle simulation with DP economy, dynamic wave gating, runes, and enemy abilities."""
    if _schedule is not None:
        schedule = _schedule
    else:
        if level_json is None and stage_repo is not None:
            level_json = stage_repo.load_level_json_for_stage(stage.stage_id)
        schedule = extract_battle_schedule(stage, level_json, challenge_mode=challenge_mode)

    from src.danger_zone import compute_stage_danger_map, score_enemy_threat_weight

    danger_map = _danger_map if _danger_map is not None else compute_stage_danger_map(stage, level_json)
    if _enemy_threat_cache is None:
        _enemy_threat_cache = {
            en.enemy_id: score_enemy_threat_weight(en) for en in stage.enemies.entries
        }
    _stage_ref_threat = max(3.2, max(_enemy_threat_cache.values(), default=2.0) * 1.35)
    _stage_rows = stage.tiles.rows
    _stage_cols = stage.tiles.cols

    # Always enforce exact fixed stage specs on predefined stages (and overlay story guests on normal stages)!
    roster = apply_predefined_roster_overlay(stage, roster)

    runes = (
        _parse_stage_runes(level_json, challenge_mode=challenge_mode, map_rows=stage.tiles.rows)
        if (_schedule is not None and level_json is not None and schedule.runes == StageRuneModifiers())
        else schedule.runes
    )
    scheduled_spawns_count = len(schedule.spawns)
    total_enemies = sum(1 for sp in schedule.spawns if not sp.enemy.not_count_in_total)
    max_lp = max(1, int(runes.global_lifepoint if runes.global_lifepoint is not None else stage.max_life_point))
    life_points = max_lp
    dp = max(0.0, float(stage.initial_cost) + float(runes.global_initial_cost_add))
    max_dp = float(runes.global_max_cost if runes.global_max_cost is not None else stage.max_cost)
    dp_rate = (
        0.0
        if runes.disable_natural_dp
        else (1.0 / max(0.1, float(stage.cost_increase_time))) * max(0.1, float(runes.cost_recovery_mul))
    )
    char_limit = max(1, int(stage.character_limit) + int(runes.global_placable_delta))

    # Initialize battlefield gimmick devices (`predefines.tokenInsts`: Ballista, Mine, Gramophone, Blizzard, Electric, Crate)
    battle_devices: list[_BattleDevice] = []
    for pdev in stage.predefined_devices:
        if pdev.is_card or pdev.row < 0 or pdev.col < 0:
            continue
        unl_t = float(schedule.predef_unlock_times.get(pdev.alias or pdev.device_id, 0.0))
        battle_devices.append(
            _BattleDevice(
                device_id=pdev.device_id,
                alias=pdev.alias,
                row=pdev.row,
                col=pdev.col,
                direction=pdev.direction,
                level=pdev.level,
                active=(not pdev.hidden) or (unl_t <= 0.0 and pdev.alias not in schedule.predef_unlock_times),
                unlock_at_sec=unl_t if pdev.hidden else 0.0,
                cd_left=3.0 if pdev.device_id == "trap_007_ballis" else (5.0 if pdev.device_id in ("trap_050_blizzard", "trap_019_electric") else 0.0),
                blackboard=dict(pdev.blackboard),
            )
        )
    triggered_branches: set[str] = set()
    pending_branch_spawns: list[tuple[float, SimSpawnEvent]] = []

    # Child spawn pool (with stage runes applied!) for authentic death-split & periodic summon skills
    spawn_pool_runed: dict[str, StageEnemyEntry] = {
        eid: _apply_runes_to_enemy_spec(ent, runes)
        for eid, ent in (stage.enemies.spawn_pool or {}).items()
    }
    for ent in stage.enemies.entries:
        if ent.enemy_id not in spawn_pool_runed:
            spawn_pool_runed[ent.enemy_id] = _apply_runes_to_enemy_spec(ent, runes)

    grid = stage.tile_grid
    rows = len(grid)
    cols = len(grid[0]) if rows else 0
    hole_set = {
        (r, c)
        for r in range(rows)
        for c in range(cols)
        if grid[r][c].tile_key == "tile_hole"
    }
    legal_melee_tiles: list[tuple[int, int]] = [
        (r, c)
        for r in range(rows)
        for c in range(cols)
        if grid[r][c].buildable_type in ("MELEE", "ALL") and (r, c) not in runes.forbid_locations
    ]
    legal_ranged_tiles: list[tuple[int, int]] = [
        (r, c)
        for r in range(rows)
        for c in range(cols)
        if grid[r][c].buildable_type in ("RANGED", "ALL") and (r, c) not in runes.forbid_locations
    ]
    legal_flex_tiles: list[tuple[int, int]] = list(dict.fromkeys([*legal_melee_tiles, *legal_ranged_tiles]))

    # Build ally entities & strictly link every summon/trap to its owning operator
    allies: list[_AllyUnit] = []
    owner_uid_by_rc: dict[tuple[int, int], int] = {}
    owner_uid_by_char: dict[str, int] = {}
    pol_map = retreat_policies or {}
    sk_timing_map = skill_timings or {}
    redep_map = redeploy_targets or {}
    for uid, hint in enumerate(placements):
        unit = _build_ally_unit(uid, hint, stage, roster)
        if not unit.is_trap:
            if runes.char_hp_mul != 1.0:
                unit.max_hp = max(100.0, unit.max_hp * runes.char_hp_mul)
                unit.hp = unit.max_hp
            if runes.char_atk_mul != 1.0:
                unit.base_atk *= runes.char_atk_mul
                unit.active_atk *= runes.char_atk_mul
            if runes.char_def_mul != 1.0:
                unit.base_def *= runes.char_def_mul
                unit.active_def *= runes.char_def_mul
            if runes.char_respawn_mul != 1.0:
                unit.respawn_time = max(1.0, unit.respawn_time * runes.char_respawn_mul)
            # Apply profession/buildable-scoped cost & block runes (e.g. Caster 3x DP, -1 block)
            b_side = "RANGED" if unit.is_ranged else "MELEE"
            for pm_r, bm_r, sc_r in runes.char_cost_rules:
                if (pm_r == "ALL" or pm_r == unit.profession) and (bm_r == "ALL" or bm_r == b_side):
                    unit.deploy_cost = float(max(0, int(round(unit.deploy_cost * sc_r))))
            for pm_r, bm_r, dv_r in runes.char_block_rules:
                if (pm_r == "ALL" or pm_r == unit.profession) and (bm_r == "ALL" or bm_r == b_side):
                    unit.base_block = max(0, unit.base_block + dv_r)
                    unit.active_block = max(0, unit.active_block + dv_r)
            # Honor scripted ACTIVATE_PREDEFINED unlock timestamps for hidden predefined cards
            cid_u = hint.loadout.operator.char_id
            if cid_u in schedule.predef_unlock_times and any(
                pu.char_id == cid_u and pu.hidden and not pu.pre_deployed for pu in stage.predefined_units
            ):
                unit.unlock_at_sec = float(schedule.predef_unlock_times[cid_u])
        rc_key = (hint.row, hint.col)
        pol = pol_map.get(rc_key, "auto")
        if pol in ("auto", "keep", "swap_out", "after_skill", "lane_clear"):
            unit.retreat_policy = pol
        sk_tm = sk_timing_map.get(rc_key, "auto")
        if sk_tm in ("auto", "immediate", "save_high_threat", "save_emergency"):
            unit.skill_timing = sk_tm
        if rc_key in redep_map and not hint.is_token:
            unit.redeploy_hint = redep_map[rc_key]
        allies.append(unit)
        if not hint.is_token:
            owner_uid_by_rc[rc_key] = uid
            owner_uid_by_char[hint.loadout.operator.char_id] = uid

    for u in allies:
        if u.is_token:
            resolved_uid = -1
            if u.hint.owner_rc is not None:
                resolved_uid = owner_uid_by_rc.get(u.hint.owner_rc, -1)
            if resolved_uid < 0:
                resolved_uid = owner_uid_by_char.get(u.hint.loadout.operator.char_id, -1)
            u.owner_uid = resolved_uid
            if resolved_uid >= 0 and allies[resolved_uid].token_respawn_delta != 0.0:
                u.respawn_time = max(1.0, u.respawn_time + allies[resolved_uid].token_respawn_delta)

    # Squad-wide passive respawn reduction (e.g., SilverAsh T2: -10%/-12% to ALL allies in squad)
    squad_respawn_mult = min((u.squad_respawn_mult for u in allies if not u.is_token), default=1.0)
    _script_mode = scripted_events is not None
    _script_queue: list[dict[str, Any]] = (
        sorted((dict(ev) for ev in scripted_events), key=lambda ev: float(ev.get("time_sec", 0.0)))
        if scripted_events is not None
        else []
    )
    _script_manual_uids: set[int] = set()
    if _script_mode:
        for u in allies:
            sk = u.hint.loadout.skill
            if sk is not None and sk.sp_cost > 0:
                st_str = str(sk.skill_type or "MANUAL").upper()
                if st_str not in ("AUTO", "PASSIVE"):
                    _script_manual_uids.add(u.uid)

    first_arrival, last_presence = _estimate_unit_wave_windows(allies, schedule)
    valid_arrs = [v for v in first_arrival.values() if v < 9000.0]
    earliest_arr = min(valid_arrs) if valid_arrs else 0.0
    has_ranged_threat = (float(stage.enemies.ranged_enemy_count) / max(1, int(stage.enemies.total_enemies))) >= 0.12

    # Precompute per-route cell sets & stage enemy threat thresholds for live lane-clear & skill-timing decisions
    route_cells_set: dict[int, frozenset[tuple[int, int]]] = {}
    route_steps_rc: dict[int, tuple[tuple[int, int], ...]] = {}
    for r_idx, rt in schedule.routes.items():
        pts_rc = tuple((int(round(s.row)), int(round(s.col))) for s in rt.steps)
        route_steps_rc[r_idx] = pts_rc
        route_cells_set[r_idx] = frozenset(pts_rc)

    if schedule.spawns:
        hp_sorted = sorted(float(sp.enemy.max_hp) for sp in schedule.spawns)
        median_enemy_hp = hp_sorted[len(hp_sorted) // 2]
        max_enemy_hp_stage = hp_sorted[-1]
    else:
        median_enemy_hp = 2000.0
        max_enemy_hp_stage = 2000.0
    high_hp_thresh = max(2400.0, median_enemy_hp * 1.55)
    has_distinct_high_hp = max_enemy_hp_stage >= high_hp_thresh

    if respect_input_order:
        # Follow explicit user ordering for operators; ensure tokens always sit after their owner
        ops_q = [u for u in allies if not u.is_token]
        toks_q = [u for u in allies if u.is_token]
        deploy_queue = []
        used_t: set[int] = set()
        for op_u in ops_q:
            deploy_queue.append(op_u)
            for tu in toks_q:
                if tu.uid not in used_t and tu.owner_uid == op_u.uid:
                    deploy_queue.append(tu)
                    used_t.add(tu.uid)
    else:
        ops_q = sorted(
            [u for u in allies if not u.is_token],
            key=lambda u: _auto_deploy_sort_key(
                u, first_arrival=first_arrival, has_ranged_threat=has_ranged_threat, earliest_arrival=earliest_arr
            ),
        )
        toks_q = sorted(
            [u for u in allies if u.is_token],
            key=lambda u: _auto_deploy_sort_key(
                u, first_arrival=first_arrival, has_ranged_threat=has_ranged_threat, earliest_arrival=earliest_arr
            ),
        )
        deploy_queue = []
        used_t = set()
        for op_u in ops_q:
            deploy_queue.append(op_u)
            for tu in toks_q:
                if tu.uid not in used_t and tu.owner_uid == op_u.uid:
                    deploy_queue.append(tu)
                    used_t.add(tu.uid)

    deploy_order_labels = [u.label for u in deploy_queue if not u.is_token]
    occupied_player_rcs = {(u.hint.row, u.hint.col) for u in allies}
    for hspec in extract_stage_helper_specs(stage, level_json):
        if (hspec.row, hspec.col) in occupied_player_rcs:
            continue
        hhint = _HelperHint(
            row=hspec.row,
            col=hspec.col,
            direction=hspec.direction,
            role_tag=hspec.role_tag,
            base_range_cells=hspec.range_cells,
            skill_range_cells=hspec.range_cells,
            loadout=_HelperLoadout(operator=_HelperOp(char_id=hspec.char_id)),
        )
        rc_set = frozenset(hspec.range_cells) | {(hspec.row, hspec.col)}
        h_unit = _AllyUnit(
            uid=len(allies),
            hint=hhint,  # type: ignore[arg-type]
            label=hspec.name,
            is_token=False,
            uses_deploy_limit=False,
            deploy_cost=0.0,
            max_hp=hspec.max_hp,
            hp=hspec.max_hp,
            base_atk=hspec.atk,
            active_atk=hspec.atk,
            base_def=hspec.defense,
            active_def=hspec.defense,
            res=hspec.res,
            base_bat=hspec.base_attack_time,
            active_bat=hspec.base_attack_time,
            base_block=hspec.block_cnt,
            active_block=hspec.block_cnt,
            base_targets=1,
            active_targets=1,
            hit_count=1,
            damage_type=hspec.damage_type,
            active_damage_type=hspec.damage_type,
            is_pure_heal=(hspec.damage_type == "HEAL"),
            is_hybrid_heal=False,
            is_ranged=hspec.is_ranged,
            ground_only=(not hspec.can_hit_air),
            air_priority=hspec.air_priority,
            can_stealth_reveal=False,
            can_silence=False,
            can_shift=False,
            dp_gen_amount=0.0,
            self_hps=0.0,
            respawn_time=99999.0,
            taunt=0,
            sp_cost=0.0,
            init_sp=0.0,
            duration=0.0,
            is_infinite=False,
            is_power_strike=False,
            is_trap=False,
            trap_stock=0,
            base_cells=rc_set,
            skill_cells=rc_set,
            retreat_policy="keep",
            original_rc=(hspec.row, hspec.col),
            is_stage_helper=True,
        )
        allies.append(h_unit)
        deploy_queue.append(h_unit)
    deploy_counter = 0

    enemies: list[_EnemyUnit] = []
    next_spawn_idx = 0
    next_eid = 0
    killed = 0
    leaked = 0
    ally_deaths = 0
    retreats = 0
    events: list[SimEvent] = []
    frames: list[SimFrameSnapshot] = []
    active_blasts: list[tuple[float, SimFrameBlast]] = []
    peak_dp_wait = 0.0

    max_t = estimate_schedule_horizon(schedule)

    def _active_deploy_used() -> int:
        return sum(1 for a in allies if a.deployed and a.uses_deploy_limit)

    def _is_high_threat_spec(spec: StageEnemyEntry, a: _AllyUnit) -> bool:
        if spec.level_type in ("BOSS", "ELITE"):
            return True
        if has_distinct_high_hp and float(spec.max_hp) >= high_hp_thresh:
            return True
        if float(spec.atk) >= a.max_hp * 0.42:
            return True
        if a.active_damage_type == "ARTS" and float(spec.defense) >= 220.0:
            return True
        return False

    def _unit_lane_cov(a: _AllyUnit) -> set[tuple[int, int]]:
        if not a.is_pure_heal:
            return set(a.base_cells) | set(a.skill_cells) | {(a.hint.row, a.hint.col)}
        h_cov = a.base_cells | a.skill_cells
        combined: set[tuple[int, int]] = set()
        for al in allies:
            if al.uid == a.uid or al.is_trap or al.permanently_retired:
                continue
            if (al.hint.row, al.hint.col) in h_cov:
                if al.deployed or al.deploy_count == 0:
                    combined.update(al.base_cells)
                    combined.update(al.skill_cells)
                    combined.add((al.hint.row, al.hint.col))
        return combined

    def _is_unit_lane_finished(a: _AllyUnit, cur_live_enemies: Sequence[_EnemyUnit], cur_t: float) -> bool:
        """Return True iff ZERO alive enemies and ZERO future spawns will ever intersect `a`'s lane/coverage."""
        if a.blocked_enemy_ids:
            return False
        cov = _unit_lane_cov(a)
        if not cov:
            # Healer with no active or future allies inside its range
            return a.is_pure_heal and (cur_t - a.deployed_at_sec >= 5.0)
        # 1) Check any unspawned enemies whose route intersects `cov`
        for si in range(next_spawn_idx, scheduled_spawns_count):
            sp_rem = schedule.spawns[si]
            rc_set = route_cells_set.get(sp_rem.route_index)
            if rc_set and not rc_set.isdisjoint(cov):
                return False
        # 2) Check any currently alive enemies whose remaining route intersects `cov`
        for en_l in cur_live_enemies:
            if not en_l.alive:
                continue
            if (int(round(en_l.row)), int(round(en_l.col))) in cov:
                return False
            stp_list = en_l.route.steps
            for s_i in range(en_l.step_idx, len(stp_list)):
                stp = stp_list[s_i]
                if (int(round(stp.row)), int(round(stp.col))) in cov:
                    return False
        return True

    def _high_threat_approaching(
        a: _AllyUnit,
        cur_live_enemies: Sequence[_EnemyUnit],
        cur_t: float,
        horizon_sec: float = 12.0,
    ) -> bool:
        """True if a high-threat enemy (not yet in skill_cells) will reach `a`'s coverage within `horizon_sec`."""
        cov = _unit_lane_cov(a) if a.is_pure_heal else a.skill_cells
        if not cov:
            return False
        for en_l in cur_live_enemies:
            if not en_l.alive or en_l.invisible:
                continue
            if a.ground_only and en_l.spec.motion == "FLY":
                continue
            if not _is_high_threat_spec(en_l.spec, a):
                continue
            if (int(round(en_l.row)), int(round(en_l.col))) in cov:
                continue
            spd = max(0.15, float(en_l.spec.move_speed) * 0.5)
            dist = 0.0
            px, py = en_l.col, en_l.row
            for s_i in range(en_l.step_idx, len(en_l.route.steps)):
                stp = en_l.route.steps[s_i]
                if not stp.teleport_jump:
                    dist += math.hypot(stp.col - px, stp.row - py)
                px, py = stp.col, stp.row
                if dist / spd > horizon_sec:
                    break
                if (int(round(stp.row)), int(round(stp.col))) in cov:
                    return True
        # Also check imminent unspawned high-threat enemies
        for si in range(next_spawn_idx, scheduled_spawns_count):
            sp_rem = schedule.spawns[si]
            if sp_rem.spawn_time > cur_t + horizon_sec:
                break
            if a.ground_only and sp_rem.enemy.motion == "FLY":
                continue
            if not _is_high_threat_spec(sp_rem.enemy, a):
                continue
            rc_set = route_cells_set.get(sp_rem.route_index)
            if rc_set and not rc_set.isdisjoint(cov):
                return True
        return False

    # Cache per-unit range offsets once so dynamic multi-tile redeployment is microsecond-fast
    from src.ranges import get_loadout_range_offsets, project_range_to_grid

    unit_range_offsets: dict[int, tuple[list[tuple[int, int]], list[tuple[int, int]], str, str]] = {}
    for u_ro in allies:
        if u_ro.is_token or u_ro.is_trap or u_ro.is_stage_helper:
            continue
        eff_ph_ro = u_ro.hint.loadout.operator.max_phase
        if roster is not None:
            sp_ro = resolve_operator_spec(u_ro.hint.loadout.operator, roster)
            if sp_ro.available:
                eff_ph_ro = sp_ro.phase
        unit_range_offsets[u_ro.uid] = get_loadout_range_offsets(u_ro.hint.loadout, phase=eff_ph_ro)

    def _select_dynamic_redeploy_hint(
        u: _AllyUnit,
        occupied_set: set[tuple[int, int]],
        cur_live_enemies: Sequence[_EnemyUnit],
        deployed_list: Sequence[_AllyUnit],
        cur_t: float,
    ) -> TilePlacementHint | None:
        """Pick the highest-value unoccupied tile & facing direction for a redeploying or blocked bench unit.

        Returns `None` when a Fast-Redeploy / Helidrop has no active target worth dropping on yet
        or when zero legal unoccupied tiles exist on the map.
        """
        if u.is_token or u.is_trap or u.hint.pre_deployed:
            return u.hint
        ro_info = unit_range_offsets.get(u.uid)
        if ro_info is None:
            return u.hint
        b_offs, s_offs, b_rid, s_lbl = ro_info
        has_dist_sk = set(s_offs) != set(b_offs)

        can_high_m = u.hint.loadout.features.get("high_ground_melee", 0.0) >= 0.5
        cand_pool = (
            legal_ranged_tiles
            if u.is_ranged
            else (legal_flex_tiles if can_high_m else legal_melee_tiles)
        )
        avail_tiles = [rc for rc in cand_pool if rc not in occupied_set]
        if not avail_tiles:
            return None

        # Fast-redeploy / helidrop units wait in hand until a live or imminent (<=3s) threat exists
        is_helidrop = u.is_fast_redeploy or u.on_deploy_aoe_atk_scale > 0.0
        if is_helidrop and u.deploy_count >= 1 and not cur_live_enemies:
            imminent = any(
                schedule.spawns[si].spawn_time <= cur_t + 3.0
                for si in range(next_spawn_idx, min(scheduled_spawns_count, next_spawn_idx + 4))
            )
            if not imminent:
                return None

        # Build live ground & aerial threat heatmaps (heavily prioritizing unblocked & near-goal enemies)
        g_heat: dict[tuple[int, int], float] = {}
        a_heat: dict[tuple[int, int], float] = {}
        for en_h in cur_live_enemies:
            if not en_h.alive or en_h.invisible:
                continue
            base_w = 11.0 if en_h.spec.level_type == "BOSS" else (6.0 if en_h.spec.level_type == "ELITE" else 2.5)
            if en_h.blocked_by_uid < 0:
                base_w *= 2.8
            base_w *= 1.0 + 3.0 / max(1.0, float(en_h.remaining_steps))
            tgt_map = a_heat if en_h.spec.motion == "FLY" else g_heat
            erc_h = _enemy_tile_rc(en_h)
            tgt_map[erc_h] = tgt_map.get(erc_h, 0.0) + base_w
            stps_h = en_h.route.steps
            for off_i, decay in ((0, 0.85), (1, 0.65), (2, 0.45)):
                si_h = en_h.step_idx + off_i
                if si_h < len(stps_h):
                    pt_h = (int(round(stps_h[si_h].row)), int(round(stps_h[si_h].col)))
                    tgt_map[pt_h] = max(tgt_map.get(pt_h, 0.0), base_w * decay)

        # Light upcoming-wave heat if board is quiet
        f_heat: dict[tuple[int, int], float] = {}
        if len(g_heat) + len(a_heat) < 3:
            for si_f in range(next_spawn_idx, min(total_enemies, next_spawn_idx + 12)):
                sp_f = schedule.spawns[si_f]
                if sp_f.spawn_time > cur_t + 20.0:
                    break
                rc_f = route_cells_set.get(sp_f.route_index)
                if rc_f:
                    wf = 1.6 if sp_f.enemy.level_type in ("BOSS", "ELITE") else 0.7
                    for pt_f in rc_f:
                        f_heat[pt_f] = f_heat.get(pt_f, 0.0) + wf

        orig_rc = (u.hint.row, u.hint.col)
        orig_dir = u.hint.direction % 4
        deployed_by_rc = {(al.hint.row, al.hint.col): al for al in deployed_list if not al.is_trap}

        best_choice: tuple[float, int, int, int, list[tuple[int, int]], list[tuple[int, int]]] | None = None
        for r_c, c_c in avail_tiles:
            tk_c = grid[r_c][c_c].tile_key
            base_sc = 0.0
            if tk_c in HAZARD_TILE_KEYS and tk_c not in ("tile_mire", "tile_quicksand", "tile_icestr"):
                base_sc -= 3.2
            elif tk_c == "tile_defup" and not u.is_ranged:
                base_sc += 1.4
            elif tk_c == "tile_healing":
                base_sc += 1.1
            elif tk_c == "tile_gazebo" and u.air_priority:
                base_sc += 1.8

            for d_c in range(4):
                b_cells = project_range_to_grid(r_c, c_c, d_c, b_offs, rows, cols)
                s_cells = project_range_to_grid(r_c, c_c, d_c, s_offs, rows, cols) if has_dist_sk else b_cells
                sc = base_sc
                if u.is_pure_heal:
                    for pt_c in b_cells:
                        al_c = deployed_by_rc.get(pt_c)
                        if al_c is not None and not al_c.cannot_be_healed_by_allies:
                            hp_r = al_c.hp / max(1.0, al_c.max_hp)
                            sc += (7.5 if hp_r < 0.75 else (4.0 if hp_r < 0.95 else 2.0))
                            if not al_c.is_ranged:
                                sc += 1.8
                elif not u.is_ranged:
                    # Melee / blocker / helidrop: strong reward for dropping directly onto an active ground threat!
                    here_g = g_heat.get((r_c, c_c), 0.0)
                    here_f = f_heat.get((r_c, c_c), 0.0)
                    sc += here_g * 4.5 + here_f * 1.4
                    for pt_c in b_cells:
                        sc += g_heat.get(pt_c, 0.0) * 0.9 + (0.0 if u.ground_only else a_heat.get(pt_c, 0.0) * 0.6)
                        sc += f_heat.get(pt_c, 0.0) * 0.25
                    if is_helidrop and has_dist_sk:
                        for pt_c in s_cells:
                            sc += g_heat.get(pt_c, 0.0) * 0.55 + a_heat.get(pt_c, 0.0) * 0.45
                else:
                    air_w = 2.6 if u.air_priority else 1.25
                    for pt_c in b_cells:
                        sc += g_heat.get(pt_c, 0.0) * 1.4 + a_heat.get(pt_c, 0.0) * air_w + f_heat.get(pt_c, 0.0) * 0.30
                    if has_dist_sk:
                        for pt_c in s_cells:
                            sc += g_heat.get(pt_c, 0.0) * 0.45 + a_heat.get(pt_c, 0.0) * (air_w * 0.4)

                # Mild stability preference for previous tile ONLY when it still has active value
                if (r_c, c_c) == orig_rc and sc > 0.8:
                    sc += 1.5 + (0.3 if d_c == orig_dir else 0.0)

                if best_choice is None or sc > best_choice[0]:
                    best_choice = (sc, r_c, c_c, d_c, b_cells, s_cells)

        if best_choice is None:
            return None
        best_sc, br_c, bc_c, bd_c, bb_cells, bs_cells = best_choice
        # For helidrops on redeploy, don't waste a drop if no meaningful threat exists anywhere
        if is_helidrop and u.deploy_count >= 1 and best_sc < 1.5:
            return None
        if (br_c, bc_c) == orig_rc and bd_c == orig_dir:
            return u.hint
        return TilePlacementHint(
            row=br_c,
            col=bc_c,
            direction=bd_c,
            loadout=u.hint.loadout,
            role_tag=u.hint.role_tag,
            reason="동적 전술 재배치",
            base_range_cells=tuple(bb_cells),
            skill_range_cells=tuple(bs_cells),
            base_range_id=b_rid,
            skill_range_label=s_lbl,
            is_token=False,
            uses_deploy_limit=u.hint.uses_deploy_limit,
            pre_deployed=False,
        )

    def _is_shift_wall_cell(rr: int, cc: int) -> bool:
        """True if `(rr, cc)` is an impassable wall/highland obstacle (NOT a passable road and NOT a pit hole)."""
        if not (0 <= rr < rows and 0 <= cc < cols):
            return True
        if (rr, cc) in hole_set:
            return False
        cell_w = grid[rr][cc]
        return (
            cell_w.height_type == "HIGHLAND"
            or cell_w.passable_mask == "FLY_ONLY"
            or cell_w.tile_key in ("tile_wall", "tile_forbidden")
        )

    def _apply_shift_impulse(
        caster: _AllyUnit,
        en_s: _EnemyUnit,
        *,
        weight_reduction: int = 0,
        cur_t: float = 0.0,
    ) -> None:
        """Apply authentic Arknights Push / Pull kinematics (Force - Weight, 2D vector, friction, Unbalance)."""
        if not en_s.alive or en_s.spec.motion == "FLY" or en_s.revive_invuln > 0.0:
            return
        if not caster.shift_mode or caster.shift_force_level <= -90:
            return

        force_lv = int(caster.shift_force_level) + int(caster.tile_force_bonus)
        if caster.shift_race_force_bonus > 0 and "감염" in (en_s.spec.race or ""):
            force_lv += int(caster.shift_race_force_bonus)
        eff_weight = max(0, int(en_s.spec.mass_level) - max(0, int(weight_reduction)))
        final_force = force_lv - eff_weight

        # Weedy S3 distance-moved True Damage debuff applies on hit even before displacement
        if caster.shift_move_true_dmg_per_tile > 0.0 and caster.shift_move_true_dmg_dur > 0.0:
            en_s.move_true_dmg_per_tile = max(en_s.move_true_dmg_per_tile, caster.shift_move_true_dmg_per_tile)
            en_s.move_true_dmg_left = max(en_s.move_true_dmg_left, caster.shift_move_true_dmg_dur)

        # Final Force <= -3 -> completely immune to forced movement & unbalance!
        if final_force <= -3:
            return
        ff = min(3, final_force)

        # Enter Unbalance State: releases blocker, breaks charge & interrupts attack wind-up
        if en_s.blocked_by_uid >= 0:
            blk_u = allies[en_s.blocked_by_uid]
            if en_s.eid in blk_u.blocked_enemy_ids:
                blk_u.blocked_enemy_ids.remove(en_s.eid)
            en_s.blocked_by_uid = -1
        en_s.charge_time = 0.0
        en_s.atk_cd = max(en_s.atk_cd, 0.35)
        en_s.shift_source_label = caster.label
        en_s.shift_wall_stun_sec = max(en_s.shift_wall_stun_sec, caster.shift_wall_stun_sec)

        if caster.shift_mode == "PULL":
            dx_p = float(caster.hint.col) - en_s.col
            dy_p = float(caster.hint.row) - en_s.row
            dist_p = math.hypot(dx_p, dy_p)
            if dist_p <= 0.06:
                return
            ux, uy = dx_p / dist_p, dy_p / dist_p
            max_pull_d, pull_spd, min_dur = SHIFT_PULL_TABLE[ff]
            rem_d = min(max_pull_d, max(0.0, dist_p - 0.05))
            if rem_d <= 1e-4:
                return
            en_s.shift_is_pull = True
            en_s.shift_vx = ux * pull_spd
            en_s.shift_vy = uy * pull_spd
            en_s.shift_rem_dist = rem_d
            en_s.unbalance_left = max(en_s.unbalance_left, max(min_dur, rem_d / max(0.2, pull_spd)))
        else:
            if caster.shift_mode == "PUSH_RADIAL":
                dx_r = en_s.col - float(caster.hint.col)
                dy_r = en_s.row - float(caster.hint.row)
                d_r = math.hypot(dx_r, dy_r)
                if d_r > 1e-4:
                    ux, uy = dx_r / d_r, dy_r / d_r
                else:
                    ux, uy = SHIFT_DIR_VECTORS[caster.hint.direction % 4]
            else:
                ux, uy = SHIFT_DIR_VECTORS[caster.hint.direction % 4]
            _p_dist, p_v0, p_dur = SHIFT_PUSH_TABLE[ff]
            if en_s.unbalance_left > 0.0 and not en_s.shift_is_pull:
                # Stack vector velocity when hit by a combo shift mid-slide (clamped to authentic max slide speed)
                nvx = en_s.shift_vx + ux * p_v0
                nvy = en_s.shift_vy + uy * p_v0
                nspd = math.hypot(nvx, nvy)
                if nspd > 7.5:
                    nvx = (nvx / nspd) * 7.5
                    nvy = (nvy / nspd) * 7.5
                    nspd = 7.5
                en_s.shift_vx = nvx
                en_s.shift_vy = nvy
                en_s.unbalance_left = max(en_s.unbalance_left, nspd / SHIFT_FRICTION_ACCEL)
            else:
                en_s.shift_is_pull = False
                en_s.shift_vx = ux * p_v0
                en_s.shift_vy = uy * p_v0
                en_s.shift_rem_dist = 0.0
                en_s.unbalance_left = max(en_s.unbalance_left, p_dur)

    def _reanchor_enemy_route_step(en_a: _EnemyUnit) -> None:
        """Smoothly re-anchor `step_idx` to the closest non-teleport waypoint after a 2D shift slide."""
        stps = en_a.route.steps
        if len(stps) < 2:
            return
        best_i = en_a.step_idx
        best_d = 1e9
        for idx_s in range(len(stps) - 1):
            if stps[idx_s].teleport_jump:
                continue
            d_s = math.hypot(stps[idx_s].col - en_a.col, stps[idx_s].row - en_a.row)
            if d_s < best_d:
                best_d = d_s
                best_i = idx_s
        en_a.step_idx = best_i

    def _next_waiting_unit() -> _AllyUnit | None:
        # Prioritize fresh bench/queue operators first, then ready redeployable operators
        redeploy_cand: _AllyUnit | None = None
        for u in deploy_queue:
            if u.deployed or u.permanently_retired or u.cooldown_left > 0.0:
                continue
            if u.unlock_at_sec > 0.0 and t < u.unlock_at_sec - 1e-6:
                continue
            if (not u.is_token) and (
                u.hint.loadout.operator.char_id in runes.excluded_char_ids
                or u.profession in runes.excluded_professions
            ):
                continue
            if u.is_trap and u.trap_stock <= 0:
                continue
            if u.is_token and (u.owner_uid < 0 or not allies[u.owner_uid].deployed):
                continue
            if u.deploy_count == 0:
                return u
            if redeploy_cand is None:
                redeploy_cand = u
        return redeploy_cand

    def _dismiss_unit(
        a: _AllyUnit,
        enemy_by_eid_map: dict[int, _EnemyUnit],
        *,
        voluntary: bool,
        reason: str,
        cur_t: float,
    ) -> float:
        nonlocal dp, retreats, ally_deaths
        if not a.deployed:
            return 0.0
        a.deployed = False
        a.skill_left = 0.0
        a.infinite_on = False
        a.has_cast_skill = False
        eff_cd = a.respawn_time
        if not a.is_token and not a.is_trap:
            if squad_respawn_mult < 1.0:
                eff_cd *= squad_respawn_mult
            if a.respawn_time >= 180.0:
                rob_mults = [al.robot_respawn_mult for al in allies if al.deployed and al.robot_respawn_mult < 1.0]
                if rob_mults:
                    eff_cd *= min(rob_mults)
        a.cooldown_left = max(1.0, round(eff_cd, 1))
        for eid in a.blocked_enemy_ids:
            en_obj = enemy_by_eid_map.get(eid)
            if en_obj is not None and en_obj.blocked_by_uid == a.uid:
                en_obj.blocked_by_uid = -1
        a.blocked_enemy_ids.clear()

        refund = 0.0
        if voluntary:
            refund = a.retreat_refund_dp()
            dp = min(max_dp, dp + refund)
            a.retreat_count += 1
            if not a.is_token:
                retreats += 1
                if len(events) < 80:
                    events.append(
                        SimEvent(
                            round(cur_t, 1),
                            "RETREAT",
                            a.label,
                            (a.hint.col, a.hint.row),
                            f"전술 퇴각 (DP +{refund:.0f} · 쿨 {a.cooldown_left:.0f}s · {reason})",
                        )
                    )
        else:
            if a.is_stage_helper:
                a.permanently_retired = True
                a.cooldown_left = 99999.0
            elif not a.is_token:
                ally_deaths += 1
                events.append(
                    SimEvent(
                        round(cur_t, 1),
                        "ALLY_DOWN",
                        a.label,
                        (a.hint.col, a.hint.row),
                        f"HP 0 퇴각 (재배치 쿨 {a.cooldown_left:.0f}s)",
                    )
                )

        # Authentic Arknights rule: when an owner leaves the field, their summons leave too
        if not a.is_token:
            for tok in allies:
                if tok.is_token and tok.owner_uid == a.uid and tok.deployed and not tok.is_trap:
                    _dismiss_unit(tok, enemy_by_eid_map, voluntary=True, reason="소환자 퇴각", cur_t=cur_t)
        return refund

    def _record_frame(cur_t: float) -> None:
        fr_e = tuple(
            SimFrameEnemy(
                col=round(e.col, 2),
                row=round(e.row, 2),
                hp_ratio=round(max(0.0, min(1.0, e.hp / max(1.0, e.max_hp))), 2),
                is_fly=(e.spec.motion == "FLY"),
                is_boss=(e.spec.level_type == "BOSS"),
                is_stealth=e.spec.is_stealth,
                name=e.spec.name,
                is_reviving=(e.revive_invuln > 0.0),
                enemy_id=e.spec.enemy_id,
            )
            for e in enemies
            if e.alive and not e.invisible
        )
        def _is_skill_active(u: _AllyUnit) -> bool:
            return u.skill_left > 0.0 or u.infinite_on or u.ammo_left > 0

        fr_a_list: list[SimFrameAlly] = []
        for a in allies:
            if not a.deployed:
                continue
            own_active = _is_skill_active(a)
            tok_owner_active = (
                a.is_token
                and a.owner_uid >= 0
                and _is_skill_active(allies[a.owner_uid])
            )
            sk_act = own_active or tok_owner_active
            has_sk = (not a.is_token) and (not a.is_trap) and (a.sp_cost > 0.0 or a.is_ammo_skill or a.duration > 0.0)
            sp_r = (
                round(max(0.0, min(1.0, a.sp / a.sp_cost)), 2)
                if (has_sk and a.sp_cost > 0.0 and not own_active)
                else 0.0
            )
            sp_rdy = bool(has_sk and a.sp_cost > 0.0 and (not own_active) and a.sp >= a.sp_cost - 1e-6)
            if a.ammo_left > 0 and a.ammo_max > 0:
                sk_r = round(max(0.0, min(1.0, a.ammo_left / float(a.ammo_max))), 2)
            elif a.skill_left > 0.0 and a.duration > 0.0:
                sk_r = round(max(0.0, min(1.0, a.skill_left / a.duration)), 2)
            elif a.infinite_on:
                sk_r = 1.0
            else:
                sk_r = 0.0
            a_icon_id = a.hint.loadout.operator.char_id
            if a.is_token:
                tok_m = next(
                    (t for t in a.hint.loadout.operator.tokens if t.name == a.hint.token_name),
                    a.hint.loadout.operator.tokens[0] if a.hint.loadout.operator.tokens else None,
                )
                if tok_m is not None:
                    a_icon_id = tok_m.token_id
            fr_a_list.append(
                SimFrameAlly(
                    col=a.hint.col,
                    row=a.hint.row,
                    hp_ratio=round(max(0.0, min(1.0, a.hp / max(1.0, a.max_hp))), 2),
                    skill_active=sk_act,
                    is_token=a.is_token,
                    label=a.label,
                    direction=a.hint.direction,
                    role_tag=a.hint.role_tag,
                    deploy_order=a.deploy_order,
                    owner_rc=a.hint.owner_rc,
                    shield_stacks=a.shield_stacks,
                    barrier_ratio=round(max(0.0, min(3.0, a.barrier_hp / max(1.0, a.max_hp))), 2),
                    has_skill=has_sk,
                    sp_ratio=sp_r,
                    sp_ready=sp_rdy,
                    skill_ratio=sk_r,
                    ammo_left=a.ammo_left,
                    ammo_max=a.ammo_max if a.is_ammo_skill else 0,
                    is_infinite_active=a.infinite_on,
                    icon_id=a_icon_id,
                )
            )
        fr_a = tuple(fr_a_list)
        nxt_u = _next_waiting_unit()
        cur_blasts = tuple(b for exp_t, b in active_blasts if exp_t >= cur_t - 1e-6)
        cur_cds = tuple(
            sorted(
                (
                    (u.label, round(u.cooldown_left, 1))
                    for u in allies
                    if (not u.deployed) and (not u.is_token) and (not u.is_trap) and u.cooldown_left > 1e-6
                ),
                key=lambda pair: pair[1],
            )
        )
        # Compute live dynamic Danger Zone cells at `cur_t` from currently active/waiting/clustered enemies
        dyn_th: dict[tuple[int, int], float] = {}
        dyn_ex: dict[tuple[int, int], float] = {}
        for e in enemies:
            if not e.alive or e.invisible:
                continue
            er, ec = int(round(e.row)), int(round(e.col))
            if not (0 <= er < _stage_rows and 0 <= ec < _stage_cols):
                continue
            w_e = _enemy_threat_cache.get(e.spec.enemy_id)
            if w_e is None:
                w_e = score_enemy_threat_weight(e.spec)
                _enemy_threat_cache[e.spec.enemy_id] = w_e
            # Stopped/hovering enemies (e.g., CA-5 drones waiting mid-map) or blocked clusters create intense danger zones!
            state_mult = 1.45 if e.wait_left > 0.0 else (1.25 if e.blocked_by_uid >= 0 else 1.0)
            val_th = w_e * state_mult
            dyn_th[(er, ec)] = dyn_th.get((er, ec), 0.0) + val_th
            # Mild adjacent aura for visual cluster continuity
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nr, nc = er + dr, ec + dc
                if 0 <= nr < _stage_rows and 0 <= nc < _stage_cols:
                    dyn_th[(nr, nc)] = dyn_th.get((nr, nc), 0.0) + val_th * 0.28

            # Live incoming ally exposure from this enemy's attack / ranged / splash / AoE radius
            if e.spec.apply_way != "NONE":
                e_atk_f = (float(e.spec.atk) / 350.0) * (1.35 if (e.spec.deals_arts or e.spec.deals_true_damage) else 1.0)
                e_atk_f *= 1.0 + (0.6 if e.spec.splash_radius > 0.0 else 0.0) + (0.5 if e.spec.aoe_skill_radius > 0.0 else 0.0)
                dyn_ex[(er, ec)] = dyn_ex.get((er, ec), 0.0) + e_atk_f * (1.8 if e.spec.level_type == "BOSS" else 0.9)
                is_r_e = e.spec.apply_way in ("RANGED", "ALL") and e.spec.range_radius > 0.5
                p_rad = max(
                    float(e.spec.range_radius) if is_r_e else 0.0,
                    float(e.spec.aoe_skill_radius),
                    float(e.spec.aura_radius),
                )
                if p_rad >= 0.9:
                    r_int = int(math.ceil(min(4.0, p_rad)))
                    for nr in range(max(0, er - r_int), min(_stage_rows, er + r_int + 1)):
                        for nc in range(max(0, ec - r_int), min(_stage_cols, ec + r_int + 1)):
                            d_pt = math.hypot(nr - er, nc - ec)
                            if d_pt <= p_rad + 0.15:
                                fall = 1.0 - 0.35 * (d_pt / max(1.0, p_rad + 0.15))
                                dyn_ex[(nr, nc)] = dyn_ex.get((nr, nc), 0.0) + e_atk_f * 0.55 * fall

        dyn_cells_list: list[tuple[int, int, float, float]] = []
        all_dyn_rcs = set(dyn_th.keys()) | set(dyn_ex.keys())
        for rr, cc in all_dyn_rcs:
            tn = min(1.0, dyn_th.get((rr, cc), 0.0) / _stage_ref_threat)
            en_v = min(1.0, dyn_ex.get((rr, cc), 0.0) / 3.0)
            if max(tn, en_v) >= 0.24:
                dyn_cells_list.append((rr, cc, round(tn, 2), round(en_v, 2)))

        frames.append(
            SimFrameSnapshot(
                time_sec=round(cur_t, 1),
                dp=round(dp, 1),
                life_points=life_points,
                killed=killed,
                total_enemies=total_enemies,
                enemies=fr_e,
                allies=fr_a,
                deploy_used=_active_deploy_used(),
                deploy_limit=char_limit,
                next_deploy_label=nxt_u.label if nxt_u is not None else "",
                next_deploy_cost=int(round(nxt_u.current_deploy_cost())) if nxt_u is not None else 0,
                retreat_count=retreats,
                blasts=cur_blasts,
                cooldowns=cur_cds,
                danger_cells=tuple(dyn_cells_list),
            )
        )

    # Pre-deployed story units (`predefines.characterInsts`) start on the field at t=0.0s for 0 DP
    pre_dep_set = set(pre_deployed_rcs or ())
    for u in deploy_queue:
        if u.hint.pre_deployed or (u.hint.row, u.hint.col) in pre_dep_set:
            u.deployed = True
            u.last_paid_cost = 0.0
            u.deploy_count = 1
            u.deployed_at_sec = 0.0
            u.hp = u.max_hp
            u.sp = u.init_sp
            u.shield_stacks = u.shield_init_stacks
            u.barrier_hp = u.max_hp * u.barrier_on_deploy_ratio if u.barrier_on_deploy_ratio > 0.0 else 0.0
            deploy_counter += 1
            u.deploy_order = deploy_counter
            events.append(
                SimEvent(0.0, "DEPLOY", u.label, (u.hint.col, u.hint.row), "사전 배치 (고정)")
            )

    t = 0.0
    _record_frame(0.0)
    next_snap_t = snapshot_interval

    # Authentic multi-wave gating state (honors wave preDelay, postDelay, and maxTimeWaitingForNextWave!)
    use_dynamic_waves = len(schedule.waves) >= 2
    wave_spec_by_idx: dict[int, SimWaveSpec] = {ws.wave_idx: ws for ws in schedule.waves}
    active_wave_idx = 0
    wave_start_t = wave_spec_by_idx[0].pre_delay if 0 in wave_spec_by_idx else 0.0
    wave_spawns_done = False
    wave_done_at_t = 0.0

    def _spawn_enemy_unit(
        ent: StageEnemyEntry,
        rt: SimRoute,
        *,
        col: float,
        row: float,
        step_idx: int = 0,
        wave_idx: int = 0,
        wait_left: float = 0.0,
        wait_until_play_time: float = 0.0,
        is_child: bool = False,
    ) -> _EnemyUnit:
        nonlocal next_eid
        aoe_init = (
            float(ent.aoe_skill_init_cd)
            if ent.aoe_skill_init_cd > 0.0
            else (max(4.0, ent.aoe_skill_cooldown * 0.6) if ent.aoe_skill_cooldown > 0.0 else 0.0)
        )
        pwr_init = (
            float(ent.power_skill_init_cd)
            if ent.power_skill_init_cd > 0.0
            else (float(ent.power_skill_cooldown) if ent.power_skill_cooldown > 0.0 else 0.0)
        )
        dot_init = (
            float(ent.dot_skill_init_cd)
            if ent.dot_skill_init_cd > 0.0
            else (float(ent.dot_skill_cooldown) if ent.dot_skill_cooldown > 0.0 else 0.0)
        )
        sum_init = (
            float(ent.summon_init_cd)
            if ent.summon_init_cd > 0.0
            else (float(ent.summon_cooldown) if ent.summon_cooldown > 0.0 else 0.0)
        )
        en_u = _EnemyUnit(
            eid=next_eid,
            spec=ent,
            route=rt,
            col=col,
            row=row,
            hp=max(1.0, float(ent.max_hp)),
            max_hp=max(1.0, float(ent.max_hp)),
            wave_idx=wave_idx,
            step_idx=step_idx,
            wait_left=wait_left,
            wait_until_play_time=wait_until_play_time,
            aoe_skill_cd=aoe_init,
            power_skill_cd=pwr_init,
            dot_skill_cd=dot_init,
            heal_skill_cd=0.0,
            bind_cd=max(3.0, ent.bind_cooldown * 0.5) if ent.bind_duration > 0.0 else 0.0,
            summon_cd=sum_init,
            shield_stacks=int(ent.enemy_shield_stacks),
            shield_refresh_cd=float(ent.enemy_shield_cooldown),
            barrier_hp=float(ent.barrier_hp),
            is_spawned_child=is_child,
        )
        next_eid += 1
        enemies.append(en_u)
        return en_u

    def _enemy_eff_stats(en: _EnemyUnit) -> tuple[float, float, float, float, float]:
        """Compute live effective `(atk, def, res, attack_interval, move_speed)` including Phase 1/2 & Half-HP stances."""
        sp = en.spec
        hp_ratio = en.hp / max(1.0, en.max_hp)
        atk_m = 1.0
        def_m = 1.0
        res_m = 1.0
        aspd_v = float(sp.attack_speed)
        spd_v = float(sp.move_speed)

        if sp.has_phase_revive and not en.revived_once:
            # Phase 1 stance (e.g., Patriot Marching Stance: +200% DEF, +100% RES, +50% ATK!)
            atk_m += float(sp.phase1_atk_bonus)
            def_m += float(sp.phase1_def_bonus)
            res_m += float(sp.phase1_res_bonus)
        elif en.revived_once:
            atk_m += float(sp.phase_revive_atk_bonus or 0.25)
            def_m = max(0.1, def_m + float(sp.phase2_def_bonus))
            res_m = max(0.0, res_m + float(sp.phase2_res_bonus))
            aspd_v = max(20.0, aspd_v + float(sp.phase2_aspd_bonus))
            spd_v = max(0.05, spd_v + float(sp.phase2_move_speed_bonus))

        if sp.enrage_hp_ratio > 0.0 and hp_ratio <= sp.enrage_hp_ratio:
            atk_m += float(sp.enrage_atk_bonus)
        if hp_ratio <= 0.5:
            # Half-HP defensive stance (e.g., Talulah +100% DEF / +80% RES below 50% HP!)
            def_m += float(sp.halfhp_def_bonus)
            res_m += float(sp.halfhp_res_bonus)

        eff_atk = max(0.0, float(sp.atk) * atk_m)
        if en.necrosis_left > 0.0:
            eff_atk *= 0.50  # Necrosis elemental burst: -50% enemy ATK!
        eff_def = max(0.0, float(sp.defense) * def_m)
        if en.shred_left > 0.0:
            eff_def = max(0.0, (eff_def - en.def_shred_flat) * max(0.0, 1.0 - en.def_shred_pct))
        refrac = float(sp.refraction_res) if en.silenced_left <= 0.0 else 0.0
        eff_res = float(sp.magic_resistance) * res_m + refrac
        if en.shred_left > 0.0:
            eff_res = max(0.0, (eff_res - en.res_shred_flat) * max(0.0, 1.0 - en.res_shred_pct))
        if en.frozen_left > 0.0:
            eff_res = max(0.0, eff_res - 15.0)
        if en.burn_res_debuff_left > 0.0:
            eff_res = max(0.0, eff_res - 20.0)
        eff_res = min(95.0, max(0.0, eff_res))
        if en.cold_left > 0.0:
            aspd_v = max(20.0, aspd_v - 30.0)
        eff_bat = max(0.35, float(sp.base_attack_time) / max(0.2, aspd_v / 100.0))
        return (eff_atk, eff_def, eff_res, eff_bat, spd_v)

    while t <= max_t and life_points > 0:
        # 1) DP regeneration & redeploy cooldown ticks for all off-field units
        dp = min(max_dp, dp + dp_rate * dt)
        for u in allies:
            if not u.deployed and u.cooldown_left > 0.0:
                u.cooldown_left = max(0.0, u.cooldown_left - dt)
                if u.cooldown_left <= 1e-6:
                    u.cooldown_left = 0.0

        # 2) Spawn scheduled enemies (with authentic dynamic wave gating when stage has multiple waves)
        if use_dynamic_waves:
            # Check if current wave finished spawning and should unlock next wave
            if not wave_spawns_done:
                if next_spawn_idx >= scheduled_spawns_count or schedule.spawns[next_spawn_idx].wave_idx > active_wave_idx:
                    wave_spawns_done = True
                    wave_done_at_t = t
            if wave_spawns_done and next_spawn_idx < scheduled_spawns_count:
                cur_ws = wave_spec_by_idx.get(active_wave_idx, SimWaveSpec(active_wave_idx))
                wave_alive = any(
                    e.alive and (not e.is_spawned_child) and e.wave_idx <= active_wave_idx
                    for e in enemies
                )
                wait_expired = (
                    cur_ws.max_wait_sec >= 0.0
                    and (t - wave_done_at_t) >= cur_ws.max_wait_sec - 1e-6
                )
                if (not wave_alive) or wait_expired:
                    next_w_idx = schedule.spawns[next_spawn_idx].wave_idx
                    nxt_ws = wave_spec_by_idx.get(next_w_idx, SimWaveSpec(next_w_idx))
                    active_wave_idx = next_w_idx
                    wave_start_t = t + cur_ws.post_delay + nxt_ws.pre_delay
                    wave_spawns_done = False
                    rem_rel = max(
                        (sp.rel_spawn_time for sp in schedule.spawns[next_spawn_idx:] if sp.wave_idx == active_wave_idx),
                        default=0.0,
                    )
                    max_t = max(max_t, min(900.0, wave_start_t + rem_rel + 120.0))

            while next_spawn_idx < scheduled_spawns_count:
                sp_ev = schedule.spawns[next_spawn_idx]
                if sp_ev.wave_idx > active_wave_idx:
                    break
                if wave_start_t + sp_ev.rel_spawn_time > t + 1e-6:
                    break
                next_spawn_idx += 1
                rt = schedule.routes.get(sp_ev.route_index)
                if rt is None or not rt.steps:
                    continue
                s0 = rt.steps[0]
                _spawn_enemy_unit(
                    sp_ev.enemy,
                    rt,
                    col=s0.col,
                    row=s0.row,
                    step_idx=0,
                    wave_idx=sp_ev.wave_idx,
                    wait_left=s0.wait_sec,
                    wait_until_play_time=s0.wait_until_play_time,
                )
                if sp_ev.enemy.level_type == "BOSS":
                    events.append(
                        SimEvent(round(t, 1), "BOSS_SPAWN", sp_ev.enemy.name, (int(s0.col), int(s0.row)), "보스 출현")
                    )
        else:
            while next_spawn_idx < scheduled_spawns_count and schedule.spawns[next_spawn_idx].spawn_time <= t + 1e-6:
                sp_ev = schedule.spawns[next_spawn_idx]
                next_spawn_idx += 1
                rt = schedule.routes.get(sp_ev.route_index)
                if rt is None or not rt.steps:
                    continue
                s0 = rt.steps[0]
                _spawn_enemy_unit(
                    sp_ev.enemy,
                    rt,
                    col=s0.col,
                    row=s0.row,
                    step_idx=0,
                    wave_idx=sp_ev.wave_idx,
                    wait_left=s0.wait_sec,
                    wait_until_play_time=s0.wait_until_play_time,
                )
                if sp_ev.enemy.level_type == "BOSS":
                    events.append(
                        SimEvent(round(t, 1), "BOSS_SPAWN", sp_ev.enemy.name, (int(s0.col), int(s0.row)), "보스 출현")
                    )

        live_enemies = [e for e in enemies if e.alive]
        enemy_by_eid = {e.eid: e for e in live_enemies}

        # 2.4) Optional exact scripted interactive timeline replay (DEPLOY / RETREAT / REDEPLOY / SKILL)
        _script_skill_fire: set[int] = set()
        if _script_mode and _script_queue:
            occupied_sc = {(al.hint.row, al.hint.col) for al in allies if al.deployed and not al.is_trap}
            next_q: list[dict[str, Any]] = []
            for ev in _script_queue:
                ev_t = float(ev.get("time_sec", 0.0))
                if ev_t > t + 1e-4:
                    next_q.append(ev)
                    continue
                kind = str(ev.get("kind", "")).upper()
                uid = int(ev.get("uid", -1))
                if not (0 <= uid < len(allies)):
                    continue
                u = allies[uid]
                if kind == "RETREAT":
                    if u.deployed:
                        occupied_sc.discard((u.hint.row, u.hint.col))
                        _dismiss_unit(u, enemy_by_eid, voluntary=True, reason="RL 전술 퇴각", cur_t=t)
                        u.permanently_retired = False
                elif kind == "DEPLOY":
                    if u.deployed:
                        continue
                    hint_ev = ev.get("hint")
                    tgt_rc = (hint_ev.row, hint_ev.col) if hint_ev is not None else (u.hint.row, u.hint.col)
                    req_cost = u.current_deploy_cost()
                    slot_ok = (not u.uses_deploy_limit) or (_active_deploy_used() < char_limit)
                    if u.cooldown_left <= 1e-4 and dp + 1e-4 >= req_cost and slot_ok and tgt_rc not in occupied_sc:
                        if hint_ev is not None:
                            _relocate_ally_to_hint(u, hint_ev, stage)
                        dp = max(0.0, dp - req_cost)
                        u.deployed = True
                        occupied_sc.add((u.hint.row, u.hint.col))
                        u.last_paid_cost = req_cost
                        u.deploy_count += 1
                        u.deployed_at_sec = t
                        u.has_cast_skill = False
                        if u.skill_hp_applied > 0.0:
                            u.max_hp = max(300.0, u.max_hp - u.skill_hp_applied)
                            u.skill_hp_applied = 0.0
                        u.hp = u.max_hp
                        u.sp = u.init_sp
                        u.skill_left = 0.0
                        u.ammo_left = 0
                        u.infinite_on = False
                        u.shield_stacks = u.shield_init_stacks
                        u.shield_timer = u.shield_interval
                        u.barrier_hp = u.max_hp * u.barrier_on_deploy_ratio if u.barrier_on_deploy_ratio > 0.0 else 0.0
                        u.kill_aspd_stacks = 0
                        u.undying_left = 0.0
                        u.undying_triggered = False
                        u.skill_invuln_left = 0.0
                        u.stun_left = 0.0
                        if not u.is_token and not u.is_trap and u.sp_cost <= 0.0 and (u.duration > 0.0 or u.is_fast_redeploy):
                            u.skill_left = u.duration if u.duration > 0.0 else 6.0
                            u.has_cast_skill = True
                        u.atk_cd = 0.0
                        u.blocked_enemy_ids.clear()
                        deploy_counter += 1
                        u.deploy_order = deploy_counter
                    elif t - ev_t <= 20.0:
                        next_q.append(ev)
                elif kind == "SKILL":
                    if u.deployed and u.skill_left <= 0.0 and not u.infinite_on and u.sp_cost > 0.0:
                        if u.sp + 1e-4 >= u.sp_cost:
                            _script_skill_fire.add(uid)
                        elif t - ev_t <= 10.0:
                            next_q.append(ev)
            _script_queue = next_q

        # 2.5) Tactical Retreats (helldrop cycle, Phase-2 redeploy relocation, lane-finished DP refund, vanguard swap-out)
        def _finish_tactical_retreat(u_ret: _AllyUnit, reason_txt: str, *, allow_retire: bool = True) -> None:
            _dismiss_unit(u_ret, enemy_by_eid, voluntary=True, reason=reason_txt, cur_t=t)
            if u_ret.redeploy_hint is not None and not u_ret.relocated_once:
                _relocate_ally_to_hint(u_ret, u_ret.redeploy_hint, stage)
                u_ret.relocated_once = True
                u_ret.permanently_retired = False
            elif allow_retire:
                u_ret.permanently_retired = True

        for a in ([] if _script_mode else list(allies)):
            if not a.deployed or a.is_trap or a.is_token or a.retreat_policy == "keep":
                continue
            on_field_a = t - a.deployed_at_sec
            # (A) After-skill / fast-redeploy helldrop cycle
            auto_helldrop = a.retreat_policy == "auto" and a.is_fast_redeploy and a.dp_on_hit <= 0.0
            if (a.retreat_policy == "after_skill" or auto_helldrop) and a.has_cast_skill:
                if a.skill_left <= 0.0 and a.ammo_left <= 0 and not a.infinite_on and on_field_a >= 3.0:
                    if not a.blocked_enemy_ids or on_field_a >= max(8.0, a.duration + 2.0):
                        _finish_tactical_retreat(a, "스킬 종료 재배치", allow_retire=False)
                        continue
            # (B) Planned Phase-2 relocation or explicit `lane_clear` retreat the moment this lane has 0 live/future enemies!
            if on_field_a >= 4.0 and not a.blocked_enemy_ids:
                if a.redeploy_hint is not None and not a.relocated_once and _is_unit_lane_finished(a, live_enemies, t):
                    _finish_tactical_retreat(a, "라인 종료 · 재배치 이동", allow_retire=False)
                    continue
                if a.retreat_policy == "lane_clear" and _is_unit_lane_finished(a, live_enemies, t):
                    _finish_tactical_retreat(a, "담당 라인 종료 · DP 환급", allow_retire=True)
                    continue
            # (C) Authentic Vanguard safe handoff retreat: dying vanguard with no healer & rear blocker on same route
            if (
                a.retreat_policy in ("auto", "swap_out")
                and a.hint.role_tag == "뱅가드"
                and a.hp < a.max_hp * 0.28
                and a.blocked_enemy_ids
                and on_field_a >= 6.0
            ):
                covered_by_healer = any(
                    al.deployed and al.is_pure_heal and (a.hint.row, a.hint.col) in al.base_cells
                    for al in allies
                )
                if not covered_by_healer:
                    # Verify every blocked enemy has another deployed blocker with spare block further along its route
                    safe_handoff = True
                    for b_eid in a.blocked_enemy_ids:
                        b_en = enemy_by_eid.get(b_eid)
                        if b_en is None:
                            continue
                        rem_rcs = {
                            (int(round(stp.row)), int(round(stp.col)))
                            for stp in b_en.route.steps[b_en.step_idx + 1 :]
                        }
                        has_rear = any(
                            al.deployed
                            and al.uid != a.uid
                            and (not al.is_ranged)
                            and (not al.is_trap)
                            and (al.hint.row, al.hint.col) in rem_rcs
                            and len(al.blocked_enemy_ids) < al.base_block
                            for al in allies
                        )
                        if not has_rear:
                            safe_handoff = False
                            break
                    if safe_handoff:
                        _finish_tactical_retreat(a, "위기 회피 교대", allow_retire=(a.redeploy_hint is None))
                        continue

        # (D) Smart Deploy-Cap & DP-Funding Tactical Retreat:
        # When deploy cap is full (`_active_deploy_used() >= char_limit`) and a new/redeploying operator
        # needs to enter the field, evaluate every deployed operator's live necessity and retreat the
        # LEAST NEEDED unit so the incoming operator can deploy!
        def _unit_power_proxy(u_p: _AllyUnit) -> float:
            if u_p.is_pure_heal:
                return u_p.base_atk * 2.1 + u_p.max_hp * 0.2
            return u_p.base_atk * (1.0 + 0.35 * max(0, u_p.base_block)) + u_p.max_hp * 0.25

        def _deployed_necessity_score(
            a_u: _AllyUnit,
            w_u: _AllyUnit,
            dep_now: Sequence[_AllyUnit],
        ) -> float:
            on_f = t - a_u.deployed_at_sec
            nec = 0.0
            # Blocking enemies (especially Elites/Bosses or sole blocker on route) = highest necessity
            if a_u.blocked_enemy_ids:
                nec += 65.0 + 25.0 * len(a_u.blocked_enemy_ids)
                for b_id in a_u.blocked_enemy_ids:
                    b_en = enemy_by_eid.get(b_id)
                    if b_en is not None and b_en.spec.level_type in ("BOSS", "ELITE"):
                        nec += 50.0
            # Active burst skill running
            if a_u.skill_left > 0.0 or a_u.ammo_left > 0:
                nec += 35.0
            # Live enemies currently inside attack range
            if not a_u.is_pure_heal:
                in_rng_l = [
                    en_r for en_r in live_enemies
                    if en_r.alive and (not en_r.invisible) and _enemy_in_ally_cells(en_r, a_u, a_u.base_cells)
                ]
                nec += 20.0 * min(3, len(in_rng_l))
                if any(en_r.spec.level_type in ("BOSS", "ELITE") for en_r in in_rng_l):
                    nec += 28.0
                # Upcoming live enemies heading into this unit's range
                if not in_rng_l:
                    approaching_here = False
                    for en_ap in live_enemies:
                        if not en_ap.alive:
                            continue
                        for s_ap in en_ap.route.steps[en_ap.step_idx : en_ap.step_idx + 6]:
                            if (int(round(s_ap.row)), int(round(s_ap.col))) in a_u.base_cells:
                                approaching_here = True
                                break
                        if approaching_here:
                            break
                    if approaching_here:
                        nec += 14.0
            else:
                # Healer necessity: allies & injured allies covered in range
                cov_allies = [
                    al_c for al_c in dep_now
                    if (not al_c.is_trap) and (not al_c.cannot_be_healed_by_allies) and (al_c.hint.row, al_c.hint.col) in a_u.base_cells
                ]
                inj_allies = [al_c for al_c in cov_allies if al_c.hp < al_c.max_hp * 0.80]
                nec += 10.0 * min(4, len(cov_allies)) + 32.0 * len(inj_allies)
                other_healers = sum(1 for al_c in dep_now if al_c.uid != a_u.uid and al_c.is_pure_heal)
                if other_healers == 0 and any(not al_c.is_ranged for al_c in cov_allies):
                    nec += 35.0
            # Early-game Vanguard obsolescence once DP/board is established
            if a_u.hint.role_tag == "뱅가드" and (not a_u.blocked_enemy_ids) and on_f >= 16.0 and (t >= 25.0 or dp >= 24.0):
                nec -= 35.0
            # Duplicate role redundancy on field
            same_role_others = sum(
                1 for al_c in dep_now if al_c.uid != a_u.uid and (not al_c.is_token) and al_c.hint.role_tag == a_u.hint.role_tag
            )
            if same_role_others >= 1:
                nec -= 10.0 * min(2, same_role_others)
            # Power comparison against incoming operator
            a_pw = _unit_power_proxy(a_u)
            w_pw = _unit_power_proxy(w_u)
            if w_pw > a_pw:
                nec -= min(22.0, 18.0 * (w_pw - a_pw) / max(1.0, w_pw))
            # Mild preference to rotate out older idle units first
            nec -= min(8.0, on_f * 0.06)
            return nec

        def _incoming_urgency_score(w_u: _AllyUnit, dep_now: Sequence[_AllyUnit]) -> float:
            urg = 45.0 if w_u.deploy_count == 0 else 15.0
            unblocked_urgent = any(
                en_u.alive and (not en_u.invisible) and en_u.blocked_by_uid < 0 and en_u.remaining_steps <= 6.5
                for en_u in live_enemies
            )
            boss_or_elite_live = any(
                en_u.alive and (not en_u.invisible) and en_u.spec.level_type in ("BOSS", "ELITE")
                for en_u in live_enemies
            )
            if unblocked_urgent and not w_u.is_pure_heal:
                urg += 42.0 if w_u.deploy_count >= 1 else 28.0
            if boss_or_elite_live and (w_u.is_fast_redeploy or w_u.on_deploy_aoe_atk_scale > 0.0 or w_u.base_atk >= 650.0):
                urg += 32.0
            if w_u.is_pure_heal:
                unhealed_inj = any(
                    (not al_c.is_trap) and (not al_c.cannot_be_healed_by_allies) and al_c.hp < al_c.max_hp * 0.72
                    and not any(h_c.is_pure_heal and (al_c.hint.row, al_c.hint.col) in h_c.base_cells for h_c in dep_now)
                    for al_c in dep_now
                )
                if unhealed_inj:
                    urg += 45.0
            return urg

        for _ret_iter in ([] if _script_mode else range(len(allies))):
            waiting_op = _next_waiting_unit()
            if waiting_op is None or waiting_op.is_token:
                break
            need_slot = waiting_op.uses_deploy_limit and (_active_deploy_used() >= char_limit)
            w_cost = waiting_op.current_deploy_cost()
            need_dp = dp < w_cost
            if not (need_slot or need_dp):
                break
            dep_now_snap = [al_s for al_s in allies if al_s.deployed and not al_s.is_trap]
            inc_urg = _incoming_urgency_score(waiting_op, dep_now_snap) if need_slot else 0.0
            swap_cands: list[tuple[int, float, _AllyUnit, str, bool]] = []
            for a in allies:
                if not a.deployed or a.is_trap or a.is_token or a.retreat_policy == "keep" or a.hint.pre_deployed:
                    continue
                on_field = t - a.deployed_at_sec
                lane_done = (on_field >= 4.0) and (not a.blocked_enemy_ids) and _is_unit_lane_finished(a, live_enemies, t)
                if lane_done:
                    # Prefer refunding highest-refund units first (e.g., 100%-refund Charger Vanguards!)
                    swap_cands.append((0, -a.retreat_refund_dp(), a, "담당 라인 종료 · DP 환급", True))
                elif a.retreat_policy == "swap_out" and on_field >= 10.0:
                    if need_slot or (not a.blocked_enemy_ids and (dp + a.retreat_refund_dp() >= w_cost or a.retreat_refund_dp() >= 5.0)):
                        swap_cands.append((1, a.deployed_at_sec, a, f"배치상한 교대 ({waiting_op.label} 투입)" if need_slot else "코스트 확보 교대", False))
                elif need_slot and on_field >= 8.0 and (dp + a.retreat_refund_dp() >= w_cost):
                    # General least-needed evaluation across ALL deployed units when deploy cap is full!
                    nec_sc = _deployed_necessity_score(a, waiting_op, dep_now_snap)
                    if inc_urg > nec_sc + 18.0:
                        swap_cands.append((2, nec_sc, a, f"배치상한 교대 · 최소 필요도 ({waiting_op.label} 투입)", False))
                elif (
                    need_dp
                    and a.retreat_policy == "auto"
                    and a.retreat_refund_ratio >= 0.95
                    and on_field >= 10.0
                    and not a.blocked_enemy_ids
                    and dp + a.retreat_refund_dp() >= w_cost
                    and waiting_op.base_block >= a.base_block
                ):
                    # Charger Vanguard (100% DP refund!) can safely cash out when idle and funding a blocker
                    near_threat = any(
                        math.hypot(en_l.col - a.hint.col, en_l.row - a.hint.row) <= 2.2
                        for en_l in live_enemies
                        if en_l.alive and not en_l.invisible
                    )
                    if not near_threat:
                        swap_cands.append((3, a.deployed_at_sec, a, "킬뱅 DP 전액 환급", False))
            if not swap_cands:
                break
            swap_cands.sort(key=lambda item: (item[0], item[1]))
            _, _, chosen, r_why, retire_flag = swap_cands[0]
            _finish_tactical_retreat(chosen, r_why, allow_retire=retire_flag)

        # 3) Deployment Loop (strictly honors DP cost, redeploy inflation, deploy order, owner presence & char_limit)
        any_injured = any(a.deployed and (not a.is_trap) and a.hp < a.max_hp * 0.72 for a in allies)
        if respect_input_order or not any_injured:
            cur_order = deploy_queue
        else:
            cur_order = sorted(
                deploy_queue,
                key=lambda u: (0 if u.is_pure_heal else 1, deploy_queue.index(u)),
            )

        occupied_now = {(a.hint.row, a.hint.col) for a in allies if a.deployed and not a.is_trap}
        deployed_snapshot_3 = [a for a in allies if a.deployed and not a.is_trap]
        for u in ([] if _script_mode else cur_order):
            if u.deployed or u.permanently_retired or u.cooldown_left > 0.0:
                continue
            if u.unlock_at_sec > 0.0 and t < u.unlock_at_sec - 1e-6:
                continue
            if (not u.is_token) and (
                u.hint.loadout.operator.char_id in runes.excluded_char_ids
                or u.profession in runes.excluded_professions
            ):
                continue
            if u.is_trap and u.trap_stock <= 0:
                continue
            if u.is_token and (u.owner_uid < 0 or not allies[u.owner_uid].deployed):
                continue
            if u.uses_deploy_limit and _active_deploy_used() >= char_limit:
                if not u.is_token:
                    break
                continue
            req_cost = u.current_deploy_cost()
            if dp < req_cost:
                # Wait for DP for the next queued operator before spending DP on later units
                if not u.is_token:
                    break
                continue

            # Dynamic Multi-Tile Redeployment (for ALL redeploys OR when planned tile is occupied/forbidden!)
            # Honor an explicit caller-provided `redeploy_hint` on its first execution if that tile is free.
            prev_rc_before_dep = (u.hint.row, u.hint.col)
            explicit_planned_ok = (
                u.redeploy_hint is not None
                and u.relocated_once
                and u.deploy_count == 1
                and prev_rc_before_dep not in occupied_now
                and prev_rc_before_dep not in runes.forbid_locations
            )
            # Honor `global_forbid_location` strictly on initial placement (`deploy_count == 0`)
            if (not u.is_token) and u.deploy_count == 0 and prev_rc_before_dep in runes.forbid_locations:
                continue
            need_dyn_tile = (
                (not u.is_token)
                and (not u.is_trap)
                and (not u.hint.pre_deployed)
                and (not explicit_planned_ok)
                and (
                    u.deploy_count >= 1
                    or prev_rc_before_dep in occupied_now
                )
            )
            if need_dyn_tile:
                dyn_hint = _select_dynamic_redeploy_hint(u, occupied_now, live_enemies, deployed_snapshot_3, t)
                if dyn_hint is None:
                    continue
                if dyn_hint is not u.hint:
                    _relocate_ally_to_hint(u, dyn_hint, stage)
                    if (u.hint.row, u.hint.col) != prev_rc_before_dep:
                        u.relocated_once = True
            elif (not u.is_token) and prev_rc_before_dep in runes.forbid_locations:
                continue
            elif (not u.is_trap) and (u.hint.row, u.hint.col) in occupied_now:
                continue

            if True:
                dp -= req_cost
                u.deployed = True
                if not u.is_trap:
                    occupied_now.add((u.hint.row, u.hint.col))
                    deployed_snapshot_3.append(u)
                u.last_paid_cost = req_cost
                u.deploy_count += 1
                u.deployed_at_sec = t
                u.has_cast_skill = False
                if u.skill_hp_applied > 0.0:
                    u.max_hp = max(300.0, u.max_hp - u.skill_hp_applied)
                    u.skill_hp_applied = 0.0
                u.hp = u.max_hp
                u.sp = u.init_sp
                u.skill_left = 0.0
                u.ammo_left = 0
                u.infinite_on = False
                u.shield_stacks = u.shield_init_stacks
                u.shield_timer = u.shield_interval
                u.barrier_hp = u.max_hp * u.barrier_on_deploy_ratio if u.barrier_on_deploy_ratio > 0.0 else 0.0
                u.kill_aspd_stacks = 0
                u.undying_left = 0.0
                u.undying_triggered = False
                u.skill_invuln_left = 0.0
                u.stun_left = 0.0
                u.def_debuff_pct = 0.0
                u.def_debuff_left = 0.0
                u.def_debuff_flat = 0.0
                u.def_debuff_flat_left = 0.0
                u.elem_gauge = 0.0
                u.elem_type_active = ""
                u.corrosion_def_loss = 0.0
                u.burn_res_debuff_left = 0.0
                u.necrosis_left = 0.0
                u.cold_left = 0.0
                u.frozen_left = 0.0
                u.aspd_debuff = 0.0
                u.aspd_debuff_left = 0.0
                u.dot_burn_dps = 0.0
                u.dot_burn_left = 0.0
                u.dot_burn_burst = 0.0
                u.bound_by_eid = -1
                u.bind_left = 0.0
                u.bind_dps = 0.0
                u.status_res_left = 0.0
                u.liberator_charge = 0.0
                u.doll_left = 0.0
                u.revived_second_life = False
                u.mystic_charges = 0
                u.mystic_charge_cd = 0.0
                u.funnel_target_eid = -1
                u.funnel_ramp_hits = 0
                u.merchant_dp_timer = 3.0
                u.periodic_sp_timer = u.periodic_sp_interval
                u.time_stacks = 0
                u.time_stack_timer = u.time_stack_interval
                u.deploy_def_buff_left = 0.0
                u.deploy_def_buff_total = 0.0
                u.first_hit_eids.clear()
                # Authentic Arknights on-deploy skills (Texas Alt S2/S3, Yato Alt, Gravel S1/S2, Ines S3!)
                if not u.is_token and not u.is_trap and u.sp_cost <= 0.0 and (u.duration > 0.0 or u.is_fast_redeploy or u.on_deploy_barrier_ratio > 0.0 or u.on_deploy_def_pct > 0.0 or u.on_deploy_aoe_atk_scale > 0.0):
                    u.skill_left = u.duration if u.duration > 0.0 else (u.on_deploy_buff_dur if u.on_deploy_buff_dur > 0.0 else 6.0)
                    u.has_cast_skill = True
                    if u.on_deploy_barrier_ratio > 0.0:
                        cap_b = u.max_hp * max(u.barrier_max_ratio, u.on_deploy_barrier_ratio, 3.0)
                        u.barrier_hp = min(cap_b, u.barrier_hp + u.max_hp * u.on_deploy_barrier_ratio)
                    if u.on_deploy_def_pct > 0.0 and u.on_deploy_buff_dur > 0.0:
                        u.deploy_def_buff_left = u.on_deploy_buff_dur
                        u.deploy_def_buff_total = u.on_deploy_buff_dur
                    if u.on_deploy_aoe_atk_scale > 0.0:
                        dep_cells = u.skill_cells or u.base_cells
                        dep_dmg_t = u.active_damage_type if u.active_damage_type != "HEAL" else "ARTS"
                        for en_d in live_enemies:
                            if not en_d.alive or en_d.invisible or en_d.revive_invuln > 0.0:
                                continue
                            if _enemy_tile_rc(en_d) in dep_cells or math.hypot(en_d.col - u.hint.col, en_d.row - u.hint.row) <= 1.65:
                                if u.on_deploy_res_shred_pct > 0.0:
                                    en_d.res_shred_pct = max(en_d.res_shred_pct, u.on_deploy_res_shred_pct)
                                    en_d.shred_left = max(en_d.shred_left, 10.0)
                                _ea_d, e_def_d, e_res_d, _eb_d, _es_d = _enemy_eff_stats(en_d)
                                hit_d = _calc_damage(u.base_atk * u.on_deploy_aoe_atk_scale, dep_dmg_t, e_def_d, e_res_d)
                                en_d.hp -= hit_d * max(1, int(u.on_deploy_aoe_hits))
                                if u.on_deploy_stun_sec > 0.0 and not en_d.spec.stun_immune:
                                    en_d.stun_left = max(en_d.stun_left, u.on_deploy_stun_sec)
                                if u.shift_on_deploy and en_d.hp > 0.0:
                                    w_red_dep = 1 if any(al_w.deployed and al_w.shift_global_weightless and (al_w.skill_left > 0.0 or al_w.infinite_on) for al_w in allies) else 0
                                    _apply_shift_impulse(u, en_d, weight_reduction=w_red_dep, cur_t=t)
                u.atk_cd = 0.0
                u.blocked_enemy_ids.clear()
                deploy_counter += 1
                u.deploy_order = deploy_counter
                if u.is_trap:
                    u.trap_stock -= 1
                if t > peak_dp_wait and not u.is_token and u.deploy_count == 1:
                    peak_dp_wait = t
                if len(events) < 80 and not u.is_trap:
                    if u.deploy_count > 1 and not u.is_token:
                        ev_kind = "REDEPLOY"
                        if prev_rc_before_dep != (u.hint.row, u.hint.col):
                            tag = f"이동 재배치 ({prev_rc_before_dep[1]},{prev_rc_before_dep[0]})→({u.hint.col},{u.hint.row})"
                        elif u.relocated_once and u.original_rc != (u.hint.row, u.hint.col):
                            tag = f"이동 재배치 ({u.original_rc[1]},{u.original_rc[0]})→({u.hint.col},{u.hint.row})"
                        else:
                            tag = f"재배치 ({u.deploy_count}회)"
                    else:
                        ev_kind = "DEPLOY"
                        tag = "소환 배치" if u.is_token else f"#{deploy_counter} 배치"
                    cost_txt = "DP 0" if req_cost <= 0.0 else f"DP -{req_cost:.0f}"
                    events.append(
                        SimEvent(
                            round(t, 1),
                            ev_kind,
                            u.label,
                            (u.hint.col, u.hint.row),
                            f"{tag} ({cost_txt})",
                        )
                    )

        # 4) Ally tile effects, team/range buff auras (Shining/Nightingale/Skadi Alt/Suzuran/Horn), shields & skills
        stealth_reveal_cells: set[tuple[int, int]] = set()
        deployed_allies = [a for a in allies if a.deployed]
        global_aura_hps = 0.0
        max_sp_aura = 0.0
        prof_sp_aura: dict[str, float] = {}
        prof_atk_bonus: dict[str, float] = {}
        # Per-ally live buff accumulators computed from deployed aura/bard/medic units
        ally_def_flat_buff: dict[int, float] = {}
        ally_def_pct_buff: dict[int, float] = {}
        ally_res_flat_buff: dict[int, float] = {}
        ally_res_pct_buff: dict[int, float] = {}
        ally_arts_dodge_buff: dict[int, float] = {}
        ally_insp_atk_buff: dict[int, float] = {}
        ally_insp_def_buff: dict[int, float] = {}
        ally_range_regen_hps: dict[int, float] = {}  # Heals ALL allies in range (incl. unhealables for Bard!)
        ally_range_heal_hps: dict[int, float] = {}   # Heals healable allies in range (Suzuran/Saria S3!)

        for a in deployed_allies:
            if a.is_trap:
                continue
            sk_on_a = (a.skill_left > 0.0) or a.infinite_on or (a.ammo_left > 0)
            a_cells = a.skill_cells if sk_on_a else a.base_cells
            if a.global_regen_hps > 0.0:
                global_aura_hps += a.global_regen_hps
            if a.sp_aura_bonus > max_sp_aura:
                max_sp_aura = a.sp_aura_bonus
            if a.squad_prof_sp_aura > 0.0 and a.squad_prof_sp_target:
                prof_sp_aura[a.squad_prof_sp_target] = max(prof_sp_aura.get(a.squad_prof_sp_target, 0.0), a.squad_prof_sp_aura)
            if a.squad_prof_atk_pct > 0.0 and a.squad_prof_atk_target:
                prof_atk_bonus[a.squad_prof_atk_target] = prof_atk_bonus.get(a.squad_prof_atk_target, 0.0) + a.squad_prof_atk_pct
            if a.can_stealth_reveal:
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        stealth_reveal_cells.add((a.hint.row + dr, a.hint.col + dc))
                for pt in a.base_cells:
                    stealth_reveal_cells.add(pt)

            # Range Ally Buff Auras: Shining DEF, Nightingale RES/Arts-dodge, Bard Regen+Inspiration, Suzuran/Saria S3 heal
            has_range_ally_buff = (
                a.range_ally_def_flat > 0.0
                or a.range_ally_res_flat > 0.0
                or a.is_bard
                or (
                    sk_on_a
                    and (
                        a.skill_range_ally_def_pct > 0.0
                        or a.skill_range_ally_res_pct > 0.0
                        or a.skill_range_ally_arts_dodge > 0.0
                        or a.skill_range_ally_heal_ratio > 0.0
                    )
                )
            )
            if has_range_ally_buff:
                for al in deployed_allies:
                    if al.is_trap or (al.hint.row, al.hint.col) not in a_cells:
                        continue
                    if a.range_ally_def_flat > 0.0:
                        ally_def_flat_buff[al.uid] = ally_def_flat_buff.get(al.uid, 0.0) + a.range_ally_def_flat
                    if a.range_ally_res_flat > 0.0:
                        ally_res_flat_buff[al.uid] = ally_res_flat_buff.get(al.uid, 0.0) + a.range_ally_res_flat
                    if sk_on_a and a.skill_range_ally_def_pct > 0.0:
                        ally_def_pct_buff[al.uid] = ally_def_pct_buff.get(al.uid, 0.0) + a.skill_range_ally_def_pct
                    if sk_on_a and a.skill_range_ally_res_pct > 0.0:
                        ally_res_pct_buff[al.uid] = ally_res_pct_buff.get(al.uid, 0.0) + a.skill_range_ally_res_pct
                    if sk_on_a and a.skill_range_ally_arts_dodge > 0.0:
                        ally_arts_dodge_buff[al.uid] = max(ally_arts_dodge_buff.get(al.uid, 0.0), a.skill_range_ally_arts_dodge)
                    if a.is_bard:
                        b_reg_r = a.bard_skill_regen_ratio if (sk_on_a and a.bard_skill_regen_ratio > 0.0) else a.bard_passive_regen_ratio
                        b_atk_now = a.active_atk if sk_on_a else a.base_atk
                        ally_range_regen_hps[al.uid] = ally_range_regen_hps.get(al.uid, 0.0) + b_atk_now * b_reg_r
                        if sk_on_a and a.bard_insp_atk_ratio > 0.0:
                            ally_insp_atk_buff[al.uid] = max(ally_insp_atk_buff.get(al.uid, 0.0), a.base_atk * a.bard_insp_atk_ratio)
                        if sk_on_a and a.bard_insp_def_ratio > 0.0:
                            ally_insp_def_buff[al.uid] = max(ally_insp_def_buff.get(al.uid, 0.0), a.base_def * a.bard_insp_def_ratio)
                    if sk_on_a and a.skill_range_ally_heal_ratio > 0.0:
                        ally_range_heal_hps[al.uid] = ally_range_heal_hps.get(al.uid, 0.0) + a.base_atk * a.skill_range_ally_heal_ratio

            # Continuous Range Enemy Debuff & Elemental Auras (Ifrit T1 -44% RES, Ines T2 -30% slow, Suzuran S3, Saria S3, Virtuosa T1!)
            has_enemy_aura = (
                a.range_res_shred_pct > 0.0
                or a.range_def_shred_flat > 0.0
                or a.range_slow_pct > 0.0
                or a.ally_ep_aura_ratio > 0.0
                or (a.is_dollkeeper and a.doll_left > 0.0 and (a.doll_aura_dps_ratio > 0.0 or a.doll_aura_slow_pct > 0.0))
                or (
                    sk_on_a
                    and (
                        a.skill_range_slow_pct > 0.0
                        or a.skill_arts_fragile_pct > 0.0
                        or (a.talent_fragile_pct > 0.0 and a.skill_fragile_mult > 1.0)
                    )
                )
            )
            if has_enemy_aura:
                for en_a in live_enemies:
                    if not en_a.alive or en_a.invisible or en_a.revive_invuln > 0.0:
                        continue
                    in_a = (
                        math.hypot(en_a.col - a.hint.col, en_a.row - a.hint.row) <= 1.55
                        if (a.is_dollkeeper and a.doll_left > 0.0)
                        else _enemy_in_ally_cells(en_a, a, a_cells)
                    )
                    if not in_a:
                        continue
                    if a.range_res_shred_pct > 0.0:
                        en_a.res_shred_pct = max(en_a.res_shred_pct, a.range_res_shred_pct)
                        en_a.shred_left = max(en_a.shred_left, dt * 2.5)
                    if a.range_def_shred_flat > 0.0:
                        en_a.def_shred_flat = max(en_a.def_shred_flat, a.range_def_shred_flat)
                        en_a.shred_left = max(en_a.shred_left, dt * 2.5)
                    if a.range_slow_pct > 0.0 or (sk_on_a and a.skill_range_slow_pct > 0.0):
                        en_a.slow_left = max(en_a.slow_left, dt * 2.5)
                    if sk_on_a and a.skill_fragile_mult > 1.0 and a.talent_fragile_pct > 0.0:
                        # e.g., Suzuran S3 applies Sluggish + doubled Fragile to ALL enemies in range!
                        en_a.sluggish_left = max(en_a.sluggish_left, dt * 2.5)
                        en_a.fragile_pct = max(en_a.fragile_pct, a.talent_fragile_pct * a.skill_fragile_mult)
                        en_a.fragile_left = max(en_a.fragile_left, dt * 2.5)
                    if sk_on_a and a.skill_arts_fragile_pct > 0.0:
                        en_a.arts_fragile_pct = max(en_a.arts_fragile_pct, a.skill_arts_fragile_pct)
                        en_a.fragile_left = max(en_a.fragile_left, dt * 2.5)
                    if a.is_dollkeeper and a.doll_left > 0.0:
                        if a.doll_aura_slow_pct > 0.0:
                            en_a.slow_left = max(en_a.slow_left, dt * 2.5)
                        if a.doll_aura_dps_ratio > 0.0:
                            _ea_dk, _ed_dk, e_res_dk, _eb_dk, _es_dk = _enemy_eff_stats(en_a)
                            en_a.hp -= _calc_damage(a.base_atk * a.doll_aura_dps_ratio * dt, "ARTS", 0.0, e_res_dk)
                    if a.ally_ep_aura_ratio > 0.0 and a.ally_elem_type:
                        # Ritualist passive elemental aura (e.g., Virtuosa T1 + S3 boosted Necrosis!)
                        ep_atk_v = a.active_atk if sk_on_a else a.base_atk
                        ep_m = a.ally_ep_scale * (a.skill_ep_scale_mult if sk_on_a else 1.0)
                        ep_res_m = max(0.05, 1.0 - float(en_a.spec.ep_resistance) / 100.0)
                        ep_add = ep_atk_v * a.ally_ep_aura_ratio * ep_m * ep_res_m * dt
                        en_a.elem_type_active = a.ally_elem_type
                        en_a.elem_gauge += ep_add
                        ep_thresh = 2000.0 if en_a.spec.level_type == "BOSS" else 1000.0
                        if en_a.elem_gauge >= ep_thresh:
                            en_a.elem_gauge = 0.0
                            if a.ally_elem_type == "NECROSIS":
                                en_a.necrosis_left = max(en_a.necrosis_left, 15.0)
                            elif a.ally_elem_type == "BURN":
                                en_a.hp -= 7000.0
                                en_a.burn_res_debuff_left = max(en_a.burn_res_debuff_left, 10.0)

        def _is_ally_untargetable_ranged(al: _AllyUnit) -> bool:
            if al.tile_camouflage or al.innate_stealth:
                return True
            if al.skill_stealth and (al.skill_left > 0.0 or al.infinite_on or al.ammo_left > 0):
                return True
            return False

        def _ally_eff_def(al: _AllyUnit) -> float:
            sk_on_al = al.skill_left > 0.0 or al.infinite_on or al.ammo_left > 0
            d_val = (al.active_def if sk_on_al else al.base_def) * al.tile_def_mult
            # Phalanx Caster trait: +200% DEF while skill is INACTIVE!
            if al.is_phalanx and not sk_on_al:
                d_val *= 3.0
            # Time-stacking DEF (e.g., Saria T1) & Second-Life DEF (Horn T2)
            if al.time_stacks > 0 and al.time_stack_def_pct > 0.0:
                d_val *= 1.0 + al.time_stacks * al.time_stack_def_pct
            if al.revived_second_life and al.talent_revive_def_pct > 0.0:
                d_val *= 1.0 + al.talent_revive_def_pct
            # Decaying on-deploy DEF buff (e.g., Gravel S1 +400% decaying over 12s)
            if al.deploy_def_buff_left > 0.0 and al.deploy_def_buff_total > 0.0 and al.on_deploy_def_pct > 0.0:
                d_val *= 1.0 + al.on_deploy_def_pct * (al.deploy_def_buff_left / al.deploy_def_buff_total)
            # Shining S3 % DEF aura + Shining T1 flat DEF + Bard Inspiration DEF
            d_val *= 1.0 + ally_def_pct_buff.get(al.uid, 0.0)
            d_val += ally_def_flat_buff.get(al.uid, 0.0) + ally_insp_def_buff.get(al.uid, 0.0)
            if al.def_debuff_left > 0.0 and al.def_debuff_pct > 0.0:
                d_val *= max(0.10, 1.0 - al.def_debuff_pct)
            if al.def_debuff_flat_left > 0.0 and al.def_debuff_flat > 0.0:
                d_val -= al.def_debuff_flat
            if al.corrosion_def_loss > 0.0:
                d_val -= al.corrosion_def_loss
            d_val = max(0.0, d_val)
            if al.is_mon3tr and al.owner_uid >= 0:
                kal = allies[al.owner_uid]
                if (not kal.deployed) or ((al.hint.row, al.hint.col) not in kal.base_cells):
                    d_val = 0.0
            return d_val

        def _ally_eff_res(al: _AllyUnit) -> float:
            sk_on_al = al.skill_left > 0.0 or al.infinite_on or al.ammo_left > 0
            r_val = float(al.res)
            # Phalanx Caster trait: +20 RES while skill is INACTIVE!
            if al.is_phalanx and not sk_on_al:
                r_val += 20.0
            # Nightingale T1 flat RES + Nightingale S3 +150% RES aura!
            r_val = (r_val + ally_res_flat_buff.get(al.uid, 0.0)) * (1.0 + ally_res_pct_buff.get(al.uid, 0.0))
            if al.frozen_left > 0.0:
                r_val -= 15.0
            if al.burn_res_debuff_left > 0.0:
                r_val -= 20.0
            return max(0.0, min(95.0, r_val))

        def _apply_cold_to_ally(al: _AllyUnit, dur: float) -> None:
            if al.is_trap or not al.deployed or dur <= 0.0:
                return
            eff_dur = dur * (0.5 if al.status_res_left > 0.0 else 1.0)
            if al.cold_left > 0.0 or al.frozen_left > 0.0:
                # Cold + Cold -> Frozen (drops block, cannot attack, -15 RES!)
                al.frozen_left = max(al.frozen_left, eff_dur)
                al.cold_left = 0.0
            else:
                al.cold_left = max(al.cold_left, eff_dur)

        def _apply_damage_to_ally(
            al: _AllyUnit,
            raw_atk: float,
            dmg_type: str,
            *,
            attacker: _EnemyUnit | None = None,
            cur_t: float = 0.0,
            def_ignore_pct: float = 0.0,
            res_ignore_flat: float = 0.0,
            ep_buildup: float = 0.0,
            ep_type: str = "",
        ) -> None:
            if al.is_trap or not al.deployed:
                return
            # 1) Invulnerability startup (e.g., Mudrock S3 10s sleep)
            if al.skill_invuln_left > 0.0:
                return
            sk_on_al = al.skill_left > 0.0 or al.infinite_on or al.ammo_left > 0
            # 2) Hit-blocking Shield stacks (e.g., Mudrock T1, Nian T2, Archetto T1)
            if al.shield_stacks > 0:
                al.shield_stacks -= 1
                if al.shield_break_heal_ratio > 0.0:
                    al.hp = min(al.max_hp, al.hp + al.max_hp * al.shield_break_heal_ratio)
                if al.shield_break_sp > 0.0 and not sk_on_al and al.sp_cost > 0.0:
                    al.sp = min(al.sp_cost, al.sp + al.shield_break_sp)
                return

            eff_def = 0.0 if dmg_type == "ARTS" else _ally_eff_def(al) * max(0.0, 1.0 - def_ignore_pct)
            eff_res = max(0.0, _ally_eff_res(al) - res_ignore_flat)
            eff_raw = raw_atk
            if al.frozen_left > 0.0 and attacker is not None and attacker.spec.frozen_target_atk_mult > 1.0:
                eff_raw *= float(attacker.spec.frozen_target_atk_mult)
            dmg = _calc_damage(eff_raw, dmg_type, eff_def, eff_res)
            # 2.5) Glass shield flat damage threshold negation (e.g., Lin T1 <=200, S3 <=600!)
            if al.talent_dmg_threshold > 0.0 and dmg_type != "TRUE":
                eff_thresh = al.talent_dmg_threshold * (al.skill_dmg_threshold_mult if sk_on_al else 1.0)
                if dmg <= eff_thresh:
                    return
            # 2.6) Passive Arts reflect on hit (e.g., Mlynar T2 18% ATK Arts reflect!)
            if al.talent_reflect_atk_scale > 0.0 and attacker is not None and attacker.alive:
                _ra, _rd, r_res, _rb, _rs = _enemy_eff_stats(attacker)
                r_atk_base = al.base_atk * (1.0 + 2.0 * al.liberator_charge) if al.is_liberator else al.base_atk
                attacker.hp -= _calc_damage(r_atk_base * al.talent_reflect_atk_scale, "ARTS", 0.0, r_res)
            # 3) Damage reduction (general + race-specific + active skill) & deterministic dodge (incl. Nightingale S3 Arts dodge)
            if dmg_type != "TRUE":
                if al.dmg_reduction > 0.0:
                    dmg *= max(0.20, 1.0 - al.dmg_reduction)
                if (
                    al.race_dmg_reduction > 0.0
                    and attacker is not None
                    and any(al.race_dmg_reduction_tag in r for r in attacker.spec.races)
                ):
                    dmg *= max(0.20, 1.0 - al.race_dmg_reduction)
                if sk_on_al and al.skill_dmg_reduction > 0.0:
                    dmg *= max(0.20, 1.0 - al.skill_dmg_reduction)
                # Abjurer (blessing) Sanctuary: 15% DR for allies in range below 40% HP!
                if al.hp < al.max_hp * 0.40 and any(
                    ab.is_abjurer and (al.hint.row, al.hint.col) in (ab.skill_cells if (ab.skill_left > 0.0 or ab.infinite_on) else ab.base_cells)
                    for ab in deployed_allies
                ):
                    dmg *= 0.85
                eff_dodge = al.dodge_prob
                if dmg_type == "ARTS":
                    eff_dodge = max(eff_dodge, ally_arts_dodge_buff.get(al.uid, 0.0))
                if eff_dodge > 0.0:
                    dmg *= max(0.25, 1.0 - eff_dodge)

            # 4) Absorb Barrier (e.g., Penance T1 + T2 Arts thorns reflect)
            if al.barrier_hp > 0.0:
                if al.barrier_thorns_atk_scale > 0.0 and attacker is not None and attacker.alive:
                    _a_atk, _a_def, a_res, _a_bat, _a_spd = _enemy_eff_stats(attacker)
                    thorns_dmg = _calc_damage(
                        al.base_atk * al.barrier_thorns_atk_scale,
                        "ARTS",
                        0.0,
                        a_res,
                    )
                    attacker.hp -= thorns_dmg
                if al.barrier_hp >= dmg:
                    al.barrier_hp -= dmg
                    dmg = 0.0
                else:
                    dmg -= al.barrier_hp
                    al.barrier_hp = 0.0

            al.hp -= dmg

            # 4.5) Elemental Damage Buildup & 1000-Gauge Burst (Nervous / Corrosion / Burn / Necrosis)
            if ep_buildup > 0.0 and ep_type:
                al.elem_type_active = ep_type
                al.elem_gauge += ep_buildup
                if al.elem_gauge >= 1000.0:
                    al.elem_gauge = 0.0
                    if ep_type == "NERVOUS":
                        al.hp -= 1000.0
                        al.stun_left = max(al.stun_left, 10.0)
                    elif ep_type == "CORROSION":
                        al.hp -= _calc_damage(800.0, "PHYSICAL", _ally_eff_def(al), _ally_eff_res(al))
                        al.corrosion_def_loss = min(500.0, al.corrosion_def_loss + 100.0)
                    elif ep_type == "BURN":
                        al.hp -= _calc_damage(1200.0, "ARTS", 0.0, _ally_eff_res(al))
                        al.burn_res_debuff_left = max(al.burn_res_debuff_left, 10.0)
                    elif ep_type == "NECROSIS":
                        al.necrosis_left = max(al.necrosis_left, 15.0)

            # 5) Defensive SP recovery (e.g., Mudrock S2, Liskarm, Penance S3)
            if al.sp_type == "INCREASE_WHEN_TAKEN_DAMAGE" and not sk_on_al and al.sp_cost > 0.0:
                al.sp = min(al.sp_cost, al.sp + 1.0)

            # 6) Undying / Dollkeeper Substitute / Horn Second-Life Revive
            if al.hp <= 0.0:
                if (sk_on_al and al.skill_undying) or al.undying_left > 0.0:
                    al.hp = 1.0
                elif al.talent_undying_duration > 0.0 and not al.undying_triggered:
                    al.undying_triggered = True
                    al.undying_left = al.talent_undying_duration
                    al.hp = 1.0
                    if len(events) < 60:
                        events.append(
                            SimEvent(round(cur_t, 1), "SKILL", al.label, (al.hint.col, al.hint.row), f"불사 발동 ({al.talent_undying_duration:.0f}s)")
                        )
                elif al.is_dollkeeper and al.doll_left <= 0.0:
                    # Dollkeeper swaps into 20s Substitute instead of dying!
                    al.doll_left = 20.0
                    al.hp = al.max_hp
                    al.skill_left = 0.0
                    if al.blocked_enemy_ids:
                        for eid_dk in list(al.blocked_enemy_ids):
                            en_dk = enemy_by_eid.get(eid_dk)
                            if en_dk is not None and en_dk.blocked_by_uid == al.uid:
                                en_dk.blocked_by_uid = -1
                        al.blocked_enemy_ids.clear()
                    if len(events) < 60:
                        events.append(
                            SimEvent(round(cur_t, 1), "SKILL", al.label, (al.hint.col, al.hint.row), "대체 인형 전환 (20s)")
                        )
                elif al.talent_revive_once and not al.revived_second_life:
                    # Second-life revive (e.g., Horn T2: -50% max HP, full heal, +ASPD, +DEF)
                    al.revived_second_life = True
                    al.max_hp = max(300.0, al.max_hp * al.talent_revive_hp_mult)
                    al.hp = al.max_hp
                    if len(events) < 60:
                        events.append(
                            SimEvent(round(cur_t, 1), "SKILL", al.label, (al.hint.col, al.hint.row), "혈전 부활 발동")
                        )

        for a in deployed_allies:
            if a.is_trap:
                continue
            if a.def_debuff_left > 0.0:
                a.def_debuff_left = max(0.0, a.def_debuff_left - dt)
                if a.def_debuff_left <= 0.0:
                    a.def_debuff_pct = 0.0
            if a.def_debuff_flat_left > 0.0:
                a.def_debuff_flat_left = max(0.0, a.def_debuff_flat_left - dt)
                if a.def_debuff_flat_left <= 0.0:
                    a.def_debuff_flat = 0.0
            if a.cold_left > 0.0:
                a.cold_left = max(0.0, a.cold_left - dt)
            if a.frozen_left > 0.0:
                a.frozen_left = max(0.0, a.frozen_left - dt)
            if a.aspd_debuff_left > 0.0:
                a.aspd_debuff_left = max(0.0, a.aspd_debuff_left - dt)
                if a.aspd_debuff_left <= 0.0:
                    a.aspd_debuff = 0.0
            if a.burn_res_debuff_left > 0.0:
                a.burn_res_debuff_left = max(0.0, a.burn_res_debuff_left - dt)
            if a.necrosis_left > 0.0:
                a.necrosis_left = max(0.0, a.necrosis_left - dt)
                _apply_damage_to_ally(a, 100.0 * dt, "ARTS", cur_t=t)
            if a.dot_burn_left > 0.0:
                a.dot_burn_left = max(0.0, a.dot_burn_left - dt)
                if a.dot_burn_dps > 0.0:
                    _apply_damage_to_ally(a, a.dot_burn_dps * dt, "ARTS", cur_t=t)
                if a.dot_burn_left <= 0.0 and a.dot_burn_burst > 0.0:
                    # Burning brand expiration burst (e.g., Talulah DragonFire)
                    b_dmg = a.dot_burn_burst
                    a.dot_burn_burst = 0.0
                    a.dot_burn_dps = 0.0
                    for al_b in deployed_allies:
                        if (not al_b.is_trap) and math.hypot(al_b.hint.col - a.hint.col, al_b.hint.row - a.hint.row) <= 1.15:
                            _apply_damage_to_ally(al_b, b_dmg, "ARTS", cur_t=t)
            if a.bind_left > 0.0:
                caster_alive = a.bound_by_eid in enemy_by_eid and enemy_by_eid[a.bound_by_eid].alive
                if not caster_alive:
                    a.bind_left = 0.0
                    a.bound_by_eid = -1
                    a.bind_dps = 0.0
                else:
                    a.bind_left = max(0.0, a.bind_left - dt)
                    if a.bind_dps > 0.0:
                        _apply_damage_to_ally(a, a.bind_dps * dt, "ARTS", cur_t=t)
                    if a.bind_left <= 0.0:
                        a.bound_by_eid = -1
                        a.bind_dps = 0.0
            if a.skill_invuln_left > 0.0:
                a.skill_invuln_left = max(0.0, a.skill_invuln_left - dt)
            if a.stun_left > 0.0:
                a.stun_left = max(0.0, a.stun_left - dt)
            if a.stun_left > 0.0 or a.frozen_left > 0.0:
                if a.blocked_enemy_ids:
                    for eid in list(a.blocked_enemy_ids):
                        en_b = enemy_by_eid.get(eid)
                        if en_b is not None and en_b.blocked_by_uid == a.uid:
                            en_b.blocked_by_uid = -1
                    a.blocked_enemy_ids.clear()

            # Periodic Shield regeneration (e.g., Mudrock T1: +1 shield every 9s up to max 3)
            if a.shield_interval > 0.0 and a.shield_stacks < a.shield_max_stacks:
                a.shield_timer -= dt
                if a.shield_timer <= 1e-6:
                    a.shield_stacks = min(a.shield_max_stacks, a.shield_stacks + 1)
                    a.shield_timer = a.shield_interval

            if a.status_res_left > 0.0:
                a.status_res_left = max(0.0, a.status_res_left - dt)
            if a.deploy_def_buff_left > 0.0:
                a.deploy_def_buff_left = max(0.0, a.deploy_def_buff_left - dt)
            if a.doll_left > 0.0:
                a.doll_left = max(0.0, a.doll_left - dt)
                if a.doll_left <= 0.0:
                    a.hp = a.max_hp  # Dollkeeper revives to 100% HP after 20s Substitute!
            # Merchant trait: consumes 3 DP every 3.0s (retreats if out of DP)
            if a.is_merchant:
                a.merchant_dp_timer -= dt
                if a.merchant_dp_timer <= 1e-6:
                    a.merchant_dp_timer = 3.0
                    if dp >= 3.0:
                        dp -= 3.0
                    else:
                        _dismiss_unit(a, enemy_by_eid, voluntary=True, reason="상인 DP 부족 퇴각", cur_t=t)
                        continue
            # Periodic SP talent (e.g., Ifrit T2 +2 SP every 5.5s) & Time-stacking talent (Saria T1)
            if a.periodic_sp_interval > 0.0 and a.periodic_sp_gain > 0.0 and a.sp_cost > 0.0:
                if a.skill_left <= 0.0 and not a.infinite_on and a.ammo_left <= 0:
                    a.periodic_sp_timer -= dt
                    if a.periodic_sp_timer <= 1e-6:
                        a.sp = min(a.sp_cost, a.sp + a.periodic_sp_gain)
                        a.periodic_sp_timer = a.periodic_sp_interval
            if a.time_stack_interval > 0.0 and a.time_stacks < a.time_stack_max:
                a.time_stack_timer -= dt
                if a.time_stack_timer <= 1e-6:
                    a.time_stacks += 1
                    a.time_stack_timer = a.time_stack_interval

            sk_on_now = (a.skill_left > 0.0) or a.infinite_on or (a.ammo_left > 0)
            # Liberator trait ramp: charges 0.0 -> 1.0 (+200% ATK) over 40s while skill is INACTIVE!
            if a.is_liberator and not sk_on_now:
                a.liberator_charge = min(1.0, a.liberator_charge + dt / 40.0)
            # Self-regen + unblocked regen + global aura regen + Bard range regen (heals even unhealables!) + skill heal aura
            unblk_hps = a.unblocked_regen_hps if not a.blocked_enemy_ids else 0.0
            sk_hps = a.skill_regen_hps if sk_on_now else 0.0
            range_reg = ally_range_regen_hps.get(a.uid, 0.0)
            range_heal = 0.0 if a.cannot_be_healed_by_allies else ally_range_heal_hps.get(a.uid, 0.0)
            tile_pct_hps = a.max_hp * a.tile_regen_pct_per_sec if a.tile_regen_pct_per_sec > 0.0 else 0.0
            total_hps = a.tile_regen_hps + tile_pct_hps + a.self_hps + unblk_hps + global_aura_hps + range_reg + range_heal + sk_hps
            if total_hps > 0.0 and a.doll_left <= 0.0:
                a.hp = min(a.max_hp, a.hp + total_hps * dt)
            if a.is_geek and a.skill_invuln_left <= 0.0:
                a.hp -= a.max_hp * 0.03 * dt
            if a.tile_hazard_dps > 0.0 and a.skill_invuln_left <= 0.0:
                a.hp -= a.tile_hazard_dps * dt
            if runes.global_periodic_true_dps > 0.0 and a.skill_invuln_left <= 0.0 and a.doll_left <= 0.0:
                a.hp -= runes.global_periodic_true_dps * dt
            if a.tile_volcano_dmg > 0.0 and a.tile_volcano_cd > 0.0 and a.skill_invuln_left <= 0.0:
                a.tile_volcano_timer -= dt
                if a.tile_volcano_timer <= 1e-6:
                    a.tile_volcano_timer = a.tile_volcano_cd
                    _apply_damage_to_ally(a, a.tile_volcano_dmg, "TRUE", cur_t=t)
            if sk_on_now and a.skill_hp_drain_hps > 0.0:
                a.hp -= a.skill_hp_drain_hps * dt
                if a.hp <= 0.0:
                    if a.skill_undying or a.undying_left > 0.0:
                        a.hp = 1.0
                    elif a.talent_undying_duration > 0.0 and not a.undying_triggered:
                        a.undying_triggered = True
                        a.undying_left = a.talent_undying_duration
                        a.hp = 1.0

            # Undying timer expiration (e.g., Surtr T2 forced retreat after 9s)
            if a.undying_left > 0.0:
                a.undying_left = max(0.0, a.undying_left - dt)
                if a.undying_left <= 0.0:
                    a.hp = 0.0

            # Active skill zone DPS (continuous AoE damage around self, using live enemy DEF/RES + Fragile)
            if sk_on_now and a.skill_zone_dps_ratio > 0.0:
                z_dmg = a.active_atk * a.skill_zone_dps_ratio * dt
                for e in live_enemies:
                    if not e.alive or e.invisible or e.revive_invuln > 0.0:
                        continue
                    if _enemy_in_ally_cells(e, a, a.skill_cells):
                        _za, z_def, z_res, _zb, _zs = _enemy_eff_stats(e)
                        z_hit = _calc_damage(z_dmg, a.active_damage_type, z_def, z_res)
                        z_frag = 1.0 + e.fragile_pct + (e.arts_fragile_pct if a.active_damage_type == "ARTS" else 0.0)
                        e.hp -= z_hit * z_frag

            # Skill timer & authentic SP regeneration (including class-specific SP auras like Suzuran T1!)
            if a.skill_left > 0.0:
                a.skill_left = max(0.0, a.skill_left - dt)
                if a.dp_gen_amount > 0.0 and a.duration > 0.0:
                    dp = min(max_dp, dp + (a.dp_gen_amount / a.duration) * dt)
                if a.skill_left <= 0.0:
                    if a.is_liberator:
                        a.liberator_charge = 0.0  # Liberator resets trait ramp when skill ends!
                        if a.blocked_enemy_ids:
                            for eid_l in list(a.blocked_enemy_ids):
                                en_l = enemy_by_eid.get(eid_l)
                                if en_l is not None and en_l.blocked_by_uid == a.uid:
                                    en_l.blocked_by_uid = -1
                            a.blocked_enemy_ids.clear()
                    if a.skill_hp_applied > 0.0:
                        a.max_hp = max(300.0, a.max_hp - a.skill_hp_applied)
                        a.hp = min(a.hp, a.max_hp)
                        a.skill_hp_applied = 0.0
            elif a.ammo_left > 0:
                # Ammo skill stays armed until all rounds are fired (no SP regen while loaded)
                pass
            elif not a.infinite_on and a.sp_cost > 0.0 and a.doll_left <= 0.0:
                sp_cap = a.sp_cost * max(1, a.max_charges)
                if a.sp_type == "INCREASE_WITH_TIME":
                    # Duelist Defender trait: SP ONLY recovers while blocking an enemy!
                    if (not a.is_duelist) or bool(a.blocked_enemy_ids):
                        eff_sp_bonus = max(max_sp_aura, prof_sp_aura.get(a.profession, 0.0))
                        a.sp = min(sp_cap, a.sp + dt * (1.0 + eff_sp_bonus))
                if a.sp >= a.sp_cost:
                    # Tactical skill activation timing: DP-gen/infinite/AUTO immediate; manual heal/tank/DPS honor `skill_timing`
                    should_cast = False
                    timing = a.skill_timing
                    if _script_mode and a.uid in _script_manual_uids:
                        should_cast = a.uid in _script_skill_fire
                    elif a.dp_gen_amount > 0.0 or a.is_infinite:
                        should_cast = True
                    elif a.skill_type == "AUTO" and (not a.is_power_strike) and (not a.shift_on_cast_instant) and (not a.is_pure_heal) and (not a.is_hybrid_heal):
                        should_cast = True
                    elif a.is_pure_heal or (a.is_hybrid_heal and a.active_damage_type == "HEAL"):
                        healables = [
                            al
                            for al in deployed_allies
                            if (not al.is_trap)
                            and (not al.cannot_be_healed_by_allies)
                            and (al.hint.row, al.hint.col) in a.skill_cells
                        ]
                        if healables:
                            if timing == "immediate":
                                should_cast = any(al.hp < al.max_hp * 0.85 for al in healables)
                            else:
                                crit_low = any(al.hp < al.max_hp * (0.55 if timing in ("save_emergency", "save_high_threat") else 0.62) for al in healables)
                                multi_inj = sum(1 for al in healables if al.hp < al.max_hp * 0.78) >= 2
                                heavy_under_fire = any(
                                    al.hp < al.max_hp * 0.84
                                    and any(
                                        (en_b := enemy_by_eid.get(eid)) is not None
                                        and _calc_damage(
                                            float(en_b.spec.atk),
                                            "ARTS" if en_b.spec.deals_arts else "PHYSICAL",
                                            _ally_eff_def(al),
                                            al.res,
                                        )
                                        >= al.max_hp * 0.18
                                        for eid in al.blocked_enemy_ids
                                    )
                                    for al in healables
                                )
                                if crit_low or multi_inj or heavy_under_fire:
                                    should_cast = True
                                elif timing == "auto" and any(al.hp < al.max_hp * 0.85 for al in healables):
                                    should_cast = not _high_threat_approaching(a, live_enemies, t, horizon_sec=14.0)
                        # Offensive support / sanctuary pure-heal skills (Suzuran S3, Saria S3, Shining S3, Nightingale S3)
                        if not should_cast and (
                            a.skill_fragile_mult > 1.0
                            or a.skill_arts_fragile_pct > 0.0
                            or a.skill_range_slow_pct > 0.0
                        ):
                            amp_targets = [
                                e
                                for e in live_enemies
                                if (not e.invisible)
                                and e.revive_invuln <= 0.0
                                and _enemy_in_ally_cells(e, a, a.skill_cells)
                            ]
                            if amp_targets and (
                                timing == "immediate"
                                or any(_is_high_threat_spec(e.spec, a) for e in amp_targets)
                                or len(amp_targets) >= 2
                                or any(e.remaining_steps <= 3.0 for e in amp_targets)
                            ):
                                should_cast = True
                        if not should_cast and (
                            a.skill_range_ally_def_pct > 0.0 or a.skill_range_ally_res_pct > 0.0
                        ) and healables:
                            # Cast sanctuary defensively when a boss or heavy enemy is attacking allies in range!
                            if any(
                                (not e.invisible)
                                and e.revive_invuln <= 0.0
                                and (e.spec.level_type in ("BOSS", "ELITE") or e.spec.aoe_skill_radius > 0.0)
                                and any(math.hypot(e.col - al.hint.col, e.row - al.hint.row) <= max(2.2, e.spec.range_radius) for al in healables)
                                for e in live_enemies
                            ):
                                should_cast = True
                    elif not a.is_power_strike:
                        in_sk_targets = [
                            e
                            for e in live_enemies
                            if (not e.invisible)
                            and e.revive_invuln <= 0.0
                            and _enemy_in_ally_cells(e, a, a.skill_cells)
                            and (not a.ground_only or e.spec.motion != "FLY")
                        ]
                        is_def_skill = (
                            (not a.is_ranged)
                            and (a.active_def > a.base_def * 1.15 or a.skill_dmg_reduction > 0.0 or a.skill_undying)
                            and a.active_atk <= a.base_atk * 1.15
                        )
                        if in_sk_targets:
                            if timing == "immediate":
                                should_cast = True
                            elif is_def_skill:
                                blk_heavy = any(
                                    (en_b := enemy_by_eid.get(eid)) is not None
                                    and _calc_damage(
                                        float(en_b.spec.atk),
                                        "ARTS" if en_b.spec.deals_arts else "PHYSICAL",
                                        _ally_eff_def(a),
                                        a.res,
                                    )
                                    >= a.max_hp * 0.14
                                    for eid in a.blocked_enemy_ids
                                )
                                high_in = any(_is_high_threat_spec(e.spec, a) for e in in_sk_targets)
                                if timing == "save_emergency":
                                    should_cast = a.hp < a.max_hp * 0.60 or blk_heavy or len(a.blocked_enemy_ids) >= 2
                                elif timing == "save_high_threat":
                                    should_cast = high_in or a.hp < a.max_hp * 0.55 or len(a.blocked_enemy_ids) >= 2
                                else:  # auto
                                    should_cast = (
                                        a.hp < a.max_hp * 0.65
                                        or blk_heavy
                                        or high_in
                                        or len(a.blocked_enemy_ids) >= 2
                                        or not _high_threat_approaching(a, live_enemies, t, horizon_sec=14.0)
                                    )
                            else:
                                high_in = any(_is_high_threat_spec(e.spec, a) for e in in_sk_targets)
                                urgent_in = any(e.remaining_steps <= 3.0 for e in in_sk_targets)
                                multi_in = len(in_sk_targets) >= 2
                                danger_in = any(
                                    danger_map.threat_at(int(round(e.row)), int(round(e.col))) >= 0.65
                                    for e in in_sk_targets
                                )
                                if timing == "save_high_threat":
                                    should_cast = high_in or urgent_in or multi_in or danger_in or (next_spawn_idx >= scheduled_spawns_count and len(live_enemies) <= len(in_sk_targets))
                                elif timing == "save_emergency":
                                    ally_low = any(
                                        (not al.is_trap) and (al.hint.row, al.hint.col) in a.skill_cells and al.hp < al.max_hp * 0.55
                                        for al in deployed_allies
                                    )
                                    should_cast = high_in or urgent_in or ally_low or (next_spawn_idx >= scheduled_spawns_count and len(live_enemies) <= len(in_sk_targets))
                                else:  # auto: fire on high threat / danger zone / urgent / multi, OR when no bigger threat approaches soon!
                                    should_cast = (
                                        high_in
                                        or danger_in
                                        or urgent_in
                                        or multi_in
                                        or not _high_threat_approaching(a, live_enemies, t, horizon_sec=12.0)
                                    )
                    if should_cast:
                        # Consume 1 charge worth of SP (preserving overflow multi-charge stacks!)
                        a.sp = max(0.0, a.sp - a.sp_cost) if a.max_charges > 1 else 0.0
                        a.has_cast_skill = True
                        if a.skill_hp_bonus > 0.0 and a.skill_hp_applied <= 0.0:
                            a.max_hp += a.skill_hp_bonus
                            a.hp += a.skill_hp_bonus
                            a.skill_hp_applied = a.skill_hp_bonus
                        if a.skill_cast_heal_ratio > 0.0:
                            a.hp = min(a.max_hp, a.hp + a.max_hp * a.skill_cast_heal_ratio)
                        if a.skill_cast_barrier_ratio > 0.0:
                            cap_b = a.max_hp * max(a.barrier_max_ratio, a.skill_cast_barrier_ratio, 3.0)
                            a.barrier_hp = min(cap_b, a.barrier_hp + a.max_hp * a.skill_cast_barrier_ratio)
                        if a.skill_invuln_startup > 0.0:
                            a.skill_invuln_left = a.skill_invuln_startup
                        if a.is_ammo_skill and a.ammo_max > 0:
                            a.ammo_left = a.ammo_max
                        elif a.is_infinite:
                            a.infinite_on = True
                        elif a.duration > 0.0:
                            a.skill_left = a.duration
                        elif a.dp_gen_amount > 0.0:
                            dp = min(max_dp, dp + a.dp_gen_amount)
                        # Instant-cast Shift skills (Shaw S2, Rope S2, Cliffheart S2, FEater S2, Enforcer S2, Weedy S3, Croissant S2, Ash S3)
                        if a.shift_on_cast_instant and a.shift_mode:
                            w_red_inst = 1 if any(
                                al_w.deployed and al_w.shift_global_weightless and (al_w.skill_left > 0.0 or al_w.infinite_on)
                                for al_w in deployed_allies
                            ) else 0
                            sk_en_cands = [
                                en_s for en_s in live_enemies
                                if en_s.alive and (not en_s.invisible) and en_s.revive_invuln <= 0.0
                                and _enemy_in_ally_cells(en_s, a, a.skill_cells)
                            ]
                            if a.shift_mode == "PULL":
                                # Hookmasters (e.g. Rope S2, Cliffheart S2) prioritize farthest enemies in range!
                                sk_en_cands.sort(key=lambda en_s: -math.hypot(en_s.col - a.hint.col, en_s.row - a.hint.row))
                            else:
                                sk_en_cands.sort(key=lambda en_s: en_s.remaining_steps)
                            hit_cap_s = max(1, int(a.active_targets))
                            for en_s in sk_en_cands[:hit_cap_s]:
                                _ea_s, e_def_s, e_res_s, _eb_s, _es_s = _enemy_eff_stats(en_s)
                                dmg_t_s = a.active_damage_type if a.active_damage_type != "HEAL" else a.damage_type
                                dmg_s = _calc_damage(a.active_atk, dmg_t_s, e_def_s, e_res_s)
                                en_s.hp -= dmg_s
                                if a.skill_stun_sec > 0.0 and a.shift_wall_stun_sec <= 0.0 and not en_s.spec.stun_immune:
                                    en_s.stun_left = max(en_s.stun_left, a.skill_stun_sec)
                                if a.skill_sluggish_sec > 0.0:
                                    en_s.sluggish_left = max(en_s.sluggish_left, a.skill_sluggish_sec)
                                if en_s.hp > 0.0:
                                    _apply_shift_impulse(a, en_s, weight_reduction=w_red_inst, cur_t=t)

        def _damage_enemy(
            en: _EnemyUnit,
            raw_dmg: float,
            dmg_type: str,
            *,
            attacker_ally: _AllyUnit | None = None,
        ) -> None:
            # 1) Hit-blocking enemy shield stacks (e.g., FrostNova IceShield, Recharging Shield)
            if en.shield_stacks > 0 and en.silenced_left <= 0.0:
                en.shield_stacks -= 1
                if (
                    en.spec.reflect_damage_scale > 0.0
                    and attacker_ally is not None
                    and attacker_ally.deployed
                    and not attacker_ally.is_trap
                ):
                    _apply_damage_to_ally(
                        attacker_ally,
                        max(50.0, raw_dmg * float(en.spec.reflect_damage_scale)),
                        "ARTS",
                        attacker=en,
                        cur_t=t,
                    )
                return

            dmg_eff = raw_dmg
            if dmg_type == "PHYSICAL":
                dmg_eff *= float(en.spec.phys_hitrate)
            elif dmg_type == "ARTS":
                dmg_eff *= float(en.spec.arts_hitrate)
            if dmg_type != "TRUE" and en.spec.damage_reduction > 0.0 and en.silenced_left <= 0.0:
                dmg_eff *= max(0.15, 1.0 - float(en.spec.damage_reduction))
            if (
                en.spec.reflect_damage_scale > 0.0
                and en.silenced_left <= 0.0
                and attacker_ally is not None
                and attacker_ally.deployed
                and not attacker_ally.is_trap
            ):
                _apply_damage_to_ally(
                    attacker_ally,
                    dmg_eff * float(en.spec.reflect_damage_scale),
                    "ARTS",
                    attacker=en,
                    cur_t=t,
                )
            if en.barrier_hp > 0.0:
                if en.barrier_hp >= dmg_eff:
                    en.barrier_hp -= dmg_eff
                    return
                dmg_eff -= en.barrier_hp
                en.barrier_hp = 0.0
            if en.sleep_left > 0.0 and dmg_eff > 0.0:
                en.sleep_left = 0.0  # Damage wakes sleeping enemies (authentic Arknights!)
            en.hp -= dmg_eff

        # 4.5) Tick battlefield gimmick devices (Ballista, Mine/Bomb, Gramophone, Blizzard, Electric) & pending branch spawns
        if pending_branch_spawns:
            still_pend: list[tuple[float, SimSpawnEvent]] = []
            for fire_t, b_ev in pending_branch_spawns:
                if t >= fire_t - 1e-6:
                    rt_b = schedule.routes.get(b_ev.route_index)
                    if rt_b is not None and rt_b.steps:
                        s0_b = rt_b.steps[0]
                        _spawn_enemy_unit(
                            b_ev.enemy,
                            rt_b,
                            col=s0_b.col,
                            row=s0_b.row,
                            step_idx=0,
                            wave_idx=active_wave_idx,
                            wait_left=s0_b.wait_sec,
                            wait_until_play_time=s0_b.wait_until_play_time,
                            is_child=True,
                        )
                        if not b_ev.enemy.not_count_in_total:
                            total_enemies += 1
                else:
                    still_pend.append((fire_t, b_ev))
            pending_branch_spawns = still_pend

        for dev in battle_devices:
            if not dev.active:
                if dev.unlock_at_sec > 0.0 and t >= dev.unlock_at_sec - 1e-6:
                    dev.active = True
                else:
                    continue
            if dev.triggered:
                continue
            if dev.device_id == "trap_007_ballis":
                dev.cd_left -= dt
                if dev.cd_left <= 1e-6:
                    dev.cd_left = 5.0
                    b_dmg = 400.0 + 80.0 * max(0, dev.level - 1)
                    for al_d in deployed_allies:
                        if al_d.is_trap:
                            continue
                        on_ray = (
                            (dev.direction == 0 and al_d.hint.row == dev.row and al_d.hint.col > dev.col)
                            or (dev.direction == 2 and al_d.hint.row == dev.row and al_d.hint.col < dev.col)
                            or (dev.direction == 1 and al_d.hint.col == dev.col and al_d.hint.row > dev.row)
                            or (dev.direction == 3 and al_d.hint.col == dev.col and al_d.hint.row < dev.row)
                        )
                        if on_ray:
                            _apply_damage_to_ally(al_d, b_dmg, "PHYSICAL", cur_t=t)
            elif dev.device_id in ("trap_012_mine", "trap_018_bomb"):
                # Detonates once when a ground enemy steps within 1.1 tiles -> AoE damage + DEF shred!
                if any(
                    en_m.alive and (not en_m.invisible) and en_m.spec.motion != "FLY"
                    and math.hypot(en_m.col - dev.col, en_m.row - dev.row) <= 1.10
                    for en_m in live_enemies
                ):
                    dev.triggered = True
                    m_dmg = 2000.0 if dev.device_id == "trap_018_bomb" else 1500.0
                    for en_m in live_enemies:
                        if en_m.alive and math.hypot(en_m.col - dev.col, en_m.row - dev.row) <= 1.65:
                            en_m.def_shred_pct = max(en_m.def_shred_pct, 0.50)
                            en_m.shred_left = max(en_m.shred_left, 10.0)
                            _damage_enemy(en_m, m_dmg, "TRUE")
            elif dev.device_id == "trap_014_tower":
                # L-44 Gramophone: ally presence charges tower; once charged fires 1200 Arts bolt or heals allies!
                adj_allies = sum(
                    1 for al_g in deployed_allies
                    if (not al_g.is_trap) and abs(al_g.hint.row - dev.row) + abs(al_g.hint.col - dev.col) <= 1
                )
                if adj_allies > 0:
                    dev.charge = min(100.0, dev.charge + 18.0 * adj_allies * dt)
                if dev.charge >= 100.0:
                    dev.cd_left -= dt
                    if dev.cd_left <= 1e-6:
                        dev.cd_left = 2.5
                        in_g = [
                            en_g for en_g in live_enemies
                            if en_g.alive and (not en_g.invisible) and math.hypot(en_g.col - dev.col, en_g.row - dev.row) <= 2.35
                        ]
                        if in_g:
                            in_g.sort(key=lambda x: x.remaining_steps)
                            _ea_g, _ed_g, er_g, _eb_g, _es_g = _enemy_eff_stats(in_g[0])
                            _damage_enemy(in_g[0], _calc_damage(1200.0, "ARTS", 0.0, er_g), "ARTS")
                        else:
                            for al_g in deployed_allies:
                                if (not al_g.is_trap) and (not al_g.cannot_be_healed_by_allies) and math.hypot(al_g.hint.col - dev.col, al_g.hint.row - dev.row) <= 2.35:
                                    al_g.hp = min(al_g.max_hp, al_g.hp + 500.0)
            elif dev.device_id in ("trap_050_blizzard", "trap_019_electric"):
                dev.cd_left -= dt
                if dev.cd_left <= 1e-6:
                    dev.cd_left = max(4.0, float(dev.blackboard.get("duration", 10.0)))
                    for al_b in deployed_allies:
                        if not al_b.is_trap:
                            if dev.device_id == "trap_050_blizzard":
                                _apply_cold_to_ally(al_b, 4.0)
                            else:
                                al_b.stun_left = max(al_b.stun_left, 2.0)

        # 5) Enemy movement, CC/debuff ticks, regen, aura DPS, blocking & trap triggers
        for e in live_enemies:
            if e.silenced_left > 0.0:
                e.silenced_left = max(0.0, e.silenced_left - dt)
            if e.slow_left > 0.0:
                e.slow_left = max(0.0, e.slow_left - dt)
            if e.stun_left > 0.0:
                e.stun_left = max(0.0, e.stun_left - dt)
            if e.bind_left > 0.0:
                e.bind_left = max(0.0, e.bind_left - dt)
            if e.sluggish_left > 0.0:
                e.sluggish_left = max(0.0, e.sluggish_left - dt)
            if e.cold_left > 0.0:
                e.cold_left = max(0.0, e.cold_left - dt)
            if e.frozen_left > 0.0:
                e.frozen_left = max(0.0, e.frozen_left - dt)
            if e.levitate_left > 0.0:
                e.levitate_left = max(0.0, e.levitate_left - dt)
            if e.sleep_left > 0.0:
                e.sleep_left = max(0.0, e.sleep_left - dt)
            if e.fear_left > 0.0:
                e.fear_left = max(0.0, e.fear_left - dt)
            if e.shred_left > 0.0:
                e.shred_left = max(0.0, e.shred_left - dt)
                if e.shred_left <= 0.0:
                    e.def_shred_flat = 0.0
                    e.def_shred_pct = 0.0
                    e.res_shred_flat = 0.0
                    e.res_shred_pct = 0.0
            if e.fragile_left > 0.0:
                e.fragile_left = max(0.0, e.fragile_left - dt)
                if e.fragile_left <= 0.0:
                    e.fragile_pct = 0.0
                    e.arts_fragile_pct = 0.0
            if e.burn_res_debuff_left > 0.0:
                e.burn_res_debuff_left = max(0.0, e.burn_res_debuff_left - dt)
            if e.dot_left > 0.0 and e.revive_invuln <= 0.0:
                e.dot_left = max(0.0, e.dot_left - dt)
                if e.dot_dps > 0.0:
                    _ea_dt, _ed_dt, e_res_dt, _eb_dt, _es_dt = _enemy_eff_stats(e)
                    e.hp -= _calc_damage(e.dot_dps * dt, "ARTS", 0.0, e_res_dt)
                if e.dot_left <= 0.0:
                    e.dot_dps = 0.0
            if e.necrosis_left > 0.0 and e.revive_invuln <= 0.0:
                e.necrosis_left = max(0.0, e.necrosis_left - dt)
                # Authentic Arknights Necrosis burst on enemies: 800 Elemental DPS (bypasses DEF & RES!)
                e.hp -= 800.0 * dt
            if e.blink_cd > 0.0:
                e.blink_cd = max(0.0, e.blink_cd - dt)
            if e.stun_cd > 0.0:
                e.stun_cd = max(0.0, e.stun_cd - dt)
            if e.spec.enemy_shield_cooldown > 0.0 and e.shield_stacks < e.spec.enemy_shield_stacks:
                e.shield_refresh_cd = max(0.0, e.shield_refresh_cd - dt)
                if e.shield_refresh_cd <= 0.0:
                    e.shield_stacks = int(e.spec.enemy_shield_stacks)
                    e.shield_refresh_cd = float(e.spec.enemy_shield_cooldown)
            if e.move_true_dmg_left > 0.0:
                e.move_true_dmg_left = max(0.0, e.move_true_dmg_left - dt)
                if e.move_true_dmg_left <= 0.0:
                    e.move_true_dmg_per_tile = 0.0
            if e.revive_invuln > 0.0:
                e.revive_invuln = max(0.0, e.revive_invuln - dt)
                # Smoothly refill Boss HP 0% -> 100% during immobile invulnerable Phase 2 transition
                if e.revive_invuln_total > 0.0:
                    prog = 1.0 - (e.revive_invuln / e.revive_invuln_total)
                    e.hp = max(1.0, min(e.max_hp, e.max_hp * prog))
                if e.revive_invuln <= 0.0:
                    e.hp = e.max_hp
                continue

            # Enemy passive HP regen / self-drain (attributes.hpRecoveryPerSec or self periodic_damage)
            if e.spec.hp_recovery_per_sec > 0.0 and e.hp < e.max_hp:
                e.hp = min(e.max_hp, e.hp + e.spec.hp_recovery_per_sec * dt)
            elif e.spec.hp_recovery_per_sec < 0.0:
                e.hp += e.spec.hp_recovery_per_sec * dt
                if e.hp <= 0.0:
                    continue

            # Enemy periodic aura DPS (e.g., Patriot Phase 2 burning aura, Emperor's Blade)
            aura_active = (
                e.spec.aura_dps > 0.0
                and e.spec.aura_radius > 0.0
                and not e.invisible
                and e.silenced_left <= 0.0
                and (not e.spec.has_phase_revive or e.revived_once or e.spec.phase1_def_bonus <= 0.0)
            )
            if aura_active:
                a_rad = e.spec.aura_radius + 0.25
                a_dmg_t = "TRUE" if e.spec.deals_true_damage else "ARTS"
                for al in deployed_allies:
                    if (not al.is_trap) and math.hypot(al.hint.col - e.col, al.hint.row - e.row) <= a_rad:
                        _apply_damage_to_ally(al, e.spec.aura_dps * dt, a_dmg_t, attacker=e, cur_t=t)

            # Release dead/undeployed blocker
            if e.blocked_by_uid >= 0:
                blk_u = allies[e.blocked_by_uid]
                if not blk_u.deployed:
                    e.blocked_by_uid = -1

            # Check trap trigger on current tile
            cur_rc = _enemy_tile_rc(e)
            if e.spec.motion != "FLY" and not e.invisible:
                for a in deployed_allies:
                    if a.is_trap and (a.hint.row, a.hint.col) == cur_rc:
                        _ea, e_def_t, e_res_t, _eb, _es = _enemy_eff_stats(e)
                        dmg = _calc_damage(a.base_atk, a.damage_type, e_def_t, e_res_t)
                        _damage_enemy(e, dmg, a.damage_type)
                        e.slow_left = max(e.slow_left, 3.0)
                        a.deployed = False
                        a.cooldown_left = max(1.0, a.respawn_time)
                        break

            # Authentic Arknights Unbalance / Shift 2D Sliding Physics (friction, wall collision, pit instant-kill!)
            if e.unbalance_left > 0.0:
                spd_sh = math.hypot(e.shift_vx, e.shift_vy)
                n_sub = max(1, int(math.ceil(max(0.01, spd_sh * dt) / 0.12)))
                sub_dt = dt / float(n_sub)
                fell_in_pit = False
                for _sub in range(n_sub):
                    cur_spd = math.hypot(e.shift_vx, e.shift_vy)
                    if cur_spd <= 1e-4:
                        e.unbalance_left = 0.0
                        break
                    if e.shift_is_pull:
                        step_len = cur_spd * sub_dt
                        if e.shift_rem_dist <= 1e-4:
                            e.shift_vx = 0.0
                            e.shift_vy = 0.0
                            e.unbalance_left = 0.0
                            break
                        step_len = min(step_len, e.shift_rem_dist)
                        e.shift_rem_dist = max(0.0, e.shift_rem_dist - step_len)
                        new_spd = cur_spd
                    else:
                        # Exact midpoint-velocity integration under constant friction a = 4.905 tiles/s^2
                        new_spd = max(0.0, cur_spd - SHIFT_FRICTION_ACCEL * sub_dt)
                        step_len = 0.5 * (cur_spd + new_spd) * sub_dt
                    ux_s = e.shift_vx / cur_spd
                    uy_s = e.shift_vy / cur_spd
                    nx_s = e.col + ux_s * step_len
                    ny_s = e.row + uy_s * step_len

                    # Check map bounds
                    if nx_s < -0.45 or nx_s > cols - 0.55 or ny_s < -0.45 or ny_s > rows - 0.55:
                        e.shift_vx = 0.0
                        e.shift_vy = 0.0
                        e.unbalance_left = 0.0
                        break

                    nr_s, nc_s = int(round(ny_s)), int(round(nx_s))
                    # 1) Pit / Hole instant-kill check (`tile_hole`! Bypasses Phase 2 revive & death effects!)
                    if hole_set and (nr_s, nc_s) in hole_set:
                        e.col, e.row = nx_s, ny_s
                        e.hp = 0.0
                        e.pit_killed = True
                        e.unbalance_left = 0.0
                        e.shift_vx = 0.0
                        e.shift_vy = 0.0
                        fell_in_pit = True
                        mode_kr = "끌어당기기" if e.shift_is_pull else "밀치기"
                        if len(events) < 80:
                            events.append(
                                SimEvent(
                                    round(t, 1),
                                    "PIT_KILL",
                                    e.shift_source_label or e.spec.name,
                                    (nc_s, nr_s),
                                    f"{e.spec.name} 강제이동 구멍 낙사 ({mode_kr})",
                                )
                            )
                        break

                    # 2) Wall / Highland collision check: ground units stop at wall edge (+ wall stun e.g. Enforcer!)
                    if _is_shift_wall_cell(nr_s, nc_s):
                        e.shift_vx = 0.0
                        e.shift_vy = 0.0
                        e.unbalance_left = 0.0
                        if e.shift_wall_stun_sec > 0.0 and not e.spec.stun_immune:
                            e.stun_left = max(e.stun_left, e.shift_wall_stun_sec)
                            e.shift_wall_stun_sec = 0.0
                        break

                    # 3) Commit passable 2D displacement + Weedy S3 distance-moved True Damage!
                    e.col = nx_s
                    e.row = ny_s
                    if e.move_true_dmg_left > 0.0 and e.move_true_dmg_per_tile > 0.0 and e.revive_invuln <= 0.0:
                        e.hp -= step_len * e.move_true_dmg_per_tile
                        if e.hp <= 0.0:
                            e.unbalance_left = 0.0
                            break

                    # Commit decelerated Push velocity
                    if not e.shift_is_pull:
                        if new_spd <= 0.10:
                            e.shift_vx = 0.0
                            e.shift_vy = 0.0
                            e.unbalance_left = 0.0
                            break
                        scale_v = new_spd / cur_spd
                        e.shift_vx *= scale_v
                        e.shift_vy *= scale_v

                if not fell_in_pit:
                    e.unbalance_left = max(0.0, e.unbalance_left - dt)
                    if e.unbalance_left <= 1e-6:
                        e.shift_vx = 0.0
                        e.shift_vy = 0.0
                        e.shift_wall_stun_sec = 0.0
                        _reanchor_enemy_route_step(e)
                continue

            # If blocked, stay halted at the blocker's hitbox offset position
            if e.blocked_by_uid >= 0:
                continue

            def _try_block_along_segment(
                en_obj: _EnemyUnit,
                x0: float,
                y0: float,
                x1: float,
                y1: float,
            ) -> bool:
                """Intercept ground enemy at the first melee blocker hitbox touched along `(x0,y0)->(x1,y1)`."""
                if en_obj.spec.motion == "FLY" or en_obj.invisible or en_obj.spec.block_cost <= 0:
                    return False
                best_hit: tuple[float, float, float, _AllyUnit] | None = None
                for a_blk_u in deployed_allies:
                    if a_blk_u.is_ranged or a_blk_u.is_trap or a_blk_u.stun_left > 0.0 or a_blk_u.frozen_left > 0.0 or a_blk_u.doll_left > 0.0:
                        continue
                    # Quick bounding-box reject before segment-circle math
                    ac = float(a_blk_u.hint.col)
                    ar = float(a_blk_u.hint.row)
                    if (
                        max(x0, x1) < ac - BLOCK_ENGAGE_RADIUS - 0.05
                        or min(x0, x1) > ac + BLOCK_ENGAGE_RADIUS + 0.05
                        or max(y0, y1) < ar - BLOCK_ENGAGE_RADIUS - 0.05
                        or min(y0, y1) > ar + BLOCK_ENGAGE_RADIUS + 0.05
                    ):
                        continue
                    a_blk_cap = (
                        a_blk_u.active_block
                        if (a_blk_u.skill_left > 0.0 or a_blk_u.infinite_on or a_blk_u.ammo_left > 0)
                        else a_blk_u.base_block
                    )
                    a_blk_u.blocked_enemy_ids = [
                        eid for eid in a_blk_u.blocked_enemy_ids if eid in enemy_by_eid and enemy_by_eid[eid].alive
                    ]
                    used_blk = sum(max(1, enemy_by_eid[eid].spec.block_cost) for eid in a_blk_u.blocked_enemy_ids)
                    if used_blk + en_obj.spec.block_cost > a_blk_cap:
                        continue
                    hit = _segment_circle_entry(x0, y0, x1, y1, ac, ar)
                    if hit is not None:
                        u_h, hx, hy = hit
                        if best_hit is None or u_h < best_hit[0]:
                            best_hit = (u_h, hx, hy, a_blk_u)

                if best_hit is None:
                    return False

                _, hx, hy, a_blk_u = best_hit
                en_obj.col = hx
                en_obj.row = hy
                # Blink / dash past blocker (e.g., Crownslayer)
                if en_obj.spec.blink_dist > 0.0 and en_obj.blink_cd <= 0.0 and en_obj.silenced_left <= 0.0:
                    en_obj.blink_cd = max(5.0, float(en_obj.spec.blink_cooldown or 15.0))
                    blink_rem = float(en_obj.spec.blink_dist)
                    while blink_rem > 1e-6 and en_obj.step_idx < len(en_obj.route.steps) - 1:
                        b_nxt = en_obj.route.steps[en_obj.step_idx + 1]
                        if b_nxt.teleport_jump:
                            break
                        bdx = b_nxt.col - en_obj.col
                        bdy = b_nxt.row - en_obj.row
                        bseg = math.hypot(bdx, bdy)
                        if bseg <= blink_rem + 1e-6:
                            en_obj.col, en_obj.row = b_nxt.col, b_nxt.row
                            en_obj.step_idx += 1
                            blink_rem -= bseg
                        else:
                            en_obj.col += (bdx / bseg) * blink_rem
                            en_obj.row += (bdy / bseg) * blink_rem
                            blink_rem = 0.0
                    if len(events) < 80:
                        events.append(
                            SimEvent(
                                round(t, 1),
                                "BLINK",
                                en_obj.spec.name,
                                (a_blk_u.hint.col, a_blk_u.hint.row),
                                f"{a_blk_u.label} 저지 돌파 (점멸)",
                            )
                        )
                    return True

                # Charge collision impact (e.g., Sarkaz Lancer)
                if en_obj.charge_time >= 1.5 and en_obj.spec.charge_atk_scale > 1.0:
                    c_atk, _cd, _cr, _cb, _cs = _enemy_eff_stats(en_obj)
                    c_dmg_t = "TRUE" if en_obj.spec.deals_true_damage else ("ARTS" if en_obj.spec.deals_arts else "PHYSICAL")
                    _apply_damage_to_ally(
                        a_blk_u,
                        c_atk * float(en_obj.spec.charge_atk_scale),
                        c_dmg_t,
                        attacker=en_obj,
                        cur_t=t,
                    )
                en_obj.charge_time = 0.0
                a_blk_u.blocked_enemy_ids.append(en_obj.eid)
                en_obj.blocked_by_uid = a_blk_u.uid
                return True

            # Immediate drop-in / stationary hitbox interception before wait/halt checks
            if _try_block_along_segment(e, e.col, e.row, e.col, e.row):
                continue

            # Immobilized by Ally CC (Stun / Bind / Frozen / Levitate / Sleep / Fear) -> cannot advance along route
            if e.stun_left > 0.0 or e.bind_left > 0.0 or e.frozen_left > 0.0 or e.levitate_left > 0.0 or e.sleep_left > 0.0 or e.fear_left > 0.0:
                e.charge_time = 0.0
                continue

            # Brief ranged firing halt (stops while launching ranged/grenade volleys)
            if e.firing_halt_left > 0.0:
                e.firing_halt_left = max(0.0, e.firing_halt_left - dt)
                continue

            # Authentic WAIT_FOR_PLAY_TIME & WAIT_FOR_SECONDS route checkpoints
            if e.wait_until_play_time > 0.0:
                if t < e.wait_until_play_time - 1e-6:
                    continue
                e.wait_until_play_time = 0.0
                if e.wait_left <= 0.0:
                    e.invisible = False
            if e.wait_left > 0.0:
                e.wait_left = max(0.0, e.wait_left - dt)
                if e.wait_left <= 0.0:
                    e.invisible = False
                continue

            # Authentic Arknights engine physics: 1.0 moveSpeed = 0.5 tiles/sec (2.0s per tile)
            _e_atk_m, _e_def_m, _e_res_m, _e_bat_m, eff_move_spd = _enemy_eff_stats(e)
            if e.spec.charge_speed_bonus > 0.0 and e.silenced_left <= 0.0:
                e.charge_time = min(6.0, e.charge_time + dt)
            charge_spd = (
                e.spec.charge_speed_bonus * 0.5 * min(1.0, e.charge_time / 4.0)
                if e.spec.charge_speed_bonus > 0.0
                else 0.0
            )
            # Authentic Sluggish (-80% speed -> 0.20x) vs general Slow (-45% speed -> 0.55x) & Ice tile (`tile_icestr` +50%)
            spd_mult = 0.20 if e.sluggish_left > 0.0 else (0.55 if e.slow_left > 0.0 else 1.0)
            erc_spd = _enemy_tile_rc(e)
            if 0 <= erc_spd[0] < rows and 0 <= erc_spd[1] < cols and grid[erc_spd[0]][erc_spd[1]].tile_key == "tile_icestr":
                spd_mult *= 1.50
            speed = (max(0.08, eff_move_spd * 0.5) + charge_spd) * spd_mult
            move_rem = speed * dt
            while move_rem > 1e-6 and e.step_idx < len(e.route.steps) - 1:
                nxt = e.route.steps[e.step_idx + 1]
                if nxt.teleport_jump:
                    e.col = nxt.col
                    e.row = nxt.row
                    e.step_idx += 1
                    e.wait_left = nxt.wait_sec
                    e.wait_until_play_time = nxt.wait_until_play_time
                    e.invisible = (nxt.wait_sec > 0.0) or (nxt.wait_until_play_time > t)
                    break
                prev_c, prev_r = e.col, e.row
                dx = nxt.col - prev_c
                dy = nxt.row - prev_r
                seg_d = math.hypot(dx, dy)
                if seg_d <= move_rem + 1e-6:
                    cand_c, cand_r = nxt.col, nxt.row
                    reached_nxt = True
                    consumed = seg_d
                else:
                    cand_c = prev_c + (dx / seg_d) * move_rem
                    cand_r = prev_r + (dy / seg_d) * move_rem
                    reached_nxt = False
                    consumed = move_rem

                # Check continuous hitbox blocking BEFORE committing movement past blocker!
                if _try_block_along_segment(e, prev_c, prev_r, cand_c, cand_r):
                    move_rem = 0.0
                    break

                e.col = cand_c
                e.row = cand_r
                if e.move_true_dmg_left > 0.0 and e.move_true_dmg_per_tile > 0.0 and e.revive_invuln <= 0.0:
                    e.hp -= consumed * e.move_true_dmg_per_tile
                move_rem = max(0.0, move_rem - consumed)
                if reached_nxt:
                    e.step_idx += 1
                    if nxt.wait_sec > 0.0 or nxt.wait_until_play_time > t:
                        e.wait_left = nxt.wait_sec
                        e.wait_until_play_time = nxt.wait_until_play_time
                        break

            # Reached defense goal?
            if e.step_idx >= len(e.route.steps) - 1 and e.wait_left <= 0.0 and e.wait_until_play_time <= t and e.blocked_by_uid < 0:
                e.alive = False
                e.leaked = True
                if not e.spec.not_count_in_total:
                    leaked += 1
                lp_loss = max(0, int(e.spec.life_point_reduce))
                if lp_loss > 0:
                    life_points = max(0, life_points - lp_loss)
                    events.append(
                        SimEvent(
                            round(t, 1),
                            "LEAK",
                            e.spec.name,
                            (int(round(e.col)), int(round(e.row))),
                            f"방어선 돌파 (남은 HP {life_points}/{max_lp})",
                        )
                    )

        # 6) Ally attacks & healing (full 71-branch sub-profession traits, CC, shared debuffs & elemental damage!)
        def _apply_ally_cold_to_enemy(en_c: _EnemyUnit, dur: float) -> None:
            if dur <= 0.0 or en_c.spec.frozen_immune:
                return
            if en_c.cold_left > 0.0 or en_c.frozen_left > 0.0:
                en_c.frozen_left = max(en_c.frozen_left, dur)
                en_c.cold_left = 0.0
            else:
                en_c.cold_left = max(en_c.cold_left, dur)

        for a in deployed_allies:
            if a.is_trap or a.is_bard or a.doll_left > 0.0:
                continue
            a.atk_cd = max(0.0, a.atk_cd - dt)
            if a.atk_cd > 1e-6:
                continue

            sk_on = (a.skill_left > 0.0) or a.infinite_on or (a.ammo_left > 0)
            # Liberator & Phalanx Caster NEVER attack while skill is inactive!
            if (a.is_liberator or a.is_phalanx) and not sk_on:
                continue
            # Stunned, Frozen, Bound, invulnerability startup (Mudrock S3 sleep), or Flagbearer stops_attacking
            if (
                a.stun_left > 0.0
                or a.frozen_left > 0.0
                or a.bind_left > 0.0
                or a.skill_invuln_left > 0.0
                or (sk_on and a.skill_stops_attacking)
            ):
                continue

            ps_trigger = a.is_power_strike and a.sp_cost > 0.0 and a.sp >= a.sp_cost
            use_active = sk_on or ps_trigger
            cur_cells = a.skill_cells if use_active else a.base_cells
            cur_atk = (a.active_atk if use_active else a.base_atk) * a.talent_crit_mult * a.tile_atk_mult
            # Liberator ramped trait bonus (+200% ATK over 40s, doubled on Mlynar S3 trait_up=2.0!)
            # Note: `a.active_atk` from `combat.py` already represents full-charge (40s) Liberator ATK,
            # so scale proportionally by `cur_mult / full_mult` to avoid double-counting!
            if a.is_liberator and use_active:
                full_lib = 1.0 + 2.0 * a.liberator_skill_trait_mult
                cur_lib = 1.0 + 2.0 * a.liberator_charge * a.liberator_skill_trait_mult
                cur_atk *= cur_lib / full_lib
            # Time-stacking ATK (e.g., Saria T1) + Squad Profession ATK buff (Horn T1 +23% to Defenders!)
            if a.time_stacks > 0 and a.time_stack_atk_pct > 0.0:
                cur_atk *= 1.0 + a.time_stacks * a.time_stack_atk_pct
            if a.profession and prof_atk_bonus.get(a.profession, 0.0) > 0.0:
                cur_atk *= 1.0 + prof_atk_bonus[a.profession]
            # Bard Inspiration flat ATK (e.g., Skadi Alter S2!)
            cur_atk += ally_insp_atk_buff.get(a.uid, 0.0)
            if a.necrosis_left > 0.0:
                cur_atk *= 0.50  # Necrosis elemental burst: -50% ATK
            cur_bat = a.active_bat if use_active else a.base_bat
            # Dynamic ASPD modifiers: tile + Musha berserk + Reaper on-kill + Horn T2 revive + Cold (-30) + enemy ASPD debuff
            dyn_aspd = a.tile_aspd_bonus
            if a.berserk_max_aspd > 0.0:
                hp_r = max(a.berserk_min_hp_ratio, min(1.0, a.hp / max(1.0, a.max_hp)))
                span = max(0.05, 1.0 - a.berserk_min_hp_ratio)
                dyn_aspd += a.berserk_max_aspd * ((1.0 - hp_r) / span)
            if a.kill_aspd_stacks > 0 and a.on_kill_aspd_step > 0.0:
                dyn_aspd += a.kill_aspd_stacks * a.on_kill_aspd_step
            if a.revived_second_life and a.talent_revive_aspd > 0.0:
                dyn_aspd += a.talent_revive_aspd
            if a.cold_left > 0.0:
                dyn_aspd -= 30.0
            if a.aspd_debuff_left > 0.0 and a.aspd_debuff < 0.0:
                dyn_aspd += a.aspd_debuff
            if abs(dyn_aspd) > 1e-6:
                cur_bat = max(0.20, cur_bat / max(0.20, 1.0 + dyn_aspd / 100.0))

            cur_targets = a.active_targets if use_active else a.base_targets
            cur_dmg_t = a.active_damage_type if use_active else a.damage_type

            # Summon / Mon3tr synergy when owner's skill is active
            if a.is_token and a.owner_uid >= 0:
                owner = allies[a.owner_uid]
                if owner.deployed and (owner.skill_left > 0.0 or owner.infinite_on or owner.ammo_left > 0):
                    if a.is_mon3tr:
                        if owner.hint.loadout.skill_slot == 3:
                            cur_atk *= 2.40
                            cur_dmg_t = "TRUE"
                        elif owner.hint.loadout.skill_slot == 2:
                            cur_atk *= 1.75
                            cur_targets = max(cur_targets, 3)
                        else:
                            cur_atk *= 1.25
                    else:
                        cur_atk *= 1.35

            if a.is_pure_heal or (a.is_hybrid_heal and cur_dmg_t == "HEAL"):
                # Heal most injured healable allies (Wandering Medics also heal elemental buildup; Chain Medics jump 3!)
                inj = [
                    al
                    for al in deployed_allies
                    if (not al.is_trap)
                    and (not al.cannot_be_healed_by_allies)
                    and al.doll_left <= 0.0
                    and (al.hp < al.max_hp or (a.is_wandering_medic and al.elem_gauge > 0.0))
                    and (al.hint.row, al.hint.col) in cur_cells
                ]
                if inj:
                    if a.is_kaltsit:
                        inj.sort(key=lambda al: (0 if (al is a or al.is_mon3tr) else 1, al.hp / al.max_hp))
                    elif a.is_wandering_medic:
                        inj.sort(key=lambda al: (min(al.hp / al.max_hp, 1.0 - al.elem_gauge / 1000.0)))
                    else:
                        inj.sort(key=lambda al: al.hp / al.max_hp)
                    h_max_t = max(3, cur_targets) if a.is_chain_medic else cur_targets
                    for j_idx, tgt in enumerate(inj[:h_max_t]):
                        jump_m = (0.75 ** j_idx) if a.is_chain_medic else 1.0
                        was_hurt = tgt.hp < tgt.max_hp
                        tgt.hp = min(tgt.max_hp, tgt.hp + cur_atk * jump_m)
                        if a.is_wandering_medic and tgt.elem_gauge > 0.0:
                            tgt.elem_gauge = max(0.0, tgt.elem_gauge - cur_atk * 0.50)
                        if a.is_therapist:
                            tgt.status_res_left = max(tgt.status_res_left, 4.0)
                        if a.heal_sp_bonus > 0.0 and was_hurt and tgt.sp_cost > 0.0 and tgt.skill_left <= 0.0 and not tgt.infinite_on:
                            tgt.sp = min(tgt.sp_cost, tgt.sp + a.heal_sp_bonus)
                    a.atk_cd = cur_bat
                    if ps_trigger:
                        a.sp = 0.0
                    elif a.sp_type == "INCREASE_WHEN_ATTACK" and not sk_on and a.sp_cost > 0.0:
                        a.sp = min(a.sp_cost, a.sp + 1.0)
                continue

            # Find valid enemies inside exact range grid (blocker always hits its own blocked enemies;
            # Fortress Defender switches to melee single-target when blocking!)
            fortress_melee = a.is_fortress and bool(a.blocked_enemy_ids)
            in_range: list[_EnemyUnit] = []
            for e in live_enemies:
                if not e.alive or e.invisible or e.revive_invuln > 0.0:
                    continue
                if fortress_melee and e.blocked_by_uid != a.uid:
                    continue
                if a.ground_only and e.spec.motion == "FLY":
                    continue
                if not _enemy_in_ally_cells(e, a, cur_cells):
                    continue
                erc = _enemy_tile_rc(e)
                if e.spec.is_stealth and e.blocked_by_uid < 0 and erc not in stealth_reveal_cells:
                    continue
                in_range.append(e)

            if not in_range:
                a.was_engaging = False
                # Mystic Caster stores up to 3 attack charges when idle!
                if a.is_mystic_caster and a.mystic_charges < 3:
                    a.mystic_charges += 1
                    a.atk_cd = cur_bat
                # Hunter Sniper reloads 1 ammo per BAT when idle!
                elif a.is_hunter and a.hunter_ammo < a.hunter_ammo_max:
                    a.hunter_ammo += 1
                    a.atk_cd = cur_bat
                continue

            # Brief first-hit attack frontswing when transitioning from idle -> engaging
            if (not a.was_engaging) and a.frontswing_sec > 0.0:
                a.was_engaging = True
                a.atk_cd = a.frontswing_sec
                continue
            a.was_engaging = True

            # Authentic sub-profession target priority (Deadeye=lowest DEF, Besieger=heaviest mass, standard=closest to goal)
            if a.is_deadeye:
                in_range.sort(
                    key=lambda e: (
                        0 if e.blocked_by_uid == a.uid else 1,
                        -(0 if e.revived_once else int(e.spec.taunt_level)),
                        float(e.spec.defense),
                        e.remaining_steps,
                    )
                )
            elif a.is_besieger:
                in_range.sort(
                    key=lambda e: (
                        0 if e.blocked_by_uid == a.uid else 1,
                        -(0 if e.revived_once else int(e.spec.taunt_level)),
                        -int(e.spec.mass_level),
                        e.remaining_steps,
                    )
                )
            else:
                in_range.sort(
                    key=lambda e: (
                        0 if e.blocked_by_uid == a.uid else 1,
                        0 if (a.air_priority and e.spec.motion == "FLY") else 1,
                        -(0 if e.revived_once else int(e.spec.taunt_level)),
                        e.remaining_steps,
                    )
                )

            hits_n = a.hit_count if use_active else 1
            # Mystic Caster unleashes all stored charges on next shot!
            mystic_mult = 1.0
            if a.is_mystic_caster and a.mystic_charges > 0:
                mystic_mult = 1.0 + a.mystic_charges * a.mystic_charge_scale
                a.mystic_charges = 0

            # True spatial splash AoE (Artilleryman / Splash Caster / Flinger / unblocked Fortress)
            if a.ally_splash_radius > 0.0 and not fortress_melee:
                prim = in_range[0]
                sp_r_a = a.ally_splash_radius + 0.10
                hit_targets = [
                    e
                    for e in live_enemies
                    if e.alive
                    and (not e.invisible)
                    and e.revive_invuln <= 0.0
                    and (not a.ground_only or e.spec.motion != "FLY")
                    and math.hypot(e.col - prim.col, e.row - prim.row) <= sp_r_a
                ]
                if prim not in hit_targets:
                    hit_targets.insert(0, prim)
            elif a.is_chain_caster:
                hit_targets = in_range[: max(4, cur_targets)]
            else:
                hit_targets = in_range[:cur_targets]

            # Mech-Accord Caster drone lock-on ramp (up to +110% bonus on same target!)
            funnel_mult = 1.0
            if a.is_funnel_caster and hit_targets:
                p_eid = hit_targets[0].eid
                if p_eid == a.funnel_target_eid:
                    a.funnel_ramp_hits = min(7, a.funnel_ramp_hits + 1)
                else:
                    a.funnel_target_eid = p_eid
                    a.funnel_ramp_hits = 1
                funnel_mult = 1.0 + 0.15 * a.funnel_ramp_hits

            # Hunter Sniper consumes 1 loaded bolt for +20% ATK (unloaded deals normal ATK)
            hunter_mult = 1.0
            if a.is_hunter and a.hunter_ammo > 0:
                a.hunter_ammo -= 1
                hunter_mult = 1.20

            # Loopshooter Sniper: boomerang return travel scales BAT shorter against closer targets!
            if a.is_loopshooter and hit_targets:
                d_loop = math.hypot(hit_targets[0].col - a.hint.col, hit_targets[0].row - a.hint.row)
                cur_bat = max(0.35, cur_bat * min(1.15, max(0.72, 0.65 + 0.14 * d_loop)))

            incant_total_dmg = 0.0
            for t_idx, tgt in enumerate(hit_targets):
                eff_atk = cur_atk * mystic_mult * funnel_mult * hunter_mult * (a.tile_air_atk_mult if tgt.spec.motion == "FLY" else 1.0)
                if a.is_chain_caster and t_idx > 0:
                    eff_atk *= 0.85 ** t_idx
                # Spreadshooter trait: 150% ATK to enemies directly in front (<= 1.5 tiles)!
                if a.is_spreadshooter and math.hypot(tgt.col - a.hint.col, tgt.row - a.hint.row) <= 1.55:
                    eff_atk *= 1.50
                # Lord ranged basic attack penalty (80% ATK when not blocking target & skill inactive)
                if a.lord_ranged_penalty and not use_active and tgt.blocked_by_uid != a.uid:
                    eff_atk *= 0.80

                # Apply shared enemy DEF/RES shred debuffs on skill hit so ALL allies benefit!
                if use_active and (a.skill_def_shred_flat > 0.0 or a.skill_def_shred_pct > 0.0 or a.skill_res_shred_flat > 0.0 or a.skill_res_shred_pct > 0.0):
                    tgt.def_shred_flat = max(tgt.def_shred_flat, a.skill_def_shred_flat)
                    tgt.def_shred_pct = max(tgt.def_shred_pct, a.skill_def_shred_pct)
                    tgt.res_shred_flat = max(tgt.res_shred_flat, a.skill_res_shred_flat)
                    tgt.res_shred_pct = max(tgt.res_shred_pct, a.skill_res_shred_pct)
                    tgt.shred_left = max(tgt.shred_left, 4.0)

                # Apply Ally-to-Enemy CC BEFORE Fragile check (e.g., Suzuran/Gnosis fragile scales on Sluggish/Cold/Frozen!)
                slug_d = max(a.basic_sluggish_sec, a.skill_sluggish_sec if use_active else 0.0)
                if slug_d > 0.0:
                    tgt.sluggish_left = max(tgt.sluggish_left, slug_d)
                cold_d = max(a.basic_cold_sec, a.skill_cold_sec if use_active else 0.0)
                if cold_d > 0.0:
                    _apply_ally_cold_to_enemy(tgt, cold_d)
                if a.first_hit_bind_sec > 0.0 and tgt.eid not in a.first_hit_eids:
                    a.first_hit_eids.add(tgt.eid)
                    tgt.bind_left = max(tgt.bind_left, a.first_hit_bind_sec)
                if use_active:
                    if a.skill_stun_sec > 0.0 and not tgt.spec.stun_immune:
                        # Deterministic expected stun when prob < 1.0 (e.g., 40% * 1.0s -> 0.4s)
                        tgt.stun_left = max(tgt.stun_left, a.skill_stun_sec * a.skill_stun_prob)
                    if a.skill_bind_sec > 0.0:
                        tgt.bind_left = max(tgt.bind_left, a.skill_bind_sec)
                    if a.skill_levitate_sec > 0.0 and not tgt.spec.levitate_immune:
                        tgt.levitate_left = max(tgt.levitate_left, a.skill_levitate_sec)
                    if a.skill_sleep_sec > 0.0 and not tgt.spec.sleep_immune:
                        tgt.sleep_left = max(tgt.sleep_left, a.skill_sleep_sec)
                    if a.skill_fear_sec > 0.0 and not tgt.spec.feared_immune:
                        tgt.fear_left = max(tgt.fear_left, a.skill_fear_sec)
                    if a.skill_enemy_dot_dps > 0.0 and a.skill_enemy_dot_dur > 0.0:
                        tgt.dot_dps = max(tgt.dot_dps, a.skill_enemy_dot_dps)
                        tgt.dot_left = max(tgt.dot_left, a.skill_enemy_dot_dur)

                # Shared Fragile debuff (Suzuran T2 on Sluggish, Gnosis T1 on Cold/Frozen!)
                if a.talent_fragile_pct > 0.0:
                    f_val = a.talent_fragile_pct * (a.skill_fragile_mult if use_active else 1.0)
                    if tgt.frozen_left > 0.0 and a.basic_cold_sec > 0.0:
                        f_val *= 2.0  # Gnosis T1: 2x fragile on Frozen!
                    if tgt.sluggish_left > 0.0 or tgt.cold_left > 0.0 or tgt.frozen_left > 0.0 or a.basic_sluggish_sec <= 0.0:
                        tgt.fragile_pct = max(tgt.fragile_pct, min(1.2, f_val))
                        tgt.fragile_left = max(tgt.fragile_left, max(1.5, slug_d, cold_d))

                # Compute live enemy DEF/RES (already includes shared shred, Frozen -15 RES, Burn -20 RES!) + personal ignore
                _te_atk, base_e_def, base_e_res, _te_bat, _te_spd = _enemy_eff_stats(tgt)
                eff_e_def = max(0.0, (base_e_def - a.talent_def_ignore_flat) * max(0.0, 1.0 - a.talent_def_ignore_pct))
                eff_e_res = min(95.0, max(0.0, (base_e_res - a.talent_res_ignore_flat) * max(0.0, 1.0 - a.talent_res_ignore_pct)))

                per_hit_dmg = _calc_damage(eff_atk, cur_dmg_t, eff_e_def, eff_e_res)
                # Shared Fragile / Arts Fragile amplification (benefits EVERY ally hitting this enemy!)
                frag_m = 1.0 + tgt.fragile_pct + (tgt.arts_fragile_pct if cur_dmg_t == "ARTS" else 0.0)
                per_hit_dmg *= frag_m

                was_alive = tgt.hp > 0.0
                hp_before_hits = tgt.hp
                for _hi in range(hits_n):
                    if tgt.hp <= 0.0:
                        break
                    _damage_enemy(tgt, per_hit_dmg, cur_dmg_t, attacker_ally=a)
                if a.is_incantation_medic and cur_dmg_t == "ARTS":
                    incant_total_dmg += max(0.0, hp_before_hits - max(0.0, tgt.hp))

                # Ally Elemental Buildup on hit (Ritualist / Primal Caster / Primal Defender & Guard), honoring enemy ep_resistance!
                if a.ally_ep_per_hit_ratio > 0.0 and a.ally_elem_type and tgt.hp > 0.0:
                    ep_m = a.ally_ep_scale * (a.skill_ep_scale_mult if use_active else 1.0)
                    ep_res_m = max(0.05, 1.0 - float(tgt.spec.ep_resistance) / 100.0)
                    tgt.elem_type_active = a.ally_elem_type
                    tgt.elem_gauge += eff_atk * a.ally_ep_per_hit_ratio * ep_m * ep_res_m
                    ep_thresh = 2000.0 if tgt.spec.level_type == "BOSS" else 1000.0
                    if tgt.elem_gauge >= ep_thresh:
                        tgt.elem_gauge = 0.0
                        if a.ally_elem_type == "NECROSIS":
                            tgt.necrosis_left = max(tgt.necrosis_left, 15.0)
                        elif a.ally_elem_type == "BURN":
                            tgt.hp -= 7000.0
                            tgt.burn_res_debuff_left = max(tgt.burn_res_debuff_left, 10.0)

                if a.dp_on_hit > 0.0:
                    dp = min(max_dp, dp + a.dp_on_hit)
                if was_alive and tgt.hp <= 0.0:
                    if a.dp_on_kill > 0.0:
                        dp = min(max_dp, dp + a.dp_on_kill)
                    if a.barrier_on_kill_ratio > 0.0:
                        cap_b = a.max_hp * max(a.barrier_max_ratio, 1.0)
                        a.barrier_hp = min(cap_b, a.barrier_hp + a.max_hp * a.barrier_on_kill_ratio)
                    if a.on_kill_aspd_step > 0.0 and a.kill_aspd_stacks < a.on_kill_aspd_max_stacks:
                        a.kill_aspd_stacks += 1
                if a.can_silence and tgt.spec.has_silenceable_ability and not tgt.spec.silence_immune:
                    tgt.silenced_left = max(tgt.silenced_left, 5.0)
                # Authentic Arknights Shift (Push / Pull) on active / Power-Strike skill hits!
                if use_active and a.shift_mode and (not a.shift_on_cast_instant) and (not a.shift_on_deploy) and tgt.hp > 0.0:
                    w_red_hit = 1 if any(
                        al_w.deployed and al_w.shift_global_weightless and (al_w.skill_left > 0.0 or al_w.infinite_on)
                        for al_w in deployed_allies
                    ) else 0
                    _apply_shift_impulse(a, tgt, weight_reduction=w_red_hit, cur_t=t)

            # Trait flat lifesteal on attack (Musha +70 HP/attack, Reaper +50 HP per enemy hit up to block_cnt)
            if a.lifesteal_flat_per_hit > 0.0 and hit_targets:
                heal_hits = min(len(hit_targets), a.lifesteal_max_targets)
                a.hp = min(a.max_hp, a.hp + a.lifesteal_flat_per_hit * heal_hits)

            if a.is_incantation_medic and incant_total_dmg > 0.0:
                # Incantation Medic (e.g. Reed Alter): heals lowest-HP healable ally in range for 50% of Arts dmg dealt!
                inj_im = [
                    al
                    for al in deployed_allies
                    if (not al.is_trap)
                    and (not al.cannot_be_healed_by_allies)
                    and al.doll_left <= 0.0
                    and al.hp < al.max_hp
                    and (al.hint.row, al.hint.col) in cur_cells
                ]
                if inj_im:
                    inj_im.sort(key=lambda al: al.hp / al.max_hp)
                    inj_im[0].hp = min(inj_im[0].max_hp, inj_im[0].hp + incant_total_dmg * 0.50)
            elif a.is_hybrid_heal:
                # Hybrid damage+heal (e.g., Incantation Medic / Guardian) heals lowest-HP healable ally in range
                inj = [
                    al
                    for al in deployed_allies
                    if (not al.is_trap)
                    and (not al.cannot_be_healed_by_allies)
                    and al.doll_left <= 0.0
                    and al.hp < al.max_hp
                    and (al.hint.row, al.hint.col) in cur_cells
                ]
                if inj:
                    inj.sort(key=lambda al: al.hp / al.max_hp)
                    inj[0].hp = min(inj[0].max_hp, inj[0].hp + cur_atk * 0.5)
                    if a.heal_sp_bonus > 0.0 and inj[0].sp_cost > 0.0 and inj[0].skill_left <= 0.0 and not inj[0].infinite_on:
                        inj[0].sp = min(inj[0].sp_cost, inj[0].sp + a.heal_sp_bonus)

            a.atk_cd = cur_bat
            if a.ammo_left > 0:
                a.ammo_left -= 1
                if a.ammo_left <= 0 and a.skill_hp_applied > 0.0:
                    a.max_hp = max(300.0, a.max_hp - a.skill_hp_applied)
                    a.hp = min(a.hp, a.max_hp)
                    a.skill_hp_applied = 0.0
            elif ps_trigger:
                a.sp = max(0.0, a.sp - a.sp_cost) if a.max_charges > 1 else 0.0
                a.has_cast_skill = True
                # Power Strike instant self-heal / barrier (e.g., Mudrock S2 heals 30% max HP on every spin!)
                if a.skill_cast_heal_ratio > 0.0:
                    a.hp = min(a.max_hp, a.hp + a.max_hp * a.skill_cast_heal_ratio)
                if a.skill_cast_barrier_ratio > 0.0:
                    cap_b = a.max_hp * max(a.barrier_max_ratio, a.skill_cast_barrier_ratio, 3.0)
                    a.barrier_hp = min(cap_b, a.barrier_hp + a.max_hp * a.skill_cast_barrier_ratio)
            elif a.sp_type == "INCREASE_WHEN_ATTACK" and not sk_on and a.sp_cost > 0.0:
                a.sp = min(a.sp_cost * max(1, a.max_charges), a.sp + 1.0)

        # 7) Process enemy deaths, Phase 2 revives, death explosions (incl. Ice freeze!) & real child splits
        for e in live_enemies:
            if not e.alive or e.hp > 0.0:
                continue
            if e.spec.has_phase_revive and not e.revived_once and not e.pit_killed:
                e.revived_once = True
                # Release blocker during invulnerable Phase 2 transition (authentic Arknights)
                if e.blocked_by_uid >= 0:
                    blk_u = allies[e.blocked_by_uid]
                    if e.eid in blk_u.blocked_enemy_ids:
                        blk_u.blocked_enemy_ids.remove(e.eid)
                    e.blocked_by_uid = -1
                rev_dur = max(3.0, float(e.spec.phase_revive_duration or 5.0))
                e.max_hp = max(100.0, float(e.spec.max_hp) * max(0.25, float(e.spec.phase2_hp_ratio or 1.0)))
                e.revive_invuln = rev_dur
                e.revive_invuln_total = rev_dur
                e.hp = max(1.0, e.max_hp * 0.01)
                e.shield_stacks = int(e.spec.enemy_shield_stacks)
                events.append(
                    SimEvent(
                        round(t, 1),
                        "REVIVE",
                        e.spec.name,
                        (int(round(e.col)), int(round(e.row))),
                        f"2페이즈 전환 (무적·부동 {rev_dur:.0f}s)",
                    )
                )
                # Trigger any dynamic branch waves linked to boss Phase 2 transition
                for b_k, b_evs in schedule.branch_spawns.items():
                    if b_k not in triggered_branches:
                        triggered_branches.add(b_k)
                        for b_ev in b_evs:
                            pending_branch_spawns.append((t + b_ev.rel_spawn_time, b_ev))
                continue
            e.alive = False
            if not e.spec.not_count_in_total:
                killed += 1
            if runes.global_kill_dp_gain > 0.0:
                dp = min(max_dp, dp + runes.global_kill_dp_gain)
            if e.blocked_by_uid >= 0:
                blk_u = allies[e.blocked_by_uid]
                if e.eid in blk_u.blocked_enemy_ids:
                    blk_u.blocked_enemy_ids.remove(e.eid)
                e.blocked_by_uid = -1
            if e.spec.level_type == "BOSS":
                events.append(
                    SimEvent(round(t, 1), "BOSS_KILL", e.spec.name, (int(round(e.col)), int(round(e.row))), "보스 처치")
                )
            # Exact death explosion (boom.atk_scale / Originium spider / Ice Originium Slug freeze!) unless silenced
            boom_scale = float(e.spec.death_boom_atk_scale)
            if boom_scale <= 0.0 and "사망효과" in e.spec.gimmick_tags:
                boom_scale = 2.2
            if (boom_scale > 0.0 or e.spec.freeze_on_death_sec > 0.0) and e.silenced_left <= 0.0 and not e.pit_killed:
                b_rad = max(1.0, float(e.spec.death_boom_radius or 1.45)) + 0.1
                for al in deployed_allies:
                    if (not al.is_trap) and math.hypot(al.hint.col - e.col, al.hint.row - e.row) <= b_rad:
                        if boom_scale > 0.0:
                            _apply_damage_to_ally(al, e.spec.atk * boom_scale, "ARTS", attacker=e, cur_t=t)
                        if e.spec.freeze_on_death_sec > 0.0:
                            _apply_cold_to_ally(al, float(e.spec.freeze_on_death_sec))

            # Death-split / summon on death: use EXACT `enemy_database.json` child from `spawn_pool` when available!
            if e.spec.death_spawn_count > 0 and not e.is_spawned_child and e.silenced_left <= 0.0 and not e.pit_killed:
                real_child = spawn_pool_runed.get(e.spec.death_spawn_enemy_id) if e.spec.death_spawn_enemy_id else None
                if real_child is not None:
                    child_spec = real_child.model_copy(
                        update={"death_spawn_count": 0, "has_phase_revive": False}
                    )
                else:
                    child_spec = e.spec.model_copy(
                        update={
                            "name": f"{e.spec.name}(분열)",
                            "max_hp": max(200.0, e.spec.max_hp * 0.35),
                            "atk": max(50.0, e.spec.atk * 0.65),
                            "move_speed": min(2.2, e.spec.move_speed * 1.1),
                            "death_spawn_count": 0,
                            "has_phase_revive": False,
                            "block_cost": 1,
                        }
                    )
                for _ci in range(e.spec.death_spawn_count):
                    _spawn_enemy_unit(
                        child_spec,
                        e.route,
                        col=e.col,
                        row=e.row,
                        step_idx=e.step_idx,
                        wave_idx=e.wave_idx,
                        is_child=True,
                    )
                    if not child_spec.not_count_in_total:
                        total_enemies += 1

        # 8) Enemy actions: periodic summons, healers, bind/burn/AoE/power skills, and standard attacks
        active_blasts = [(exp_t, b) for exp_t, b in active_blasts if exp_t > t]

        for e in live_enemies:
            if (
                not e.alive
                or e.invisible
                or e.revive_invuln > 0.0
                or e.unbalance_left > 0.0
                or e.stun_left > 0.0
                or e.frozen_left > 0.0
                or e.levitate_left > 0.0
                or e.sleep_left > 0.0
                or e.fear_left > 0.0
            ):
                continue

            eff_e_atk, _ed, _er, eff_e_bat, _es = _enemy_eff_stats(e)
            e_dmg_t = "TRUE" if e.spec.deals_true_damage else ("ARTS" if e.spec.deals_arts else "PHYSICAL")
            e_ep_type = e.spec.elemental_type if (e.spec.ep_damage_ratio > 0.0 and e.silenced_left <= 0.0) else ""
            e_ep_per_hit = eff_e_atk * float(e.spec.ep_damage_ratio) if e_ep_type else 0.0

            # (8.0) Periodic Summon skill (e.g., SummonSailor, Snack Cart, Drones; capped at 4 casts/enemy)
            if (
                e.spec.summon_enemy_id
                and e.spec.summon_cooldown > 0.0
                and e.summon_casts < 4
                and e.silenced_left <= 0.0
            ):
                e.summon_cd = max(0.0, e.summon_cd - dt)
                if e.summon_cd <= 0.0:
                    child_sp = spawn_pool_runed.get(e.spec.summon_enemy_id)
                    if child_sp is not None:
                        c_clean = child_sp.model_copy(update={"summon_enemy_id": "", "death_spawn_count": 0})
                        for _si in range(max(1, int(e.spec.summon_count))):
                            _spawn_enemy_unit(
                                c_clean,
                                e.route,
                                col=e.col,
                                row=e.row,
                                step_idx=e.step_idx,
                                wave_idx=e.wave_idx,
                                is_child=True,
                            )
                            if not c_clean.not_count_in_total:
                                total_enemies += 1
                    e.summon_casts += 1
                    e.summon_cd = float(e.spec.summon_cooldown)

            # (8.1) Enemy Healer (e.g., Medic Drone, Sarkaz Medic, Cathedral Caretaker)
            if e.spec.is_enemy_healer and e.silenced_left <= 0.0:
                e.heal_skill_cd = max(0.0, e.heal_skill_cd - dt)
                if e.heal_skill_cd <= 0.0:
                    h_rad = max(1.8, float(e.spec.heal_radius or e.spec.range_radius or 2.5)) + 0.25
                    hurt_e = [
                        oe
                        for oe in live_enemies
                        if oe.alive
                        and oe.hp < oe.max_hp
                        and math.hypot(oe.col - e.col, oe.row - e.row) <= h_rad
                    ]
                    if hurt_e:
                        hurt_e.sort(key=lambda oe: oe.hp / max(1.0, oe.max_hp))
                        heal_amt = max(50.0, eff_e_atk * max(0.5, float(e.spec.heal_scale)))
                        for h_tgt in hurt_e[: max(1, int(e.spec.heal_targets))]:
                            h_tgt.hp = min(h_tgt.max_hp, h_tgt.hp + heal_amt)
                        e.heal_skill_cd = max(1.0, float(e.spec.heal_cooldown or eff_e_bat))
                        if "HEAL" in e.spec.damage_types and len(e.spec.damage_types) == 1:
                            continue

            if (
                e.spec.apply_way == "NONE"
                and e.spec.aoe_skill_radius <= 0.0
                and e.spec.power_skill_atk_scale <= 0.0
                and e.spec.dot_skill_dps <= 0.0
                and e.spec.bind_duration <= 0.0
            ):
                continue

            # (8.2) Bind / Lasso channeling skill (e.g., Sarkaz Caster / Lasso)
            if e.spec.bind_duration > 0.0 and e.spec.bind_cooldown > 0.0 and e.silenced_left <= 0.0:
                e.bind_cd = max(0.0, e.bind_cd - dt)
                if e.bind_cd <= 0.0:
                    b_rad = max(1.8, float(e.spec.bind_range or e.spec.range_radius or 2.8)) + 0.25
                    b_cands = [
                        al
                        for al in deployed_allies
                        if (not al.is_trap)
                        and (not _is_ally_untargetable_ranged(al))
                        and al.bind_left <= 0.0
                        and math.hypot(al.hint.col - e.col, al.hint.row - e.row) <= b_rad
                    ]
                    if b_cands:
                        b_cands.sort(key=lambda al: (al.taunt, al.deploy_order), reverse=True)
                        bt = b_cands[0]
                        bt.bound_by_eid = e.eid
                        bt.bind_left = float(e.spec.bind_duration)
                        bt.bind_dps = eff_e_atk * max(0.2, float(e.spec.bind_dps_scale or 0.45))
                        e.bind_cd = float(e.spec.bind_cooldown)

            # (8.3) Burning DoT Skill (e.g., Talulah DragonFire)
            if e.spec.dot_skill_dps > 0.0 and e.spec.dot_skill_cooldown > 0.0 and e.silenced_left <= 0.0:
                e.dot_skill_cd = max(0.0, e.dot_skill_cd - dt)
                if e.dot_skill_cd <= 0.0:
                    d_rad = max(2.8, float(e.spec.range_radius or 3.0)) + 0.35
                    d_cands = [
                        al
                        for al in deployed_allies
                        if (not al.is_trap)
                        and (not _is_ally_untargetable_ranged(al))
                        and math.hypot(al.hint.col - e.col, al.hint.row - e.row) <= d_rad
                    ]
                    if d_cands:
                        d_cands.sort(key=lambda al: (al.taunt, al.deploy_order), reverse=True)
                        dt_tgt = d_cands[0]
                        dt_tgt.dot_burn_dps = max(dt_tgt.dot_burn_dps, float(e.spec.dot_skill_dps))
                        dt_tgt.dot_burn_left = max(dt_tgt.dot_burn_left, float(e.spec.dot_skill_duration))
                        dt_tgt.dot_burn_burst = max(dt_tgt.dot_burn_burst, float(e.spec.dot_skill_burst_dmg))
                        # Half-HP accelerates Talulah's cooldown cleanly; full HP uses conservative 1.8x base spacing
                        cd_mult = 1.0 if (e.hp / max(1.0, e.max_hp)) <= 0.5 else 1.8
                        e.dot_skill_cd = float(e.spec.dot_skill_cooldown) * cd_mult

            # (8a) Periodic Boss / Elite AoE Skills (e.g. FrostNova ArcticBlast + ASPD debuff, Talulah DanceFire, W C4)
            if e.spec.aoe_skill_radius > 0.0 and e.spec.aoe_skill_cooldown > 0.0:
                e.aoe_skill_cd = max(0.0, e.aoe_skill_cd - dt)
                if e.aoe_skill_cd <= 0.0:
                    s_rad = e.spec.aoe_skill_radius + 0.25
                    hit_allies = [
                        al
                        for al in deployed_allies
                        if (not al.is_trap)
                        and math.hypot(al.hint.col - e.col, al.hint.row - e.row) <= s_rad
                    ]
                    if hit_allies:
                        sk_atk = eff_e_atk * e.spec.aoe_skill_atk_scale
                        for al in hit_allies:
                            _apply_damage_to_ally(
                                al,
                                sk_atk,
                                e_dmg_t,
                                attacker=e,
                                cur_t=t,
                                def_ignore_pct=float(e.spec.def_ignore_pct),
                                res_ignore_flat=float(e.spec.res_ignore_flat),
                                ep_buildup=e_ep_per_hit,
                                ep_type=e_ep_type,
                            )
                            if e.spec.skill_aspd_debuff < 0.0 and e.spec.skill_aspd_debuff_dur > 0.0:
                                al.aspd_debuff = min(al.aspd_debuff, float(e.spec.skill_aspd_debuff))
                                al.aspd_debuff_left = max(al.aspd_debuff_left, float(e.spec.skill_aspd_debuff_dur))
                            if e.spec.cold_duration > 0.0 and e.silenced_left <= 0.0:
                                _apply_cold_to_ally(al, float(e.spec.cold_duration))
                        active_blasts.append(
                            (
                                t + 1.0,
                                SimFrameBlast(
                                    col=round(e.col, 2),
                                    row=round(e.row, 2),
                                    radius=e.spec.aoe_skill_radius,
                                    is_arts=(e_dmg_t == "ARTS"),
                                    actor=e.spec.name,
                                ),
                            )
                        )
                        e.aoe_skill_cd = e.spec.aoe_skill_cooldown
                        e.atk_cd = max(e.atk_cd, 1.0)
                        continue

            # (8a-2) Periodic Power / Spear Attack (e.g. Patriot Phase 2 throwspear, PowerAttack, CrossAttack)
            if e.spec.power_skill_atk_scale > 0.0 and e.spec.power_skill_cooldown > 0.0:
                # Patriot spear only fires in Phase 2 when phase1_def_bonus > 0
                pwr_ready_phase = (not e.spec.has_phase_revive) or e.revived_once or (e.spec.phase1_def_bonus <= 0.0)
                if pwr_ready_phase:
                    e.power_skill_cd = max(0.0, e.power_skill_cd - dt)
                    if e.power_skill_cd <= 0.0:
                        p_tgt: _AllyUnit | None = None
                        if e.spec.power_skill_range > 1.0:
                            p_rad = float(e.spec.power_skill_range) + 0.35
                            pcands = [
                                al
                                for al in deployed_allies
                                if (not al.is_trap)
                                and (not _is_ally_untargetable_ranged(al))
                                and math.hypot(al.hint.col - e.col, al.hint.row - e.row) <= p_rad
                            ]
                            if pcands:
                                pcands.sort(key=lambda al: (al.taunt, al.deploy_order), reverse=True)
                                p_tgt = pcands[0]
                        elif e.blocked_by_uid >= 0 and allies[e.blocked_by_uid].deployed:
                            p_tgt = allies[e.blocked_by_uid]
                        if p_tgt is not None:
                            p_dmg_t = "TRUE" if e.spec.deals_true_damage else ("ARTS" if e.spec.power_skill_is_arts else e_dmg_t)
                            _apply_damage_to_ally(
                                p_tgt,
                                eff_e_atk * float(e.spec.power_skill_atk_scale),
                                p_dmg_t,
                                attacker=e,
                                cur_t=t,
                                def_ignore_pct=float(e.spec.def_ignore_pct),
                                res_ignore_flat=float(e.spec.res_ignore_flat),
                                ep_buildup=e_ep_per_hit,
                                ep_type=e_ep_type,
                            )
                            e.power_skill_cd = float(e.spec.power_skill_cooldown)
                            e.atk_cd = max(e.atk_cd, 0.8)
                            continue

            # (8b) Standard attack cycle (blocked -> melee single; unblocked RANGED/ALL -> ranged + splash AoE)
            e.atk_cd = max(0.0, e.atk_cd - dt)
            if e.atk_cd > 1e-6:
                continue

            target_allies: list[_AllyUnit] = []
            is_ranged_shot = False
            if e.blocked_by_uid >= 0 and allies[e.blocked_by_uid].deployed:
                # Blocked enemies (including ALL like Skullshatterer) switch to melee single-target!
                target_allies = [allies[e.blocked_by_uid]]
                is_ranged_shot = False
            elif e.spec.apply_way in ("RANGED", "ALL") and e.spec.range_radius > 0.5:
                r_rad = float(e.spec.range_radius) + 0.35
                cands = [
                    al
                    for al in deployed_allies
                    if (not al.is_trap)
                    and (not _is_ally_untargetable_ranged(al))
                    and math.hypot(al.hint.col - e.col, al.hint.row - e.row) <= r_rad
                ]
                if cands:
                    # Arknights aggro: highest taunt -> most recently deployed! (supports multi-target enemies!)
                    cands.sort(key=lambda al: (al.taunt, al.deploy_order), reverse=True)
                    target_allies = cands[: max(1, int(e.spec.multi_target_count))]
                    is_ranged_shot = True

            if target_allies:
                primary_ally = target_allies[0]
                e_hits = max(1, int(e.spec.hit_count))
                if is_ranged_shot and e.spec.splash_radius > 0.0:
                    # Splash AoE hits primary target AND all allies within splash_radius (camouflage does NOT dodge splash!)
                    sp_r = float(e.spec.splash_radius) + 0.08
                    splash_victims = [
                        al
                        for al in deployed_allies
                        if (not al.is_trap)
                        and math.hypot(al.hint.col - primary_ally.hint.col, al.hint.row - primary_ally.hint.row) <= sp_r
                    ]
                    if primary_ally not in splash_victims:
                        splash_victims.append(primary_ally)
                    for al in splash_victims:
                        for _eh in range(e_hits):
                            _apply_damage_to_ally(
                                al,
                                eff_e_atk,
                                e_dmg_t,
                                attacker=e,
                                cur_t=t,
                                def_ignore_pct=float(e.spec.def_ignore_pct),
                                res_ignore_flat=float(e.spec.res_ignore_flat),
                                ep_buildup=e_ep_per_hit,
                                ep_type=e_ep_type,
                            )
                        if e.spec.splash_def_down_pct > 0.0:
                            al.def_debuff_pct = max(al.def_debuff_pct, e.spec.splash_def_down_pct)
                            al.def_debuff_left = max(al.def_debuff_left, 5.0)
                        if e.spec.def_down_flat > 0.0:
                            al.def_debuff_flat = min(400.0, al.def_debuff_flat + float(e.spec.def_down_flat))
                            al.def_debuff_flat_left = max(al.def_debuff_flat_left, 10.0)
                        if e.spec.cold_duration > 0.0 and e.silenced_left <= 0.0:
                            _apply_cold_to_ally(al, float(e.spec.cold_duration))
                    active_blasts.append(
                        (
                            t + 0.95,
                            SimFrameBlast(
                                col=float(primary_ally.hint.col),
                                row=float(primary_ally.hint.row),
                                radius=float(e.spec.splash_radius),
                                is_arts=(e_dmg_t == "ARTS"),
                                actor=e.spec.name,
                            ),
                        )
                    )
                else:
                    apply_stun = e.spec.stun_on_hit_sec > 0.0 and e.stun_cd <= 0.0 and e.silenced_left <= 0.0
                    for tgt_al in target_allies:
                        for _eh in range(e_hits):
                            _apply_damage_to_ally(
                                tgt_al,
                                eff_e_atk,
                                e_dmg_t,
                                attacker=e,
                                cur_t=t,
                                def_ignore_pct=float(e.spec.def_ignore_pct),
                                res_ignore_flat=float(e.spec.res_ignore_flat),
                                ep_buildup=e_ep_per_hit,
                                ep_type=e_ep_type,
                            )
                        if apply_stun:
                            tgt_al.stun_left = max(tgt_al.stun_left, float(e.spec.stun_on_hit_sec))
                        if e.spec.splash_def_down_pct > 0.0:
                            tgt_al.def_debuff_pct = max(tgt_al.def_debuff_pct, e.spec.splash_def_down_pct)
                            tgt_al.def_debuff_left = max(tgt_al.def_debuff_left, 5.0)
                        if e.spec.def_down_flat > 0.0:
                            tgt_al.def_debuff_flat = min(400.0, tgt_al.def_debuff_flat + float(e.spec.def_down_flat))
                            tgt_al.def_debuff_flat_left = max(tgt_al.def_debuff_flat_left, 10.0)
                        if e.spec.cold_duration > 0.0 and e.silenced_left <= 0.0:
                            _apply_cold_to_ally(tgt_al, float(e.spec.cold_duration))
                    if apply_stun:
                        e.stun_cd = max(4.0, float(e.spec.stun_skill_cooldown or 8.0))

                e.atk_cd = eff_e_bat
                if is_ranged_shot and e.spec.range_radius <= 4.5:
                    # Pause briefly while firing ranged/grenade volleys without permanently soft-locking the map
                    e.firing_halt_left = min(1.4, e.atk_cd * 0.45)

        # 9) Process ally deaths / forced retreats
        for a in deployed_allies:
            if a.is_trap or a.hp > 0.0:
                continue
            _dismiss_unit(a, enemy_by_eid, voluntary=False, reason="전투 불능", cur_t=t)

        t += dt
        if t >= next_snap_t - 1e-6:
            _record_frame(t)
            next_snap_t += snapshot_interval

        # Stop early once all scheduled enemies have spawned and all live enemies have been resolved
        if next_spawn_idx >= scheduled_spawns_count and all(not e.alive for e in enemies):
            break

    _record_frame(t)
    cleared = life_points > 0 and (killed + leaked >= total_enemies)
    if not cleared:
        stars = 0
    elif leaked == 0 and ally_deaths == 0:
        stars = 3
    elif leaked == 0:
        stars = 2
    else:
        stars = 1

    # Concise Korean diagnostic bottleneck summary
    first_leak = next((ev for ev in events if ev.kind == "LEAK"), None)
    first_down = next((ev for ev in events if ev.kind == "ALLY_DOWN"), None)
    ret_txt = f" · 전술퇴각 {retreats}회" if retreats > 0 else ""
    if cleared and stars == 3:
        summary = f"3★ 클리어 추정 ({t:.0f}초 · 처치 {killed}/{total_enemies} · 누수 0{ret_txt})"
    elif cleared:
        detail_bits = []
        if leaked > 0 and first_leak:
            detail_bits.append(f"누수 {leaked}체 (최초 {first_leak.time_sec:.0f}초 {first_leak.actor})")
        if ally_deaths > 0 and first_down:
            detail_bits.append(f"전투불능 {ally_deaths}회 (최초 {first_down.time_sec:.0f}초 {first_down.actor})")
        if retreats > 0:
            detail_bits.append(f"전술퇴각 {retreats}회")
        summary = f"{stars}★ 클리어 추정 ({t:.0f}초 · {' / '.join(detail_bits)})"
    else:
        cause = (
            f"{first_leak.time_sec:.0f}초 [{first_leak.actor}] 누수"
            if first_leak
            else "방어선 붕괴"
        )
        down_txt = f" · {first_down.time_sec:.0f}초 [{first_down.actor}] 전투불능" if first_down else ""
        summary = f"실패 추정 — {cause}{down_txt} (처치 {killed}/{total_enemies}, 누수 {leaked}{ret_txt})"

    return BattleSimResult(
        stage_id=stage.stage_id,
        stage_code=stage.code,
        cleared=cleared,
        stars=stars,
        life_points_left=life_points,
        max_life_points=max_lp,
        enemies_killed=killed,
        total_enemies=total_enemies,
        leaked_count=leaked,
        ally_deaths=ally_deaths,
        duration_sec=round(t, 1),
        peak_dp_wait_sec=round(peak_dp_wait, 1),
        events=events,
        bottleneck_summary_kr=summary,
        frames=frames,
        retreats=retreats,
        deploy_order_labels=deploy_order_labels,
    )


# ------------------------------------------------------------------ Simulation-Guided Placement Optimizer
@dataclass(frozen=True)
class PlacementOptimizationResult:
    """Outcome of simulator-guided iterative placement, deploy-order, retreat & skill-timing optimization."""

    placements: list[TilePlacementHint]
    sim_result: BattleSimResult
    initial_stars: int
    initial_leaks: int
    final_stars: int
    final_leaks: int
    evals_used: int
    improved: bool
    summary_kr: str
    initial_duration_sec: float = 0.0
    final_duration_sec: float = 0.0
    speed_bonus: float = 0.0
    total_score: float = 0.0
    clear_variants_found: int = 0
    retreat_policies: dict[tuple[int, int], str] = field(default_factory=dict)
    skill_timings: dict[tuple[int, int], str] = field(default_factory=dict)
    redeploy_targets: dict[tuple[int, int], TilePlacementHint] = field(default_factory=dict)


def compute_clear_speed_bonus(res: BattleSimResult, last_spawn_t: float) -> float:
    """Award up to +30.0 bonus points for faster clears (higher as post-final-spawn tail shrinks)."""
    if not res.cleared:
        return 0.0
    tail_sec = max(0.0, float(res.duration_sec) - max(0.0, float(last_spawn_t)))
    return round(30.0 * math.exp(-tail_sec / 35.0), 2)


def compute_sim_total_score(res: BattleSimResult, last_spawn_t: float) -> float:
    """Unified simulation quality score combining clear star rating + clear speed bonus."""
    if not res.cleared:
        kill_ratio = float(res.enemies_killed) / max(1, int(res.total_enemies))
        return round(max(0.0, 40.0 * kill_ratio - 4.0 * res.leaked_count - 2.0 * res.ally_deaths), 2)
    base_grade = {3: 100.0, 2: 78.0, 1: 60.0}.get(int(res.stars), 50.0)
    spd_bonus = compute_clear_speed_bonus(res, last_spawn_t)
    return round(base_grade + spd_bonus + 0.5 * res.life_points_left - 2.0 * res.ally_deaths, 2)


def _sim_objective(
    res: BattleSimResult,
    last_spawn_t: float = 0.0,
) -> tuple[int, int, int, int, int, int, float, float]:
    """Lexicographic maximization objective: 3* clear -> 0 leaks -> LP -> kills -> 0 deaths -> speed bonus."""
    spd = compute_clear_speed_bonus(res, last_spawn_t)
    return (
        1 if res.cleared else 0,
        int(res.stars),
        -int(res.leaked_count),
        int(res.life_points_left),
        int(res.enemies_killed),
        -int(res.ally_deaths),
        spd,
        -float(res.duration_sec),
    )


def optimize_placements_with_simulator(
    stage: StageProfile,
    placements: Sequence[TilePlacementHint],
    *,
    level_json: dict[str, Any] | None = None,
    stage_repo: StageRepository | None = None,
    roster: UserRoster | None = None,
    retreat_policies: dict[tuple[int, int], str] | None = None,
    skill_timings: dict[tuple[int, int], str] | None = None,
    redeploy_targets: dict[tuple[int, int], TilePlacementHint] | None = None,
    max_evals: int = 36,
    locked_rcs: set[tuple[int, int]] | None = None,
    placement_model: Any | None = None,
    use_placement_transformer: bool = True,
) -> PlacementOptimizationResult:
    """Iteratively refine operator tile positions, facing directions & deploy order via live battle simulation.

    Uses failure-guided local search:
      1. Extracts the exact enemy routes responsible for leaks & downed frontline positions.
      2. Scores unoccupied legal melee/ranged tiles around leaked chokepoints & injured tanks.
      3. Evaluates targeted mutations (deploy-order promotion, directional rotation, tile
         relocation, and blocker-role swaps) using fast snapshot-free 0.25s-tick sims (~8-15 ms/eval).
      4. Stops immediately on 3★ clear and returns a full-fidelity 0.20s-tick simulation result.
    """
    if not placements:
        empty_res = simulate_stage_battle(
            stage,
            [],
            level_json=level_json,
            stage_repo=stage_repo,
            roster=roster,
        )
        return PlacementOptimizationResult(
            placements=[],
            sim_result=empty_res,
            initial_stars=0,
            initial_leaks=empty_res.leaked_count,
            final_stars=0,
            final_leaks=empty_res.leaked_count,
            evals_used=1,
            improved=False,
            summary_kr="배치된 오퍼레이터가 없습니다.",
        )

    if level_json is None and stage_repo is not None:
        level_json = stage_repo.load_level_json_for_stage(stage.stage_id)
    schedule = extract_battle_schedule(stage, level_json)
    eff_roster = apply_predefined_roster_overlay(stage, roster)

    grid = stage.tile_grid
    rows = len(grid)
    cols = len(grid[0]) if rows else 0
    locked = set(locked_rcs or ())
    for h in placements:
        if h.pre_deployed:
            locked.add((h.row, h.col))

    # Precompute tile route-traffic maps & forwardness (`min_route_prog`: 0=spawn, 1=goal)
    last_spawn_t = schedule.spawns[-1].spawn_time if schedule.spawns else 30.0
    route_cells_by_idx: dict[int, list[tuple[int, int]]] = {}
    upstream_cells_by_tile: dict[tuple[int, int], set[tuple[int, int]]] = {}
    ground_traffic: dict[tuple[int, int], float] = {}
    all_traffic: dict[tuple[int, int], float] = {}
    goal_dist_weight: dict[tuple[int, int], float] = {}
    min_route_prog: dict[tuple[int, int], float] = {}

    spawn_weight_by_rt: dict[int, float] = {}
    for sp in schedule.spawns:
        spawn_weight_by_rt[sp.route_index] = spawn_weight_by_rt.get(sp.route_index, 0.0) + 1.0

    for r_idx, rt in schedule.routes.items():
        w = max(1.0, spawn_weight_by_rt.get(r_idx, 1.0))
        cells_rt: list[tuple[int, int]] = []
        n_stp = max(1, len(rt.steps))
        for si, stp in enumerate(rt.steps):
            rc = (max(0, min(rows - 1, int(round(stp.row)))), max(0, min(cols - 1, int(round(stp.col)))))
            if not cells_rt or cells_rt[-1] != rc:
                cells_rt.append(rc)
            all_traffic[rc] = all_traffic.get(rc, 0.0) + w
            if rt.motion_mode != "FLY":
                ground_traffic[rc] = ground_traffic.get(rc, 0.0) + w
            # Prefer chokepoints closer to defense line (60-90% along route) so all branches converge
            prog = si / max(1, n_stp - 1)
            gw = 1.0 + (1.4 if 0.50 <= prog <= 0.92 else 0.3)
            if gw > goal_dist_weight.get(rc, 0.0):
                goal_dist_weight[rc] = gw
            if rc not in min_route_prog or prog < min_route_prog[rc]:
                min_route_prog[rc] = prog
        route_cells_by_idx[r_idx] = cells_rt
        if rt.motion_mode != "FLY":
            for ci in range(1, len(cells_rt)):
                upstream_cells_by_tile.setdefault(cells_rt[ci], set()).add(cells_rt[ci - 1])

    cur_ret_pols: dict[tuple[int, int], str] = dict(retreat_policies or {})
    cur_sk_timings: dict[tuple[int, int], str] = dict(skill_timings or {})
    cur_redep_targets: dict[tuple[int, int], TilePlacementHint] = dict(redeploy_targets or {})

    def _remap_tactical_move(
        old_rc: tuple[int, int],
        new_rc: tuple[int, int],
        rp_src: dict[tuple[int, int], str],
        st_src: dict[tuple[int, int], str],
        rd_src: dict[tuple[int, int], TilePlacementHint],
    ) -> tuple[dict[tuple[int, int], str], dict[tuple[int, int], str], dict[tuple[int, int], TilePlacementHint]]:
        if old_rc == new_rc:
            return dict(rp_src), dict(st_src), dict(rd_src)
        rp_n = dict(rp_src)
        st_n = dict(st_src)
        rd_n = dict(rd_src)
        if old_rc in rp_n:
            rp_n[new_rc] = rp_n.pop(old_rc)
        if old_rc in st_n:
            st_n[new_rc] = st_n.pop(old_rc)
        if old_rc in rd_n:
            rd_n[new_rc] = rd_n.pop(old_rc)
        return rp_n, st_n, rd_n

    def _layout_sig(
        cand: Sequence[TilePlacementHint],
        rp: dict[tuple[int, int], str] | None = None,
        st: dict[tuple[int, int], str] | None = None,
        rd: dict[tuple[int, int], TilePlacementHint] | None = None,
    ) -> tuple[tuple[str, int, int, int, str, str, tuple[int, int, int] | None], ...]:
        rp_m = cur_ret_pols if rp is None else rp
        st_m = cur_sk_timings if st is None else st
        rd_m = cur_redep_targets if rd is None else rd
        out_sig = []
        for h in cand:
            if h.is_token:
                continue
            rc = (h.row, h.col)
            rd_h = rd_m.get(rc)
            rd_key = (rd_h.row, rd_h.col, rd_h.direction) if rd_h is not None else None
            out_sig.append(
                (
                    h.loadout.operator.char_id,
                    h.row,
                    h.col,
                    h.direction,
                    rp_m.get(rc, "auto"),
                    st_m.get(rc, "auto"),
                    rd_key,
                )
            )
        return tuple(out_sig)

    clear_variant_sigs: set[tuple[Any, ...]] = set()
    evaluated_sigs: set[tuple[Any, ...]] = set()

    def _sync_tokens(cand: Sequence[TilePlacementHint]) -> list[TilePlacementHint]:
        """Keep every token strictly bound to its owner's current `(row, col)` and placed after its owner."""
        ops_list = [h for h in cand if not h.is_token]
        toks_list = [h for h in cand if h.is_token]
        op_rcs = {(h.row, h.col) for h in ops_list}
        out_sync: list[TilePlacementHint] = []
        used_t_idx: set[int] = set()
        for op_h in ops_list:
            out_sync.append(op_h)
            o_rc = (op_h.row, op_h.col)
            o_cid = op_h.loadout.operator.char_id
            for ti, th in enumerate(toks_list):
                if ti in used_t_idx:
                    continue
                if th.loadout.operator.char_id != o_cid:
                    continue
                used_t_idx.add(ti)
                if (th.row, th.col) in op_rcs:
                    continue
                if th.owner_rc != o_rc:
                    out_sync.append(
                        TilePlacementHint(
                            row=th.row,
                            col=th.col,
                            direction=th.direction,
                            loadout=th.loadout,
                            role_tag=th.role_tag,
                            reason=th.reason,
                            base_range_cells=th.base_range_cells,
                            skill_range_cells=th.skill_range_cells,
                            base_range_id=th.base_range_id,
                            skill_range_label=th.skill_range_label,
                            is_token=True,
                            token_name=th.token_name,
                            token_index=th.token_index,
                            token_total=th.token_total,
                            uses_deploy_limit=th.uses_deploy_limit,
                            owner_rc=o_rc,
                            pre_deployed=th.pre_deployed,
                        )
                    )
                else:
                    out_sync.append(th)
        return out_sync

    def _fast_eval(
        cand: list[TilePlacementHint],
        *,
        rp: dict[tuple[int, int], str] | None = None,
        st: dict[tuple[int, int], str] | None = None,
        rd: dict[tuple[int, int], TilePlacementHint] | None = None,
    ) -> BattleSimResult:
        synced = _sync_tokens(cand)
        rp_use = cur_ret_pols if rp is None else rp
        st_use = cur_sk_timings if st is None else st
        rd_use = cur_redep_targets if rd is None else rd
        sig = _layout_sig(synced, rp_use, st_use, rd_use)
        evaluated_sigs.add(sig)
        res = simulate_stage_battle(
            stage,
            synced,
            roster=eff_roster,
            respect_input_order=True,
            retreat_policies=rp_use,
            skill_timings=st_use,
            redeploy_targets=rd_use,
            dt=0.20,
            snapshot_interval=999.0,
            _schedule=schedule,
        )
        if res.cleared:
            clear_variant_sigs.add(sig)
        return res

    def _obj(res: BattleSimResult) -> tuple[int, int, int, int, int, int, float, float]:
        return _sim_objective(res, last_spawn_t)

    def _rebuilt_hint(old_h: TilePlacementHint, nr: int, nc: int, ndir: int, reason: str) -> TilePlacementHint:
        h_new = create_manual_placement_hint(
            stage,
            old_h.loadout,
            nr,
            nc,
            ndir,
            roster=eff_roster,
            reason=reason,
        )
        if not old_h.is_token and not old_h.pre_deployed and old_h.uses_deploy_limit:
            return h_new
        return TilePlacementHint(
            row=h_new.row,
            col=h_new.col,
            direction=h_new.direction,
            loadout=h_new.loadout,
            role_tag=old_h.role_tag or h_new.role_tag,
            reason=h_new.reason,
            base_range_cells=h_new.base_range_cells,
            skill_range_cells=h_new.skill_range_cells,
            base_range_id=h_new.base_range_id,
            skill_range_label=h_new.skill_range_label,
            is_token=old_h.is_token,
            token_name=old_h.token_name,
            token_index=old_h.token_index,
            token_total=old_h.token_total,
            uses_deploy_limit=old_h.uses_deploy_limit,
            owner_rc=old_h.owner_rc,
            pre_deployed=old_h.pre_deployed,
        )

    def _best_dir_for_tile(
        old_h: TilePlacementHint,
        nr: int,
        nc: int,
        target_weights: dict[tuple[int, int], float],
        ally_rcs: set[tuple[int, int]],
    ) -> tuple[int, TilePlacementHint]:
        is_heal = old_h.role_tag == "힐러" or old_h.loadout.operator.basic_damage_type == "HEAL"
        best_d = old_h.direction % 4
        best_hint = _rebuilt_hint(old_h, nr, nc, best_d, old_h.reason)
        best_sc = -1e9
        for d in range(4):
            h_d = _rebuilt_hint(old_h, nr, nc, d, old_h.reason)
            cov = set(h_d.base_range_cells) | set(h_d.skill_range_cells)
            if is_heal:
                sc = sum(3.0 for rc in ally_rcs if rc in cov and rc != (nr, nc))
                sc += sum(target_weights.get(rc, 0.0) * 0.15 for rc in cov)
            else:
                sc = sum(target_weights.get(rc, 0.0) for rc in h_d.base_range_cells)
                sc += sum(target_weights.get(rc, 0.0) * 0.35 for rc in h_d.skill_range_cells)
            if sc > best_sc:
                best_sc = sc
                best_d = d
                best_hint = h_d
        return best_d, best_hint

    def _leak_heat_map(sim_res: BattleSimResult) -> dict[tuple[int, int], float]:
        """Weight tiles along routes that actually leaked enemies in `sim_res`."""
        heat: dict[tuple[int, int], float] = {
            rc: v * goal_dist_weight.get(rc, 1.0) for rc, v in all_traffic.items()
        }
        leak_evs = [ev for ev in sim_res.events if ev.kind == "LEAK"]
        if not leak_evs:
            return heat
        leaked_names = {ev.actor for ev in leak_evs}
        leaked_goals = {(ev.pos[1], ev.pos[0]) for ev in leak_evs}  # (row, col)
        for sp in schedule.spawns:
            rt = schedule.routes.get(sp.route_index)
            if rt is None or not rt.steps:
                continue
            end_rc = (int(round(rt.steps[-1].row)), int(round(rt.steps[-1].col)))
            if sp.enemy.name in leaked_names or end_rc in leaked_goals:
                cells_rt = route_cells_by_idx.get(sp.route_index, [])
                n_c = max(1, len(cells_rt))
                for idx_c, rc in enumerate(cells_rt):
                    # Strongly weight chokepoints approaching the leaked defense box
                    prog = idx_c / max(1, n_c - 1)
                    boost = 18.0 if 0.45 <= prog <= 0.94 else 8.0
                    heat[rc] = heat.get(rc, 0.0) + boost
        return heat

    # Start with smart default order (or respect current list) & compare both quickly
    cur_best = list(placements)
    best_res = _fast_eval(cur_best)
    evals = 1
    init_stars = best_res.stars
    init_leaks = best_res.leaked_count
    init_dur = float(best_res.duration_sec)
    init_obj = _obj(best_res)
    best_obj = init_obj

    auto_ordered = compute_default_deploy_order(stage, cur_best, level_json=level_json, roster=eff_roster)
    if _layout_sig(auto_ordered) not in evaluated_sigs and evals < max_evals:
        res_auto = _fast_eval(auto_ordered)
        evals += 1
        if _obj(res_auto) > best_obj:
            cur_best = auto_ordered
            best_res = res_auto
            best_obj = _obj(res_auto)

    # Pre-collect legal deployable tiles on map
    all_melee_tiles = [
        (r, c)
        for r in range(rows)
        for c in range(cols)
        if grid[r][c].buildable_type in ("MELEE", "ALL")
    ]
    all_ranged_tiles = [
        (r, c)
        for r in range(rows)
        for c in range(cols)
        if grid[r][c].buildable_type in ("RANGED", "ALL")
    ]

    # Build a route-covering candidate parameterized by spatial zone ("rear" | "mid" | "forward"):
    # - "rear": defensive chokepoints near defense box (0.55..0.94)
    # - "mid": midfield crossfire interception (0.32..0.72)
    # - "forward": aggressive spawn-cut interception (0.10..0.48) for fastest possible clears!
    def _build_lane_balanced_candidate(zone_mode: str = "rear") -> list[TilePlacementHint]:
        fixed_h = [h for h in cur_best if h.is_token or (h.row, h.col) in locked]
        mov_ops = [h for h in cur_best if not h.is_token and (h.row, h.col) not in locked]
        if not mov_ops:
            return list(cur_best)
        used: set[tuple[int, int]] = {(h.row, h.col) for h in fixed_h}
        out_ops: list[TilePlacementHint] = []

        if zone_mode == "forward":
            z_lo, z_hi = 0.08, 0.48
        elif zone_mode == "mid":
            z_lo, z_hi = 0.30, 0.72
        else:
            z_lo, z_hi = 0.55, 0.94

        # Group ground routes by traffic weight
        ground_rts = [
            (r_idx, route_cells_by_idx[r_idx], spawn_weight_by_rt.get(r_idx, 1.0))
            for r_idx, rt in schedule.routes.items()
            if rt.motion_mode != "FLY" and route_cells_by_idx.get(r_idx)
        ]
        ground_rts.sort(key=lambda x: -x[2])

        melee_mov = [h for h in mov_ops if h.loadout.features.get("is_ranged", 0.0) < 0.5]
        ranged_dps_mov = [
            h
            for h in mov_ops
            if h.loadout.features.get("is_ranged", 0.0) >= 0.5 and h.role_tag != "힐러"
        ]
        healer_mov = [
            h
            for h in mov_ops
            if h.loadout.features.get("is_ranged", 0.0) >= 0.5 and h.role_tag == "힐러"
        ]
        melee_mov.sort(key=lambda h: (-h.loadout.operator.block_cnt, h.loadout.operator.cost))
        melee_placed_rcs: set[tuple[int, int]] = {
            (h.row, h.col)
            for h in fixed_h
            if not h.is_token and h.loadout.features.get("is_ranged", 0.0) < 0.5
        }
        covered_rt_ids: set[int] = set()
        for r_idx, r_cells, _w in ground_rts:
            if any(rc in melee_placed_rcs for rc in r_cells):
                covered_rt_ids.add(r_idx)

        heat_base: dict[tuple[int, int], float] = {}
        for rc, v in all_traffic.items():
            pr = min_route_prog.get(rc, 0.5)
            z_mult = 2.0 if z_lo <= pr <= z_hi else (1.1 if abs(pr - 0.5 * (z_lo + z_hi)) <= 0.30 else 0.55)
            heat_base[rc] = v * z_mult

        for h_m in melee_mov:
            best_rc = None
            best_sc = -1e9
            for r, c in all_melee_tiles:
                if (r, c) in used:
                    continue
                ok_t, _ = can_place_loadout_on_cell(h_m.loadout, grid[r][c])
                if not ok_t:
                    continue
                unblock_bonus = 0.0
                for r_idx, r_cells, w in ground_rts:
                    if (r, c) in r_cells:
                        idx_p = r_cells.index((r, c))
                        prog = idx_p / max(1, len(r_cells) - 1)
                        pos_w = 1.8 if z_lo <= prog <= z_hi else 0.65
                        if r_idx not in covered_rt_ids:
                            unblock_bonus += (25.0 + w * 2.0) * pos_w
                        else:
                            unblock_bonus += w * 0.45 * pos_w
                adj_ranged = sum(
                    1
                    for rr, cc in all_ranged_tiles
                    if abs(rr - r) + abs(cc - c) <= 2
                )
                sc = unblock_bonus + min(4, adj_ranged) * 1.4
                if grid[r][c].tile_key in HAZARD_TILE_KEYS:
                    sc -= 12.0
                if sc > best_sc:
                    best_sc = sc
                    best_rc = (r, c)
            if best_rc is None:
                continue
            used.add(best_rc)
            melee_placed_rcs.add(best_rc)
            for r_idx, r_cells, _w in ground_rts:
                if best_rc in r_cells:
                    covered_rt_ids.add(r_idx)
            _, placed_m = _best_dir_for_tile(h_m, best_rc[0], best_rc[1], heat_base, melee_placed_rcs)
            out_ops.append(placed_m)

        # Place ranged DPS aiming at the real hitbox-offset engagement tiles upstream of melee blockers!
        dps_heat = dict(heat_base)
        for mrc in melee_placed_rcs:
            up_tiles = upstream_cells_by_tile.get(mrc)
            if up_tiles:
                for urc in up_tiles:
                    dps_heat[urc] = dps_heat.get(urc, 0.0) + 22.0
                dps_heat[mrc] = dps_heat.get(mrc, 0.0) + 6.0
            else:
                dps_heat[mrc] = dps_heat.get(mrc, 0.0) + 16.0
        for h_r in ranged_dps_mov:
            best_h = None
            best_sc = -1e9
            for r, c in all_ranged_tiles:
                if (r, c) in used:
                    continue
                ok_t, _ = can_place_loadout_on_cell(h_r.loadout, grid[r][c])
                if not ok_t:
                    continue
                _, cand_h = _best_dir_for_tile(h_r, r, c, dps_heat, melee_placed_rcs)
                sc = sum(dps_heat.get(rc, 0.0) for rc in cand_h.base_range_cells)
                if grid[r][c].tile_key in HAZARD_TILE_KEYS:
                    sc -= 12.0
                if sc > best_sc:
                    best_sc = sc
                    best_h = cand_h
            if best_h is not None:
                used.add((best_h.row, best_h.col))
                out_ops.append(best_h)

        # Place healers covering frontline melee blockers
        all_placed_rcs = set(melee_placed_rcs) | {(h.row, h.col) for h in out_ops}
        healed_melee: set[tuple[int, int]] = set()
        for h_heal in healer_mov:
            best_h = None
            best_sc = -1e9
            for r, c in all_ranged_tiles:
                if (r, c) in used:
                    continue
                ok_t, _ = can_place_loadout_on_cell(h_heal.loadout, grid[r][c])
                if not ok_t:
                    continue
                for d in range(4):
                    cand_h = _rebuilt_hint(h_heal, r, c, d, "전방 저지 힐 커버")
                    cov = set(cand_h.base_range_cells)
                    unhealed_m = sum(18.0 for mrc in melee_placed_rcs if mrc in cov and mrc not in healed_melee)
                    any_m = sum(6.0 for mrc in melee_placed_rcs if mrc in cov)
                    any_a = sum(2.0 for arc in all_placed_rcs if arc in cov and arc != (r, c))
                    sc = unhealed_m + any_m + any_a
                    if grid[r][c].tile_key in HAZARD_TILE_KEYS:
                        sc -= 12.0
                    if sc > best_sc:
                        best_sc = sc
                        best_h = cand_h
            if best_h is not None:
                used.add((best_h.row, best_h.col))
                healed_melee.update(mrc for mrc in melee_placed_rcs if mrc in best_h.base_range_cells)
                out_ops.append(best_h)

        combined = fixed_h + out_ops
        ordered_c = compute_default_deploy_order(stage, combined, level_json=level_json, roster=eff_roster)
        char_limit = max(1, int(stage.character_limit))
        if len(ordered_c) > char_limit:
            core: list[TilePlacementHint] = []
            reserves: list[TilePlacementHint] = []
            quotas = {"뱅가드": 2, "탱커": 2, "힐러": 2, "대공/원딜": 2, "원거리/마딜": 2, "근거리/딜러": 2}
            used_q: dict[str, int] = {}
            for h_c in ordered_c:
                if h_c.pre_deployed or h_c.is_token:
                    core.append(h_c)
                    continue
                rt_tag = h_c.role_tag
                if len(core) < char_limit and used_q.get(rt_tag, 0) < quotas.get(rt_tag, 1):
                    core.append(h_c)
                    used_q[rt_tag] = used_q.get(rt_tag, 0) + 1
                else:
                    reserves.append(h_c)
            while len(core) < char_limit and reserves:
                core.append(reserves.pop(0))
            ordered_c = compute_default_deploy_order(stage, core, level_json=level_json, roster=eff_roster) + reserves
        return ordered_c

    lane_cand = _build_lane_balanced_candidate("rear")
    if lane_cand and _layout_sig(lane_cand) not in evaluated_sigs and evals < max_evals:
        res_lane = _fast_eval(lane_cand)
        evals += 1
        if _obj(res_lane) > best_obj:
            cur_best = lane_cand
            best_res = res_lane
            best_obj = _obj(res_lane)

    # ------------------------------------------------------------------
    # Neural-Guided Beam Search Candidates (Placement Policy & Value Transformer)
    # Generates diverse multi-operator joint formations ranked by the Surrogate Value Head.
    # ------------------------------------------------------------------
    _pm_active: Any | None = None
    if use_placement_transformer:
        try:
            from src.placement_transformer import get_default_placement_manager

            _pm_cand = placement_model if placement_model is not None else get_default_placement_manager()
            if _pm_cand is not None and _pm_cand.is_trained:
                _pm_active = _pm_cand
        except Exception:
            _pm_active = None

    def _build_transformer_beam_candidates(beam_width: int = 4) -> list[list[TilePlacementHint]]:
        if _pm_active is None:
            return []
        from src.active_learner import RecommendedSquadMember

        fixed_h = [h for h in cur_best if h.is_token or (h.row, h.col) in locked]
        mov_ops = [h for h in cur_best if not h.is_token and (h.row, h.col) not in locked]
        if not mov_ops:
            return []
        fixed_rcs = {(h.row, h.col) for h in fixed_h if not h.is_token}

        mem_list: list[RecommendedSquadMember] = []
        for h_m in mov_ops:
            cid = h_m.loadout.operator.char_id
            ph, lv = 2, 90
            if eff_roster is not None and cid in eff_roster.entries:
                ph = int(eff_roster.entries[cid].phase)
                lv = int(eff_roster.entries[cid].level)
            mem_list.append(
                RecommendedSquadMember(
                    loadout=h_m.loadout,
                    phase=ph,
                    level=lv,
                    spec_cost=0.0,
                    primary_gate_idx=0,
                    primary_gate_name="",
                    synergy_scale=1.0,
                    role_tag=h_m.role_tag or "근거리/딜러",
                )
            )
        try:
            beams = _pm_active.generate_beam_operator_placements(
                stage,
                mem_list,
                beam_width=max(2, int(beam_width)),
            )
        except Exception:
            return []

        built_beams: list[list[TilePlacementHint]] = []
        for bm in beams:
            if any((h.row, h.col) in fixed_rcs for h in bm.hints):
                continue
            combined = fixed_h + list(bm.hints)
            ordered_b = compute_default_deploy_order(stage, combined, level_json=level_json, roster=eff_roster)
            built_beams.append(ordered_b)
        return built_beams

    if _pm_active is not None and not (best_res.cleared and best_res.stars >= 3) and evals < max_evals:
        for bm_cand in _build_transformer_beam_candidates(beam_width=4)[:3]:
            if evals >= max_evals or (best_res.cleared and best_res.stars >= 3):
                break
            if _layout_sig(bm_cand) in evaluated_sigs:
                continue
            r_bm = _fast_eval(bm_cand)
            evals += 1
            if _obj(r_bm) > best_obj:
                cur_best = bm_cand
                best_res = r_bm
                best_obj = _obj(r_bm)

    # ------------------------------------------------------------------
    # General Temporal-Lane Clustering & Phased Tactical Retreat Candidates
    # Detects stages whose enemy lanes activate sequentially (e.g., Phase-1 early lane
    # finishes before/near Phase-2 late lane), assigns early cheap/refund ops to Phase-1
    # with `lane_clear` retreat (and Phase-2 redeploy target if cooldown fits!), and
    # reserves heavy tanks / Arts armor-breakers for Phase-2 funded by refunded DP.
    # ------------------------------------------------------------------
    def _cluster_temporal_lanes() -> list[dict[str, Any]]:
        active_rids = sorted({sp.route_index for sp in schedule.spawns if route_cells_by_idx.get(sp.route_index)})
        if not active_rids:
            return []
        parent = {r: r for r in active_rids}

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        r_sets = {r: set(route_cells_by_idx[r]) for r in active_rids}
        for i_a in range(len(active_rids)):
            for i_b in range(i_a + 1, len(active_rids)):
                ra, rb = active_rids[i_a], active_rids[i_b]
                sa, sb = r_sets[ra], r_sets[rb]
                inter = len(sa & sb)
                denom = max(1, min(len(sa), len(sb)))
                if inter / denom >= 0.40:
                    pa, pb = _find(ra), _find(rb)
                    if pa != pb:
                        parent[pb] = pa

        groups: dict[int, list[int]] = {}
        for r in active_rids:
            groups.setdefault(_find(r), []).append(r)

        lanes_out: list[dict[str, Any]] = []
        for g_rids in groups.values():
            g_spawns = [sp for sp in schedule.spawns if sp.route_index in g_rids]
            if not g_spawns:
                continue
            g_cells_ordered: list[tuple[int, int]] = []
            seen_c: set[tuple[int, int]] = set()
            for r in g_rids:
                for rc in route_cells_by_idx.get(r, []):
                    if rc not in seen_c:
                        seen_c.add(rc)
                        g_cells_ordered.append(rc)
            g_ground_cells: set[tuple[int, int]] = set()
            for r in g_rids:
                rt_obj = schedule.routes.get(r)
                if rt_obj is not None and rt_obj.motion_mode != "FLY":
                    g_ground_cells.update(route_cells_by_idx.get(r, []))
            lanes_out.append(
                {
                    "rids": g_rids,
                    "first_spawn": min(sp.spawn_time for sp in g_spawns),
                    "last_spawn": max(sp.spawn_time for sp in g_spawns),
                    "max_hp": max(float(sp.enemy.max_hp) for sp in g_spawns),
                    "max_atk": max(float(sp.enemy.atk) for sp in g_spawns),
                    "max_def": max(float(sp.enemy.defense) for sp in g_spawns),
                    "count": len(g_spawns),
                    "cells": g_cells_ordered,
                    "cell_set": seen_c,
                    "ground_set": g_ground_cells,
                }
            )
        lanes_out.sort(key=lambda ln: (ln["first_spawn"], -ln["count"]))
        return lanes_out

    temporal_lanes = _cluster_temporal_lanes()

    def _place_group_on_lane(
        group_ops: list[TilePlacementHint],
        lane_info: dict[str, Any],
        used_rcs: set[tuple[int, int]],
        zone_lo: float = 0.42,
        zone_hi: float = 0.88,
    ) -> list[TilePlacementHint]:
        l_cells = lane_info["cells"]
        l_ground = lane_info["ground_set"] or lane_info["cell_set"]
        n_lc = max(1, len(l_cells))
        l_heat: dict[tuple[int, int], float] = {}
        for idx_c, rc in enumerate(l_cells):
            pr = idx_c / max(1, n_lc - 1)
            zw = 2.2 if zone_lo <= pr <= zone_hi else 1.0
            l_heat[rc] = 10.0 * zw

        melee_g = [h for h in group_ops if h.loadout.features.get("is_ranged", 0.0) < 0.5]
        ranged_g = [
            h for h in group_ops if h.loadout.features.get("is_ranged", 0.0) >= 0.5 and h.role_tag != "힐러"
        ]
        heal_g = [
            h for h in group_ops if h.loadout.features.get("is_ranged", 0.0) >= 0.5 and h.role_tag == "힐러"
        ]
        # Place highest-block melee at rear chokepoint, cheaper/1-block melee slightly ahead or adjacent
        melee_g.sort(key=lambda h: (-h.loadout.operator.block_cnt, h.loadout.operator.cost))
        placed_out: list[TilePlacementHint] = []
        lane_melee_rcs: list[tuple[int, int]] = []

        for m_i, h_m in enumerate(melee_g):
            best_rc = None
            best_sc = -1e9
            for r, c in all_melee_tiles:
                if (r, c) in used_rcs or (r, c) not in l_ground:
                    continue
                ok_t, _ = can_place_loadout_on_cell(h_m.loadout, grid[r][c])
                if not ok_t:
                    continue
                idx_p = l_cells.index((r, c)) if (r, c) in l_cells else n_lc // 2
                prog = idx_p / max(1, n_lc - 1)
                # First blocker prefers rear-mid chokepoint; second blocker prefers just ahead so both fight/cover!
                target_prog = 0.72 if m_i == 0 else 0.52
                sc = 30.0 - abs(prog - target_prog) * 28.0
                adj_r = sum(1 for rr, cc in all_ranged_tiles if abs(rr - r) + abs(cc - c) <= 2)
                sc += min(4, adj_r) * 2.2
                if grid[r][c].tile_key in HAZARD_TILE_KEYS:
                    sc -= 14.0
                if sc > best_sc:
                    best_sc = sc
                    best_rc = (r, c)
            if best_rc is None:
                continue
            used_rcs.add(best_rc)
            lane_melee_rcs.append(best_rc)
            _, pm = _best_dir_for_tile(h_m, best_rc[0], best_rc[1], l_heat, set(lane_melee_rcs))
            placed_out.append(pm)

        dps_heat = dict(l_heat)
        lane_engage_rcs: set[tuple[int, int]] = set()
        for mrc in lane_melee_rcs:
            up_tiles = [urc for urc in upstream_cells_by_tile.get(mrc, ()) if urc in lane_info["cell_set"]]
            if up_tiles:
                for urc in up_tiles:
                    dps_heat[urc] = dps_heat.get(urc, 0.0) + 34.0
                    lane_engage_rcs.add(urc)
                dps_heat[mrc] = dps_heat.get(mrc, 0.0) + 8.0
            else:
                dps_heat[mrc] = dps_heat.get(mrc, 0.0) + 24.0
                lane_engage_rcs.add(mrc)
        for h_r in ranged_g:
            best_h = None
            best_sc = -1e9
            for r, c in all_ranged_tiles:
                if (r, c) in used_rcs:
                    continue
                ok_t, _ = can_place_loadout_on_cell(h_r.loadout, grid[r][c])
                if not ok_t:
                    continue
                _, ch = _best_dir_for_tile(h_r, r, c, dps_heat, set(lane_melee_rcs))
                cov_engage = sum(1 for erc in lane_engage_rcs if erc in ch.base_range_cells)
                cov_lane = sum(dps_heat.get(rc, 0.0) for rc in ch.base_range_cells if rc in lane_info["cell_set"])
                sc = cov_engage * 28.0 + cov_lane
                if grid[r][c].tile_key in HAZARD_TILE_KEYS:
                    sc -= 14.0
                if sc > best_sc:
                    best_sc = sc
                    best_h = ch
            if best_h is not None:
                used_rcs.add((best_h.row, best_h.col))
                placed_out.append(best_h)

        lane_all_rcs = set(lane_melee_rcs) | {(h.row, h.col) for h in placed_out}
        for h_heal in heal_g:
            best_h = None
            best_sc = -1e9
            for r, c in all_ranged_tiles:
                if (r, c) in used_rcs:
                    continue
                ok_t, _ = can_place_loadout_on_cell(h_heal.loadout, grid[r][c])
                if not ok_t:
                    continue
                for d in range(4):
                    ch = _rebuilt_hint(h_heal, r, c, d, "단계별 라인 힐 커버")
                    cov = set(ch.base_range_cells)
                    sc = sum(24.0 for mrc in lane_melee_rcs if mrc in cov) + sum(
                        4.0 for arc in lane_all_rcs if arc in cov and arc != (r, c)
                    )
                    if grid[r][c].tile_key in HAZARD_TILE_KEYS:
                        sc -= 14.0
                    if sc > best_sc:
                        best_sc = sc
                        best_h = ch
            if best_h is not None:
                used_rcs.add((best_h.row, best_h.col))
                placed_out.append(best_h)

        return placed_out

    def _build_phased_retreat_candidates() -> list[
        tuple[list[TilePlacementHint], dict[tuple[int, int], str], dict[tuple[int, int], str], dict[tuple[int, int], TilePlacementHint]]
    ]:
        if len(temporal_lanes) < 2:
            return []
        early_ln = temporal_lanes[0]
        late_ln = temporal_lanes[-1]
        if late_ln["first_spawn"] - early_ln["first_spawn"] < 12.0:
            return []
        fixed_h = [h for h in cur_best if h.is_token or (h.row, h.col) in locked]
        mov_ops = [h for h in cur_best if not h.is_token and (h.row, h.col) not in locked]
        if len(mov_ops) < 3:
            return []

        vanguards = [h for h in mov_ops if h.role_tag == "뱅가드"]
        tanks = [h for h in mov_ops if h.role_tag == "탱커"]
        melee_other = [
            h
            for h in mov_ops
            if h.loadout.features.get("is_ranged", 0.0) < 0.5 and h.role_tag not in ("뱅가드", "탱커")
        ]
        healers = [h for h in mov_ops if h.role_tag == "힐러"]
        ranged_dps = [
            h for h in mov_ops if h.loadout.features.get("is_ranged", 0.0) >= 0.5 and h.role_tag != "힐러"
        ]
        arts_dps = [h for h in ranged_dps if h.loadout.operator.basic_damage_type == "ARTS" or h.role_tag == "원거리/마딜"]
        phys_dps = [h for h in ranged_dps if h not in arts_dps]

        # Prioritize Charger (100% DP refund!) & low-cost vanguards for Phase-1 early lane
        vanguards.sort(
            key=lambda h: (
                0 if h.loadout.operator.sub_profession_id == "charger" else 1,
                h.loadout.operator.cost,
            )
        )
        tanks.sort(key=lambda h: (-h.loadout.operator.block_cnt, h.loadout.operator.cost))
        melee_other.sort(key=lambda h: h.loadout.operator.cost)

        # Match damage type to lane armor (Arts vs high-DEF lane, Physical vs low-DEF lane!)
        late_needs_arts = late_ln["max_def"] >= 180.0 and early_ln["max_def"] < late_ln["max_def"]
        early_dps_pref = (phys_dps + arts_dps) if late_needs_arts else (arts_dps + phys_dps)

        variants: list[tuple[list[TilePlacementHint], list[TilePlacementHint]]] = []
        # Variant A: Vanguards + Early DPS + Early Healer (if early has heavy hitter!) -> Retreat on lane clear -> Tank + Late DPS
        for heal_on_early in ([True, False] if healers else [False]):
            p1: list[TilePlacementHint] = []
            p2: list[TilePlacementHint] = []
            used_ids: set[int] = set()

            # Early blockers: all vanguards (up to 2) or cheapest melee
            early_blk_pool = vanguards[:2] if vanguards else (melee_other[:1] or tanks[:1])
            for h in early_blk_pool:
                p1.append(h)
                used_ids.add(id(h))
            # Early DPS: cheapest matching DPS (1 unit)
            if early_dps_pref:
                p1.append(early_dps_pref[0])
                used_ids.add(id(early_dps_pref[0]))
            # Optional early healer when early lane hits hard (e.g. high-ATK enemy)
            if heal_on_early and healers:
                p1.append(healers[0])
                used_ids.add(id(healers[0]))
            # Everyone else handles Late Lane (Phase 2) funded by passive + refunded DP!
            for h in mov_ops:
                if id(h) not in used_ids:
                    p2.append(h)
            if p1 and p2:
                variants.append((p1, p2))

        # Variant B: Minimal-cost Phase-1 (1 vanguard + 1 DPS + 1 healer) so remaining vanguard/tank/caster defend Phase-2
        if len(vanguards) >= 2 and healers and early_dps_pref:
            p1_b = [vanguards[0], early_dps_pref[0], healers[0]]
            p1_ids = {id(h) for h in p1_b}
            p2_b = [h for h in mov_ops if id(h) not in p1_ids]
            if p2_b:
                variants.append((p1_b, p2_b))

        built: list[
            tuple[list[TilePlacementHint], dict[tuple[int, int], str], dict[tuple[int, int], str], dict[tuple[int, int], TilePlacementHint]]
        ] = []
        for p1_ops, p2_ops in variants:
            used_rcs: set[tuple[int, int]] = {(h.row, h.col) for h in fixed_h}
            placed_p1 = _place_group_on_lane(p1_ops, early_ln, used_rcs, zone_lo=0.42, zone_hi=0.86)
            placed_p2 = _place_group_on_lane(p2_ops, late_ln, used_rcs, zone_lo=0.45, zone_hi=0.88)
            if not placed_p1 or not placed_p2:
                continue
            # Deploy order: Phase-1 (early lane) ops first, then Phase-2 (late lane) ops!
            ord_p1 = compute_default_deploy_order(stage, placed_p1, level_json=level_json, roster=eff_roster)
            ord_p2 = compute_default_deploy_order(stage, placed_p2, level_json=level_json, roster=eff_roster)
            full_cand = fixed_h + ord_p1 + ord_p2

            rp_map: dict[tuple[int, int], str] = {}
            st_map: dict[tuple[int, int], str] = {}
            rd_map: dict[tuple[int, int], TilePlacementHint] = {}
            for h1 in ord_p1:
                rc1 = (h1.row, h1.col)
                # Explicit `lane_clear` retreat when Phase-1 lane finishes well before stage end!
                if early_ln["last_spawn"] + 18.0 < late_ln["last_spawn"] + 25.0:
                    rp_map[rc1] = "lane_clear"
                # If this Phase-1 op's effective respawn time fits before Phase-2 finishes, attach a Phase-2 redeploy tile!
                op_rsp = _build_ally_unit(0, h1, stage, eff_roster).respawn_time
                if early_ln["last_spawn"] + 16.0 + op_rsp <= late_ln["last_spawn"] + 12.0:
                    reloc = _place_group_on_lane([h1], late_ln, set(used_rcs), zone_lo=0.35, zone_hi=0.85)
                    if reloc:
                        rd_map[rc1] = reloc[0]
                        used_rcs.add((reloc[0].row, reloc[0].col))
                if h1.role_tag == "힐러":
                    st_map[rc1] = "save_emergency"
                elif h1.loadout.operator.basic_damage_type == "ARTS" or early_ln["max_hp"] >= 3500.0:
                    st_map[rc1] = "save_high_threat"
            for h2 in ord_p2:
                rc2 = (h2.row, h2.col)
                st_map[rc2] = "auto"
            built.append((full_cand, rp_map, st_map, rd_map))
        return built

    for ph_cand, ph_rp, ph_st, ph_rd in _build_phased_retreat_candidates():
        if evals >= max_evals:
            break
        if _layout_sig(ph_cand, ph_rp, ph_st, ph_rd) in evaluated_sigs:
            continue
        r_ph = _fast_eval(ph_cand, rp=ph_rp, st=ph_st, rd=ph_rd)
        evals += 1
        if _obj(r_ph) > best_obj:
            cur_best = ph_cand
            cur_ret_pols = dict(ph_rp)
            cur_sk_timings = dict(ph_st)
            cur_redep_targets = dict(ph_rd)
            best_res = r_ph
            best_obj = _obj(r_ph)
            if best_res.cleared and best_res.stars >= 3:
                break

    # Iterative failure-guided hill climbing until 3★ clear or eval budget exhausted
    round_idx = 0
    while evals < max_evals and not (best_res.cleared and best_res.stars >= 3):
        round_idx += 1
        heat = _leak_heat_map(best_res)
        improved_in_round = False

        op_indices = [
            i for i, h in enumerate(cur_best) if (not h.is_token) and ((h.row, h.col) not in locked)
        ]
        if not op_indices:
            break

        occupied = {(h.row, h.col) for h in cur_best}
        melee_occupied = {(h.row, h.col) for h in cur_best if not h.is_token and h.loadout.features.get("is_ranged", 0.0) < 0.5}
        first_leak = next((ev for ev in best_res.events if ev.kind == "LEAK"), None)
        first_down = next((ev for ev in best_res.events if ev.kind == "ALLY_DOWN"), None)

        # (1) Deploy-order promotion on early leaks (<55s) or early ally deaths
        if first_leak is not None and first_leak.time_sec <= 55.0 and len(op_indices) >= 2:
            # Try promoting low-cost melee blockers or vanguards earlier in queue
            for oi in op_indices[1:]:
                if evals >= max_evals:
                    break
                h_op = cur_best[oi]
                if h_op.is_token or (h_op.row, h_op.col) in locked:
                    continue
                is_rng = h_op.loadout.features.get("is_ranged", 0.0) >= 0.5
                if is_rng and first_down is None:
                    continue
                if h_op.loadout.operator.cost > 22 and h_op.role_tag != "힐러":
                    continue
                cand = list(cur_best)
                cand.insert(0, cand.pop(oi))
                r_try = _fast_eval(cand)
                evals += 1
                obj_try = _obj(r_try)
                if obj_try > best_obj:
                    cur_best, best_res, best_obj = cand, r_try, obj_try
                    improved_in_round = True
                    if best_res.cleared and best_res.stars >= 3:
                        break
            if best_res.cleared and best_res.stars >= 3:
                break
            op_indices = [
                i for i, h in enumerate(cur_best) if (not h.is_token) and ((h.row, h.col) not in locked)
            ]

        # (2) If an ally died, try promoting, rotating & relocating healers to cover the downed ally!
        if first_down is not None and evals < max_evals:
            down_rc = (int(first_down.pos[1]), int(first_down.pos[0]))
            for oi in op_indices:
                if evals >= max_evals:
                    break
                h_op = cur_best[oi]
                if h_op.role_tag != "힐러":
                    continue
                # Try moving healer earlier if deployed after first_down
                if oi > 1:
                    cand = list(cur_best)
                    cand.insert(1, cand.pop(oi))
                    r_try = _fast_eval(cand)
                    evals += 1
                    if _obj(r_try) > best_obj:
                        cur_best, best_res, best_obj = cand, r_try, _obj(r_try)
                        improved_in_round = True
                        break
                # Try rotating healer toward downed ally + melee frontline
                heal_targets = set(melee_occupied) | {down_rc}
                _, rot_h = _best_dir_for_tile(h_op, h_op.row, h_op.col, heat, heal_targets)
                if rot_h.direction != h_op.direction and evals < max_evals:
                    cand = list(cur_best)
                    cand[oi] = rot_h
                    r_try = _fast_eval(cand)
                    evals += 1
                    if _obj(r_try) > best_obj:
                        cur_best, best_res, best_obj = cand, r_try, _obj(r_try)
                        improved_in_round = True
                        break
                # Try relocating healer onto top unoccupied ranged tiles that actually cover `down_rc`!
                if down_rc not in h_op.base_range_cells and evals < max_evals:
                    near_ranged = sorted(
                        [rc for rc in all_ranged_tiles if rc not in occupied and abs(rc[0] - down_rc[0]) + abs(rc[1] - down_rc[1]) <= 4],
                        key=lambda rc: abs(rc[0] - down_rc[0]) + abs(rc[1] - down_rc[1]),
                    )[:3]
                    for nr, nc in near_ranged:
                        if evals >= max_evals:
                            break
                        _, rel_h = _best_dir_for_tile(h_op, nr, nc, heat, heal_targets)
                        if down_rc not in rel_h.base_range_cells:
                            continue
                        cand = list(cur_best)
                        cand[oi] = rel_h
                        r_try = _fast_eval(cand)
                        evals += 1
                        if _obj(r_try) > best_obj:
                            cur_best, best_res, best_obj = cand, r_try, _obj(r_try)
                            improved_in_round = True
                            occupied = {(h.row, h.col) for h in cur_best}
                            break

        if best_res.cleared and best_res.stars >= 3:
            break

        # (3) Failure-guided tile relocation: prioritize operators contributing least to leaked heat
        def _current_heat_cov(h: TilePlacementHint) -> float:
            if h.role_tag == "힐러":
                return sum(12.0 for mrc in melee_occupied if mrc in h.base_range_cells)
            return sum(heat.get(rc, 0.0) for rc in h.base_range_cells)

        # Sort movable operators: lowest coverage of leaked routes first!
        ordered_movers = sorted(op_indices, key=lambda idx: _current_heat_cov(cur_best[idx]))

        # Rank unoccupied melee tiles by leaked ground heat, ranged tiles by nearby leaked heat
        free_melee = sorted(
            [rc for rc in all_melee_tiles if rc not in occupied],
            key=lambda rc: heat.get(rc, 0.0) * (1.5 if ground_traffic.get(rc, 0.0) > 0 else 0.1),
            reverse=True,
        )
        free_ranged = sorted(
            [rc for rc in all_ranged_tiles if rc not in occupied],
            key=lambda rc: sum(
                w for hrc, w in heat.items() if abs(hrc[0] - rc[0]) + abs(hrc[1] - rc[1]) <= 3
            ),
            reverse=True,
        )

        for oi in ordered_movers[:4]:
            if evals >= max_evals or (best_res.cleared and best_res.stars >= 3):
                break
            h_op = cur_best[oi]
            if h_op.is_token or (h_op.row, h_op.col) in locked:
                continue
            is_rng = h_op.loadout.features.get("is_ranged", 0.0) >= 0.5
            cand_pool = free_ranged[:4] if is_rng else free_melee[:4]
            # Also try rotating on current tile for ranged/healers
            if is_rng:
                for d_alt in range(4):
                    if d_alt == h_op.direction or evals >= max_evals:
                        continue
                    cand = list(cur_best)
                    cand[oi] = _rebuilt_hint(h_op, h_op.row, h_op.col, d_alt, "시뮬 방향 최적화")
                    r_try = _fast_eval(cand)
                    evals += 1
                    if _obj(r_try) > best_obj:
                        cur_best, best_res, best_obj = cand, r_try, _obj(r_try)
                        improved_in_round = True
                        break
            if best_res.cleared and best_res.stars >= 3:
                break

            for nr, nc in cand_pool:
                if evals >= max_evals:
                    break
                ok_tile, _ = can_place_loadout_on_cell(h_op.loadout, grid[nr][nc])
                if not ok_tile:
                    continue
                _, moved_h = _best_dir_for_tile(h_op, nr, nc, heat, melee_occupied)
                moved_h = TilePlacementHint(
                    row=moved_h.row,
                    col=moved_h.col,
                    direction=moved_h.direction,
                    loadout=moved_h.loadout,
                    role_tag=moved_h.role_tag,
                    reason="시뮬 누수 보완 재배치",
                    base_range_cells=moved_h.base_range_cells,
                    skill_range_cells=moved_h.skill_range_cells,
                    base_range_id=moved_h.base_range_id,
                    skill_range_label=moved_h.skill_range_label,
                    is_token=False,
                    uses_deploy_limit=True,
                )
                cand = list(cur_best)
                cand[oi] = moved_h
                rp_m, st_m, rd_m = _remap_tactical_move(
                    (h_op.row, h_op.col), (nr, nc), cur_ret_pols, cur_sk_timings, cur_redep_targets
                )
                r_try = _fast_eval(cand, rp=rp_m, st=st_m, rd=rd_m)
                evals += 1
                if _obj(r_try) > best_obj:
                    cur_best, best_res, best_obj = cand, r_try, _obj(r_try)
                    cur_ret_pols, cur_sk_timings, cur_redep_targets = rp_m, st_m, rd_m
                    improved_in_round = True
                    occupied = {(h.row, h.col) for h in cur_best}
                    break

        if best_res.cleared and best_res.stars >= 3:
            break

        # (4) Position swap between two compatible placed operators (e.g. Defender <-> Vanguard)
        if not improved_in_round and len(op_indices) >= 2 and evals < max_evals:
            for a_i in range(len(op_indices)):
                if evals >= max_evals or improved_in_round:
                    break
                for b_i in range(a_i + 1, len(op_indices)):
                    if evals >= max_evals:
                        break
                    ia, ib = op_indices[a_i], op_indices[b_i]
                    ha, hb = cur_best[ia], cur_best[ib]
                    ok_a, _ = can_place_loadout_on_cell(ha.loadout, grid[hb.row][hb.col])
                    ok_b, _ = can_place_loadout_on_cell(hb.loadout, grid[ha.row][ha.col])
                    if not (ok_a and ok_b):
                        continue
                    _, new_ha = _best_dir_for_tile(ha, hb.row, hb.col, heat, melee_occupied)
                    _, new_hb = _best_dir_for_tile(hb, ha.row, ha.col, heat, melee_occupied)
                    cand = list(cur_best)
                    cand[ia] = new_ha
                    cand[ib] = new_hb
                    r_try = _fast_eval(cand)
                    evals += 1
                    if _obj(r_try) > best_obj:
                        cur_best, best_res, best_obj = cand, r_try, _obj(r_try)
                        improved_in_round = True
                        break

        # (5) Tactical Policy Tuning: Skill Timing, Retreat-for-DP & Phase-2 Redeploy Relocation
        if not (best_res.cleared and best_res.stars >= 3) and evals < max_evals:
            # (5a) Skill-timing mutations for DPS / Tank / Healer on ally deaths or high-HP leaks
            timing_targets = ("save_high_threat", "save_emergency", "immediate")
            for oi in op_indices:
                if evals >= max_evals or (best_res.cleared and best_res.stars >= 3):
                    break
                h_op = cur_best[oi]
                rc_op = (h_op.row, h_op.col)
                sk_obj = h_op.loadout.skill
                if sk_obj is None or sk_obj.sp_cost <= 0 or sk_obj.is_infinite:
                    continue
                cur_tm = cur_sk_timings.get(rc_op, "auto")
                pref_tms = (
                    ("save_emergency", "immediate")
                    if h_op.role_tag in ("힐러", "탱커")
                    else ("save_high_threat", "immediate")
                )
                for tm_try in pref_tms:
                    if tm_try == cur_tm or evals >= max_evals:
                        continue
                    st_try = dict(cur_sk_timings)
                    st_try[rc_op] = tm_try
                    if _layout_sig(cur_best, cur_ret_pols, st_try, cur_redep_targets) in evaluated_sigs:
                        continue
                    r_try = _fast_eval(cur_best, rp=cur_ret_pols, st=st_try, rd=cur_redep_targets)
                    evals += 1
                    if _obj(r_try) > best_obj:
                        best_res, best_obj = r_try, _obj(r_try)
                        cur_sk_timings = st_try
                        improved_in_round = True
                        break

            # (5b) Retreat-policy & Phase-2 Redeploy mutations when DP shortage or late leak occurs
            if not (best_res.cleared and best_res.stars >= 3) and evals < max_evals and first_leak is not None:
                deployed_labels = {ev.actor for ev in best_res.events if ev.kind == "DEPLOY"}
                has_undeployed = any(
                    (f"{h.loadout.operator.name} S{h.loadout.skill_slot}" if h.loadout.skill_slot > 0 else h.loadout.operator.name)
                    not in deployed_labels
                    for h in cur_best
                    if not h.is_token
                )
                if has_undeployed:
                    for oi in op_indices[:3]:
                        if evals >= max_evals or (best_res.cleared and best_res.stars >= 3):
                            break
                        h_op = cur_best[oi]
                        rc_op = (h_op.row, h_op.col)
                        for rp_try_val in ("lane_clear", "swap_out"):
                            if cur_ret_pols.get(rc_op, "auto") == rp_try_val or evals >= max_evals:
                                continue
                            rp_try = dict(cur_ret_pols)
                            rp_try[rc_op] = rp_try_val
                            if _layout_sig(cur_best, rp_try, cur_sk_timings, cur_redep_targets) in evaluated_sigs:
                                continue
                            r_try = _fast_eval(cur_best, rp=rp_try, st=cur_sk_timings, rd=cur_redep_targets)
                            evals += 1
                            if _obj(r_try) > best_obj:
                                best_res, best_obj = r_try, _obj(r_try)
                                cur_ret_pols = rp_try
                                improved_in_round = True
                                break

                # (5c) Phase-2 Redeploy target onto leaked chokepoint for fast-redeploy or early-finished units
                if first_leak.time_sec >= 35.0 and evals < max_evals and not (best_res.cleared and best_res.stars >= 3):
                    for oi in op_indices[:3]:
                        if evals >= max_evals or (best_res.cleared and best_res.stars >= 3):
                            break
                        h_op = cur_best[oi]
                        rc_op = (h_op.row, h_op.col)
                        if rc_op in cur_redep_targets:
                            continue
                        rsp = _build_ally_unit(0, h_op, stage, eff_roster).respawn_time
                        if rsp > first_leak.time_sec - 12.0:
                            continue
                        is_rng = h_op.loadout.features.get("is_ranged", 0.0) >= 0.5
                        pool_rd = free_ranged[:2] if is_rng else free_melee[:2]
                        for nr, nc in pool_rd:
                            if evals >= max_evals:
                                break
                            ok_t, _ = can_place_loadout_on_cell(h_op.loadout, grid[nr][nc])
                            if not ok_t:
                                continue
                            _, rd_hint = _best_dir_for_tile(h_op, nr, nc, heat, melee_occupied)
                            rd_try = dict(cur_redep_targets)
                            rd_try[rc_op] = rd_hint
                            rp_try = dict(cur_ret_pols)
                            if rp_try.get(rc_op, "auto") == "keep":
                                rp_try[rc_op] = "auto"
                            if _layout_sig(cur_best, rp_try, cur_sk_timings, rd_try) in evaluated_sigs:
                                continue
                            r_try = _fast_eval(cur_best, rp=rp_try, st=cur_sk_timings, rd=rd_try)
                            evals += 1
                            if _obj(r_try) > best_obj:
                                best_res, best_obj = r_try, _obj(r_try)
                                cur_ret_pols, cur_redep_targets = rp_try, rd_try
                                improved_in_round = True
                                break

        if not improved_in_round:
            break

    # ------------------------------------------------------------------
    # Phase 2: Post-Clear Alternative Layouts & Speedrun Optimization
    # Once a clear is found, DO NOT stop at the first clearing layout:
    # try distinct forward/midfield alternative formations + forward-push
    # & early-DPS refinements to maximize the Clear Speed Bonus!
    # ------------------------------------------------------------------
    if best_res.cleared:
        phase2_cap = max(max_evals, evals + 14)

        # (2a) Try completely distinct full-board alternative formations (forward spawn-cut, midfield & neural beams)
        for z_mode in ("forward", "mid"):
            if evals >= phase2_cap:
                break
            alt_cand = _build_lane_balanced_candidate(z_mode)
            if not alt_cand or _layout_sig(alt_cand) in evaluated_sigs:
                continue
            r_alt = _fast_eval(alt_cand)
            evals += 1
            if _obj(r_alt) > best_obj:
                cur_best, best_res, best_obj = alt_cand, r_alt, _obj(r_alt)

        if _pm_active is not None and evals < phase2_cap:
            for bm_alt in _build_transformer_beam_candidates(beam_width=4)[:2]:
                if evals >= phase2_cap:
                    break
                if _layout_sig(bm_alt) in evaluated_sigs:
                    continue
                r_bm_alt = _fast_eval(bm_alt)
                evals += 1
                if _obj(r_bm_alt) > best_obj:
                    cur_best, best_res, best_obj = bm_alt, r_bm_alt, _obj(r_bm_alt)

        # Forward-weighted tile heat map (strongly rewards tiles close to enemy spawns!)
        fwd_heat: dict[tuple[int, int], float] = {
            rc: v * (2.2 - 1.4 * min_route_prog.get(rc, 0.5))
            for rc, v in all_traffic.items()
        }

        # (2b) Speedrun local refinement: push units forward toward spawns & accelerate DPS deploy order
        for _spd_round in range(2):
            if evals >= phase2_cap:
                break
            spd_improved = False
            op_indices = [
                i for i, h in enumerate(cur_best) if (not h.is_token) and ((h.row, h.col) not in locked)
            ]
            occupied = {(h.row, h.col) for h in cur_best}
            melee_occ = {
                (h.row, h.col)
                for h in cur_best
                if not h.is_token and h.loadout.features.get("is_ranged", 0.0) < 0.5
            }

            # Try moving operators (starting with rear-most ones) onto more forward active-route tiles
            def _unit_forwardness(idx: int) -> float:
                h = cur_best[idx]
                if h.loadout.features.get("is_ranged", 0.0) < 0.5:
                    return min_route_prog.get((h.row, h.col), 0.9)
                cov_progs = [min_route_prog[rc] for rc in h.base_range_cells if rc in min_route_prog]
                return min(cov_progs) if cov_progs else 0.9

            # Rear-most operators first (largest progress = closest to goal = most room to push forward!)
            rear_first = sorted(op_indices, key=_unit_forwardness, reverse=True)
            fwd_melee = sorted(
                [rc for rc in all_melee_tiles if rc not in occupied and ground_traffic.get(rc, 0.0) > 0.0],
                key=lambda rc: (min_route_prog.get(rc, 1.0), -ground_traffic.get(rc, 0.0)),
            )
            fwd_ranged = sorted(
                [rc for rc in all_ranged_tiles if rc not in occupied],
                key=lambda rc: sum(
                    w for hrc, w in fwd_heat.items() if abs(hrc[0] - rc[0]) + abs(hrc[1] - rc[1]) <= 3
                ),
                reverse=True,
            )

            for oi in rear_first[:4]:
                if evals >= phase2_cap:
                    break
                h_op = cur_best[oi]
                if h_op.is_token or (h_op.row, h_op.col) in locked or h_op.role_tag == "힐러":
                    continue
                is_rng = h_op.loadout.features.get("is_ranged", 0.0) >= 0.5

                # Try aiming current tile toward spawns first (cheap & often trims seconds!)
                _, fwd_rot = _best_dir_for_tile(h_op, h_op.row, h_op.col, fwd_heat, melee_occ)
                if fwd_rot.direction != h_op.direction and evals < phase2_cap:
                    cand = list(cur_best)
                    cand[oi] = TilePlacementHint(
                        row=fwd_rot.row,
                        col=fwd_rot.col,
                        direction=fwd_rot.direction,
                        loadout=fwd_rot.loadout,
                        role_tag=fwd_rot.role_tag,
                        reason="속도 최적화 전방 조준",
                        base_range_cells=fwd_rot.base_range_cells,
                        skill_range_cells=fwd_rot.skill_range_cells,
                        base_range_id=fwd_rot.base_range_id,
                        skill_range_label=fwd_rot.skill_range_label,
                        is_token=False,
                        uses_deploy_limit=True,
                    )
                    if _layout_sig(cand) not in evaluated_sigs:
                        r_try = _fast_eval(cand)
                        evals += 1
                        if _obj(r_try) > best_obj:
                            cur_best, best_res, best_obj = cand, r_try, _obj(r_try)
                            spd_improved = True
                            continue

                # Try pushing unit onto top forward tiles
                pool = fwd_ranged[:3] if is_rng else fwd_melee[:3]
                for nr, nc in pool:
                    if evals >= phase2_cap:
                        break
                    ok_t, _ = can_place_loadout_on_cell(h_op.loadout, grid[nr][nc])
                    if not ok_t:
                        continue
                    _, moved_h = _best_dir_for_tile(h_op, nr, nc, fwd_heat, melee_occ)
                    cand = list(cur_best)
                    cand[oi] = TilePlacementHint(
                        row=moved_h.row,
                        col=moved_h.col,
                        direction=moved_h.direction,
                        loadout=moved_h.loadout,
                        role_tag=moved_h.role_tag,
                        reason="속도 최적화 전진 배치",
                        base_range_cells=moved_h.base_range_cells,
                        skill_range_cells=moved_h.skill_range_cells,
                        base_range_id=moved_h.base_range_id,
                        skill_range_label=moved_h.skill_range_label,
                        is_token=False,
                        uses_deploy_limit=True,
                    )
                    rp_m, st_m, rd_m = _remap_tactical_move(
                        (h_op.row, h_op.col), (nr, nc), cur_ret_pols, cur_sk_timings, cur_redep_targets
                    )
                    if _layout_sig(cand, rp_m, st_m, rd_m) in evaluated_sigs:
                        continue
                    r_try = _fast_eval(cand, rp=rp_m, st=st_m, rd=rd_m)
                    evals += 1
                    if _obj(r_try) > best_obj:
                        cur_best, best_res, best_obj = cand, r_try, _obj(r_try)
                        cur_ret_pols, cur_sk_timings, cur_redep_targets = rp_m, st_m, rd_m
                        occupied = {(h.row, h.col) for h in cur_best}
                        spd_improved = True
                        break

            # Try promoting a DPS operator earlier in deploy order (faster early-wave kill!)
            for oi in op_indices[1:]:
                if evals >= phase2_cap:
                    break
                if cur_best[oi].role_tag not in ("원거리/마딜", "대공/원딜", "근거리/딜러"):
                    continue
                target_pos = max(0, oi - 2)
                cand = list(cur_best)
                cand.insert(target_pos, cand.pop(oi))
                if _layout_sig(cand) in evaluated_sigs:
                    continue
                r_try = _fast_eval(cand)
                evals += 1
                if _obj(r_try) > best_obj:
                    cur_best, best_res, best_obj = cand, r_try, _obj(r_try)
                    spd_improved = True
                    break

            if not spd_improved:
                break

    # Final full-fidelity 0.20s-tick simulation with playback frames
    cur_best = _sync_tokens(cur_best)
    # Prune tactical dicts to only active operator coordinates
    active_op_rcs = {(h.row, h.col) for h in cur_best if not h.is_token}
    final_ret_pols = {rc: pol for rc, pol in cur_ret_pols.items() if rc in active_op_rcs and pol != "auto"}
    final_sk_timings = {rc: tm for rc, tm in cur_sk_timings.items() if rc in active_op_rcs and tm != "auto"}
    final_redep_targets = {rc: rh for rc, rh in cur_redep_targets.items() if rc in active_op_rcs}

    final_res = simulate_stage_battle(
        stage,
        cur_best,
        roster=eff_roster,
        respect_input_order=True,
        retreat_policies=final_ret_pols,
        skill_timings=final_sk_timings,
        redeploy_targets=final_redep_targets,
        dt=0.20,
        snapshot_interval=0.60,
        _schedule=schedule,
    )
    final_spd_bonus = compute_clear_speed_bonus(final_res, last_spawn_t)
    final_total_sc = compute_sim_total_score(final_res, last_spawn_t)
    if final_res.cleared:
        clear_variant_sigs.add(_layout_sig(cur_best, final_ret_pols, final_sk_timings, final_redep_targets))
    n_variants = len(clear_variant_sigs)
    dt_saved = round(init_dur - float(final_res.duration_sec), 1)
    improved = (
        final_res.stars > init_stars
        or final_res.leaked_count < init_leaks
        or (final_res.cleared and init_stars == final_res.stars and dt_saved >= 1.0)
    )

    spd_tag = f" · 속도 가산 +{final_spd_bonus:.1f}점 (총점 {final_total_sc:.1f})" if final_res.cleared else ""
    var_tag = f" · 클리어 대안 {n_variants}종 비교" if n_variants >= 2 else ""
    ret_tag = f" · 전술퇴각 {final_res.retreats}회" if final_res.retreats > 0 else ""
    time_tag = (
        f" · {init_dur:.0f}s→{final_res.duration_sec:.0f}s (-{dt_saved:.0f}s 단축)"
        if (final_res.cleared and init_stars > 0 and dt_saved >= 1.0)
        else f" · {final_res.duration_sec:.0f}s"
    )

    if final_res.cleared and final_res.stars >= 3:
        msg = f"3★ 최적화 완료 ({evals}회 탐색{var_tag}{ret_tag}{time_tag}{spd_tag})"
    elif improved:
        msg = (
            f"시뮬 배치 개선 ({evals}회 탐색{var_tag}{ret_tag}): "
            f"{init_stars}★(누수 {init_leaks}) → {final_res.stars}★(누수 {final_res.leaked_count}){time_tag}{spd_tag}"
        )
    else:
        msg = f"시뮬 배치 탐색 완료 ({evals}회): 현재 최선 {final_res.stars}★ · {final_res.bottleneck_summary_kr}"

    return PlacementOptimizationResult(
        placements=cur_best,
        sim_result=final_res,
        initial_stars=init_stars,
        initial_leaks=init_leaks,
        final_stars=final_res.stars,
        final_leaks=final_res.leaked_count,
        evals_used=evals,
        improved=improved,
        summary_kr=msg,
        initial_duration_sec=round(init_dur, 1),
        final_duration_sec=round(float(final_res.duration_sec), 1),
        speed_bonus=final_spd_bonus,
        total_score=final_total_sc,
        clear_variants_found=n_variants,
        retreat_policies=final_ret_pols,
        skill_timings=final_sk_timings,
        redeploy_targets=final_redep_targets,
    )
