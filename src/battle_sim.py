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
from dataclasses import dataclass, field
from typing import Any, Sequence

from src.placement import (
    TilePlacementHint,
    can_place_loadout_on_cell,
    create_manual_placement_hint,
)
from src.combat import evaluate_loadout_cycle
from src.config import DATA_DIR
from src.roster import RosterEntry, UserRoster, resolve_operator_spec
from src.stage import (
    HAZARD_TILE_KEYS,
    StageEnemyEntry,
    StageProfile,
    StageRepository,
    _find_ground_path,
    infer_ground_routes_from_grid,
)

CAMOUFLAGE_TILE_KEYS: frozenset[str] = frozenset(
    {"tile_grass", "tile_reed", "tile_reedf", "tile_reedw", "tile_smog"}
)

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


@dataclass(frozen=True)
class SimRoute:
    motion_mode: str  # "WALK" | "FLY"
    steps: tuple[SimRouteStep, ...]


@dataclass(frozen=True)
class SimSpawnEvent:
    spawn_time: float
    enemy: StageEnemyEntry
    route_index: int


@dataclass(frozen=True)
class StageBattleSchedule:
    routes: dict[int, SimRoute]
    spawns: list[SimSpawnEvent]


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


# ------------------------------------------------------------------ Schedule Extraction
def extract_battle_schedule(
    stage: StageProfile,
    level_json: dict[str, Any] | None = None,
) -> StageBattleSchedule:
    """Build exact timed enemy spawns and pathfinding-resolved routes from `level_*.json`."""
    grid = stage.tile_grid
    rows = len(grid)
    cols = len(grid[0]) if rows else 0
    enemy_by_id = {e.enemy_id: e for e in stage.enemies.entries}

    routes: dict[int, SimRoute] = {}
    spawns: list[SimSpawnEvent] = []

    if level_json and rows > 0 and cols > 0:
        path_memo: dict[tuple[tuple[int, int], tuple[int, int], bool], list[tuple[int, int]]] = {}
        raw_routes = level_json.get("routes") or []

        for r_idx, rt in enumerate(raw_routes):
            if not isinstance(rt, dict):
                continue
            mm = str(rt.get("motionMode") or "")
            if mm in ("E_NUM", ""):
                continue
            is_fly = mm in ("FLY", "E_FLY")
            allow_diag = bool(rt.get("allowDiagonalMove", True))

            steps: list[SimRouteStep] = []
            sp = rt.get("startPosition")
            cur_xy: tuple[int, int] | None = None
            if isinstance(sp, dict) and "col" in sp and "row" in sp:
                cur_xy = (int(sp["col"]), (rows - 1) - int(sp["row"]))
                steps.append(SimRouteStep(float(cur_xy[0]), float(cur_xy[1])))

            def _append_move(target_xy: tuple[int, int], wait_t: float = 0.0) -> None:
                nonlocal cur_xy
                if cur_xy is None:
                    cur_xy = target_xy
                    steps.append(SimRouteStep(float(target_xy[0]), float(target_xy[1]), wait_sec=wait_t))
                    return
                if target_xy == cur_xy:
                    if wait_t > 0.0 and steps:
                        last = steps[-1]
                        steps[-1] = SimRouteStep(last.col, last.row, last.wait_sec + wait_t, last.teleport_jump)
                    return
                if is_fly:
                    steps.append(SimRouteStep(float(target_xy[0]), float(target_xy[1]), wait_sec=wait_t))
                else:
                    mkey = (cur_xy, target_xy, allow_diag)
                    sub = path_memo.get(mkey)
                    if sub is None:
                        sub = _find_ground_path(grid, cur_xy, target_xy, allow_diagonal=allow_diag)
                        path_memo[mkey] = sub
                    for pt_i, pt in enumerate(sub[1:]):
                        w = wait_t if pt_i == len(sub) - 2 else 0.0
                        steps.append(SimRouteStep(float(pt[0]), float(pt[1]), wait_sec=w))
                cur_xy = target_xy

            disappeared = False
            pending_disappear_wait = 0.0
            for cp in rt.get("checkpoints") or []:
                if not isinstance(cp, dict):
                    continue
                ctype = str(cp.get("type") or "")
                t_val = max(0.0, float(cp.get("time") or 0.0))
                if ctype in ("WAIT_FOR_SECONDS", "WAIT_FOR_PLAY_TIME", "WAIT_CURRENT_FRAGMENT_TIME"):
                    # Cap extreme wait-for-play-time markers cleanly so simulation finishes smoothly
                    w_sec = min(45.0, t_val) if ctype == "WAIT_FOR_SECONDS" else min(12.0, t_val)
                    if disappeared:
                        pending_disappear_wait += w_sec
                    elif steps:
                        last = steps[-1]
                        steps[-1] = SimRouteStep(last.col, last.row, last.wait_sec + w_sec, last.teleport_jump)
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
                routes[r_idx] = SimRoute(motion_mode="FLY" if is_fly else "WALK", steps=tuple(steps))

        # Extract exact SPAWN timeline across waves -> fragments -> actions
        wave_t = 0.0
        for wave in level_json.get("waves") or []:
            if not isinstance(wave, dict):
                continue
            wave_t += max(0.0, float(wave.get("preDelay") or 0.0))
            frag_t = wave_t
            for frag in wave.get("fragments") or []:
                if not isinstance(frag, dict):
                    continue
                frag_t += max(0.0, float(frag.get("preDelay") or 0.0))
                frag_end_t = frag_t
                seen_random_groups: set[str] = set()
                for act in frag.get("actions") or []:
                    if not isinstance(act, dict):
                        continue
                    if str(act.get("actionType") or "") != "SPAWN":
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
                    pre = max(0.0, float(act.get("preDelay") or 0.0))
                    interval = max(0.1, float(act.get("interval") or 1.0))
                    ridx = int(act.get("routeIndex") or 0)
                    if ridx not in routes and routes:
                        # Fallback to a route matching the enemy's motion mode
                        want_m = "FLY" if ent.motion == "FLY" else "WALK"
                        ridx = next((k for k, v in routes.items() if v.motion_mode == want_m), next(iter(routes)))
                    for i in range(cnt):
                        st_t = frag_t + pre + i * interval
                        spawns.append(SimSpawnEvent(spawn_time=st_t, enemy=ent, route_index=ridx))
                        if st_t > frag_end_t:
                            frag_end_t = st_t
                # Advance fragment clock smoothly for multi-fragment stages
                frag_t = max(frag_t + 3.0, frag_end_t + 2.0)
            wave_t = max(wave_t, frag_t + max(0.0, float(wave.get("postDelay") or 0.0)))

    # Fallback schedule when raw `level_*.json` is unavailable (synthetic / unseen stages)
    if not routes:
        preview_routes = stage.routes_preview or infer_ground_routes_from_grid(grid)
        for idx, rt in enumerate(preview_routes):
            stps = tuple(SimRouteStep(float(c), float(r)) for c, r in rt.points)
            if len(stps) >= 2:
                routes[idx] = SimRoute(motion_mode=rt.motion_mode, steps=stps)

    if not spawns and routes and stage.enemies.entries:
        cur_t = 3.0
        walk_ids = [k for k, v in routes.items() if v.motion_mode != "FLY"] or list(routes.keys())
        fly_ids = [k for k, v in routes.items() if v.motion_mode == "FLY"] or list(routes.keys())
        for ent in stage.enemies.entries:
            pool = fly_ids if ent.motion == "FLY" else walk_ids
            for i in range(max(1, ent.count)):
                spawns.append(
                    SimSpawnEvent(
                        spawn_time=cur_t + i * 2.2,
                        enemy=ent,
                        route_index=pool[i % len(pool)],
                    )
                )
            cur_t += 6.0

    spawns.sort(key=lambda s: s.spawn_time)
    return StageBattleSchedule(routes=routes, spawns=spawns)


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
    shield_stacks: int = 0
    shield_timer: float = 0.0
    barrier_hp: float = 0.0
    kill_aspd_stacks: int = 0
    undying_left: float = 0.0
    undying_triggered: bool = False
    skill_invuln_left: float = 0.0
    skill_hp_applied: float = 0.0
    stun_left: float = 0.0
    blocked_enemy_ids: list[int] = field(default_factory=list)

    def current_deploy_cost(self) -> float:
        """Authentic Arknights redeploy cost scaling: 1.0x -> 1.5x -> 2.0x (tokens & no-inflation talents stay flat)."""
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
    step_idx: int = 0
    wait_left: float = 0.0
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
    aoe_skill_cd: float = 0.0
    firing_halt_left: float = 0.0
    barrier_hp: float = 0.0
    blink_cd: float = 0.0
    stun_cd: float = 0.0
    charge_time: float = 0.0
    is_spawned_child: bool = False

    @property
    def remaining_steps(self) -> float:
        return max(0.0, float(len(self.route.steps) - 1 - self.step_idx))


def _calc_damage(atk: float, dmg_type: str, target_def: float, target_res: float) -> float:
    if dmg_type == "TRUE":
        return max(0.0, atk)
    if dmg_type == "ARTS":
        return max(atk * 0.05, atk * (1.0 - min(95.0, max(0.0, target_res)) / 100.0))
    return max(atk * 0.05, atk - max(0.0, target_def))


# Cached game-table lookup for exact skill level (Lv.1..10) parameters on fixed/custom-level units
_SKILL_TABLE_CACHE: dict[str, Any] | None = None


def _lookup_skill_level_data(skill_id: str, skill_level: int) -> dict[str, Any] | None:
    """Return exact `levels[skill_level - 1]` dict from `skill_table.json` if available."""
    global _SKILL_TABLE_CACHE
    if _SKILL_TABLE_CACHE is None:
        _SKILL_TABLE_CACHE = {}
        candidates = [
            DATA_DIR / "kr" / "gamedata" / "excel" / "skill_table.json",
            DATA_DIR / "en" / "gamedata" / "excel" / "skill_table.json",
            DATA_DIR / "cn" / "gamedata" / "excel" / "skill_table.json",
        ]
        for p in candidates:
            if p.exists():
                try:
                    _SKILL_TABLE_CACHE = json.loads(p.read_text(encoding="utf-8"))
                except Exception:
                    _SKILL_TABLE_CACHE = {}
                break
    entry = _SKILL_TABLE_CACHE.get(skill_id)
    if not isinstance(entry, dict):
        return None
    levels = entry.get("levels")
    if not isinstance(levels, list) or not levels:
        return None
    idx = max(0, min(len(levels) - 1, int(skill_level) - 1))
    lv = levels[idx]
    return lv if isinstance(lv, dict) else None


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

    tile_def_m = 1.25 if tk == "tile_defup" else (0.75 if tk in ("tile_corrosion", "tile_corrosion_2", "tile_defbreak") else 1.0)
    tile_regen = 45.0 if tk == "tile_healing" else 0.0
    tile_haz = 35.0 if tk in HAZARD_TILE_KEYS and tk not in ("tile_corrosion", "tile_corrosion_2", "tile_defbreak", "tile_mire", "tile_quicksand") else 0.0
    tile_air_m = 1.20 if tk == "tile_gazebo" else 1.0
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
    sk = lo.skill

    use_exact_phase_stats = bool(
        op.phases
        and (
            spec.phase < op.max_phase
            or spec.level < op.max_level
            or spec.favor_percent != 100
            or spec.skill_level is not None
        )
    )
    eff_cost = float(op.cost)
    eff_base_blk = int(round(f["inactive_block"]))
    eff_respawn = max(1.0, float(op.respawn_time))

    if use_exact_phase_stats:
        cur_st = op.stats_at(spec.phase, spec.level, spec.favor_percent)
        hp = max(300.0, float(cur_st["hp"]))
        b_atk = max(50.0, float(cur_st["atk"]))
        b_def = float(cur_st["defense"])
        res = float(cur_st["magic_resistance"])
        b_bat = max(0.35, float(cur_st["base_attack_time"]))
        eff_cost = float(cur_st["cost"])
        eff_base_blk = int(round(cur_st["block_cnt"]))
        eff_respawn = max(1.0, float(cur_st["respawn_time"]))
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
    a_dmg = act.damage_type
    is_pure_heal = (a_dmg == "HEAL") or (b_dmg == "HEAL")
    is_hybrid_heal = (not is_pure_heal) and (f["hybrid_healer"] >= 0.5)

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

    # Gate talents by promotion phase (3★-6★ unlock at E1+; 1★ robots unlock at E0 Lv.1, 2★ at E0 Lv.30)
    active_talents = (
        op.talents
        if (spec.phase >= 1 or (op.max_phase == 0 and (op.rarity <= 1 or spec.level >= 30)))
        else []
    )
    kit_txt = (sk.description if sk else "") + " " + " ".join(t.description for t in active_talents)
    can_sil = ("특수 능력 무효화" in kit_txt) or ("침묵" in kit_txt)

    sp_cost = float(sk.sp_cost) if sk is not None else 0.0
    init_sp = float(sk.init_sp) if sk is not None else 0.0
    sp_type = str(sk.sp_type) if sk is not None else "INCREASE_WITH_TIME"
    is_ammo_sk = bool(sk is not None and sk.is_ammo and sk.ammo_count > 0)
    ammo_max = int(sk.ammo_count) if is_ammo_sk and sk is not None else 0
    dur = 0.0 if is_ammo_sk else (float(sk.duration) if sk is not None and sk.duration > 0 else 0.0)
    is_inf = bool(sk and sk.is_infinite and not is_ammo_sk)
    is_ps = cyc.archetype == "POWER_STRIKE" and not is_ammo_sk

    # Apply exact `skill_table.json` level override (e.g. Lv.1 on predefined tutorial/story stages!)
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
            atk_pct = float(bb_lv.get("atk", 0.0))
            atk_sc = float(bb_lv.get("atk_scale", 1.0))
            if atk_sc <= 0.0:
                atk_sc = 1.0
            heal_sc = float(bb_lv.get("heal_scale", 1.0))
            if heal_sc <= 0.0:
                heal_sc = 1.0
            a_atk = max(b_atk * 0.5, b_atk * (1.0 + max(-0.5, atk_pct)) * (heal_sc if is_pure_heal and heal_sc != 1.0 else atk_sc))
            def_pct = float(bb_lv.get("def", 0.0))
            a_def = max(0.0, b_def * (1.0 + max(-0.8, def_pct)))
            aspd_add = float(bb_lv.get("attack_speed", 0.0))
            bat_add = float(bb_lv.get("base_attack_time", 0.0))
            a_bat = max(0.25, (b_bat + bat_add) / max(0.2, 1.0 + aspd_add / 100.0))
            if has_dp_skill:
                lv_dp = float(bb_lv.get("value") or bb_lv.get("cost") or dp_gen)
                dp_gen = max(4.0, min(22.0, lv_dp))

    # --- Data-driven extraction of Sub-Profession Traits, Talents (blackboard), and Skill Modifiers ---
    subp = op.sub_profession_id or ""
    trait_desc = getattr(op, "trait_description", "") or ""
    cannot_be_healed = (
        subp in ("unyield", "musha", "reaper")
        or ("치료 대상이 되지" in trait_desc)
        or ("아군의 치료를 받지" in trait_desc)
    )
    lifesteal_flat = 70.0 if subp == "musha" else (50.0 if subp == "reaper" else 0.0)
    lifesteal_max_t = max(1, int(round(f["inactive_block"]))) if subp == "reaper" else 1
    lord_ranged_pen = subp == "lord"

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
    dodge_prob = 0.0
    res_ignore_flat = 0.0
    def_ignore_flat = 0.0
    crit_mult = 1.0
    talent_undying_dur = 0.0
    talent_self_hps = float(f["trait_self_hps"])
    squad_rsp_mult = 1.0
    robot_rsp_mult = 1.0
    no_redep_cost_inc = False
    tok_rsp_delta = 0.0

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

        # 6) Global SP recovery aura (e.g., Ptilopsis)
        if ("모든 아군" in td or "SP" in td) and float(tbb.get("sp_recovery_per_sec", 0.0)) > 0.0:
            if "모든 아군" in td:
                sp_aura = max(sp_aura, float(tbb["sp_recovery_per_sec"]))

        # 7) Damage reduction & race-specific resistance (e.g., Mudrock T2 vs Sarkaz)
        if float(tbb.get("damage_resistance", 0.0)) > 0.0:
            dr_val = min(0.75, float(tbb["damage_resistance"]))
            if "살카즈" in td:
                race_dmg_red = max(race_dmg_red, dr_val)
                race_dmg_tag = "살카즈"
            elif "받는 대미지" in td or "피해" in td:
                dmg_red = max(dmg_red, dr_val)

        # 8) Physical/Arts dodge (e.g., Hoshiguma, Mountain)
        if ("회피" in td or "저항" in td) and ("물리" in td or "마법" in td) and 0.0 < float(tbb.get("prob", 0.0)) <= 0.75:
            dodge_prob = max(dodge_prob, float(tbb["prob"]))

        # 9) Flat RES / DEF penetration (e.g., Surtr T1)
        if float(tbb.get("magic_resist_penetrate_fixed", 0.0)) > 0.0:
            res_ignore_flat += float(tbb["magic_resist_penetrate_fixed"])
        if float(tbb.get("def_penetrate_fixed", 0.0)) > 0.0:
            def_ignore_flat += float(tbb["def_penetrate_fixed"])

        # 10) Talent critical strike (e.g., Mountain T1)
        if ("공격 시" in td) and 0.0 < float(tbb.get("prob", 0.0)) <= 1.0 and float(tbb.get("atk_scale", 0.0)) > 1.0:
            p_c = float(tbb["prob"])
            s_c = float(tbb["atk_scale"])
            crit_mult *= 1.0 + p_c * (s_c - 1.0)

        # 11) Lethal undying passive (e.g., Surtr T2)
        if ("치명상" in td or "HP 최소 1" in td) and ("퇴각" in td):
            for bk, bv in tbb.items():
                if "interval" in bk.lower() and bv > 0.0:
                    talent_undying_dur = max(talent_undying_dur, float(bv))

        # 12) Redeploy cooldown & redeploy cost modifiers (SilverAsh, Yato, April, Skadi, Tachanka, Chiave, Phantom, Orchid Alt)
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

    if sk is not None:
        sbb = sk.blackboard or {}
        sdesc = sk.description or ""
        if sk.modifiers.hp_pct > 0.0:
            sk_hp_bonus += hp * float(sk.modifiers.hp_pct)
        if sk.modifiers.hp_flat > 0.0:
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
            sk_cast_barrier = float(sbb["hp_ratio"])
            barrier_max = max(barrier_max, sk_cast_barrier, 3.0)
        if float(sbb.get("damage_resistance", 0.0)) > 0.0:
            sk_dmg_red = min(0.75, float(sbb["damage_resistance"]))
        if "HP가 1 미만으로" in sdesc or "전투 불능 상태가 되지" in sdesc:
            sk_undying = True
        if ("HP가 점차 감소" in sdesc or "초당 최대 HP의" in sdesc) and ("감소" in sdesc) and float(sbb.get("hp_ratio", 0.0)) > 0.0:
            # e.g., Surtr S3 HP drain (ramps up to 20%/s; average ~10%/s)
            sk_hp_drain = (hp + sk_hp_bonus) * min(0.12, float(sbb["hp_ratio"]) * 0.5)
        if ("무적" in sdesc or "공격하지 않으며" in sdesc) and float(sbb.get("sleep", 0.0)) > 0.0:
            sk_invuln_start = float(sbb["sleep"])

    blk_delta = int(round(f["active_block"])) - int(round(f["inactive_block"]))
    eff_active_blk = 0 if sk_stops else max(0, eff_base_blk + blk_delta)

    return _AllyUnit(
        uid=uid,
        hint=hint,
        label=f"{op.name} S{lo.skill_slot}" if lo.skill_slot > 0 else op.name,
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
        base_targets=max(1, int(inact.inactive_max_targets)),
        active_targets=max(1, int(act.max_targets)),
        hit_count=max(1, int(act.hit_count)),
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
        taunt=int(op.taunt_level),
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
        tile_def_mult=tile_def_m,
        tile_regen_hps=tile_regen,
        tile_hazard_dps=tile_haz,
        tile_air_atk_mult=tile_air_m,
        tile_camouflage=tile_camo,
        original_rc=(hint.row, hint.col),
    )


def _relocate_ally_to_hint(a: _AllyUnit, new_hint: TilePlacementHint, stage: StageProfile) -> None:
    """Re-target a retreated operator onto its Phase-2 tile/direction & refresh tile buffs."""
    grid = stage.tile_grid
    cell = grid[new_hint.row][new_hint.col]
    tk = cell.tile_key
    a.hint = new_hint
    a.base_cells = frozenset(new_hint.base_range_cells or ((new_hint.row, new_hint.col),))
    a.skill_cells = frozenset(new_hint.skill_range_cells or new_hint.base_range_cells or ((new_hint.row, new_hint.col),))
    a.tile_def_mult = (
        1.25
        if tk == "tile_defup"
        else (0.75 if tk in ("tile_corrosion", "tile_corrosion_2", "tile_defbreak") else 1.0)
    )
    a.tile_regen_hps = 45.0 if tk == "tile_healing" else 0.0
    a.tile_hazard_dps = (
        35.0
        if tk in HAZARD_TILE_KEYS
        and tk not in ("tile_corrosion", "tile_corrosion_2", "tile_defbreak", "tile_mire", "tile_quicksand")
        else 0.0
    )
    a.tile_air_atk_mult = 1.20 if tk == "tile_gazebo" else 1.0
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
    """Construct an exact `UserRoster` reflecting fixed `(phase, level, favor_percent, skill_level)` for a predefined stage."""
    if not stage.is_predefined or not stage.predefined_units:
        return None
    non_hidden = [pu for pu in stage.predefined_units if not pu.hidden]
    # Tutorial stages like TR-S-1 mark cards `hidden=True` until scripted unlock -> fall back to all units
    source = non_hidden if any(not pu.pre_deployed for pu in non_hidden) else list(stage.predefined_units)
    entries: dict[str, RosterEntry] = {}
    for pu in source:
        prev = entries.get(pu.char_id)
        if prev is None or (pu.phase, pu.level) > (prev.phase, prev.level):
            entries[pu.char_id] = RosterEntry(
                char_id=pu.char_id,
                owned=True,
                phase=pu.phase,
                level=pu.level,
                favor_percent=pu.favor_percent,
                skill_level=pu.main_skill_lvl,
            )
    return UserRoster(restrict_to_owned=True, entries=entries) if entries else None


def simulate_stage_battle(
    stage: StageProfile,
    placements: Sequence[TilePlacementHint],
    *,
    level_json: dict[str, Any] | None = None,
    stage_repo: StageRepository | None = None,
    roster: UserRoster | None = None,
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
    """Run a 0.2s-tick tactical battle simulation with DP economy, deploy order, retreats, redeploy & skill timing."""
    if _schedule is not None:
        schedule = _schedule
    else:
        if level_json is None and stage_repo is not None:
            level_json = stage_repo.load_level_json_for_stage(stage.stage_id)
        schedule = extract_battle_schedule(stage, level_json)

    from src.danger_zone import compute_stage_danger_map, score_enemy_threat_weight

    danger_map = _danger_map if _danger_map is not None else compute_stage_danger_map(stage, level_json)
    if _enemy_threat_cache is None:
        _enemy_threat_cache = {
            en.enemy_id: score_enemy_threat_weight(en) for en in stage.enemies.entries
        }
    _stage_ref_threat = max(3.2, max(_enemy_threat_cache.values(), default=2.0) * 1.35)
    _stage_rows = stage.tiles.rows
    _stage_cols = stage.tiles.cols

    # For official predefined story stages, honor exact fixed E0/E1/E2 level specs automatically!
    if roster is None and stage.is_predefined and stage.predefined_units:
        roster = build_predefined_roster(stage)

    scheduled_count = len(schedule.spawns)
    total_enemies = scheduled_count
    max_lp = max(1, int(stage.max_life_point))
    life_points = max_lp
    dp = float(stage.initial_cost)
    max_dp = float(stage.max_cost)
    dp_rate = 1.0 / max(0.1, float(stage.cost_increase_time))
    char_limit = max(1, int(stage.character_limit))

    grid = stage.tile_grid
    rows = len(grid)
    cols = len(grid[0]) if rows else 0
    hole_set = {
        (r, c)
        for r in range(rows)
        for c in range(cols)
        if grid[r][c].tile_key == "tile_hole"
    }

    # Build ally entities & strictly link every summon/trap to its owning operator
    allies: list[_AllyUnit] = []
    owner_uid_by_rc: dict[tuple[int, int], int] = {}
    owner_uid_by_char: dict[str, int] = {}
    pol_map = retreat_policies or {}
    sk_timing_map = skill_timings or {}
    redep_map = redeploy_targets or {}
    for uid, hint in enumerate(placements):
        unit = _build_ally_unit(uid, hint, stage, roster)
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

    last_spawn_t = schedule.spawns[-1].spawn_time if schedule.spawns else 30.0
    max_t = min(480.0, max(120.0, last_spawn_t + 200.0))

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
        for si in range(next_spawn_idx, scheduled_count):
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
        for si in range(next_spawn_idx, scheduled_count):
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

    def _next_waiting_unit() -> _AllyUnit | None:
        for u in deploy_queue:
            if u.deployed or u.permanently_retired:
                continue
            if u.is_trap and u.trap_stock <= 0:
                continue
            if u.is_token and (u.owner_uid < 0 or not allies[u.owner_uid].deployed):
                continue
            if u.cooldown_left > 0.0:
                continue
            return u
        return None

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
            if not a.is_token:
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

    while t <= max_t and life_points > 0:
        # 1) DP regeneration & redeploy cooldown ticks for all off-field units
        dp = min(max_dp, dp + dp_rate * dt)
        for u in allies:
            if not u.deployed and u.cooldown_left > 0.0:
                u.cooldown_left = max(0.0, u.cooldown_left - dt)
                if u.cooldown_left <= 1e-6:
                    u.cooldown_left = 0.0

        # 2) Spawn scheduled enemies
        while next_spawn_idx < scheduled_count and schedule.spawns[next_spawn_idx].spawn_time <= t + 1e-6:
            sp_ev = schedule.spawns[next_spawn_idx]
            next_spawn_idx += 1
            rt = schedule.routes.get(sp_ev.route_index)
            if rt is None or not rt.steps:
                continue
            s0 = rt.steps[0]
            en = _EnemyUnit(
                eid=next_eid,
                spec=sp_ev.enemy,
                route=rt,
                col=s0.col,
                row=s0.row,
                hp=max(1.0, float(sp_ev.enemy.max_hp)),
                max_hp=max(1.0, float(sp_ev.enemy.max_hp)),
                step_idx=0,
                wait_left=s0.wait_sec,
                aoe_skill_cd=max(4.0, sp_ev.enemy.aoe_skill_cooldown * 0.6) if sp_ev.enemy.aoe_skill_cooldown > 0.0 else 0.0,
                barrier_hp=float(sp_ev.enemy.barrier_hp),
            )
            next_eid += 1
            enemies.append(en)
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

        # (D) Lane-finished DP-funding & Vanguard swap-out retreat when queued operator needs deploy slot or DP
        for _ret_iter in ([] if _script_mode else range(len(allies))):
            waiting_op = _next_waiting_unit()
            if waiting_op is None or waiting_op.is_token:
                break
            need_slot = waiting_op.uses_deploy_limit and (_active_deploy_used() >= char_limit)
            w_cost = waiting_op.current_deploy_cost()
            need_dp = dp < w_cost
            if not (need_slot or need_dp):
                break
            swap_cands: list[tuple[int, float, _AllyUnit, str]] = []
            for a in allies:
                if not a.deployed or a.is_trap or a.is_token or a.retreat_policy == "keep":
                    continue
                on_field = t - a.deployed_at_sec
                lane_done = (on_field >= 4.0) and (not a.blocked_enemy_ids) and _is_unit_lane_finished(a, live_enemies, t)
                if lane_done:
                    # Prefer refunding highest-refund units first (e.g., 100%-refund Charger Vanguards!)
                    swap_cands.append((0, -a.retreat_refund_dp(), a, "담당 라인 종료 · DP 환급"))
                elif a.retreat_policy == "swap_out" and on_field >= 10.0:
                    if need_slot or (not a.blocked_enemy_ids and (dp + a.retreat_refund_dp() >= w_cost or a.retreat_refund_dp() >= 5.0)):
                        swap_cands.append((1, a.deployed_at_sec, a, "배치상한 교대" if need_slot else "코스트 확보 교대"))
                elif (
                    need_slot
                    and a.retreat_policy == "auto"
                    and a.hint.role_tag == "뱅가드"
                    and on_field >= 20.0
                    and not a.blocked_enemy_ids
                ):
                    swap_cands.append((2, a.deployed_at_sec, a, "배치상한 교대"))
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
                        swap_cands.append((3, a.deployed_at_sec, a, "킬뱅 DP 전액 환급"))
            if not swap_cands:
                break
            swap_cands.sort(key=lambda item: (item[0], item[1]))
            _, _, chosen, r_why = swap_cands[0]
            _finish_tactical_retreat(chosen, r_why, allow_retire=True)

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
        for u in ([] if _script_mode else cur_order):
            if u.deployed or u.permanently_retired or u.cooldown_left > 0.0:
                continue
            if u.is_trap and u.trap_stock <= 0:
                continue
            if u.is_token and (u.owner_uid < 0 or not allies[u.owner_uid].deployed):
                continue
            if (not u.is_trap) and (u.hint.row, u.hint.col) in occupied_now:
                continue
            if u.uses_deploy_limit and _active_deploy_used() >= char_limit:
                if not u.is_token:
                    break
                continue
            req_cost = u.current_deploy_cost()
            if dp >= req_cost:
                dp -= req_cost
                u.deployed = True
                if not u.is_trap:
                    occupied_now.add((u.hint.row, u.hint.col))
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
                # Authentic Arknights on-deploy skills (e.g., Texas Alt, Yato Alt, Gravel: sp_cost==0 & duration>0 or fast-redeploy)
                if not u.is_token and not u.is_trap and u.sp_cost <= 0.0 and (u.duration > 0.0 or u.is_fast_redeploy):
                    u.skill_left = u.duration if u.duration > 0.0 else 6.0
                    u.has_cast_skill = True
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
                        if u.relocated_once and u.original_rc != (u.hint.row, u.hint.col):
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
            else:
                # Wait for DP for the next queued operator before spending DP on later units
                if not u.is_token:
                    break

        # 4) Ally tile effects, shields, talent/global regen, SP aura & auto skill activation
        stealth_reveal_cells: set[tuple[int, int]] = set()
        deployed_allies = [a for a in allies if a.deployed]
        global_aura_hps = 0.0
        max_sp_aura = 0.0
        for a in deployed_allies:
            if a.is_trap:
                continue
            if a.global_regen_hps > 0.0:
                global_aura_hps += a.global_regen_hps
            if a.sp_aura_bonus > max_sp_aura:
                max_sp_aura = a.sp_aura_bonus
            if a.can_stealth_reveal:
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        stealth_reveal_cells.add((a.hint.row + dr, a.hint.col + dc))
                for pt in a.base_cells:
                    stealth_reveal_cells.add(pt)

        def _ally_eff_def(al: _AllyUnit) -> float:
            sk_on_al = al.skill_left > 0.0 or al.infinite_on or al.ammo_left > 0
            d_val = (al.active_def if sk_on_al else al.base_def) * al.tile_def_mult
            if al.def_debuff_left > 0.0 and al.def_debuff_pct > 0.0:
                d_val *= max(0.10, 1.0 - al.def_debuff_pct)
            if al.is_mon3tr and al.owner_uid >= 0:
                kal = allies[al.owner_uid]
                if (not kal.deployed) or ((al.hint.row, al.hint.col) not in kal.base_cells):
                    d_val = 0.0
            return d_val

        def _apply_damage_to_ally(
            al: _AllyUnit,
            raw_atk: float,
            dmg_type: str,
            *,
            attacker: _EnemyUnit | None = None,
            cur_t: float = 0.0,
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

            eff_def = 0.0 if dmg_type == "ARTS" else _ally_eff_def(al)
            dmg = _calc_damage(raw_atk, dmg_type, eff_def, al.res)
            # 3) Damage reduction (general + race-specific + active skill) & deterministic dodge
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
                if al.dodge_prob > 0.0:
                    dmg *= max(0.25, 1.0 - al.dodge_prob)

            # 4) Absorb Barrier (e.g., Penance T1 + T2 Arts thorns reflect)
            if al.barrier_hp > 0.0:
                if al.barrier_thorns_atk_scale > 0.0 and attacker is not None and attacker.alive:
                    thorns_dmg = _calc_damage(
                        al.base_atk * al.barrier_thorns_atk_scale,
                        "ARTS",
                        0.0,
                        attacker.spec.magic_resistance,
                    )
                    attacker.hp -= thorns_dmg
                if al.barrier_hp >= dmg:
                    al.barrier_hp -= dmg
                    dmg = 0.0
                else:
                    dmg -= al.barrier_hp
                    al.barrier_hp = 0.0

            al.hp -= dmg

            # 5) Defensive SP recovery (e.g., Mudrock S2, Liskarm, Penance S3)
            if al.sp_type == "INCREASE_WHEN_TAKEN_DAMAGE" and not sk_on_al and al.sp_cost > 0.0:
                al.sp = min(al.sp_cost, al.sp + 1.0)

            # 6) Undying / Lethal survival (e.g., Specter S2, Surtr T2)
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

        for a in deployed_allies:
            if a.is_trap:
                continue
            if a.def_debuff_left > 0.0:
                a.def_debuff_left = max(0.0, a.def_debuff_left - dt)
                if a.def_debuff_left <= 0.0:
                    a.def_debuff_pct = 0.0
            if a.skill_invuln_left > 0.0:
                a.skill_invuln_left = max(0.0, a.skill_invuln_left - dt)
            if a.stun_left > 0.0:
                a.stun_left = max(0.0, a.stun_left - dt)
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

            sk_on_now = (a.skill_left > 0.0) or a.infinite_on or (a.ammo_left > 0)
            # Self-regen + unblocked regen + global aura regen (heals even unhealable ops!) + skill regen
            unblk_hps = a.unblocked_regen_hps if not a.blocked_enemy_ids else 0.0
            sk_hps = a.skill_regen_hps if sk_on_now else 0.0
            total_hps = a.tile_regen_hps + a.self_hps + unblk_hps + global_aura_hps + sk_hps
            if total_hps > 0.0:
                a.hp = min(a.max_hp, a.hp + total_hps * dt)
            if a.tile_hazard_dps > 0.0 and a.skill_invuln_left <= 0.0:
                a.hp -= a.tile_hazard_dps * dt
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

            # Active skill zone DPS (continuous AoE damage around self)
            if sk_on_now and a.skill_zone_dps_ratio > 0.0:
                z_dmg = a.active_atk * a.skill_zone_dps_ratio * dt
                for e in live_enemies:
                    if not e.alive or e.invisible or e.revive_invuln > 0.0:
                        continue
                    if _enemy_in_ally_cells(e, a, a.skill_cells):
                        e.hp -= _calc_damage(z_dmg, a.active_damage_type, e.spec.defense, e.spec.magic_resistance)

            # Skill timer & authentic SP regeneration
            if a.skill_left > 0.0:
                a.skill_left = max(0.0, a.skill_left - dt)
                if a.dp_gen_amount > 0.0 and a.duration > 0.0:
                    dp = min(max_dp, dp + (a.dp_gen_amount / a.duration) * dt)
                if a.skill_left <= 0.0 and a.skill_hp_applied > 0.0:
                    a.max_hp = max(300.0, a.max_hp - a.skill_hp_applied)
                    a.hp = min(a.hp, a.max_hp)
                    a.skill_hp_applied = 0.0
            elif a.ammo_left > 0:
                # Ammo skill stays armed until all rounds are fired (no SP regen while loaded)
                pass
            elif not a.infinite_on and a.sp_cost > 0.0:
                if a.sp_type == "INCREASE_WITH_TIME":
                    a.sp = min(a.sp_cost, a.sp + dt * (1.0 + max_sp_aura))
                if a.sp >= a.sp_cost:
                    # Tactical skill activation timing: DP-gen/infinite immediate; heal/tank/DPS honor `skill_timing`
                    should_cast = False
                    timing = a.skill_timing
                    if _script_mode and a.uid in _script_manual_uids:
                        should_cast = a.uid in _script_skill_fire
                    elif a.dp_gen_amount > 0.0 or a.is_infinite:
                        should_cast = True
                    elif a.is_pure_heal:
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
                                    should_cast = high_in or urgent_in or multi_in or danger_in or (next_spawn_idx >= scheduled_count and len(live_enemies) <= len(in_sk_targets))
                                elif timing == "save_emergency":
                                    ally_low = any(
                                        (not al.is_trap) and (al.hint.row, al.hint.col) in a.skill_cells and al.hp < al.max_hp * 0.55
                                        for al in deployed_allies
                                    )
                                    should_cast = high_in or urgent_in or ally_low or (next_spawn_idx >= scheduled_count and len(live_enemies) <= len(in_sk_targets))
                                else:  # auto: fire on high threat / danger zone / urgent / multi, OR when no bigger threat approaches soon!
                                    should_cast = (
                                        high_in
                                        or danger_in
                                        or urgent_in
                                        or multi_in
                                        or not _high_threat_approaching(a, live_enemies, t, horizon_sec=12.0)
                                    )
                    if should_cast:
                        a.sp = 0.0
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

        def _damage_enemy(en: _EnemyUnit, raw_dmg: float, dmg_type: str) -> None:
            dmg_eff = raw_dmg
            if dmg_type == "PHYSICAL":
                dmg_eff *= float(en.spec.phys_hitrate)
            elif dmg_type == "ARTS":
                dmg_eff *= float(en.spec.arts_hitrate)
            if dmg_type != "TRUE" and en.spec.damage_reduction > 0.0 and en.silenced_left <= 0.0:
                dmg_eff *= max(0.15, 1.0 - float(en.spec.damage_reduction))
            if en.barrier_hp > 0.0:
                if en.barrier_hp >= dmg_eff:
                    en.barrier_hp -= dmg_eff
                    return
                dmg_eff -= en.barrier_hp
                en.barrier_hp = 0.0
            en.hp -= dmg_eff

        # 5) Enemy movement, regen, aura DPS, blocking (block_cost/unblockable/blink/charge) & trap triggers
        for e in live_enemies:
            if e.silenced_left > 0.0:
                e.silenced_left = max(0.0, e.silenced_left - dt)
            if e.slow_left > 0.0:
                e.slow_left = max(0.0, e.slow_left - dt)
            if e.blink_cd > 0.0:
                e.blink_cd = max(0.0, e.blink_cd - dt)
            if e.stun_cd > 0.0:
                e.stun_cd = max(0.0, e.stun_cd - dt)
            if e.revive_invuln > 0.0:
                e.revive_invuln = max(0.0, e.revive_invuln - dt)
                # Smoothly refill Boss HP 0% -> 100% during immobile invulnerable Phase 2 transition
                if e.revive_invuln_total > 0.0:
                    prog = 1.0 - (e.revive_invuln / e.revive_invuln_total)
                    e.hp = max(1.0, min(e.max_hp, e.max_hp * prog))
                if e.revive_invuln <= 0.0:
                    e.hp = e.max_hp
                continue

            # Enemy passive HP regen (attributes.hpRecoveryPerSec)
            if e.spec.hp_recovery_per_sec > 0.0 and e.hp < e.max_hp:
                e.hp = min(e.max_hp, e.hp + e.spec.hp_recovery_per_sec * dt)

            # Enemy periodic aura DPS (e.g., Patriot burning aura, Emperor's Blade)
            if e.spec.aura_dps > 0.0 and e.spec.aura_radius > 0.0 and not e.invisible and e.silenced_left <= 0.0:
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
                        dmg = _calc_damage(a.base_atk, a.damage_type, e.spec.defense, e.spec.magic_resistance)
                        e.hp -= dmg
                        e.slow_left = max(e.slow_left, 3.0)
                        a.deployed = False
                        a.cooldown_left = max(1.0, a.respawn_time)
                        break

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
                    if a_blk_u.is_ranged or a_blk_u.is_trap or a_blk_u.stun_left > 0.0:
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
                    c_dmg_t = "TRUE" if en_obj.spec.deals_true_damage else ("ARTS" if en_obj.spec.deals_arts else "PHYSICAL")
                    _apply_damage_to_ally(
                        a_blk_u,
                        float(en_obj.spec.atk) * float(en_obj.spec.charge_atk_scale),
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

            # Brief ranged firing halt (stops while launching ranged/grenade volleys)
            if e.firing_halt_left > 0.0:
                e.firing_halt_left = max(0.0, e.firing_halt_left - dt)
                continue

            # Move along route steps
            if e.wait_left > 0.0:
                e.wait_left = max(0.0, e.wait_left - dt)
                if e.wait_left <= 0.0:
                    e.invisible = False
                continue

            # Authentic Arknights engine physics: 1.0 moveSpeed = 0.5 tiles/sec (2.0s per tile)
            if e.spec.charge_speed_bonus > 0.0 and e.silenced_left <= 0.0:
                e.charge_time = min(6.0, e.charge_time + dt)
            charge_spd = (
                e.spec.charge_speed_bonus * 0.5 * min(1.0, e.charge_time / 4.0)
                if e.spec.charge_speed_bonus > 0.0
                else 0.0
            )
            speed = (max(0.08, float(e.spec.move_speed) * 0.5) + charge_spd) * (0.55 if e.slow_left > 0.0 else 1.0)
            move_rem = speed * dt
            while move_rem > 1e-6 and e.step_idx < len(e.route.steps) - 1:
                nxt = e.route.steps[e.step_idx + 1]
                if nxt.teleport_jump:
                    e.col = nxt.col
                    e.row = nxt.row
                    e.step_idx += 1
                    e.wait_left = nxt.wait_sec
                    e.invisible = nxt.wait_sec > 0.0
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
                move_rem = max(0.0, move_rem - consumed)
                if reached_nxt:
                    e.step_idx += 1
                    if nxt.wait_sec > 0.0:
                        e.wait_left = nxt.wait_sec
                        break

            # Reached defense goal?
            if e.step_idx >= len(e.route.steps) - 1 and e.wait_left <= 0.0 and e.blocked_by_uid < 0:
                e.alive = False
                e.leaked = True
                leaked += 1
                life_points = max(0, life_points - max(1, e.spec.life_point_reduce))
                events.append(
                    SimEvent(
                        round(t, 1),
                        "LEAK",
                        e.spec.name,
                        (int(round(e.col)), int(round(e.row))),
                        f"방어선 돌파 (남은 HP {life_points}/{max_lp})",
                    )
                )

        # 6) Ally attacks & healing
        for a in deployed_allies:
            if a.is_trap:
                continue
            a.atk_cd = max(0.0, a.atk_cd - dt)
            if a.atk_cd > 0.0:
                continue

            sk_on = (a.skill_left > 0.0) or a.infinite_on or (a.ammo_left > 0)
            # Stunned, invulnerability startup (Mudrock S3 sleep), or Flagbearer stops_attacking
            if a.stun_left > 0.0 or a.skill_invuln_left > 0.0 or (sk_on and a.skill_stops_attacking):
                continue

            ps_trigger = a.is_power_strike and a.sp_cost > 0.0 and a.sp >= a.sp_cost
            use_active = sk_on or ps_trigger
            cur_cells = a.skill_cells if use_active else a.base_cells
            cur_atk = (a.active_atk if use_active else a.base_atk) * a.talent_crit_mult
            cur_bat = a.active_bat if use_active else a.base_bat
            # Dynamic ASPD bonuses: Musha berserk HP-loss ASPD + Reaper on-kill ASPD stacks
            dyn_aspd = 0.0
            if a.berserk_max_aspd > 0.0:
                hp_r = max(a.berserk_min_hp_ratio, min(1.0, a.hp / max(1.0, a.max_hp)))
                span = max(0.05, 1.0 - a.berserk_min_hp_ratio)
                dyn_aspd += a.berserk_max_aspd * ((1.0 - hp_r) / span)
            if a.kill_aspd_stacks > 0 and a.on_kill_aspd_step > 0.0:
                dyn_aspd += a.kill_aspd_stacks * a.on_kill_aspd_step
            if dyn_aspd > 0.0:
                cur_bat = max(0.20, cur_bat / (1.0 + dyn_aspd / 100.0))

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
                # Heal most injured healable allies inside exact range grid (skip unhealable Juggernaut/Musha/Reaper!)
                inj = [
                    al
                    for al in deployed_allies
                    if (not al.is_trap)
                    and (not al.cannot_be_healed_by_allies)
                    and al.hp < al.max_hp
                    and (al.hint.row, al.hint.col) in cur_cells
                ]
                if inj:
                    if a.is_kaltsit:
                        inj.sort(key=lambda al: (0 if (al is a or al.is_mon3tr) else 1, al.hp / al.max_hp))
                    else:
                        inj.sort(key=lambda al: al.hp / al.max_hp)
                    for tgt in inj[:cur_targets]:
                        tgt.hp = min(tgt.max_hp, tgt.hp + cur_atk)
                    a.atk_cd = cur_bat
                    if ps_trigger:
                        a.sp = 0.0
                    elif a.sp_type == "INCREASE_WHEN_ATTACK" and not sk_on and a.sp_cost > 0.0:
                        a.sp = min(a.sp_cost, a.sp + 1.0)
                continue

            # Find valid enemies inside exact range grid (blocker always hits its own blocked enemies;
            # all other allies must cover the enemy's actual hitbox-offset tile!)
            in_range: list[_EnemyUnit] = []
            for e in live_enemies:
                if not e.alive or e.invisible or e.revive_invuln > 0.0:
                    continue
                if a.ground_only and e.spec.motion == "FLY":
                    continue
                if not _enemy_in_ally_cells(e, a, cur_cells):
                    continue
                erc = _enemy_tile_rc(e)
                # Stealth check: unblocked stealth enemies require reveal aura
                if e.spec.is_stealth and e.blocked_by_uid < 0 and erc not in stealth_reveal_cells:
                    continue
                in_range.append(e)

            if not in_range:
                continue

            # Arknights authentic target priority: blocked by self -> air_priority -> enemy taunt -> closest to defense goal
            in_range.sort(
                key=lambda e: (
                    0 if e.blocked_by_uid == a.uid else 1,
                    0 if (a.air_priority and e.spec.motion == "FLY") else 1,
                    -(0 if e.revived_once else int(e.spec.taunt_level)),
                    e.remaining_steps,
                )
            )
            hits_n = a.hit_count if use_active else 1
            hit_targets = in_range[:cur_targets]
            for tgt in hit_targets:
                eff_atk = cur_atk * (a.tile_air_atk_mult if tgt.spec.motion == "FLY" else 1.0)
                # Lord ranged basic attack penalty (80% ATK when not blocking target & skill inactive)
                if a.lord_ranged_penalty and not use_active and tgt.blocked_by_uid != a.uid:
                    eff_atk *= 0.80

                # Apply enemy refraction (+RES unless silenced), talent DEF/RES ignore & active skill DEF/RES shred
                eff_e_def = max(0.0, float(tgt.spec.defense) - a.talent_def_ignore_flat)
                refrac = float(tgt.spec.refraction_res) if tgt.silenced_left <= 0.0 else 0.0
                eff_e_res = min(95.0, max(0.0, float(tgt.spec.magic_resistance) + refrac - a.talent_res_ignore_flat))
                if use_active:
                    if a.skill_def_shred_flat > 0.0 or a.skill_def_shred_pct > 0.0:
                        eff_e_def = max(0.0, (eff_e_def - a.skill_def_shred_flat) * (1.0 - a.skill_def_shred_pct))
                    if a.skill_res_shred_flat > 0.0 or a.skill_res_shred_pct > 0.0:
                        eff_e_res = max(0.0, (eff_e_res - a.skill_res_shred_flat) * (1.0 - a.skill_res_shred_pct))

                dmg = _calc_damage(eff_atk, cur_dmg_t, eff_e_def, eff_e_res) * hits_n
                was_alive = tgt.hp > 0.0
                _damage_enemy(tgt, dmg, cur_dmg_t)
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
                # Shift specialist instant pit-kill check for light enemies next to a hole
                if a.can_shift and tgt.spec.motion != "FLY" and tgt.spec.mass_level <= 2 and hole_set:
                    tr_i, tc_i = int(round(tgt.row)), int(round(tgt.col))
                    if any(abs(tr_i - hr) + abs(tc_i - hc) <= 1 for hr, hc in hole_set):
                        tgt.hp = 0.0
                        if len(events) < 40:
                            events.append(
                                SimEvent(round(t, 1), "PIT_KILL", a.label, (tc_i, tr_i), f"{tgt.spec.name} 구멍 낙사")
                            )

            # Trait flat lifesteal on attack (Musha +70 HP/attack, Reaper +50 HP per enemy hit up to block_cnt)
            if a.lifesteal_flat_per_hit > 0.0 and hit_targets:
                heal_hits = min(len(hit_targets), a.lifesteal_max_targets)
                a.hp = min(a.max_hp, a.hp + a.lifesteal_flat_per_hit * heal_hits)

            if a.is_hybrid_heal:
                # Hybrid damage+heal (e.g., Incantation Medic / Guardian) heals lowest-HP healable ally in range
                inj = [
                    al
                    for al in deployed_allies
                    if (not al.is_trap)
                    and (not al.cannot_be_healed_by_allies)
                    and al.hp < al.max_hp
                    and (al.hint.row, al.hint.col) in cur_cells
                ]
                if inj:
                    inj.sort(key=lambda al: al.hp / al.max_hp)
                    inj[0].hp = min(inj[0].max_hp, inj[0].hp + cur_atk * 0.5)

            a.atk_cd = cur_bat
            if a.ammo_left > 0:
                a.ammo_left -= 1
                if a.ammo_left <= 0 and a.skill_hp_applied > 0.0:
                    a.max_hp = max(300.0, a.max_hp - a.skill_hp_applied)
                    a.hp = min(a.hp, a.max_hp)
                    a.skill_hp_applied = 0.0
            elif ps_trigger:
                a.sp = 0.0
                a.has_cast_skill = True
                # Power Strike instant self-heal / barrier (e.g., Mudrock S2 heals 30% max HP on every spin!)
                if a.skill_cast_heal_ratio > 0.0:
                    a.hp = min(a.max_hp, a.hp + a.max_hp * a.skill_cast_heal_ratio)
                if a.skill_cast_barrier_ratio > 0.0:
                    cap_b = a.max_hp * max(a.barrier_max_ratio, a.skill_cast_barrier_ratio, 3.0)
                    a.barrier_hp = min(cap_b, a.barrier_hp + a.max_hp * a.skill_cast_barrier_ratio)
            elif a.sp_type == "INCREASE_WHEN_ATTACK" and not sk_on and a.sp_cost > 0.0:
                a.sp = min(a.sp_cost, a.sp + 1.0)

        # 7) Process enemy deaths, Phase 2 revives & death explosions
        for e in live_enemies:
            if not e.alive or e.hp > 0.0:
                continue
            if e.spec.has_phase_revive and not e.revived_once:
                e.revived_once = True
                # Release blocker during invulnerable Phase 2 transition (authentic Arknights)
                if e.blocked_by_uid >= 0:
                    blk_u = allies[e.blocked_by_uid]
                    if e.eid in blk_u.blocked_enemy_ids:
                        blk_u.blocked_enemy_ids.remove(e.eid)
                    e.blocked_by_uid = -1
                rev_dur = max(3.0, float(e.spec.phase_revive_duration or 5.0))
                e.revive_invuln = rev_dur
                e.revive_invuln_total = rev_dur
                e.hp = max(1.0, e.max_hp * 0.01)
                events.append(
                    SimEvent(
                        round(t, 1),
                        "REVIVE",
                        e.spec.name,
                        (int(round(e.col)), int(round(e.row))),
                        f"2페이즈 전환 (무적·부동 {rev_dur:.0f}s)",
                    )
                )
                continue
            e.alive = False
            killed += 1
            if e.blocked_by_uid >= 0:
                blk_u = allies[e.blocked_by_uid]
                if e.eid in blk_u.blocked_enemy_ids:
                    blk_u.blocked_enemy_ids.remove(e.eid)
                e.blocked_by_uid = -1
            if e.spec.level_type == "BOSS":
                events.append(
                    SimEvent(round(t, 1), "BOSS_KILL", e.spec.name, (int(round(e.col)), int(round(e.row))), "보스 처치")
                )
            # Exact death explosion (boom.atk_scale / Originium spider) unless silenced
            boom_scale = float(e.spec.death_boom_atk_scale)
            if boom_scale <= 0.0 and "사망효과" in e.spec.gimmick_tags:
                boom_scale = 2.2
            if boom_scale > 0.0 and e.silenced_left <= 0.0:
                b_rad = max(1.0, float(e.spec.death_boom_radius or 1.45)) + 0.1
                for al in deployed_allies:
                    if (not al.is_trap) and math.hypot(al.hint.col - e.col, al.hint.row - e.row) <= b_rad:
                        _apply_damage_to_ally(al, e.spec.atk * boom_scale, "ARTS", attacker=e, cur_t=t)

            # Death-split / summon on death (e.g., Split Slugs, Dublinn, Mutated Spiders) unless silenced
            if e.spec.death_spawn_count > 0 and not e.is_spawned_child and e.silenced_left <= 0.0:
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
                    enemies.append(
                        _EnemyUnit(
                            eid=next_eid,
                            spec=child_spec,
                            route=e.route,
                            col=e.col,
                            row=e.row,
                            hp=child_spec.max_hp,
                            max_hp=child_spec.max_hp,
                            step_idx=e.step_idx,
                            is_spawned_child=True,
                        )
                    )
                    next_eid += 1
                    total_enemies += 1

        # 8) Enemy attacks: melee vs ranged, splash AoE, DEF-down debuff, HP enrage & periodic AoE skills
        active_blasts = [(exp_t, b) for exp_t, b in active_blasts if exp_t > t]

        for e in live_enemies:
            if not e.alive or e.invisible or e.revive_invuln > 0.0:
                continue
            if e.spec.apply_way == "NONE" and e.spec.aoe_skill_radius <= 0.0:
                continue

            # Effective enemy ATK (HP-threshold enrage + Phase 2 revive bonus)
            eff_e_atk = float(e.spec.atk)
            if e.spec.enrage_hp_ratio > 0.0 and (e.hp / max(1.0, e.max_hp)) <= e.spec.enrage_hp_ratio:
                eff_e_atk *= 1.0 + e.spec.enrage_atk_bonus
            if e.revived_once:
                eff_e_atk *= 1.0 + float(e.spec.phase_revive_atk_bonus or 0.25)
            e_dmg_t = "TRUE" if e.spec.deals_true_damage else ("ARTS" if e.spec.deals_arts else "PHYSICAL")

            # (8a) Periodic Boss / Elite AoE Skills (e.g. FrostNova ArcticBlast, W C4)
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
                            _apply_damage_to_ally(al, sk_atk, e_dmg_t, attacker=e, cur_t=t)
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

            # (8b) Standard attack cycle (blocked -> melee single; unblocked RANGED/ALL -> ranged + splash AoE)
            e.atk_cd = max(0.0, e.atk_cd - dt)
            if e.atk_cd > 0.0:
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
                    and (not al.tile_camouflage)
                    and math.hypot(al.hint.col - e.col, al.hint.row - e.row) <= r_rad
                ]
                if cands:
                    # Arknights aggro: highest taunt -> most recently deployed! (supports multi-target enemies!)
                    cands.sort(key=lambda al: (al.taunt, al.deploy_order), reverse=True)
                    target_allies = cands[: max(1, int(e.spec.multi_target_count))]
                    is_ranged_shot = True

            if target_allies:
                primary_ally = target_allies[0]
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
                        _apply_damage_to_ally(al, eff_e_atk, e_dmg_t, attacker=e, cur_t=t)
                        if e.spec.splash_def_down_pct > 0.0:
                            al.def_debuff_pct = max(al.def_debuff_pct, e.spec.splash_def_down_pct)
                            al.def_debuff_left = max(al.def_debuff_left, 5.0)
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
                        _apply_damage_to_ally(tgt_al, eff_e_atk, e_dmg_t, attacker=e, cur_t=t)
                        if apply_stun:
                            tgt_al.stun_left = max(tgt_al.stun_left, float(e.spec.stun_on_hit_sec))
                    if apply_stun:
                        e.stun_cd = max(4.0, float(e.spec.stun_skill_cooldown or 8.0))

                e.atk_cd = max(0.4, float(e.spec.base_attack_time))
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

        # Stop early once all enemies have spawned and been resolved
        if next_spawn_idx >= scheduled_count and all(not e.alive for e in enemies):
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
    eff_roster = roster
    if eff_roster is None and stage.is_predefined and stage.predefined_units:
        eff_roster = build_predefined_roster(stage)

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
        return create_manual_placement_hint(
            stage,
            old_h.loadout,
            nr,
            nc,
            ndir,
            roster=eff_roster,
            reason=reason,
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

        # (2a) Try completely distinct full-board alternative formations (forward spawn-cut & midfield crossfire)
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
                if h_op.role_tag == "힐러":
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
