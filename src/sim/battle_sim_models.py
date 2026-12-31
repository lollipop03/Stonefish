"""Shared dataclasses, physics constants, geometry, and scoring helpers for `battle_sim`."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from src.ml.active_learner import TilePlacementHint
from src.sim.stage import StageEnemyEntry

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
    is_checkpoint: bool = False


@dataclass(frozen=True)
class SimRoute:
    motion_mode: str  # "WALK" | "FLY"
    steps: tuple[SimRouteStep, ...]
    cum_dist_from_end: tuple[float, ...] = ()
    ends_at_defense_goal: bool = True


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
    char_hp_add: float = 0.0
    char_atk_add: float = 0.0
    char_def_add: float = 0.0
    char_respawn_mul: float = 1.0
    char_respawn_add: float = 0.0
    forbid_locations: frozenset[tuple[int, int]] = frozenset()  # top-down (row, col)
    excluded_char_ids: frozenset[str] = frozenset()
    excluded_professions: frozenset[str] = frozenset()
    char_cost_rules: tuple[tuple[str, str, float], ...] = ()  # (prof_mask, buildable_mask, scale)
    char_cost_add_rules: tuple[tuple[str, str, float], ...] = ()  # (prof_mask, buildable_mask, delta)
    char_block_rules: tuple[tuple[str, str, int], ...] = ()  # (prof_mask, buildable_mask, delta)
    char_skill_cd_rules: tuple[tuple[str, str, str, float], ...] = ()  # (prof_mask, buildable_mask, char_filter, scale)
    char_attr_mul_rules: tuple[tuple[str, str, str, str, float], ...] = ()  # (prof_mask, buildable_mask, char_filter, attr, mul)
    char_attr_add_rules: tuple[tuple[str, str, str, str, float], ...] = ()  # (prof_mask, buildable_mask, char_filter, attr, add)
    global_squad_num_limit: int | None = None
    token_cnt_deltas: tuple[tuple[str, int], ...] = ()  # (trap_or_token_id, delta)
    ally_sp_recovery_mul: float = 1.0
    deploy_damage_ratio: float = 0.0
    enemy_mul: dict[str, dict[str, float]] = field(default_factory=dict)  # enemy_id ("" = all) -> attr -> mul
    enemy_add: dict[str, dict[str, float]] = field(default_factory=dict)  # enemy_id ("" = all) -> attr -> add
    enemy_range_mul: dict[str, float] = field(default_factory=dict)
    enemy_weight_add: dict[str, int] = field(default_factory=dict)
    enemy_skill_cd_mul: dict[str, float] = field(default_factory=dict)
    enemy_skill_init_cd_mul: dict[str, float] = field(default_factory=dict)
    enemy_boom_mul: float = 1.0
    enemy_bb_add: dict[str, dict[str, float]] = field(default_factory=dict)  # enemy_id ("" = all) -> field -> add
    enemy_bb_mul: dict[str, dict[str, float]] = field(default_factory=dict)  # enemy_id ("" = all) -> field -> mul
    enemy_replace: dict[str, str] = field(default_factory=dict)  # src_enemy_id -> dst_enemy_id
    enemy_dynamic_abilities: dict[str, tuple[str, ...]] = field(default_factory=dict)  # enemy_id ("" = all) -> ability keys
    enemy_skill_radius_mul: dict[str, float] = field(default_factory=dict)
    # Wave g6 stage environment modifiers (`env_system_new` / `env_gbuff_new` / `cbuff_max_cost`)
    avalanche_env: bool = False
    avalanche_enemy_dmg: float = 5000.0
    avalanche_char_dmg_fail: float = 5000.0
    avalanche_char_dmg_ok: float = 750.0
    avalanche_stun_sec: float = 10.0
    avalanche_char_sp: float = 3.0
    steam_env: bool = False
    steam_ally_dmg_res: float = 0.75
    steam_pink_ally_dps: float = 0.0
    steam_pink_ep: float = 350.0
    steam_pink_enemy_dmg_scale: float = 1.5
    carnival_env: bool = False
    fountain_env: bool = False
    audio_phases: tuple[tuple[int, float], ...] = ()
    # Wave g12 event environment modifiers
    prism_env: bool = False  # act35side / act1break env_017_act35side
    prism_enemy_aspd_debuff: float = -60.0
    babel_env: bool = False  # act33side env_012_act33side
    babel_stun_sec: float = 10.0
    mujica_light_env: bool = False  # act45side env_034_act45side_light
    mujica_light_duration: float = 75.0
    mujica_ally_aspd_buff: float = 0.0
    mujica_enemy_aspd_buff: float = 0.0
    mujica_enemy_ms_buff: float = 0.0
    print_env: bool = False  # act49side env_037_act49side_print_manager
    print_init_cd: float = 25.0
    print_cd: float = 40.0
    print_enemy_dmg: float = 3000.0
    print_ally_dmg: float = 1000.0
    forest_env: bool = False  # act41side env_026_act41side
    theater_env: bool = False  # act43side env_031_act43side
    theater_speed_scale: float = 0.1
    fate_env: bool = False
    fate_init_score: float = 0.0
    fate_total_score: float = 200.0
    fate_duration: float = 35.0
    fate_respawn_mult: float = 0.1
    fate_sp_bonus: float = 100.0
    fate_cost_delta: float = -99.0
    sleep_env: bool = False
    enemy_cancelable_def_buff: float = 0.0
    main16_env: bool = False
    farm_pollute_env: bool = False
    farm_regen_hps: float = 50.0
    farm_blight_dps: float = 20.0
    farm_init_polluted: tuple[tuple[int, int], ...] = ()
    dynamic_max_cost_init: float = 0.0
    dynamic_max_cost_ceil: float = 0.0
    # Wave g9 stage environment & tile blackboard rune modifiers
    night_map_env: bool = False
    magic_circuit_env: bool = False
    magic_circuit_out_sp_ratio: float = -0.5
    magic_circuit_in_sp_ratio: float = 0.5
    tile_bb_mul: dict[str, dict[str, float]] = field(default_factory=dict)
    tile_bb_add: dict[str, dict[str, float]] = field(default_factory=dict)
    tile_bb_assign: dict[str, dict[str, float]] = field(default_factory=dict)
    tile_bb_loc_mul: dict[tuple[int, int], dict[str, float]] = field(default_factory=dict)
    tile_bb_loc_add: dict[tuple[int, int], dict[str, float]] = field(default_factory=dict)
    tile_bb_loc_assign: dict[tuple[int, int], dict[str, float]] = field(default_factory=dict)
    # Authentic `globalBuffs` (toxic mist `periodic_damage`, DP-on-kill `kill_to_add_cost`)
    global_periodic_true_dps: float = 0.0
    global_kill_dp_gain: float = 0.0
    disable_natural_dp: bool = False
    enabled_hidden_groups: frozenset[str] = frozenset()
    disabled_hidden_groups: frozenset[str] = frozenset()
    predef_enable_overrides: dict[str, bool] = field(default_factory=dict)
    # Automatically populated by `_parse_stage_runes` (SSOT: no separate manual list!)
    unhandled_runes: tuple[str, ...] = ()
    soft_unhandled_runes: tuple[str, ...] = ()
    stub_runes: tuple[str, ...] = ()


@dataclass(frozen=True)
class StageBattleSchedule:
    routes: dict[int, SimRoute]
    spawns: list[SimSpawnEvent]
    waves: tuple[SimWaveSpec, ...] = ()
    runes: StageRuneModifiers = field(default_factory=StageRuneModifiers)
    predef_unlock_times: dict[str, float] = field(default_factory=dict)
    predef_unlock_wave: dict[str, tuple[int, float]] = field(default_factory=dict)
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
    uid: int = -1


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
    shape: str = "circle"  # "circle" | "diamond" | "square"
    id: int = 0
    progress: float = 0.0
    dur: float = 0.8


@dataclass(frozen=True)
class SimFrameProjectile:
    from_col: float
    from_row: float
    from_z: float
    to_col: float
    to_row: float
    to_z: float
    progress: float
    kind: str
    skill_boost: bool = False
    id: int = 0
    dur: float = 0.40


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
    projectiles: tuple[SimFrameProjectile, ...] = ()
    cooldowns: tuple[tuple[str, float], ...] = ()
    # Dynamic per-frame Danger Zone cells: (row, col, threat_norm, exposure_norm)
    danger_cells: tuple[tuple[int, int, float, float], ...] = ()


@dataclass(frozen=True)
class BattleSimResult:
    """Complete outcome, timeline diagnostics, and 3D playback frames of one stage simulation."""

    stage_id: str
    stage_code: str
    cleared: bool
    stars: int  # 3 = full LP (life_points == max_lp), 2 = cleared with LP loss (0 < LP < max_lp), 0 = failed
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
    # Continuous partial-damage progress for unkilled/leaked enemies (higher when surviving/leaked HP is lower)
    unkilled_damage_progress: float = 0.0
    boss_damage_progress: float = 0.0


def _calc_damage(atk: float, dmg_type: str, target_def: float, target_res: float) -> float:
    if dmg_type == "TRUE":
        return max(0.0, atk)
    if dmg_type == "ARTS":
        return max(atk * 0.05, atk * (1.0 - min(95.0, max(0.0, target_res)) / 100.0))
    return max(atk * 0.05, atk - max(0.0, target_def))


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
        eff_kills = float(res.enemies_killed) + max(0.0, float(res.unkilled_damage_progress))
        kill_ratio = min(1.0, eff_kills / max(1, int(res.total_enemies)))
        boss_bonus = min(12.0, 5.0 * max(0.0, float(res.boss_damage_progress)))
        return round(max(0.0, 40.0 * kill_ratio + boss_bonus - 4.0 * res.leaked_count - 2.0 * res.ally_deaths), 2)
    base_grade = {3: 100.0, 2: 78.0, 1: 60.0}.get(int(res.stars), 50.0)
    spd_bonus = compute_clear_speed_bonus(res, last_spawn_t)
    return round(base_grade + spd_bonus + 0.5 * res.life_points_left - 2.0 * res.ally_deaths, 2)


def _sim_objective(
    res: BattleSimResult,
    last_spawn_t: float = 0.0,
) -> tuple[int, int, int, int, float, float, int, float, float]:
    """Lexicographic maximization objective: 3* clear -> 0 leaks -> LP -> boss/enemy HP damage progress -> 0 deaths -> speed."""
    spd = compute_clear_speed_bonus(res, last_spawn_t)
    eff_kills = round(float(res.enemies_killed) + max(0.0, float(res.unkilled_damage_progress)), 4)
    boss_prog = round(max(0.0, float(res.boss_damage_progress)), 4)
    return (
        1 if res.cleared else 0,
        int(res.stars),
        -int(res.leaked_count),
        int(res.life_points_left),
        boss_prog,
        eff_kills,
        -int(res.ally_deaths),
        spd,
        -float(res.duration_sec),
    )


