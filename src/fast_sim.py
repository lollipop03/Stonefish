"""Zero-dependency ctypes bridge to the C++17 tactical rollout simulator (`src/fast_sim.cpp`, v3).

Provides BOTH:
  - `PackedStageSim.run_packed(...)`: legacy single-call open-loop deployment simulator.
  - `InteractiveSimSession`: stateful, event-driven real-time simulator exposing native
    `deploy`, `retreat` (50% / 100% Charger DP refund + `respawn_time` cooldown),
    `redeploy` (1.0x -> 1.5x -> 2.0x cost scaling), manual `activate_skill`,
    event-waking `advance`, `run_to_end` (`HOLD`), and zero-malloc `fill_obs`.
"""

from __future__ import annotations

import ctypes
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.battle_sim import (
    CAMOUFLAGE_TILE_KEYS,
    HAZARD_TILE_KEYS,
    StageBattleSchedule,
    StageHelperSpec,
    estimate_schedule_horizon,
    extract_battle_schedule,
    extract_stage_helper_specs,
)
from src.config import FAST_SIM_SO, PROJECT_ROOT
from src.loadout import OperatorLoadout
from src.placement import TilePlacementHint
from src.roster import UserRoster, resolve_operator_spec
from src.stage import StageProfile

FAST_SIM_CPP = PROJECT_ROOT / "src" / "fast_sim.cpp"

# Skill trigger encodings (must match src/fast_sim.cpp)
TRIGGER_AUTO_OR_PASSIVE = 0  # S0, PASSIVE, or AUTO -> 0 manual clicks
TRIGGER_MANUAL_INFINITE = 1  # MANUAL + infinite duration -> 1 click total
TRIGGER_MANUAL_TIMED = 2     # MANUAL timed/instant -> +1 click per cast

# rt_advance event wakeup bits (must match src/fast_sim.cpp)
EV_DONE = 1 << 0
EV_LEAK = 1 << 1
EV_ALLY_DEATH = 1 << 2
EV_LOW_HP = 1 << 3
EV_DP_UNLOCK = 1 << 4
EV_SKILL_READY = 1 << 5
EV_REDEPLOY_READY = 1 << 6
EV_NEAR_GOAL = 1 << 7

_NO_HAZARD_SUBSET = frozenset(
    ("tile_corrosion", "tile_corrosion_2", "tile_defbreak", "tile_mire", "tile_quicksand")
)


class CRouteStep(ctypes.Structure):
    _fields_ = [
        ("col", ctypes.c_float),
        ("row", ctypes.c_float),
        ("wait_sec", ctypes.c_float),
        ("teleport_jump", ctypes.c_int32),
    ]


class CRouteMeta(ctypes.Structure):
    _fields_ = [
        ("offset", ctypes.c_int32),
        ("length", ctypes.c_int32),
        ("is_fly", ctypes.c_int32),
    ]


class CSpawnSpec(ctypes.Structure):
    _fields_ = [
        ("spawn_time", ctypes.c_float),
        ("route_idx", ctypes.c_int32),
        ("type_slot", ctypes.c_int32),
        ("max_hp", ctypes.c_float),
        ("atk", ctypes.c_float),
        ("defense", ctypes.c_float),
        ("res", ctypes.c_float),
        ("move_speed", ctypes.c_float),
        ("attack_interval", ctypes.c_float),
        ("range_radius", ctypes.c_float),
        ("block_cost", ctypes.c_int32),
        ("lp_reduce", ctypes.c_int32),
        ("dmg_type", ctypes.c_int32),
        ("is_aerial", ctypes.c_int32),
        ("is_stealth", ctypes.c_int32),
        ("is_ranged", ctypes.c_int32),
        ("has_revive", ctypes.c_int32),
        ("revive_hp_ratio", ctypes.c_float),
        ("revive_invuln", ctypes.c_float),
        ("splash_radius", ctypes.c_float),
        ("hp_regen", ctypes.c_float),
        ("death_spawn_count", ctypes.c_int32),
        ("death_boom_atk_scale", ctypes.c_float),
        ("death_boom_radius", ctypes.c_float),
        ("wave_idx", ctypes.c_int32),
        ("rel_spawn_time", ctypes.c_float),
        ("wave_pre_delay", ctypes.c_float),
        ("wave_post_delay", ctypes.c_float),
        ("wave_max_wait", ctypes.c_float),
        ("multi_target_count", ctypes.c_int32),
        ("hit_count", ctypes.c_int32),
        ("def_ignore_pct", ctypes.c_float),
        ("res_ignore_flat", ctypes.c_float),
    ]


class CAllySpec(ctypes.Structure):
    _fields_ = [
        ("row", ctypes.c_int32),
        ("col", ctypes.c_int32),
        ("cost", ctypes.c_float),
        ("max_hp", ctypes.c_float),
        ("defense", ctypes.c_float),
        ("skill_defense", ctypes.c_float),
        ("res", ctypes.c_float),
        ("skill_res", ctypes.c_float),
        ("block_cnt", ctypes.c_int32),
        ("skill_block_cnt", ctypes.c_int32),
        ("base_atk", ctypes.c_float),
        ("base_hits", ctypes.c_int32),
        ("base_interval", ctypes.c_float),
        ("base_targets", ctypes.c_int32),
        ("base_dmg_type", ctypes.c_int32),
        ("base_splash", ctypes.c_float),
        ("skill_atk", ctypes.c_float),
        ("skill_hits", ctypes.c_int32),
        ("skill_interval", ctypes.c_float),
        ("skill_targets", ctypes.c_int32),
        ("skill_dmg_type", ctypes.c_int32),
        ("skill_splash", ctypes.c_float),
        ("sp_cost", ctypes.c_float),
        ("init_sp", ctypes.c_float),
        ("sp_mode", ctypes.c_int32),
        ("skill_trigger", ctypes.c_int32),
        ("skill_duration", ctypes.c_float),
        ("skill_dp_gain", ctypes.c_float),
        ("hp_regen", ctypes.c_float),
        ("skill_hp_regen", ctypes.c_float),
        ("respawn_time", ctypes.c_float),
        ("retreat_refund_ratio", ctypes.c_float),
        ("dp_on_kill", ctypes.c_float),
        ("dp_on_hit", ctypes.c_float),
        ("can_hit_air", ctypes.c_int32),
        ("air_priority", ctypes.c_int32),
        ("is_heal", ctypes.c_int32),
        ("skill_is_heal", ctypes.c_int32),
        ("reveals_stealth", ctypes.c_int32),
        ("is_fast_redeploy", ctypes.c_int32),
        ("cannot_be_healed", ctypes.c_int32),
        ("no_redeploy_cost_inc", ctypes.c_int32),
        ("uses_deploy_limit", ctypes.c_int32),
        ("base_range_offset", ctypes.c_int32),
        ("base_range_len", ctypes.c_int32),
        ("skill_range_offset", ctypes.c_int32),
        ("skill_range_len", ctypes.c_int32),
        ("taunt_level", ctypes.c_int32),
        ("dmg_reduction", ctypes.c_float),
        ("skill_dmg_reduction", ctypes.c_float),
        ("dodge_prob", ctypes.c_float),
        ("innate_stealth", ctypes.c_int32),
        ("skill_stealth", ctypes.c_int32),
        ("global_regen_hps", ctypes.c_float),
    ]


class CStageConfig(ctypes.Structure):
    _fields_ = [
        ("rows", ctypes.c_int32),
        ("cols", ctypes.c_int32),
        ("max_lp", ctypes.c_int32),
        ("char_limit", ctypes.c_int32),
        ("initial_dp", ctypes.c_float),
        ("max_dp", ctypes.c_float),
        ("dp_rate", ctypes.c_float),
        ("dt", ctypes.c_float),
        ("max_time", ctypes.c_float),
        ("global_kill_dp", ctypes.c_float),
    ]


class CSimResult(ctypes.Structure):
    _fields_ = [
        ("cleared", ctypes.c_int32),
        ("stars", ctypes.c_int32),
        ("life_points_left", ctypes.c_int32),
        ("max_life_points", ctypes.c_int32),
        ("enemies_killed", ctypes.c_int32),
        ("total_enemies", ctypes.c_int32),
        ("leaked_count", ctypes.c_int32),
        ("ally_deaths", ctypes.c_int32),
        ("manual_skill_casts", ctypes.c_int32),
        ("deployed_count", ctypes.c_int32),
        ("unique_deployed_count", ctypes.c_int32),
        ("retreat_count", ctypes.c_int32),
        ("redeploy_count", ctypes.c_int32),
        ("save_retreat_count", ctypes.c_int32),
        ("duration_sec", ctypes.c_float),
        ("damage_ratio", ctypes.c_float),
        ("total_dp_spent", ctypes.c_float),
        ("min_ally_hp_ratio", ctypes.c_float),
        ("peak_dp_wait_sec", ctypes.c_float),
    ]


class CStepDelta(ctypes.Structure):
    _fields_ = [
        ("event_mask", ctypes.c_int32),
        ("delta_kills", ctypes.c_int32),
        ("delta_leaks", ctypes.c_int32),
        ("delta_deaths", ctypes.c_int32),
        ("delta_damage_ratio", ctypes.c_float),
        ("elapsed_sec", ctypes.c_float),
        ("cur_time", ctypes.c_float),
        ("cur_dp", ctypes.c_float),
    ]


class CFailDiag(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_int32),
        ("route_idx", ctypes.c_int32),
        ("ally_u", ctypes.c_int32),
        ("row", ctypes.c_int32),
        ("col", ctypes.c_int32),
        ("enemy_fly", ctypes.c_int32),
        ("enemy_stealth", ctypes.c_int32),
        ("fail_time", ctypes.c_float),
        ("enemy_def", ctypes.c_float),
        ("enemy_res", ctypes.c_float),
        ("enemy_hp_rem", ctypes.c_float),
        ("enemy_max_hp", ctypes.c_float),
    ]


@dataclass(frozen=True)
class FailDiag:
    kind: int = 0              # 0=none, 1=first leak, 2=first ally death
    route_idx: int = -1        # packed C++ route index (map via packed_sim.packed_route_keys)
    ally_u: int = -1
    row: int = -1
    col: int = -1
    enemy_fly: bool = False
    enemy_stealth: bool = False
    fail_time: float = -1.0
    enemy_def: float = 0.0
    enemy_res: float = 0.0
    enemy_hp_rem: float = 0.0
    enemy_max_hp: float = 0.0


@dataclass(frozen=True)
class FastSimOutcome:
    cleared: bool
    stars: int
    life_points_left: int
    max_life_points: int
    enemies_killed: int
    total_enemies: int
    leaked_count: int
    ally_deaths: int
    manual_skill_casts: int
    deployed_count: int
    unique_deployed_count: int
    retreat_count: int
    redeploy_count: int
    save_retreat_count: int
    duration_sec: float
    damage_ratio: float
    total_dp_spent: float
    min_ally_hp_ratio: float
    peak_dp_wait_sec: float


def _result_to_outcome(res: CSimResult) -> FastSimOutcome:
    return FastSimOutcome(
        cleared=bool(res.cleared),
        stars=int(res.stars),
        life_points_left=int(res.life_points_left),
        max_life_points=int(res.max_life_points),
        enemies_killed=int(res.enemies_killed),
        total_enemies=int(res.total_enemies),
        leaked_count=int(res.leaked_count),
        ally_deaths=int(res.ally_deaths),
        manual_skill_casts=int(res.manual_skill_casts),
        deployed_count=int(res.deployed_count),
        unique_deployed_count=int(res.unique_deployed_count),
        retreat_count=int(res.retreat_count),
        redeploy_count=int(res.redeploy_count),
        save_retreat_count=int(res.save_retreat_count),
        duration_sec=float(res.duration_sec),
        damage_ratio=float(res.damage_ratio),
        total_dp_spent=float(res.total_dp_spent),
        min_ally_hp_ratio=float(res.min_ally_hp_ratio),
        peak_dp_wait_sec=float(res.peak_dp_wait_sec),
    )


_LIB_CACHE: ctypes.CDLL | None = None
_LIB_MTIME: float = 0.0


def compile_fast_sim(force: bool = False, out_path: Path = FAST_SIM_SO) -> Path:
    """Compile `src/fast_sim.cpp` into a native shared library using `g++ -O3 -march=native`."""
    global _LIB_CACHE, _LIB_MTIME
    if not FAST_SIM_CPP.exists():
        raise FileNotFoundError(f"C++ simulator source missing: {FAST_SIM_CPP}")
    if (
        not force
        and out_path.exists()
        and out_path.stat().st_mtime >= FAST_SIM_CPP.stat().st_mtime
    ):
        return out_path
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        raise RuntimeError("No C++ compiler (g++ / clang++) found on PATH.")
    cmd = [
        compiler,
        "-std=c++17",
        "-O3",
        "-march=native",
        "-Wall",
        "-Wextra",
        "-fno-exceptions",
        "-fno-rtti",
        "-shared",
        "-fPIC",
        str(FAST_SIM_CPP),
        "-o",
        str(out_path),
    ]
    subprocess.run(cmd, check=True)
    _LIB_CACHE = None
    _LIB_MTIME = 0.0
    return out_path


def load_fast_sim_lib(auto_build: bool = False) -> ctypes.CDLL | None:
    """Load `libstonefish_sim.so` if available, rebuilding if stale when `auto_build=True`."""
    global _LIB_CACHE, _LIB_MTIME
    stale = (
        not FAST_SIM_SO.exists()
        or (FAST_SIM_CPP.exists() and FAST_SIM_SO.stat().st_mtime < FAST_SIM_CPP.stat().st_mtime)
    )
    if stale:
        if not auto_build:
            return None
        try:
            compile_fast_sim(force=True)
        except Exception:
            return None
    cur_mtime = FAST_SIM_SO.stat().st_mtime
    if _LIB_CACHE is not None and cur_mtime == _LIB_MTIME:
        return _LIB_CACHE

    lib = ctypes.CDLL(str(FAST_SIM_SO))
    c_fp = ctypes.POINTER(ctypes.c_float)
    c_ip = ctypes.POINTER(ctypes.c_int32)
    c_u8p = ctypes.POINTER(ctypes.c_uint8)
    c_vp = ctypes.c_void_p

    lib.simulate_battle.argtypes = [
        ctypes.POINTER(CStageConfig),
        ctypes.POINTER(CRouteStep),
        ctypes.c_int32,
        ctypes.POINTER(CRouteMeta),
        ctypes.c_int32,
        ctypes.POINTER(CSpawnSpec),
        ctypes.c_int32,
        ctypes.POINTER(CAllySpec),
        ctypes.c_int32,
        c_ip,
        ctypes.c_int32,
        c_fp,
        c_fp,
        c_fp,
        c_fp,
        c_u8p,
        ctypes.POINTER(CSimResult),
    ]
    lib.simulate_battle.restype = None

    lib.rt_create.argtypes = [
        ctypes.POINTER(CStageConfig),
        ctypes.POINTER(CRouteStep),
        ctypes.c_int32,
        ctypes.POINTER(CRouteMeta),
        ctypes.c_int32,
        ctypes.POINTER(CSpawnSpec),
        ctypes.c_int32,
        c_fp,
        c_fp,
        c_fp,
        c_fp,
        c_u8p,
        ctypes.c_int32,
    ]
    lib.rt_create.restype = c_vp

    lib.rt_destroy.argtypes = [c_vp]
    lib.rt_destroy.restype = None

    lib.rt_reset.argtypes = [c_vp, ctypes.POINTER(CAllySpec), ctypes.c_int32]
    lib.rt_reset.restype = None

    lib.rt_deploy.argtypes = [
        c_vp,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        c_ip,
        ctypes.c_int32,
        c_ip,
        ctypes.c_int32,
    ]
    lib.rt_deploy.restype = ctypes.c_int32

    lib.rt_retreat.argtypes = [c_vp, ctypes.c_int32]
    lib.rt_retreat.restype = ctypes.c_int32

    lib.rt_activate_skill.argtypes = [c_vp, ctypes.c_int32]
    lib.rt_activate_skill.restype = ctypes.c_int32

    lib.rt_advance.argtypes = [
        c_vp,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.POINTER(CStepDelta),
    ]
    lib.rt_advance.restype = None

    lib.rt_run_to_end.argtypes = [c_vp, ctypes.POINTER(CStepDelta)]
    lib.rt_run_to_end.restype = None

    lib.rt_get_result.argtypes = [c_vp, ctypes.POINTER(CSimResult)]
    lib.rt_get_result.restype = None

    lib.rt_get_fail_diag.argtypes = [c_vp, ctypes.POINTER(CFailDiag)]
    lib.rt_get_fail_diag.restype = None

    lib.rt_snapshot_create.argtypes = []
    lib.rt_snapshot_create.restype = c_vp

    lib.rt_snapshot_destroy.argtypes = [c_vp]
    lib.rt_snapshot_destroy.restype = None

    lib.rt_snapshot_save.argtypes = [c_vp, c_vp]
    lib.rt_snapshot_save.restype = None

    lib.rt_snapshot_restore.argtypes = [c_vp, c_vp]
    lib.rt_snapshot_restore.restype = ctypes.c_int32

    lib.rt_fill_obs.argtypes = [
        c_vp,
        c_ip,
        c_ip,
        ctypes.c_int32,
        ctypes.c_float,
        c_fp,
        c_fp,
        c_fp,
        c_fp,
        c_fp,
        c_fp,
        c_fp,
        c_fp,
        c_fp,
        c_u8p,
        c_u8p,
        c_u8p,
    ]
    lib.rt_fill_obs.restype = None

    _LIB_CACHE = lib
    _LIB_MTIME = cur_mtime
    return lib


def is_fast_sim_available() -> bool:
    return load_fast_sim_lib(auto_build=False) is not None


def _encode_dmg_type(raw: str) -> int:
    s = str(raw).upper()
    if "TRUE" in s or "ELEM" in s:
        return 2
    if "ART" in s:
        return 1
    return 0


def _encode_sp_mode(raw: str) -> int:
    s = str(raw).upper()
    if "ATTACK" in s:
        return 1
    if "TAKEN" in s or "DEF" in s:
        return 2
    if "PASSIVE" in s:
        return 3
    return 0


def classify_skill_trigger(loadout: OperatorLoadout) -> int:
    """Return skill trigger complexity tier: 0=AUTO/PASSIVE/S0, 1=MANUAL_INFINITE, 2=MANUAL_TIMED."""
    sk = loadout.skill
    if sk is None:
        return TRIGGER_AUTO_OR_PASSIVE
    stype = str(sk.skill_type or "MANUAL").upper()
    if stype in ("AUTO", "PASSIVE") or sk.sp_cost <= 0:
        return TRIGGER_AUTO_OR_PASSIVE
    if sk.is_infinite or sk.duration < 0:
        return TRIGGER_MANUAL_INFINITE
    return TRIGGER_MANUAL_TIMED


@dataclass(frozen=True)
class PackedAllyTemplate:
    """Immutable combat, redeploy & gameplay-complexity template for an `OperatorLoadout`."""

    cost: float
    rarity: int
    max_hp: float
    defense: float
    skill_defense: float
    res: float
    skill_res: float
    block_cnt: int
    skill_block_cnt: int
    base_atk: float       # per-hit ATK
    base_hits: int
    base_interval: float
    base_targets: int
    base_dmg_type: int
    base_splash: float
    skill_atk: float      # per-hit ATK
    skill_hits: int
    skill_interval: float
    skill_targets: int
    skill_dmg_type: int
    skill_splash: float
    sp_cost: float
    init_sp: float
    sp_mode: int
    skill_trigger: int
    skill_duration: float
    skill_dp_gain: float
    hp_regen: float
    skill_hp_regen: float
    respawn_time: float
    retreat_refund_ratio: float
    dp_on_kill: float
    dp_on_hit: float
    can_hit_air: int
    air_priority: int
    is_heal: int
    skill_is_heal: int
    reveals_stealth: int
    is_fast_redeploy: int
    cannot_be_healed: int
    no_redeploy_cost_inc: int
    uses_deploy_limit: int
    taunt_level: int = 0
    dmg_reduction: float = 0.0
    skill_dmg_reduction: float = 0.0
    dodge_prob: float = 0.0
    innate_stealth: int = 0
    skill_stealth: int = 0
    global_regen_hps: float = 0.0

    def to_c_spec(
        self,
        *,
        row: int = 0,
        col: int = 0,
        base_off: int = 0,
        base_len: int = 0,
        skill_off: int = 0,
        skill_len: int = 0,
    ) -> CAllySpec:
        return CAllySpec(
            row=int(row),
            col=int(col),
            cost=float(self.cost),
            max_hp=float(self.max_hp),
            defense=float(self.defense),
            skill_defense=float(self.skill_defense),
            res=float(self.res),
            skill_res=float(self.skill_res),
            block_cnt=int(self.block_cnt),
            skill_block_cnt=int(self.skill_block_cnt),
            base_atk=float(self.base_atk),
            base_hits=int(self.base_hits),
            base_interval=float(self.base_interval),
            base_targets=int(self.base_targets),
            base_dmg_type=int(self.base_dmg_type),
            base_splash=float(self.base_splash),
            skill_atk=float(self.skill_atk),
            skill_hits=int(self.skill_hits),
            skill_interval=float(self.skill_interval),
            skill_targets=int(self.skill_targets),
            skill_dmg_type=int(self.skill_dmg_type),
            skill_splash=float(self.skill_splash),
            sp_cost=float(self.sp_cost),
            init_sp=float(self.init_sp),
            sp_mode=int(self.sp_mode),
            skill_trigger=int(self.skill_trigger),
            skill_duration=float(self.skill_duration),
            skill_dp_gain=float(self.skill_dp_gain),
            hp_regen=float(self.hp_regen),
            skill_hp_regen=float(self.skill_hp_regen),
            respawn_time=float(self.respawn_time),
            retreat_refund_ratio=float(self.retreat_refund_ratio),
            dp_on_kill=float(self.dp_on_kill),
            dp_on_hit=float(self.dp_on_hit),
            can_hit_air=int(self.can_hit_air),
            air_priority=int(self.air_priority),
            is_heal=int(self.is_heal),
            skill_is_heal=int(self.skill_is_heal),
            reveals_stealth=int(self.reveals_stealth),
            is_fast_redeploy=int(self.is_fast_redeploy),
            cannot_be_healed=int(self.cannot_be_healed),
            no_redeploy_cost_inc=int(self.no_redeploy_cost_inc),
            uses_deploy_limit=int(self.uses_deploy_limit),
            base_range_offset=int(base_off),
            base_range_len=int(base_len),
            skill_range_offset=int(skill_off),
            skill_range_len=int(skill_len),
            taunt_level=int(self.taunt_level),
            dmg_reduction=float(self.dmg_reduction),
            skill_dmg_reduction=float(self.skill_dmg_reduction),
            dodge_prob=float(self.dodge_prob),
            innate_stealth=int(self.innate_stealth),
            skill_stealth=int(self.skill_stealth),
            global_regen_hps=float(self.global_regen_hps),
        )


def pack_loadout_template(
    loadout: OperatorLoadout,
    roster: UserRoster | None = None,
) -> PackedAllyTemplate:
    """Convert an `OperatorLoadout` into a compact C-ready combat/redeploy template."""
    from src.battle_sim import (
        _lookup_module_attr_bonuses,
        _lookup_potential_bonuses,
        _lookup_skill_level_data,
        _resolve_phase_talents,
    )

    op = loadout.operator
    f = loadout.features
    spec = resolve_operator_spec(op, roster) if roster is not None else None
    atk_scale = spec.atk_scale if spec is not None else 1.0
    hp_scale = spec.hp_scale if spec is not None else 1.0
    def_scale = spec.def_scale if spec is not None else 1.0

    cyc = loadout.cycle
    inact = cyc.inactive
    act = cyc.active
    no_skill_forced = bool(spec is not None and spec.skill_slot_override == 0)
    sk = None if no_skill_forced else loadout.skill

    sub = (op.sub_profession_id or "").lower()
    is_ranged = f.get("is_ranged", 0.0) >= 0.5
    can_hit_air = int(
        is_ranged
        or f.get("can_hit_air", 0.0) >= 0.5
        or f.get("air_priority", 0.0) >= 0.5
        or sub in ("lord", "agent", "tactician", "hunter", "skybreaker", "skywalker")
    )
    air_prio = int(f.get("air_priority", 0.0) >= 0.5 or sub in ("fastshot", "hunter"))
    reveals_stealth = int(f.get("cap_stealth_reveal", 0.0) >= 0.5)
    is_fast_redeploy_flag = bool(
        f.get("cap_fast_redeploy", 0.0) >= 0.5
        or sub in ("executor", "merchant", "agent")
    )
    cannot_be_healed = int(
        f.get("cannot_be_healed", 0.0) >= 0.5
        or sub in ("musha", "reaper", "unyield")
    )
    refund_ratio = 1.0 if sub == "charger" else 0.5
    dp_on_kill = 1.0 if sub == "charger" else 0.0
    dp_on_hit = 1.0 if sub == "agent" else 0.0

    base_splash = 1.25 if sub in ("aoesniper", "bombarder") else (1.15 if sub in ("splashcaster", "fortress") else 0.0)
    skill_splash = base_splash

    b_dmg_str = op.basic_damage_type
    a_dmg_str = b_dmg_str if no_skill_forced else act.damage_type
    is_pure_heal = (b_dmg_str == "HEAL") and (a_dmg_str == "HEAL")

    has_dp_skill = False
    dp_gain = 0.0
    if sk is not None and f.get("cap_dp_gen", 0.0) >= 0.5:
        sdesc_dp = sk.description or ""
        bb_dp = sk.blackboard or {}
        has_dp_skill = (
            sub == "bearer"
            or "코스트" in sdesc_dp
            or ("cost" in bb_dp and float(bb_dp.get("cost") or 0.0) > 0.0)
        )
        if has_dp_skill:
            dp_gain = float(bb_dp.get("value", 0.0) or bb_dp.get("cost", 0.0) or 0.0)
            if dp_gain <= 0.0:
                dp_gain = 14.0 if sub == "bearer" else (9.0 if op.profession == "PIONEER" else 4.0)
            dp_gain = max(4.0, min(22.0, dp_gain))

    use_exact_phase_stats = bool(
        spec is not None
        and op.phases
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
    respawn = max(5.0, float(op.respawn_time or 70.0))
    base_hits = max(1, int(inact.inactive_hit_count))
    skill_hits = 1 if no_skill_forced else max(1, int(act.hit_count))

    if use_exact_phase_stats and spec is not None:
        cur_st = op.stats_at(spec.phase, spec.level, spec.favor_percent)
        max_hp = max(300.0, float(round(float(cur_st["hp"]))))
        inact_atk = 0.0 if not inact.can_attack else max(50.0, float(round(float(cur_st["atk"]))))
        base_def = float(round(float(cur_st["defense"])))
        base_res = float(round(float(cur_st["magic_resistance"])))
        inact_int = max(0.35, float(cur_st["base_attack_time"]))
        eff_cost = float(cur_st["cost"])
        base_blk = max(0, int(round(cur_st["block_cnt"])))
        respawn = max(5.0, float(cur_st["respawn_time"]))

        pot_aspd = 0.0
        if spec.potential_rank > 0:
            pbon = _lookup_potential_bonuses(op.char_id, spec.potential_rank)
            max_hp = max(300.0, max_hp + pbon.get("MAX_HP", 0.0))
            if inact.can_attack:
                inact_atk = max(50.0, inact_atk + pbon.get("ATK", 0.0))
            base_def = max(0.0, base_def + pbon.get("DEF", 0.0))
            base_res = max(0.0, base_res + pbon.get("MAGIC_RESISTANCE", 0.0))
            eff_cost = max(0.0, eff_cost + pbon.get("COST", 0.0))
            respawn = max(1.0, respawn + pbon.get("RESPAWN_TIME", 0.0))
            pot_aspd += pbon.get("ATTACK_SPEED", 0.0)

        if spec.equip_id and spec.equip_level > 0:
            ebon = _lookup_module_attr_bonuses(spec.equip_id, spec.equip_level)
            max_hp = max(300.0, max_hp + ebon.get("max_hp", 0.0))
            if inact.can_attack:
                inact_atk = max(50.0, inact_atk + ebon.get("atk", 0.0))
            base_def = max(0.0, base_def + ebon.get("def", 0.0))
            base_res = max(0.0, base_res + ebon.get("magic_resistance", 0.0))
            eff_cost = max(0.0, eff_cost + ebon.get("cost", 0.0))
            base_blk = max(0, base_blk + int(round(ebon.get("block_cnt", 0.0))))
            respawn = max(1.0, respawn + ebon.get("respawn_time", 0.0))
            pot_aspd += ebon.get("attack_speed", 0.0)

        if abs(pot_aspd) > 1e-6:
            inact_int = max(0.25, inact_int / max(0.2, 1.0 + pot_aspd / 100.0))

        active_talents = _resolve_phase_talents(op, spec.phase, spec.level, spec.potential_rank)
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
            if 0.0 < float(tbb_p.get("atk", 0.0)) <= 0.35 and "공격력" in td_p and inact.can_attack:
                inact_atk = float(round(inact_atk * (1.0 + float(tbb_p["atk"]))))
            if 0.0 < float(tbb_p.get("max_hp", 0.0)) <= 0.35 and "HP" in td_p:
                max_hp = float(round(max_hp * (1.0 + float(tbb_p["max_hp"]))))
            if 0.0 < float(tbb_p.get("def", 0.0)) <= 0.40 and "방어력" in td_p:
                base_def = float(round(base_def * (1.0 + float(tbb_p["def"]))))
            if 0.0 < float(tbb_p.get("attack_speed", 0.0)) <= 30.0 and "공격 속도" in td_p:
                tal_aspd_add += float(tbb_p["attack_speed"])
            if 0.0 < float(tbb_p.get("magic_resistance", 0.0)) <= 30.0 and "마법 저항" in td_p:
                base_res = min(95.0, base_res + float(tbb_p["magic_resistance"]))
        if tal_aspd_add > 0.0:
            inact_int = max(0.25, inact_int / (1.0 + tal_aspd_add / 100.0))

        if no_skill_forced:
            act_atk = inact_atk
            skill_def = base_def
            skill_res = base_res
            act_int = inact_int
        else:
            atk_ratio = float(act.active_atk_per_hit or act.active_atk) / max(1.0, float(inact.inactive_atk or 1.0))
            def_ratio = (
                float(act.active_def) / max(1.0, float(inact.inactive_def))
                if float(inact.inactive_def) > 1.0
                else 1.0
            )
            act_atk = 0.0 if act.stops_attacking else max(inact_atk * 0.5, inact_atk * atk_ratio)
            skill_def = max(base_def * 0.5, base_def * def_ratio)
            res_delta = (
                float(act.active_res) - float(inact.inactive_res or op.effective_magic_resistance)
                if act.active_res is not None
                else 0.0
            )
            skill_res = max(0.0, base_res + res_delta)
            act_int = max(0.20, float(act.active_interval or inact_int) * (inact_int / max(0.35, float(inact.inactive_interval or inact_int))))
        respawn = max(5.0, respawn)
    else:
        max_hp = max(300.0, float(inact.inactive_hp or op.effective_hp) * hp_scale)
        base_def = max(0.0, float(inact.inactive_def or op.effective_def) * def_scale)
        skill_def = max(base_def * 0.5, float(act.active_def or base_def) * def_scale)
        base_res = max(0.0, float(inact.inactive_res or op.effective_magic_resistance))
        skill_res = max(0.0, float(act.active_res if act.active_res is not None else base_res))
        inact_atk = 0.0 if not inact.can_attack else max(50.0, float(inact.inactive_atk) * atk_scale)
        act_atk = (
            0.0
            if act.stops_attacking
            else max(inact_atk * 0.5, float(act.active_atk_per_hit or act.active_atk) * atk_scale)
        )
        inact_int = max(0.35, float(inact.inactive_interval or op.base_attack_time or 1.0))
        act_int = max(0.25, float(act.active_interval or inact_int))
        base_blk = max(0, int(inact.inactive_block))
        active_talents = list(op.talents)

    is_fast_redeploy = int(is_fast_redeploy_flag or respawn <= 35.0)
    if no_skill_forced:
        sk_blk = base_blk
    elif int(act.active_block) == 0:
        sk_blk = 0
    else:
        sk_blk = max(0, base_blk + (int(act.active_block) - int(inact.inactive_block)))

    eff_base_targets = (
        max(1, base_blk)
        if sub in ("centurion", "reaper")
        else max(1, int(inact.inactive_max_targets))
    )
    eff_active_targets = eff_base_targets if no_skill_forced else max(1, int(act.max_targets))

    base_hps = max(0.0, float(inact.trait_self_hps))
    sk_hps = base_hps
    if sk is not None and sk.blackboard:
        bb_h = sk.blackboard
        hp_rec_ratio = float(bb_h.get("hp_recovery_per_sec_by_max_hp_ratio", 0.0) or 0.0)
        hp_rec_flat = float(bb_h.get("hp_recovery_per_sec", 0.0) or 0.0)
        if hp_rec_ratio > 0.0:
            sk_hps = max(sk_hps, base_hps + max_hp * hp_rec_ratio)
        if hp_rec_flat > 0.0:
            sk_hps = max(sk_hps, base_hps + hp_rec_flat)

    sp_cost = float(sk.sp_cost) if sk is not None else 0.0
    init_sp = float(sk.init_sp) if sk is not None else 0.0
    sp_mode = _encode_sp_mode(sk.sp_type) if sk is not None else 3
    skill_trigger = classify_skill_trigger(loadout) if sk is not None else TRIGGER_AUTO_OR_PASSIVE
    sk_dur = 0.0
    if sk is not None:
        if sk.is_infinite or sk.duration < 0:
            sk_dur = 999.0
        elif not sk.is_ammo and sk.duration > 0:
            sk_dur = float(sk.duration)

    if spec is not None and spec.skill_level is not None and sk is not None:
        lv_data = _lookup_skill_level_data(sk.skill_id, spec.skill_level)
        if lv_data is not None:
            sp_d = lv_data.get("spData") or {}
            if "spCost" in sp_d:
                sp_cost = float(sp_d["spCost"])
            if "initSp" in sp_d:
                init_sp = float(sp_d["initSp"])
            lv_stype = str(lv_data.get("skillType") or "MANUAL").upper()
            lv_dur = float(lv_data.get("duration") or 0.0)
            is_inf_lv = bool(sk.is_infinite or lv_dur < 0.0)
            if is_inf_lv:
                sk_dur = 999.0
            elif not sk.is_ammo:
                sk_dur = lv_dur if lv_dur > 0.0 else 0.0
            if lv_stype in ("AUTO", "PASSIVE") or sp_cost <= 0.0:
                skill_trigger = TRIGGER_AUTO_OR_PASSIVE
            elif is_inf_lv:
                skill_trigger = TRIGGER_MANUAL_INFINITE
            else:
                skill_trigger = TRIGGER_MANUAL_TIMED

            bb_lv: dict[str, float] = {}
            for item in lv_data.get("blackboard") or []:
                if isinstance(item, dict) and item.get("key") is not None and item.get("value") is not None:
                    try:
                        bb_lv[str(item["key"])] = float(item["value"])
                    except (TypeError, ValueError):
                        pass

            if not act.stops_attacking:
                atk_pct = float(bb_lv.get("atk", 0.0))
                if is_pure_heal:
                    heal_sc = float(bb_lv.get("heal_scale", 1.0))
                    if heal_sc <= 0.0:
                        heal_sc = 1.0
                    elif heal_sc < 1.0:
                        hot_dur = float(bb_lv.get("duration", 0.0))
                        heal_sc = (
                            (1.0 + heal_sc * min(4.0, hot_dur))
                            if ("초당" in (sk.description or "") and hot_dur > 0.0)
                            else 1.0
                        )
                    act_atk = max(inact_atk * 0.5, inact_atk * (1.0 + max(-0.5, atk_pct)) * heal_sc)
                else:
                    atk_sc_raw = float(bb_lv.get("attack@atk_scale", 0.0))
                    if atk_sc_raw <= 0.0:
                        atk_sc_raw = float(bb_lv.get("atk_scale", 1.0))
                    atk_sc = atk_sc_raw if atk_sc_raw > 0.0 else 1.0
                    lib_m = (1.0 + 2.0 * max(1.0, float(bb_lv.get("trait_up", 1.0)))) if sub == "librator" else 1.0
                    act_atk = max(inact_atk * 0.5, inact_atk * lib_m * (1.0 + max(-0.5, atk_pct)) * atk_sc)
            def_pct = float(bb_lv.get("def", 0.0))
            skill_def = max(0.0, base_def * (1.0 + max(-0.8, def_pct)))
            if "magic_resistance" in bb_lv:
                mr_v = float(bb_lv["magic_resistance"])
                skill_res = max(0.0, base_res + mr_v)
            aspd_add = float(bb_lv.get("attack_speed", 0.0))
            bat_add = float(bb_lv.get("base_attack_time", 0.0))
            act_int = max(0.25, (inact_int + bat_add) / max(0.2, 1.0 + aspd_add / 100.0))
            lv_max_t = int(round(float(bb_lv.get("attack@max_target") or bb_lv.get("max_target") or 0.0)))
            if lv_max_t >= 1:
                eff_active_targets = lv_max_t
            lv_hits = int(round(float(bb_lv.get("attack@times") or bb_lv.get("times") or 0.0)))
            if lv_hits >= 1:
                skill_hits = lv_hits
            if has_dp_skill:
                lv_dp = float(bb_lv.get("value") or bb_lv.get("cost") or dp_gain)
                dp_gain = max(4.0, min(22.0, lv_dp))
            lv_hr = float(bb_lv.get("hp_recovery_per_sec_by_max_hp_ratio", 0.0) or 0.0)
            lv_hf = float(bb_lv.get("hp_recovery_per_sec", 0.0) or 0.0)
            if lv_hr > 0.0 or lv_hf > 0.0:
                sk_hps = max(base_hps, base_hps + max_hp * lv_hr + lv_hf)

    # Enemy-targeting & damage-mitigation fidelity fields (mirroring battle_sim.py)
    eff_taunt = int(getattr(op, "taunt_level", 0) or 0)
    dodge_prob = 0.50 if sub == "stalker" else 0.0
    if sub == "stalker" and eff_taunt >= 0:
        eff_taunt = -1
    dmg_red = 0.0
    global_regen = 0.0
    innate_stealth = 0
    for tal in active_talents:
        td = tal.description or ""
        tbb = tal.blackboard or {}
        if float(tbb.get("damage_resistance", 0.0)) > 0.0 and "살카즈" not in td:
            if "받는 대미지" in td or "피해" in td or "피격 대미지" in td:
                dmg_red = max(dmg_red, min(0.75, float(tbb["damage_resistance"])))
        if ("회피" in td or "저항" in td) and ("물리" in td or "마법" in td) and 0.0 < float(tbb.get("prob", 0.0)) <= 0.75:
            dodge_prob = max(dodge_prob, float(tbb["prob"]))
        if float(tbb.get("taunt_level", 0.0)) != 0.0:
            eff_taunt += int(round(float(tbb["taunt_level"])))
        if "배치 후" in td and ("위장" in td or "은신" in td) and ("지속" not in td):
            innate_stealth = 1
        hp_rec_ratio = 0.0
        hp_rec_flat = 0.0
        for bk, bv in tbb.items():
            bkl = bk.lower()
            if bkl.endswith("hp_recovery_per_sec_by_max_hp_ratio") and float(bv) > 0.0:
                hp_rec_ratio = max(hp_rec_ratio, float(bv))
            elif bkl.endswith("hp_recovery_per_sec") and float(bv) > 0.0:
                hp_rec_flat = max(hp_rec_flat, float(bv))
        atk_rec_ratio = float(tbb.get("atk_to_hp_recovery_ratio", 0.0) or 0.0)
        if ("모든 아군" in td or "전장" in td) and (hp_rec_flat > 0.0 or hp_rec_ratio > 0.0 or atk_rec_ratio > 0.0):
            global_regen += hp_rec_flat + max_hp * hp_rec_ratio + inact_atk * atk_rec_ratio

    sk_dmg_red = 0.0
    sk_stealth = 0
    if sk is not None:
        sdesc = sk.description or ""
        sbb = sk.blackboard or {}
        if float(sbb.get("damage_resistance", 0.0)) > 0.0:
            sk_dmg_red = min(0.75, float(sbb["damage_resistance"]))
        if ("은신 효과 획득" in sdesc or "위장 효과 획득" in sdesc) and "무효화" not in sdesc:
            sk_stealth = 1

    return PackedAllyTemplate(
        cost=max(1.0, eff_cost),
        rarity=int(op.rarity),
        max_hp=max_hp,
        defense=base_def,
        skill_defense=skill_def,
        res=base_res,
        skill_res=skill_res,
        block_cnt=base_blk,
        skill_block_cnt=sk_blk,
        base_atk=inact_atk,
        base_hits=base_hits,
        base_interval=inact_int,
        base_targets=eff_base_targets,
        base_dmg_type=_encode_dmg_type(inact.damage_type),
        base_splash=base_splash,
        skill_atk=act_atk,
        skill_hits=skill_hits,
        skill_interval=act_int,
        skill_targets=eff_active_targets,
        skill_dmg_type=_encode_dmg_type(act.damage_type),
        skill_splash=skill_splash,
        sp_cost=sp_cost,
        init_sp=init_sp,
        sp_mode=sp_mode,
        skill_trigger=skill_trigger,
        skill_duration=sk_dur,
        skill_dp_gain=dp_gain,
        hp_regen=base_hps,
        skill_hp_regen=sk_hps,
        respawn_time=respawn,
        retreat_refund_ratio=refund_ratio,
        dp_on_kill=dp_on_kill,
        dp_on_hit=dp_on_hit,
        can_hit_air=can_hit_air,
        air_priority=air_prio,
        is_heal=int(inact.damage_type == "HEAL" or op.profession == "MEDIC"),
        skill_is_heal=int(act.damage_type == "HEAL" or op.profession == "MEDIC"),
        reveals_stealth=reveals_stealth,
        is_fast_redeploy=is_fast_redeploy,
        cannot_be_healed=cannot_be_healed,
        no_redeploy_cost_inc=0,
        uses_deploy_limit=1,  # matches battle_sim.py line 1120 for exact parity
        taunt_level=eff_taunt,
        dmg_reduction=dmg_red,
        skill_dmg_reduction=sk_dmg_red,
        dodge_prob=dodge_prob,
        innate_stealth=innate_stealth,
        skill_stealth=sk_stealth,
        global_regen_hps=global_regen,
    )


def _extract_tile_modifier_arrays(
    stage: StageProfile,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rows = max(1, int(stage.tiles.rows))
    cols = max(1, int(stage.tiles.cols))
    gs = rows * cols
    t_def = np.ones(gs, dtype=np.float32)
    t_reg = np.zeros(gs, dtype=np.float32)
    t_haz = np.zeros(gs, dtype=np.float32)
    t_air = np.ones(gs, dtype=np.float32)
    t_camo = np.zeros(gs, dtype=np.uint8)
    for r in range(rows):
        row_cells = stage.tile_grid[r]
        for c in range(cols):
            tk = row_cells[c].tile_key
            ci = r * cols + c
            if tk == "tile_defup":
                t_def[ci] = 1.25
            elif tk in ("tile_corrosion", "tile_corrosion_2", "tile_defbreak"):
                t_def[ci] = 0.75
            if tk == "tile_healing":
                t_reg[ci] = 45.0
            if tk in HAZARD_TILE_KEYS and tk not in _NO_HAZARD_SUBSET:
                t_haz[ci] = 35.0
            if tk == "tile_gazebo":
                t_air[ci] = 1.20
            if tk in CAMOUFLAGE_TILE_KEYS:
                t_camo[ci] = 1
    return t_def, t_reg, t_haz, t_air, t_camo


def pack_stage_helper_template(helper: StageHelperSpec) -> PackedAllyTemplate:
    """Build a C++ template for a non-controllable pre-deployed stage helper (`uses_deploy_limit = -1`)."""
    dmg_t = 1 if helper.damage_type == "ARTS" else 0
    is_heal = 1 if helper.damage_type == "HEAL" else 0
    return PackedAllyTemplate(
        cost=0.0,
        rarity=5,
        max_hp=float(helper.max_hp),
        defense=float(helper.defense),
        skill_defense=float(helper.defense),
        res=float(helper.res),
        skill_res=float(helper.res),
        block_cnt=int(helper.block_cnt),
        skill_block_cnt=int(helper.block_cnt),
        base_atk=float(helper.atk),
        base_hits=1,
        base_interval=float(helper.base_attack_time),
        base_targets=1,
        base_dmg_type=dmg_t,
        base_splash=0.0,
        skill_atk=float(helper.atk),
        skill_hits=1,
        skill_interval=float(helper.base_attack_time),
        skill_targets=1,
        skill_dmg_type=dmg_t,
        skill_splash=0.0,
        sp_cost=0.0,
        init_sp=0.0,
        sp_mode=0,
        skill_trigger=TRIGGER_AUTO_OR_PASSIVE,
        skill_duration=0.0,
        skill_dp_gain=0.0,
        hp_regen=0.0,
        skill_hp_regen=0.0,
        respawn_time=99999.0,
        retreat_refund_ratio=0.0,
        dp_on_kill=0.0,
        dp_on_hit=0.0,
        can_hit_air=1 if helper.can_hit_air else 0,
        air_priority=1 if helper.air_priority else 0,
        is_heal=is_heal,
        skill_is_heal=is_heal,
        reveals_stealth=0,
        is_fast_redeploy=0,
        cannot_be_healed=0,
        no_redeploy_cost_inc=1,
        uses_deploy_limit=-1,
    )


class PackedStageSim:
    """Pre-packed immutable C buffers for one stage (supports both open-loop and interactive sessions)."""

    def __init__(
        self,
        stage: StageProfile,
        schedule: StageBattleSchedule | None = None,
        level_json: dict[str, Any] | None = None,
        enemy_id_to_slot: dict[str, int] | None = None,
        num_enemy_types: int = 1,
        dt: float = 0.25,
    ) -> None:
        self.stage = stage
        self.schedule = schedule if schedule is not None else extract_battle_schedule(stage, level_json)
        self.rows = max(1, int(stage.tiles.rows))
        self.cols = max(1, int(stage.tiles.cols))
        self.grid_size = self.rows * self.cols
        self.dt = float(dt)
        self.num_enemy_types = max(1, int(num_enemy_types))
        slot_map = enemy_id_to_slot or {}

        route_steps_list: list[CRouteStep] = []
        route_meta_list: list[CRouteMeta] = []
        ridx_map: dict[int, int] = {}
        self.packed_route_keys: tuple[int, ...] = tuple(sorted(self.schedule.routes.keys()))
        for orig_idx in self.packed_route_keys:
            rt = self.schedule.routes[orig_idx]
            ridx_map[orig_idx] = len(route_meta_list)
            off = len(route_steps_list)
            for st in rt.steps:
                route_steps_list.append(
                    CRouteStep(
                        col=float(st.col),
                        row=float(st.row),
                        wait_sec=float(st.wait_sec),
                        teleport_jump=1 if st.teleport_jump else 0,
                    )
                )
            route_meta_list.append(
                CRouteMeta(offset=off, length=len(rt.steps), is_fly=1 if rt.motion_mode == "FLY" else 0)
            )

        wave_specs = getattr(self.schedule, "waves", ()) or ()
        wave_spec_by_idx = {int(ws.wave_idx): ws for ws in wave_specs}
        use_dyn_waves = len(wave_specs) >= 2
        if use_dyn_waves:
            sorted_spawns = sorted(
                self.schedule.spawns,
                key=lambda s: (int(getattr(s, "wave_idx", 0)), float(getattr(s, "rel_spawn_time", 0.0)), float(s.spawn_time)),
            )
        else:
            sorted_spawns = sorted(self.schedule.spawns, key=lambda s: s.spawn_time)
        spawn_list: list[CSpawnSpec] = []
        for sp in sorted_spawns:
            en = sp.enemy
            w_idx = int(getattr(sp, "wave_idx", 0))
            ws = wave_spec_by_idx.get(w_idx)
            w_pre = float(ws.pre_delay) if ws is not None else 0.0
            w_post = float(ws.post_delay) if ws is not None else 0.0
            w_wait = float(ws.max_wait_sec) if ws is not None else -1.0
            dmg_t = 2 if en.deals_true_damage else (1 if en.deals_arts else 0)
            is_air = 1 if (
                en.motion == "FLY"
                or (sp.route_index in self.schedule.routes and self.schedule.routes[sp.route_index].motion_mode == "FLY")
            ) else 0
            rr = float(en.range_radius or 0.0)
            is_rng = 1 if (en.apply_way in ("RANGED", "ALL") or rr > 0.5) else 0
            boom_sc = float(getattr(en, "death_boom_atk_scale", 0.0) or 0.0)
            if boom_sc <= 0.0 and "사망효과" in (getattr(en, "gimmick_tags", ()) or ()):
                boom_sc = 2.2
            spawn_list.append(
                CSpawnSpec(
                    spawn_time=float(sp.spawn_time),
                    route_idx=ridx_map.get(sp.route_index, -1),
                    type_slot=int(slot_map.get(en.enemy_id, -1)),
                    max_hp=max(1.0, float(en.max_hp)),
                    atk=max(0.0, float(en.atk)),
                    defense=max(0.0, float(en.defense)),
                    res=max(0.0, float(en.magic_resistance)),
                    move_speed=max(0.08, float(en.move_speed or 0.8) * 0.5),
                    attack_interval=max(0.25, float(en.base_attack_time or 2.0)),
                    range_radius=rr if is_rng else 0.0,
                    block_cost=max(0, int(en.block_cost)),
                    lp_reduce=max(1, int(en.life_point_reduce or 1)),
                    dmg_type=dmg_t,
                    is_aerial=is_air,
                    is_stealth=1 if en.is_stealth else 0,
                    is_ranged=is_rng,
                    has_revive=1 if en.has_phase_revive else 0,
                    revive_hp_ratio=float(getattr(en, "phase_revive_hp_ratio", 1.0) or 1.0),
                    revive_invuln=float(en.phase_revive_duration or 3.0),
                    splash_radius=float(en.splash_radius or 0.0),
                    hp_regen=float(en.hp_recovery_per_sec or 0.0),
                    death_spawn_count=max(0, int(getattr(en, "death_spawn_count", 0) or 0)),
                    death_boom_atk_scale=max(0.0, boom_sc),
                    death_boom_radius=float(getattr(en, "death_boom_radius", 0.0) or 0.0),
                    wave_idx=w_idx,
                    rel_spawn_time=float(getattr(sp, "rel_spawn_time", sp.spawn_time)),
                    wave_pre_delay=w_pre,
                    wave_post_delay=w_post,
                    wave_max_wait=w_wait,
                    multi_target_count=max(1, int(getattr(en, "multi_target_count", 1) or 1)),
                    hit_count=max(1, int(getattr(en, "hit_count", 1) or 1)),
                    def_ignore_pct=float(getattr(en, "def_ignore_pct", 0.0) or 0.0),
                    res_ignore_flat=float(getattr(en, "res_ignore_flat", 0.0) or 0.0),
                )
            )

        self._num_steps = len(route_steps_list)
        self._num_routes = len(route_meta_list)
        self._num_spawns = len(spawn_list)
        self._steps_arr = (CRouteStep * max(1, self._num_steps))(*route_steps_list)
        self._routes_arr = (CRouteMeta * max(1, self._num_routes))(*route_meta_list)
        self._spawns_arr = (CSpawnSpec * max(1, self._num_spawns))(*spawn_list)

        runes = getattr(self.schedule, "runes", None)
        self.tile_def_mult, self.tile_regen_hps, self.tile_hazard_dps, self.tile_air_mult, self.tile_camo = (
            _extract_tile_modifier_arrays(stage)
        )
        toxic_dps = float(getattr(runes, "global_periodic_true_dps", 0.0) or 0.0)
        if toxic_dps > 0.0:
            self.tile_hazard_dps = self.tile_hazard_dps + np.float32(toxic_dps)
        self._tdef_ptr = self.tile_def_mult.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self._treg_ptr = self.tile_regen_hps.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self._thaz_ptr = self.tile_hazard_dps.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self._tair_ptr = self.tile_air_mult.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self._tcamo_ptr = self.tile_camo.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

        last_t = sorted_spawns[-1].spawn_time if sorted_spawns else 0.0
        self.last_spawn_time = float(last_t)
        self.stage_helpers: tuple[tuple[int, int, int, PackedAllyTemplate, np.ndarray], ...] = tuple(
            (
                h.row,
                h.col,
                h.direction,
                pack_stage_helper_template(h),
                np.asarray([r * self.cols + c for r, c in h.range_cells], dtype=np.int32),
            )
            for h in extract_stage_helper_specs(stage, level_json)
        )
        g_lp = getattr(runes, "global_lifepoint", None)
        g_max_dp = getattr(runes, "global_max_cost", None)
        g_init_add = float(getattr(runes, "global_initial_cost_add", 0.0) or 0.0)
        g_pl_delta = int(getattr(runes, "global_placable_delta", 0) or 0)
        g_dp_mul = float(getattr(runes, "cost_recovery_mul", 1.0) or 1.0)
        g_no_nat_dp = bool(getattr(runes, "disable_natural_dp", False))
        g_kill_dp = float(getattr(runes, "global_kill_dp_gain", 0.0) or 0.0)
        base_dp_rate = 0.0 if g_no_nat_dp else (g_dp_mul / max(0.1, float(stage.cost_increase_time)))
        self._cfg = CStageConfig(
            rows=self.rows,
            cols=self.cols,
            max_lp=max(1, int(g_lp if g_lp is not None else stage.max_life_point)),
            char_limit=max(1, int(stage.character_limit) + g_pl_delta),
            initial_dp=max(0.0, float(stage.initial_cost) + g_init_add),
            max_dp=float(g_max_dp if g_max_dp is not None else stage.max_cost),
            dp_rate=float(base_dp_rate),
            dt=self.dt,
            max_time=estimate_schedule_horizon(self.schedule),
            global_kill_dp=float(g_kill_dp),
        )

    def create_session(self, *, lib: ctypes.CDLL | None = None) -> "InteractiveSimSession":
        """Create a reusable stateful real-time C++ simulation session for this stage."""
        so = lib if lib is not None else load_fast_sim_lib(auto_build=True)
        if so is None:
            raise RuntimeError("C++ fast_sim library is not available. Run `stonefish build-accel`.")
        return InteractiveSimSession(self, so)

    def run_packed(
        self,
        placements: Sequence[tuple[int, int, PackedAllyTemplate, Sequence[int], Sequence[int]]],
        *,
        lib: ctypes.CDLL | None = None,
    ) -> FastSimOutcome:
        """Run one open-loop simulation from pre-indexed `(row, col, template, base_cells, skill_cells)`."""
        so = lib if lib is not None else load_fast_sim_lib(auto_build=True)
        if so is None:
            raise RuntimeError("C++ fast_sim library is not available. Run `stonefish build-accel`.")

        occ_rcs = {(int(row), int(col)) for row, col, _, _, _ in placements}
        all_items: list[tuple[int, int, PackedAllyTemplate, Sequence[int], Sequence[int]]] = [
            (hr, hc, htpl, hcells, hcells)
            for hr, hc, _, htpl, hcells in self.stage_helpers
            if (hr, hc) not in occ_rcs
        ]
        all_items.extend(placements)
        range_flat: list[int] = []
        ally_specs: list[CAllySpec] = []
        for row, col, tpl, base_cells, skill_cells in all_items:
            b_off = len(range_flat)
            range_flat.extend(int(c) for c in base_cells)
            b_len = len(range_flat) - b_off
            if skill_cells is base_cells or list(skill_cells) == list(base_cells):
                s_off, s_len = b_off, b_len
            else:
                s_off = len(range_flat)
                range_flat.extend(int(c) for c in skill_cells)
                s_len = len(range_flat) - s_off
            ally_specs.append(
                tpl.to_c_spec(row=row, col=col, base_off=b_off, base_len=b_len, skill_off=s_off, skill_len=s_len)
            )

        n_allies = len(ally_specs)
        n_rc = len(range_flat)
        allies_arr = (CAllySpec * max(1, n_allies))(*ally_specs)
        rc_arr = (ctypes.c_int32 * max(1, n_rc))(*range_flat)
        out = CSimResult()
        so.simulate_battle(
            ctypes.byref(self._cfg),
            self._steps_arr,
            self._num_steps,
            self._routes_arr,
            self._num_routes,
            self._spawns_arr,
            self._num_spawns,
            allies_arr,
            n_allies,
            rc_arr,
            n_rc,
            self._tdef_ptr,
            self._treg_ptr,
            self._thaz_ptr,
            self._tair_ptr,
            self._tcamo_ptr,
            ctypes.byref(out),
        )
        return _result_to_outcome(out)

    def run_hints(
        self,
        placements: Sequence[TilePlacementHint],
        roster: UserRoster | None = None,
    ) -> FastSimOutcome:
        """Convenience wrapper accepting `TilePlacementHint` objects directly."""
        packed = []
        cols = self.cols
        for h in placements:
            tpl = pack_loadout_template(h.loadout, roster=roster)
            bc = [r * cols + c for r, c in (h.base_range_cells or ((h.row, h.col),))]
            sc = [r * cols + c for r, c in (h.skill_range_cells or h.base_range_cells or ((h.row, h.col),))]
            packed.append((h.row, h.col, tpl, bc, sc))
        return self.run_packed(packed)


class InteractiveSimSession:
    """Reusable stateful C++17 real-time battle session (`deploy`, `retreat`, `redeploy`, `skill`, `advance`, `hold`)."""

    def __init__(self, stage_sim: PackedStageSim, lib: ctypes.CDLL) -> None:
        self._stage_sim = stage_sim
        self._lib = lib
        self._ptr: int | None = lib.rt_create(
            ctypes.byref(stage_sim._cfg),
            stage_sim._steps_arr,
            stage_sim._num_steps,
            stage_sim._routes_arr,
            stage_sim._num_routes,
            stage_sim._spawns_arr,
            stage_sim._num_spawns,
            stage_sim._tdef_ptr,
            stage_sim._treg_ptr,
            stage_sim._thaz_ptr,
            stage_sim._tair_ptr,
            stage_sim._tcamo_ptr,
            stage_sim.num_enemy_types,
        )
        self._delta = CStepDelta()
        self._res = CSimResult()
        self._fail_diag = CFailDiag()
        self.num_pool = 0
        self._obs_num_pool = 0
        self._scratch_ud: np.ndarray | None = None
        self._scratch_ld: np.ndarray | None = None
        self._scratch_ls: np.ndarray | None = None
        self._scratch_lr: np.ndarray | None = None
        self.cur_time = 0.0
        self.cur_dp = float(stage_sim._cfg.initial_dp)
        self.done = False

    def close(self) -> None:
        ptr = getattr(self, "_ptr", None)
        if ptr:
            self._lib.rt_destroy(ptr)
            self._ptr = None

    def __del__(self) -> None:
        self.close()

    def reset(self, pool_templates: Sequence[PackedAllyTemplate]) -> None:
        assert self._ptr is not None
        helpers = self._stage_sim.stage_helpers
        n_user = len(pool_templates)
        n_tot = n_user + len(helpers)
        all_specs = [tpl.to_c_spec() for tpl in pool_templates]
        for hr, hc, _, htpl, _ in helpers:
            all_specs.append(htpl.to_c_spec(row=hr, col=hc))
        specs = (CAllySpec * max(1, n_tot))(*all_specs)
        self._lib.rt_reset(self._ptr, specs, n_tot)
        self.num_pool = n_tot
        self._obs_num_pool = n_user
        self.cur_time = 0.0
        self.cur_dp = float(self._stage_sim._cfg.initial_dp)
        self.done = False
        for i, (hr, hc, hdir, _, hcells) in enumerate(helpers):
            self.deploy(n_user + i, -1, hr, hc, hdir, hcells, hcells)

    def deploy(
        self,
        u: int,
        tile_idx: int,
        row: int,
        col: int,
        direction: int,
        base_arr: np.ndarray,
        skill_arr: np.ndarray,
    ) -> bool:
        assert self._ptr is not None
        bp = base_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if base_arr.size else None
        sp = skill_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if skill_arr.size else None
        ok = self._lib.rt_deploy(
            self._ptr,
            int(u),
            int(tile_idx),
            int(row),
            int(col),
            int(direction),
            bp,
            int(base_arr.size),
            sp,
            int(skill_arr.size),
        )
        return ok != 0

    def retreat(self, u: int) -> int:
        """Retreat slot `u`. Returns `0`=illegal, `1`=normal retreat, `2`=emergency save retreat."""
        assert self._ptr is not None
        return int(self._lib.rt_retreat(self._ptr, int(u)))

    def activate_skill(self, u: int) -> bool:
        """Activate manual skill on deployed slot `u` when SP is full."""
        assert self._ptr is not None
        return int(self._lib.rt_activate_skill(self._ptr, int(u))) != 0

    def advance(
        self,
        *,
        max_wait_sec: float = 5.0,
        min_wait_sec: float = 1.5,
        wake_on_events: bool = True,
        auto_skip_idle_sec: float = 14.0,
    ) -> CStepDelta:
        assert self._ptr is not None
        self._lib.rt_advance(
            self._ptr,
            float(max_wait_sec),
            float(min_wait_sec),
            1 if wake_on_events else 0,
            float(auto_skip_idle_sec),
            ctypes.byref(self._delta),
        )
        self.cur_time = float(self._delta.cur_time)
        self.cur_dp = float(self._delta.cur_dp)
        if self._delta.event_mask & EV_DONE:
            self.done = True
        return self._delta

    def run_to_end(self) -> CStepDelta:
        """Fast-forward hands-free (`HOLD` / AFK finish) to battle completion."""
        assert self._ptr is not None
        self._lib.rt_run_to_end(self._ptr, ctypes.byref(self._delta))
        self.cur_time = float(self._delta.cur_time)
        self.cur_dp = float(self._delta.cur_dp)
        self.done = True
        return self._delta

    def fill_obs(
        self,
        tile_rows: np.ndarray,
        tile_cols: np.ndarray,
        retreat_min_stay_sec: float,
        meta_dyn: np.ndarray,
        tile_dyn: np.ndarray,
        unit_dyn: np.ndarray,
        enemy_dyn: np.ndarray,
        live_enemy_pad: np.ndarray,
        upcoming_enemy_pad: np.ndarray,
        ally_cells_pad: np.ndarray,
        dmg_cov_pad: np.ndarray,
        heal_cov_pad: np.ndarray,
        legal_deploy: np.ndarray,
        legal_skill: np.ndarray,
        legal_retreat: np.ndarray,
    ) -> None:
        assert self._ptr is not None
        nu = int(unit_dyn.shape[0])
        use_scratch = self.num_pool > nu
        if use_scratch:
            if self._scratch_ud is None or self._scratch_ud.shape[0] < self.num_pool:
                self._scratch_ud = np.zeros((self.num_pool, unit_dyn.shape[1]), dtype=unit_dyn.dtype)
                self._scratch_ld = np.zeros((self.num_pool,), dtype=legal_deploy.dtype)
                self._scratch_ls = np.zeros((self.num_pool,), dtype=legal_skill.dtype)
                self._scratch_lr = np.zeros((self.num_pool,), dtype=legal_retreat.dtype)
            ud_buf = self._scratch_ud
            ld_buf = self._scratch_ld
            ls_buf = self._scratch_ls
            lr_buf = self._scratch_lr
        else:
            ud_buf = unit_dyn
            ld_buf = legal_deploy
            ls_buf = legal_skill
            lr_buf = legal_retreat
        c_fp = ctypes.POINTER(ctypes.c_float)
        c_ip = ctypes.POINTER(ctypes.c_int32)
        c_u8p = ctypes.POINTER(ctypes.c_uint8)
        self._lib.rt_fill_obs(
            self._ptr,
            tile_rows.ctypes.data_as(c_ip),
            tile_cols.ctypes.data_as(c_ip),
            int(tile_rows.size),
            float(retreat_min_stay_sec),
            meta_dyn.ctypes.data_as(c_fp),
            tile_dyn.ctypes.data_as(c_fp),
            ud_buf.ctypes.data_as(c_fp),
            enemy_dyn.ctypes.data_as(c_fp),
            live_enemy_pad.ctypes.data_as(c_fp),
            upcoming_enemy_pad.ctypes.data_as(c_fp),
            ally_cells_pad.ctypes.data_as(c_fp),
            dmg_cov_pad.ctypes.data_as(c_fp),
            heal_cov_pad.ctypes.data_as(c_fp),
            ld_buf.ctypes.data_as(c_u8p),
            ls_buf.ctypes.data_as(c_u8p),
            lr_buf.ctypes.data_as(c_u8p),
        )
        if use_scratch and nu > 0:
            unit_dyn[:] = ud_buf[:nu]
            legal_deploy[:] = ld_buf[:nu]
            legal_skill[:] = ls_buf[:nu]
            legal_retreat[:] = lr_buf[:nu]
        self.cur_dp = float(meta_dyn[1]) * float(self._stage_sim._cfg.max_dp)

    def get_result(self) -> FastSimOutcome:
        assert self._ptr is not None
        self._lib.rt_get_result(self._ptr, ctypes.byref(self._res))
        return _result_to_outcome(self._res)

    def get_fail_diag(self) -> FailDiag:
        assert self._ptr is not None
        self._lib.rt_get_fail_diag(self._ptr, ctypes.byref(self._fail_diag))
        fd = self._fail_diag
        return FailDiag(
            kind=int(fd.kind),
            route_idx=int(fd.route_idx),
            ally_u=int(fd.ally_u),
            row=int(fd.row),
            col=int(fd.col),
            enemy_fly=bool(fd.enemy_fly),
            enemy_stealth=bool(fd.enemy_stealth),
            fail_time=float(fd.fail_time),
            enemy_def=float(fd.enemy_def),
            enemy_res=float(fd.enemy_res),
            enemy_hp_rem=float(fd.enemy_hp_rem),
            enemy_max_hp=float(fd.enemy_max_hp),
        )

    def create_snapshot(self) -> "SimSnapshotHandle":
        return SimSnapshotHandle(self._lib)

    def save_snapshot(self, snap: "SimSnapshotHandle") -> None:
        assert self._ptr is not None and snap._ptr is not None
        self._lib.rt_snapshot_save(self._ptr, snap._ptr)
        snap.cur_time = self.cur_time
        snap.cur_dp = self.cur_dp
        snap.done = self.done
        snap.num_pool = self.num_pool

    def restore_snapshot(self, snap: "SimSnapshotHandle") -> bool:
        assert self._ptr is not None and snap._ptr is not None
        ok = int(self._lib.rt_snapshot_restore(self._ptr, snap._ptr)) != 0
        if ok:
            self.cur_time = snap.cur_time
            self.cur_dp = snap.cur_dp
            self.done = snap.done
        return ok


class SimSnapshotHandle:
    """Reusable C++ mutable battle-state snapshot handle (< 2 us save/restore)."""

    __slots__ = ("_lib", "_ptr", "cur_time", "cur_dp", "done", "num_pool")

    def __init__(self, lib: ctypes.CDLL) -> None:
        self._lib = lib
        self._ptr: int | None = lib.rt_snapshot_create()
        self.cur_time: float = 0.0
        self.cur_dp: float = 0.0
        self.done: bool = False
        self.num_pool: int = 0

    def close(self) -> None:
        ptr = getattr(self, "_ptr", None)
        if ptr:
            self._lib.rt_snapshot_destroy(ptr)
            self._ptr = None

    def __del__(self) -> None:
        self.close()
