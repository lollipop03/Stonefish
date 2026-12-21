"""Cross-platform C++17 native simulator bridge (`src/sim/fast_sim.cpp`) for `simulate_stage_battle`."""

from __future__ import annotations

import copy
import ctypes
import math
import os
import shutil
import subprocess
import sys
import tempfile
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np

from src.core.config import FAST_SIM_CPP, FAST_SIM_LIB
from src.core.ranges import get_loadout_range_offsets
from src.core.roster import UserRoster, resolve_operator_spec
from src.sim.battle_sim_models import (
    CAMOUFLAGE_TILE_KEYS,
    BattleSimResult,
    SimEvent,
    SimFrameAlly,
    SimFrameBlast,
    SimFrameEnemy,
    SimFrameSnapshot,
    StageBattleSchedule,
    StageRuneModifiers,
)
from src.sim.stage import HAZARD_TILE_KEYS, StageProfile, StageRepository

if TYPE_CHECKING:
    from src.ml.active_learner import TilePlacementHint
    from src.sim.battle_sim import _AllyUnit

EXPECTED_ABI_VERSION = 2

_DMG_TYPE_MAP = {
    "PHYSICAL": 0,
    "ARTS": 1,
    "TRUE": 2,
    "HEAL": 3,
}
_SP_MODE_MAP = {
    "INCREASE_WITH_TIME": 0,
    "INCREASE_WHEN_ATTACK": 1,
    "INCREASE_WHEN_TAKEN_DAMAGE": 2,
    "PASSIVE": 3,
}
_SKILL_TYPE_MAP = {
    "MANUAL": 0,
    "AUTO": 1,
    "PASSIVE": 2,
}
_RETREAT_POLICY_MAP = {
    "auto": 0,
    "keep": 1,
    "swap_out": 2,
    "after_skill": 3,
    "lane_clear": 4,
}
_SKILL_TIMING_MAP = {
    "auto": 0,
    "immediate": 1,
    "save_high_threat": 2,
    "save_emergency": 3,
}
_BUILDABLE_MAP = {
    "NONE": 0,
    "MELEE": 1,
    "RANGED": 2,
    "ALL": 3,
}


class CRouteStep(ctypes.Structure):
    _fields_ = [
        ("col", ctypes.c_float),
        ("row", ctypes.c_float),
        ("wait_sec", ctypes.c_float),
        ("wait_until_play_time", ctypes.c_float),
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
        ("rel_spawn_time", ctypes.c_float),
        ("wave_pre_delay", ctypes.c_float),
        ("wave_post_delay", ctypes.c_float),
        ("wave_max_wait", ctypes.c_float),
        ("route_idx", ctypes.c_int32),
        ("wave_idx", ctypes.c_int32),
        ("not_count_in_total", ctypes.c_int32),
        ("is_boss", ctypes.c_int32),
        ("is_elite", ctypes.c_int32),
        ("max_hp", ctypes.c_float),
        ("atk", ctypes.c_float),
        ("defense", ctypes.c_float),
        ("res", ctypes.c_float),
        ("move_speed", ctypes.c_float),
        ("attack_speed", ctypes.c_float),
        ("attack_interval", ctypes.c_float),
        ("range_radius", ctypes.c_float),
        ("block_cost", ctypes.c_int32),
        ("lp_reduce", ctypes.c_int32),
        ("dmg_type", ctypes.c_int32),
        ("is_aerial", ctypes.c_int32),
        ("is_stealth", ctypes.c_int32),
        ("is_ranged", ctypes.c_int32),
        ("taunt_level", ctypes.c_int32),
        ("has_revive", ctypes.c_int32),
        ("multi_target_count", ctypes.c_int32),
        ("hit_count", ctypes.c_int32),
        ("phase1_hit_count", ctypes.c_int32),
        ("death_spawn_count", ctypes.c_int32),
        ("revive_hp_ratio", ctypes.c_float),
        ("revive_invuln", ctypes.c_float),
        ("phase_revive_atk_bonus", ctypes.c_float),
        ("phase1_atk_bonus", ctypes.c_float),
        ("phase1_def_bonus", ctypes.c_float),
        ("phase1_res_bonus", ctypes.c_float),
        ("phase2_def_bonus", ctypes.c_float),
        ("phase2_def_flat_bonus", ctypes.c_float),
        ("phase2_res_bonus", ctypes.c_float),
        ("phase2_aspd_bonus", ctypes.c_float),
        ("phase2_move_speed_bonus", ctypes.c_float),
        ("phase2_bat_delta", ctypes.c_float),
        ("phase2_range_radius", ctypes.c_float),
        ("halfhp_def_bonus", ctypes.c_float),
        ("halfhp_res_bonus", ctypes.c_float),
        ("enrage_hp_ratio", ctypes.c_float),
        ("enrage_atk_bonus", ctypes.c_float),
        ("splash_radius", ctypes.c_float),
        ("splash_def_down_pct", ctypes.c_float),
        ("def_down_flat", ctypes.c_float),
        ("hp_regen", ctypes.c_float),
        ("death_boom_atk_scale", ctypes.c_float),
        ("death_boom_radius", ctypes.c_float),
        ("damage_reduction", ctypes.c_float),
        ("refraction_res", ctypes.c_float),
        ("phys_hitrate", ctypes.c_float),
        ("arts_hitrate", ctypes.c_float),
        ("def_ignore_pct", ctypes.c_float),
        ("res_ignore_flat", ctypes.c_float),
        ("charge_speed_bonus", ctypes.c_float),
        ("charge_atk_scale", ctypes.c_float),
        ("aura_dps", ctypes.c_float),
        ("aura_radius", ctypes.c_float),
        ("aura_active_during_revive", ctypes.c_int32),
    ]


class CRangeOffset(ctypes.Structure):
    _fields_ = [
        ("row_off", ctypes.c_int32),
        ("col_off", ctypes.c_int32),
    ]


class CAllySpec(ctypes.Structure):
    _fields_ = [
        ("row", ctypes.c_int32),
        ("col", ctypes.c_int32),
        ("dir", ctypes.c_int32),
        ("cost", ctypes.c_float),
        ("max_hp", ctypes.c_float),
        ("defense", ctypes.c_float),
        ("skill_defense", ctypes.c_float),
        ("res", ctypes.c_float),
        ("block_cnt", ctypes.c_int32),
        ("skill_block_cnt", ctypes.c_int32),
        ("base_atk", ctypes.c_float),
        ("skill_atk", ctypes.c_float),
        ("base_interval", ctypes.c_float),
        ("skill_interval", ctypes.c_float),
        ("base_targets", ctypes.c_int32),
        ("skill_targets", ctypes.c_int32),
        ("skill_hits", ctypes.c_int32),
        ("base_dmg_type", ctypes.c_int32),
        ("skill_dmg_type", ctypes.c_int32),
        ("ally_splash_radius", ctypes.c_float),
        ("sp_cost", ctypes.c_float),
        ("init_sp", ctypes.c_float),
        ("sp_mode", ctypes.c_int32),
        ("skill_type", ctypes.c_int32),
        ("max_charges", ctypes.c_int32),
        ("skill_duration", ctypes.c_float),
        ("is_infinite", ctypes.c_int32),
        ("is_power_strike", ctypes.c_int32),
        ("is_ammo_skill", ctypes.c_int32),
        ("ammo_max", ctypes.c_int32),
        ("skill_dp_gain", ctypes.c_float),
        ("self_hps", ctypes.c_float),
        ("skill_regen_hps", ctypes.c_float),
        ("unblocked_regen_hps", ctypes.c_float),
        ("global_regen_hps", ctypes.c_float),
        ("sp_aura_bonus", ctypes.c_float),
        ("respawn_time", ctypes.c_float),
        ("squad_respawn_mult", ctypes.c_float),
        ("retreat_refund_ratio", ctypes.c_float),
        ("dp_on_kill", ctypes.c_float),
        ("dp_on_hit", ctypes.c_float),
        ("unlock_at_sec", ctypes.c_float),
        ("can_hit_air", ctypes.c_int32),
        ("air_priority", ctypes.c_int32),
        ("is_pure_heal", ctypes.c_int32),
        ("is_hybrid_heal", ctypes.c_int32),
        ("is_ranged", ctypes.c_int32),
        ("reveals_stealth", ctypes.c_int32),
        ("is_fast_redeploy", ctypes.c_int32),
        ("is_vanguard", ctypes.c_int32),
        ("can_high_melee", ctypes.c_int32),
        ("cannot_be_healed", ctypes.c_int32),
        ("no_redeploy_cost_inc", ctypes.c_int32),
        ("free_first_deploy", ctypes.c_int32),
        ("uses_deploy_limit", ctypes.c_int32),
        ("pre_deployed", ctypes.c_int32),
        ("excluded", ctypes.c_int32),
        ("retreat_policy", ctypes.c_int32),
        ("skill_timing", ctypes.c_int32),
        ("taunt_level", ctypes.c_int32),
        ("dmg_reduction", ctypes.c_float),
        ("skill_dmg_reduction", ctypes.c_float),
        ("dodge_prob", ctypes.c_float),
        ("frontswing_sec", ctypes.c_float),
        ("innate_stealth", ctypes.c_int32),
        ("skill_stealth", ctypes.c_int32),
        ("lord_ranged_penalty", ctypes.c_int32),
        ("skill_stops_attacking", ctypes.c_int32),
        ("lifesteal_flat_per_hit", ctypes.c_float),
        ("lifesteal_max_targets", ctypes.c_int32),
        ("shield_init_stacks", ctypes.c_int32),
        ("shield_max_stacks", ctypes.c_int32),
        ("shield_interval", ctypes.c_float),
        ("shield_break_heal_ratio", ctypes.c_float),
        ("shield_break_sp", ctypes.c_float),
        ("barrier_on_deploy_ratio", ctypes.c_float),
        ("barrier_on_kill_ratio", ctypes.c_float),
        ("barrier_max_ratio", ctypes.c_float),
        ("skill_cast_barrier_ratio", ctypes.c_float),
        ("skill_cast_heal_ratio", ctypes.c_float),
        ("talent_def_ignore_flat", ctypes.c_float),
        ("talent_def_ignore_pct", ctypes.c_float),
        ("talent_res_ignore_flat", ctypes.c_float),
        ("talent_res_ignore_pct", ctypes.c_float),
        ("talent_crit_mult", ctypes.c_float),
        ("skill_def_shred_flat", ctypes.c_float),
        ("skill_def_shred_pct", ctypes.c_float),
        ("skill_res_shred_flat", ctypes.c_float),
        ("skill_res_shred_pct", ctypes.c_float),
        ("basic_sluggish_sec", ctypes.c_float),
        ("skill_sluggish_sec", ctypes.c_float),
        ("tile_def_mult", ctypes.c_float),
        ("tile_regen_hps", ctypes.c_float),
        ("tile_regen_pct_per_sec", ctypes.c_float),
        ("tile_hazard_dps", ctypes.c_float),
        ("tile_air_atk_mult", ctypes.c_float),
        ("tile_aspd_bonus", ctypes.c_float),
        ("tile_atk_mult", ctypes.c_float),
        ("tile_volcano_dmg", ctypes.c_float),
        ("tile_volcano_cd", ctypes.c_float),
        ("tile_camo", ctypes.c_int32),
        ("base_range_offset", ctypes.c_int32),
        ("base_range_len", ctypes.c_int32),
        ("skill_range_offset", ctypes.c_int32),
        ("skill_range_len", ctypes.c_int32),
        ("base_off_offset", ctypes.c_int32),
        ("base_off_len", ctypes.c_int32),
        ("skill_off_offset", ctypes.c_int32),
        ("skill_off_len", ctypes.c_int32),
        ("has_redeploy_target", ctypes.c_int32),
        ("redeploy_row", ctypes.c_int32),
        ("redeploy_col", ctypes.c_int32),
        ("redeploy_dir", ctypes.c_int32),
        ("redeploy_base_off", ctypes.c_int32),
        ("redeploy_base_len", ctypes.c_int32),
        ("redeploy_skill_off", ctypes.c_int32),
        ("redeploy_skill_len", ctypes.c_int32),
        ("redeploy_tile_def_mult", ctypes.c_float),
        ("redeploy_tile_regen_hps", ctypes.c_float),
        ("redeploy_tile_regen_pct", ctypes.c_float),
        ("redeploy_tile_hazard_dps", ctypes.c_float),
        ("redeploy_tile_air_mult", ctypes.c_float),
        ("redeploy_tile_aspd_bonus", ctypes.c_float),
        ("redeploy_tile_atk_mult", ctypes.c_float),
        ("redeploy_tile_volcano_dmg", ctypes.c_float),
        ("redeploy_tile_volcano_cd", ctypes.c_float),
        ("redeploy_tile_camo", ctypes.c_int32),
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
        ("global_periodic_true_dps", ctypes.c_float),
        ("high_hp_thresh", ctypes.c_float),
        ("has_distinct_high_hp", ctypes.c_int32),
        ("respect_input_order", ctypes.c_int32),
        ("total_counted_enemies", ctypes.c_int32),
        ("snapshot_interval", ctypes.c_float),
        ("record_frames", ctypes.c_int32),
    ]


class CSimEvent(ctypes.Structure):
    _fields_ = [
        ("time_sec", ctypes.c_float),
        ("kind", ctypes.c_int32),
        ("actor_idx", ctypes.c_int32),
        ("col", ctypes.c_int32),
        ("row", ctypes.c_int32),
        ("prev_col", ctypes.c_int32),
        ("prev_row", ctypes.c_int32),
        ("extra", ctypes.c_int32),
    ]


class CFrameHeader(ctypes.Structure):
    _fields_ = [
        ("time_sec", ctypes.c_float),
        ("dp", ctypes.c_float),
        ("life_points", ctypes.c_int32),
        ("killed", ctypes.c_int32),
        ("total_enemies", ctypes.c_int32),
        ("deploy_used", ctypes.c_int32),
        ("deploy_limit", ctypes.c_int32),
        ("next_deploy_uid", ctypes.c_int32),
        ("next_deploy_cost", ctypes.c_int32),
        ("retreat_count", ctypes.c_int32),
        ("enemy_offset", ctypes.c_int32),
        ("enemy_len", ctypes.c_int32),
        ("ally_offset", ctypes.c_int32),
        ("ally_len", ctypes.c_int32),
        ("cd_offset", ctypes.c_int32),
        ("cd_len", ctypes.c_int32),
        ("blast_offset", ctypes.c_int32),
        ("blast_len", ctypes.c_int32),
    ]


class CFrameEnemy(ctypes.Structure):
    _fields_ = [
        ("col", ctypes.c_float),
        ("row", ctypes.c_float),
        ("hp_ratio", ctypes.c_float),
        ("spec_idx", ctypes.c_int32),
        ("is_fly", ctypes.c_uint8),
        ("is_boss", ctypes.c_uint8),
        ("is_stealth", ctypes.c_uint8),
        ("is_reviving", ctypes.c_uint8),
        ("is_blocked", ctypes.c_uint8),
        ("is_waiting", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 2),
    ]


class CFrameAlly(ctypes.Structure):
    _fields_ = [
        ("uid", ctypes.c_int32),
        ("col", ctypes.c_int32),
        ("row", ctypes.c_int32),
        ("dir", ctypes.c_int32),
        ("deploy_order", ctypes.c_int32),
        ("hp_ratio", ctypes.c_float),
        ("barrier_ratio", ctypes.c_float),
        ("sp_ratio", ctypes.c_float),
        ("skill_ratio", ctypes.c_float),
        ("shield_stacks", ctypes.c_int32),
        ("ammo_left", ctypes.c_int32),
        ("ammo_max", ctypes.c_int32),
        ("skill_active", ctypes.c_uint8),
        ("has_skill", ctypes.c_uint8),
        ("sp_ready", ctypes.c_uint8),
        ("is_infinite_active", ctypes.c_uint8),
    ]


class CFrameCooldown(ctypes.Structure):
    _fields_ = [
        ("uid", ctypes.c_int32),
        ("cooldown_left", ctypes.c_float),
    ]


class CFrameBlast(ctypes.Structure):
    _fields_ = [
        ("col", ctypes.c_float),
        ("row", ctypes.c_float),
        ("radius", ctypes.c_float),
        ("actor_idx", ctypes.c_int32),
        ("is_arts", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 3),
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
        ("retreats", ctypes.c_int32),
        ("duration_sec", ctypes.c_float),
        ("peak_dp_wait_sec", ctypes.c_float),
        ("unkilled_damage_progress", ctypes.c_float),
        ("boss_damage_progress", ctypes.c_float),
        ("event_count", ctypes.c_int32),
        ("frame_count", ctypes.c_int32),
        ("frame_enemy_count", ctypes.c_int32),
        ("frame_ally_count", ctypes.c_int32),
        ("frame_cd_count", ctypes.c_int32),
        ("frame_blast_count", ctypes.c_int32),
    ]


class CEpisodeSlice(ctypes.Structure):
    _fields_ = [
        ("cfg", CStageConfig),
        ("ally_offset", ctypes.c_int32),
        ("num_allies", ctypes.c_int32),
        ("ev_offset", ctypes.c_int32),
        ("max_events", ctypes.c_int32),
    ]


_LIB_CACHE: ctypes.CDLL | None = None
_LIB_MTIME: float = 0.0
_LOAD_FAILED: bool = False
_LOAD_FAILED_SRC_MTIME: float = 0.0


def reset_fast_sim_cache() -> None:
    """Clear cached ctypes library handles and stage packing caches."""
    global _LIB_CACHE, _LIB_MTIME, _LOAD_FAILED, _LOAD_FAILED_SRC_MTIME
    _LIB_CACHE = None
    _LIB_MTIME = 0.0
    _LOAD_FAILED = False
    _LOAD_FAILED_SRC_MTIME = 0.0
    _PACKED_STAGE_CACHE.clear()
    _ALLY_TEMPLATE_CACHE.clear()
    _RANGE_OFFSET_CACHE.clear()


def _bind_lib_signatures(lib: ctypes.CDLL) -> None:
    c_fp = ctypes.POINTER(ctypes.c_float)
    c_ip = ctypes.POINTER(ctypes.c_int32)
    c_u8p = ctypes.POINTER(ctypes.c_uint8)
    c_vp = ctypes.c_void_p
    c_vpp = ctypes.POINTER(ctypes.c_void_p)

    stage_route_spawn_types = [
        ctypes.POINTER(CRouteStep),
        c_fp,
        ctypes.c_int32,
        ctypes.POINTER(CRouteMeta),
        ctypes.c_int32,
        ctypes.POINTER(CSpawnSpec),
        ctypes.c_int32,
    ]
    stage_grid_types = [
        c_u8p,
        c_u8p,
        c_u8p,
        c_fp,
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
        c_u8p,
        c_u8p,
    ]

    lib.fast_sim_abi_version.argtypes = []
    lib.fast_sim_abi_version.restype = ctypes.c_int32

    lib.simulate_upstream_battle.argtypes = [
        ctypes.POINTER(CStageConfig),
        *stage_route_spawn_types,
        ctypes.POINTER(CAllySpec),
        ctypes.c_int32,
        c_ip,
        ctypes.c_int32,
        ctypes.POINTER(CRangeOffset),
        ctypes.c_int32,
        *stage_grid_types,
        ctypes.POINTER(CSimEvent),
        ctypes.c_int32,
        ctypes.POINTER(CFrameHeader),
        ctypes.c_int32,
        ctypes.POINTER(CFrameEnemy),
        ctypes.c_int32,
        ctypes.POINTER(CFrameAlly),
        ctypes.c_int32,
        ctypes.POINTER(CFrameCooldown),
        ctypes.c_int32,
        ctypes.POINTER(CFrameBlast),
        ctypes.c_int32,
        ctypes.POINTER(CSimResult),
    ]
    lib.simulate_upstream_battle.restype = None

    lib.simulate_upstream_batch.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        *stage_route_spawn_types,
        ctypes.POINTER(CAllySpec),
        c_ip,
        ctypes.c_int32,
        ctypes.POINTER(CRangeOffset),
        ctypes.c_int32,
        *stage_grid_types,
        ctypes.POINTER(CEpisodeSlice),
        ctypes.c_int32,
        ctypes.POINTER(CSimEvent),
        ctypes.POINTER(CSimResult),
        ctypes.c_int32,
    ]
    lib.simulate_upstream_batch.restype = None

    lib.cpp_env_create.argtypes = [
        ctypes.POINTER(CStageConfig),
        *stage_route_spawn_types,
        ctypes.POINTER(CAllySpec),
        ctypes.c_int32,
        c_ip,
        ctypes.c_int32,
        ctypes.POINTER(CRangeOffset),
        ctypes.c_int32,
        *stage_grid_types,
    ]
    lib.cpp_env_create.restype = c_vp

    lib.cpp_env_destroy.argtypes = [c_vp]
    lib.cpp_env_destroy.restype = None

    lib.cpp_env_reset.argtypes = [c_vp, c_fp, c_u8p]
    lib.cpp_env_reset.restype = None

    lib.cpp_env_step.argtypes = [
        c_vp,
        ctypes.c_int32,
        ctypes.c_int32,
        c_fp,
        c_fp,
        c_u8p,
        c_u8p,
    ]
    lib.cpp_env_step.restype = None

    lib.cpp_env_is_done.argtypes = [c_vp]
    lib.cpp_env_is_done.restype = ctypes.c_int32

    lib.cpp_env_current_time.argtypes = [c_vp]
    lib.cpp_env_current_time.restype = ctypes.c_float

    lib.cpp_vec_env_reset_batch.argtypes = [
        c_vpp,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        c_fp,
        c_u8p,
        ctypes.c_int32,
    ]
    lib.cpp_vec_env_reset_batch.restype = None

    lib.cpp_vec_env_step_batch.argtypes = [
        c_vpp,
        c_ip,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        c_fp,
        c_fp,
        c_u8p,
        c_u8p,
        ctypes.c_int32,
    ]
    lib.cpp_vec_env_step_batch.restype = None


def compile_fast_sim(force: bool = False, out_path: Path = FAST_SIM_LIB) -> Path:
    """Compile `src/sim/fast_sim.cpp` into the native shared library for the current OS."""
    global _LIB_CACHE, _LIB_MTIME, _LOAD_FAILED
    if not FAST_SIM_CPP.exists():
        raise FileNotFoundError(f"C++ simulator source missing: {FAST_SIM_CPP}")
    if (
        not force
        and out_path.exists()
        and out_path.stat().st_mtime >= FAST_SIM_CPP.stat().st_mtime
    ):
        return out_path

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp{out_path.suffix}")

    try:
        if sys.platform == "win32":
            cl_exe = shutil.which("cl")
            if cl_exe is not None:
                with tempfile.TemporaryDirectory() as tmpdir:
                    obj_path = Path(tmpdir) / "fast_sim.obj"
                    cmd = [
                        cl_exe,
                        "/nologo",
                        "/std:c++17",
                        "/O2",
                        "/LD",
                        "/GR-",
                        "/EHs-c-",
                        str(FAST_SIM_CPP),
                        f"/Fo{obj_path}",
                        f"/Fe{tmp_path}",
                    ]
                    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            else:
                compiler = shutil.which("g++") or shutil.which("clang++")
                if compiler is None:
                    raise RuntimeError("No C++ compiler (cl / g++ / clang++) found on PATH.")
                cmd = [
                    compiler,
                    "-std=c++17",
                    "-O3",
                    "-Wall",
                    "-Wextra",
                    "-fno-exceptions",
                    "-fno-rtti",
                    "-pthread",
                    "-shared",
                    str(FAST_SIM_CPP),
                    "-o",
                    str(tmp_path),
                ]
                subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        elif sys.platform == "darwin":
            compiler = shutil.which("clang++") or shutil.which("g++")
            if compiler is None:
                raise RuntimeError("No C++ compiler (clang++ / g++) found on PATH.")
            cmd = [
                compiler,
                "-std=c++17",
                "-O3",
                "-Wall",
                "-Wextra",
                "-fno-exceptions",
                "-fno-rtti",
                "-pthread",
                "-dynamiclib",
                "-fPIC",
                str(FAST_SIM_CPP),
                "-o",
                str(tmp_path),
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        else:
            compiler = shutil.which("g++") or shutil.which("clang++")
            if compiler is None:
                raise RuntimeError("No C++ compiler (g++ / clang++) found on PATH.")
            cmd = [
                compiler,
                "-std=c++17",
                "-O3",
                "-Wall",
                "-Wextra",
                "-fno-exceptions",
                "-fno-rtti",
                "-pthread",
                "-shared",
                "-fPIC",
                str(FAST_SIM_CPP),
                "-o",
                str(tmp_path),
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise

    _LIB_CACHE = None
    _LIB_MTIME = 0.0
    _LOAD_FAILED = False
    return out_path


def load_fast_sim_lib(auto_build: bool = True) -> ctypes.CDLL | None:
    """Load the native simulator library, building on demand when possible, else returning None."""
    global _LIB_CACHE, _LIB_MTIME, _LOAD_FAILED, _LOAD_FAILED_SRC_MTIME
    src_exists = FAST_SIM_CPP.exists()
    src_mtime = FAST_SIM_CPP.stat().st_mtime if src_exists else 0.0

    if _LOAD_FAILED and src_mtime == _LOAD_FAILED_SRC_MTIME:
        return None
    if src_mtime != _LOAD_FAILED_SRC_MTIME:
        _LOAD_FAILED = False

    stale = (not FAST_SIM_LIB.exists()) or (src_exists and FAST_SIM_LIB.stat().st_mtime < src_mtime)
    if stale:
        if not auto_build:
            return None
        try:
            compile_fast_sim(force=True)
        except Exception:
            _LOAD_FAILED = True
            _LOAD_FAILED_SRC_MTIME = src_mtime
            return None

    try:
        cur_mtime = FAST_SIM_LIB.stat().st_mtime
        if _LIB_CACHE is not None and cur_mtime == _LIB_MTIME:
            return _LIB_CACHE
        lib = ctypes.CDLL(str(FAST_SIM_LIB))
        _bind_lib_signatures(lib)
        if int(lib.fast_sim_abi_version()) != EXPECTED_ABI_VERSION:
            if not auto_build:
                return None
            compile_fast_sim(force=True)
            cur_mtime = FAST_SIM_LIB.stat().st_mtime
            lib = ctypes.CDLL(str(FAST_SIM_LIB))
            _bind_lib_signatures(lib)
            if int(lib.fast_sim_abi_version()) != EXPECTED_ABI_VERSION:
                _LOAD_FAILED = True
                _LOAD_FAILED_SRC_MTIME = src_mtime
                return None
        _LIB_CACHE = lib
        _LIB_MTIME = cur_mtime
        _LOAD_FAILED = False
        return lib
    except Exception:
        _LOAD_FAILED = True
        _LOAD_FAILED_SRC_MTIME = src_mtime
        return None


def is_fast_sim_available(auto_build: bool = False) -> bool:
    return load_fast_sim_lib(auto_build=auto_build) is not None


def _compute_tile_props(
    stage: StageProfile, row: int, col: int
) -> tuple[float, float, float, float, float, float, float, float, float, int]:
    cell = stage.tile_grid[row][col]
    tk = cell.tile_key
    tbb = cell.blackboard or {}
    if tk == "tile_defup":
        tile_def_m = 1.25
    elif tk in ("tile_corrosion", "tile_corrosion_2", "tile_defbreak"):
        d_bb = float(tbb.get("def", -0.25))
        tile_def_m = max(0.25, 1.0 + d_bb) if (d_bb < 0.0 and abs(d_bb) <= 1.0) else 0.75
    else:
        tile_def_m = 1.0

    tile_regen_pct = float(tbb.get("HP_RECOVERY_PER_SEC_BY_MAX_HP_RATIO", 0.0)) if tk == "tile_healing" else 0.0
    tile_regen = 0.0 if tile_regen_pct > 0.0 else (45.0 if tk == "tile_healing" else 0.0)
    tile_volc_dmg = float(tbb.get("damage", 0.0)) if tk in ("tile_volcano", "tile_volspread") else 0.0
    tile_volc_cd = (
        0.5 * (float(tbb.get("cd_min", 10.0)) + float(tbb.get("cd_max", 10.0)))
        if tile_volc_dmg > 0.0
        else 0.0
    )
    if tk in ("tile_toxic", "tile_toxichill", "tile_toxicroad", "tile_toxicwall"):
        tile_haz = max(15.0, float(tbb.get("damage", 40.0)))
    elif tile_volc_dmg > 0.0:
        tile_haz = 0.0
    elif tk in HAZARD_TILE_KEYS and tk not in (
        "tile_corrosion",
        "tile_corrosion_2",
        "tile_defbreak",
        "tile_mire",
        "tile_quicksand",
    ):
        tile_haz = 35.0
    else:
        tile_haz = 0.0
    tile_air_m = max(1.0, float(tbb.get("atk_scale", 1.20))) if tk == "tile_gazebo" else 1.0
    tile_aspd_b = (
        float(tbb.get("attack_speed", 0.0))
        if tk == "tile_gazebo"
        else (-30.0 if tk in ("tile_deepwater", "tile_deepsea") else 0.0)
    )
    tile_atk_m = 1.0
    if tk in ("tile_yinyang_road", "tile_yinyang_wall"):
        yy_s = float(tbb.get("buff_yinyang[same].atk_scale", 0.0))
        if yy_s > 0.5:
            tile_atk_m = yy_s
    tile_camo = 1 if tk in CAMOUFLAGE_TILE_KEYS else 0
    return (
        tile_def_m,
        tile_regen,
        tile_regen_pct,
        tile_haz,
        tile_air_m,
        tile_aspd_b,
        tile_atk_m,
        tile_volc_dmg,
        tile_volc_cd,
        tile_camo,
    )


def _check_enemy_unsupported(en: Any) -> str | None:
    if en.aoe_skill_atk_scale > 0.0 and en.aoe_skill_cooldown > 0.0:
        return "enemy_aoe_skill"
    if en.power_skill_atk_scale > 0.0 and en.power_skill_cooldown > 0.0:
        return "enemy_power_skill"
    if en.dot_skill_dps > 0.0 and en.dot_skill_cooldown > 0.0:
        return "enemy_dot_skill"
    if en.is_enemy_healer:
        return "enemy_healer"
    if en.blink_dist > 0.0:
        return "enemy_blink"
    if en.stun_on_hit_sec > 0.0:
        return "enemy_stun_on_hit"
    if en.barrier_hp > 0.0:
        return "enemy_barrier"
    if en.deals_elemental or en.ep_damage_ratio > 0.0 or bool(en.elemental_type):
        return "enemy_elemental"
    if en.cold_duration > 0.0 or en.freeze_on_death_sec > 0.0:
        return "enemy_cold_freeze"
    if en.skill_aspd_debuff < 0.0:
        return "enemy_aspd_debuff"
    if en.bind_duration > 0.0:
        return "enemy_bind"
    if en.enemy_shield_stacks > 0:
        return "enemy_shield"
    if en.reflect_damage_scale > 0.0:
        return "enemy_reflect"
    if en.summon_enemy_id and en.summon_cooldown > 0.0:
        return "enemy_summon"
    if en.ally_enemy_atk_buff_pct > 0.0 or en.ally_enemy_def_buff_flat > 0.0:
        return "enemy_global_aura"
    if en.death_spawn_count > 0 and bool(en.death_spawn_enemy_id):
        return "enemy_custom_death_spawn"
    return None


def _check_ally_unsupported(u: "_AllyUnit") -> str | None:
    if u.is_token or u.is_trap or u.hint.is_token:
        return "ally_token_or_trap"
    if u.hint.loadout.operator.char_id in ("trap_012_mine", "trap_018_bomb"):
        return "stage_card_device"
    if u.requires_owner_range or u.is_kaltsit or u.is_mon3tr or u.is_wandering_medic:
        return "ally_special_archetype"
    for attr in (
        "is_liberator",
        "is_phalanx",
        "is_dollkeeper",
        "is_bard",
        "is_merchant",
        "is_geek",
        "is_therapist",
        "is_fortress",
        "is_chain_caster",
        "is_chain_medic",
        "is_mystic_caster",
        "is_funnel_caster",
        "is_spreadshooter",
        "is_deadeye",
        "is_besieger",
        "is_incantation_medic",
        "is_abjurer",
        "is_duelist",
        "is_hunter",
        "is_loopshooter",
        "can_shift",
        "can_silence",
        "skill_undying",
        "talent_revive_once",
        "is_anchor_dash_skill",
    ):
        if getattr(u, attr, False):
            return f"ally_{attr}"
    if u.shift_mode or u.shift_push_dist > 0.0 or u.ally_elem_type:
        return "ally_shift_or_elem"
    if u.auto_spawn_spec is not None:
        return "ally_auto_spawn"
    if u.robot_respawn_mult != 1.0 or u.token_respawn_delta != 0.0:
        return "ally_special_respawn"
    for attr in (
        "talent_undying_duration",
        "skill_zone_dps_ratio",
        "skill_hp_drain_hps",
        "skill_invuln_startup",
        "skill_hp_bonus",
        "berserk_max_aspd",
        "on_kill_aspd_step",
        "basic_cold_sec",
        "skill_cold_sec",
        "first_hit_bind_sec",
        "skill_stun_sec",
        "skill_bind_sec",
        "skill_levitate_sec",
        "skill_sleep_sec",
        "skill_fear_sec",
        "ally_ep_per_hit_ratio",
        "ally_ep_aura_ratio",
        "range_res_shred_pct",
        "range_def_shred_flat",
        "range_slow_pct",
        "skill_range_slow_pct",
        "talent_fragile_pct",
        "skill_arts_fragile_pct",
        "skill_enemy_dot_dps",
        "range_ally_def_flat",
        "skill_range_ally_def_pct",
        "range_ally_res_flat",
        "skill_range_ally_res_pct",
        "skill_range_ally_arts_dodge",
        "skill_range_ally_heal_ratio",
        "squad_prof_atk_pct",
        "squad_prof_sp_aura",
        "heal_sp_bonus",
        "talent_dmg_threshold",
        "talent_reflect_atk_scale",
        "periodic_sp_gain",
        "time_stack_max",
        "on_deploy_aoe_atk_scale",
        "on_deploy_barrier_ratio",
        "on_deploy_def_pct",
        "barrier_thorns_atk_scale",
        "race_dmg_reduction",
        "on_damaged_heal_flat",
        "on_kill_stat_max_stacks",
    ):
        if getattr(u, attr, 0.0) > 0.0:
            return f"ally_{attr}"
    return None


@dataclass
class PackedStageSchedule:
    stage_id: str
    stage_sig: tuple[Any, ...]
    schedule: StageBattleSchedule
    runes: StageRuneModifiers
    rows: int
    cols: int
    grid_size: int
    unsupported_reason: str | None
    total_counted_enemies: int
    high_hp_thresh: float
    has_distinct_high_hp: int
    spawn_names: tuple[str, ...]
    spawn_ids: tuple[str, ...]
    spawn_threat_meta: tuple[tuple[float, float, tuple[tuple[int, int, float], ...], bool, bool], ...]
    stage_ref_threat: float
    steps_arr: Any
    cum_dist_arr: Any
    routes_arr: Any
    spawns_arr: Any
    num_steps: int
    num_routes: int
    num_spawns: int
    tile_icestr: np.ndarray
    tile_forbid: np.ndarray
    tile_buildable: np.ndarray
    tile_threat: np.ndarray
    tile_def_mult: np.ndarray
    tile_regen_hps: np.ndarray
    tile_regen_pct: np.ndarray
    tile_hazard_dps: np.ndarray
    tile_air_mult: np.ndarray
    tile_aspd_bonus: np.ndarray
    tile_atk_mult: np.ndarray
    tile_volcano_dmg: np.ndarray
    tile_volcano_cd: np.ndarray
    tile_camo: np.ndarray
    tile_hazard_pen: np.ndarray
    tile_defup: np.ndarray
    tile_heal: np.ndarray
    tile_gazebo: np.ndarray
    level_json: Any = None
    schedule_sig: tuple[Any, ...] = ()


def _schedule_cache_sig(schedule: StageBattleSchedule) -> tuple[Any, ...]:
    spawns = schedule.spawns
    return (
        len(spawns),
        len(schedule.routes),
        len(schedule.waves),
        len(schedule.branch_spawns),
        spawns[0].spawn_time if spawns else 0.0,
        spawns[-1].spawn_time if spawns else 0.0,
        spawns[0].enemy.enemy_id if spawns else "",
        spawns[0].enemy.max_hp if spawns else 0.0,
    )


_PACKED_STAGE_CACHE: OrderedDict[tuple[Any, ...], PackedStageSchedule] = OrderedDict()
_PACKED_STAGE_CACHE_MAX = 32
_ALLY_TEMPLATE_CACHE: OrderedDict[tuple[Any, ...], tuple[Any, UserRoster | None, Any]] = OrderedDict()
_ALLY_TEMPLATE_CACHE_MAX = 256
_RANGE_OFFSET_CACHE: OrderedDict[
    tuple[int, int],
    tuple[Any, UserRoster | None, tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]],
] = OrderedDict()
_RANGE_OFFSET_CACHE_MAX = 512


_SIMULATED_PREDEF_DEVICES = frozenset(
    {
        "trap_001_crate",
        "trap_007_ballis",
        "trap_011_ore",
        "trap_012_mine",
        "trap_014_tower",
        "trap_018_bomb",
        "trap_019_electric",
        "trap_050_blizzard",
    }
)


def _build_packed_stage(
    stage: StageProfile,
    schedule: StageBattleSchedule,
    runes: StageRuneModifiers,
    level_json: dict[str, Any] | None,
) -> PackedStageSchedule:
    rows = max(1, int(stage.tiles.rows))
    cols = max(1, int(stage.tiles.cols))
    gs = rows * cols

    unsupported: str | None = None
    for pdev in stage.predefined_devices:
        if (
            (not pdev.is_card)
            and pdev.row >= 0
            and pdev.col >= 0
            and pdev.device_id in _SIMULATED_PREDEF_DEVICES
        ):
            unsupported = f"predefined_device:{pdev.device_id}"
            break
    if unsupported is None and schedule.branch_spawns:
        unsupported = "branch_spawns"

    if unsupported is None:
        for sp in schedule.spawns:
            reason = _check_enemy_unsupported(sp.enemy)
            if reason is not None:
                unsupported = reason
                break

    route_keys = sorted(schedule.routes.keys())
    ridx_map: dict[int, int] = {}
    steps_list: list[CRouteStep] = []
    cum_list: list[float] = []
    routes_list: list[CRouteMeta] = []
    for orig_idx in route_keys:
        rt = schedule.routes[orig_idx]
        ridx_map[orig_idx] = len(routes_list)
        off = len(steps_list)
        cdists = rt.cum_dist_from_end
        n_st = len(rt.steps)
        for i_st, st in enumerate(rt.steps):
            steps_list.append(
                CRouteStep(
                    col=float(st.col),
                    row=float(st.row),
                    wait_sec=float(st.wait_sec),
                    wait_until_play_time=float(st.wait_until_play_time),
                    teleport_jump=1 if st.teleport_jump else 0,
                )
            )
            cd = float(cdists[i_st]) if len(cdists) == n_st else float(max(0, n_st - 1 - i_st))
            cum_list.append(cd)
        routes_list.append(
            CRouteMeta(offset=off, length=n_st, is_fly=1 if rt.motion_mode == "FLY" else 0)
        )

    wave_specs = getattr(schedule, "waves", ()) or ()
    wave_by_idx = {int(ws.wave_idx): ws for ws in wave_specs}

    spawn_list: list[CSpawnSpec] = []
    spawn_names: list[str] = []
    hp_vals: list[float] = []
    total_counted = 0
    for sp in schedule.spawns:
        en = sp.enemy
        hp_vals.append(float(en.max_hp))
        if not en.not_count_in_total:
            total_counted += 1
        spawn_names.append(en.name)
        ws = wave_by_idx.get(int(sp.wave_idx))
        w_pre = float(ws.pre_delay) if ws is not None else 0.0
        w_post = float(ws.post_delay) if ws is not None else 0.0
        w_wait = float(ws.max_wait_sec) if ws is not None else -1.0
        is_air = 1 if (
            en.motion == "FLY"
            or (sp.route_index in schedule.routes and schedule.routes[sp.route_index].motion_mode == "FLY")
        ) else 0
        if en.deals_true_damage:
            dmg_t = 2
        elif en.deals_arts:
            dmg_t = 1
        else:
            dmg_t = 0
        is_rng = 1 if (en.apply_way in ("RANGED", "ALL") and float(en.range_radius) > 0.5) else 0
        boom_sc = float(en.death_boom_atk_scale)
        if boom_sc <= 0.0 and "사망효과" in en.gimmick_tags:
            boom_sc = 2.2
        spawn_list.append(
            CSpawnSpec(
                spawn_time=float(sp.spawn_time),
                rel_spawn_time=float(sp.rel_spawn_time),
                wave_pre_delay=w_pre,
                wave_post_delay=w_post,
                wave_max_wait=w_wait,
                route_idx=ridx_map.get(sp.route_index, -1),
                wave_idx=int(sp.wave_idx),
                not_count_in_total=1 if en.not_count_in_total else 0,
                is_boss=1 if en.level_type == "BOSS" else 0,
                is_elite=1 if en.level_type == "ELITE" else 0,
                max_hp=max(1.0, float(en.max_hp)),
                atk=max(0.0, float(en.atk)),
                defense=max(0.0, float(en.defense)),
                res=float(en.magic_resistance),
                move_speed=float(en.move_speed),
                attack_speed=float(en.attack_speed),
                attack_interval=float(en.base_attack_time),
                range_radius=float(en.range_radius),
                block_cost=max(0, int(en.block_cost)),
                lp_reduce=max(0, int(en.life_point_reduce)),
                dmg_type=dmg_t,
                is_aerial=is_air,
                is_stealth=1 if en.is_stealth else 0,
                is_ranged=is_rng,
                taunt_level=int(en.taunt_level),
                has_revive=1 if en.has_phase_revive else 0,
                multi_target_count=max(1, int(en.multi_target_count)),
                hit_count=max(1, int(en.hit_count)),
                phase1_hit_count=max(1, int(en.phase1_hit_count)),
                death_spawn_count=max(0, int(en.death_spawn_count)),
                revive_hp_ratio=float(en.phase2_hp_ratio or 1.0),
                revive_invuln=float(en.phase_revive_duration or 5.0),
                phase_revive_atk_bonus=float(en.phase_revive_atk_bonus),
                phase1_atk_bonus=float(en.phase1_atk_bonus),
                phase1_def_bonus=float(en.phase1_def_bonus),
                phase1_res_bonus=float(en.phase1_res_bonus),
                phase2_def_bonus=float(en.phase2_def_bonus),
                phase2_def_flat_bonus=float(en.phase2_def_flat_bonus),
                phase2_res_bonus=float(en.phase2_res_bonus),
                phase2_aspd_bonus=float(en.phase2_aspd_bonus),
                phase2_move_speed_bonus=float(en.phase2_move_speed_bonus),
                phase2_bat_delta=float(en.phase2_bat_delta),
                phase2_range_radius=float(en.phase2_range_radius),
                halfhp_def_bonus=float(en.halfhp_def_bonus),
                halfhp_res_bonus=float(en.halfhp_res_bonus),
                enrage_hp_ratio=float(en.enrage_hp_ratio),
                enrage_atk_bonus=float(en.enrage_atk_bonus),
                splash_radius=float(en.splash_radius),
                splash_def_down_pct=float(en.splash_def_down_pct),
                def_down_flat=float(en.def_down_flat),
                hp_regen=float(en.hp_recovery_per_sec),
                death_boom_atk_scale=boom_sc,
                death_boom_radius=float(en.death_boom_radius or 1.45),
                damage_reduction=float(en.damage_reduction),
                refraction_res=float(en.refraction_res),
                phys_hitrate=float(en.phys_hitrate),
                arts_hitrate=float(en.arts_hitrate),
                def_ignore_pct=float(en.def_ignore_pct),
                res_ignore_flat=float(en.res_ignore_flat),
                charge_speed_bonus=float(en.charge_speed_bonus),
                charge_atk_scale=float(en.charge_atk_scale),
                aura_dps=float(en.aura_dps),
                aura_radius=float(en.aura_radius),
                aura_active_during_revive=1 if en.aura_active_during_revive else 0,
            )
        )

    if hp_vals:
        hp_sorted = sorted(hp_vals)
        median_hp = hp_sorted[len(hp_sorted) // 2]
        max_hp_st = hp_sorted[-1]
    else:
        median_hp = 2000.0
        max_hp_st = 2000.0
    high_hp_thresh = max(2400.0, median_hp * 1.55)
    has_distinct = 1 if (max_hp_st >= high_hp_thresh) else 0

    tile_icestr = np.zeros(gs, dtype=np.uint8)
    tile_forbid = np.zeros(gs, dtype=np.uint8)
    tile_buildable = np.zeros(gs, dtype=np.uint8)
    tile_def_mult = np.ones(gs, dtype=np.float32)
    tile_regen_hps = np.zeros(gs, dtype=np.float32)
    tile_regen_pct = np.zeros(gs, dtype=np.float32)
    tile_hazard_dps = np.zeros(gs, dtype=np.float32)
    tile_air_mult = np.ones(gs, dtype=np.float32)
    tile_aspd_bonus = np.zeros(gs, dtype=np.float32)
    tile_atk_mult = np.ones(gs, dtype=np.float32)
    tile_volcano_dmg = np.zeros(gs, dtype=np.float32)
    tile_volcano_cd = np.zeros(gs, dtype=np.float32)
    tile_camo = np.zeros(gs, dtype=np.uint8)
    tile_hazard_pen = np.zeros(gs, dtype=np.uint8)
    tile_defup = np.zeros(gs, dtype=np.uint8)
    tile_heal = np.zeros(gs, dtype=np.uint8)
    tile_gazebo = np.zeros(gs, dtype=np.uint8)

    for r in range(rows):
        for c in range(cols):
            ci = r * cols + c
            cell = stage.tile_grid[r][c]
            tk = cell.tile_key
            if tk == "tile_icestr":
                tile_icestr[ci] = 1
            if (r, c) in runes.forbid_locations:
                tile_forbid[ci] = 1
            tile_buildable[ci] = _BUILDABLE_MAP.get(cell.buildable_type, 0)
            if tk in HAZARD_TILE_KEYS and tk not in ("tile_mire", "tile_quicksand", "tile_icestr"):
                tile_hazard_pen[ci] = 1
            elif tk == "tile_defup":
                tile_defup[ci] = 1
            elif tk == "tile_healing":
                tile_heal[ci] = 1
            elif tk == "tile_gazebo":
                tile_gazebo[ci] = 1

            td, tr, trp, th, ta, taspd, tatk, tvd, tvc, tcam = _compute_tile_props(stage, r, c)
            tile_def_mult[ci] = td
            tile_regen_hps[ci] = tr
            tile_regen_pct[ci] = trp
            tile_hazard_dps[ci] = th
            tile_air_mult[ci] = ta
            tile_aspd_bonus[ci] = taspd
            tile_atk_mult[ci] = tatk
            tile_volcano_dmg[ci] = tvd
            tile_volcano_cd[ci] = tvc
            tile_camo[ci] = tcam

    from src.sim.danger_zone import compute_stage_danger_map, score_enemy_threat_weight

    enemy_w_cache: dict[str, float] = {
        en.enemy_id: score_enemy_threat_weight(en) for en in stage.enemies.entries
    }
    stage_ref_threat = max(3.2, max(enemy_w_cache.values(), default=2.0) * 1.35)
    spawn_ids: list[str] = []
    spawn_threat_meta: list[tuple[float, float, tuple[tuple[int, int, float], ...], bool, bool]] = []
    spread_cache: dict[float, tuple[tuple[int, int, float], ...]] = {}
    for sp in schedule.spawns:
        en = sp.enemy
        spawn_ids.append(en.enemy_id)
        w_e = enemy_w_cache.get(en.enemy_id)
        if w_e is None:
            w_e = score_enemy_threat_weight(en)
            enemy_w_cache[en.enemy_id] = w_e
        e_atk_f = (float(en.atk) / 350.0) * (1.35 if (en.deals_arts or en.deals_true_damage) else 1.0)
        e_atk_f *= 1.0 + (0.6 if en.splash_radius > 0.0 else 0.0) + (0.5 if en.aoe_skill_radius > 0.0 else 0.0)
        is_r_e = en.apply_way in ("RANGED", "ALL") and float(en.range_radius) > 0.5
        p_rad = max(
            float(en.range_radius) if is_r_e else 0.0,
            float(en.aoe_skill_radius),
            float(en.aura_radius),
        )
        offs_cached = spread_cache.get(p_rad)
        if offs_cached is None:
            if p_rad >= 0.9:
                r_int = int(math.ceil(min(4.0, p_rad)))
                pts: list[tuple[int, int, float]] = []
                for dr in range(-r_int, r_int + 1):
                    for dc in range(-r_int, r_int + 1):
                        d_pt = math.hypot(dr, dc)
                        if d_pt <= p_rad + 0.15:
                            fall = 1.0 - 0.35 * (d_pt / max(1.0, p_rad + 0.15))
                            pts.append((dr, dc, e_atk_f * 0.55 * fall if False else 0.55 * fall))
                offs_cached = tuple(pts)
            else:
                offs_cached = ()
            spread_cache[p_rad] = offs_cached
        spawn_threat_meta.append(
            (w_e, e_atk_f, offs_cached, en.apply_way != "NONE", en.level_type == "BOSS")
        )

    danger_map = compute_stage_danger_map(stage, level_json)
    if danger_map.enemy_threat.size == gs:
        tile_threat = np.ascontiguousarray(danger_map.enemy_threat, dtype=np.float32).ravel()
    else:
        tile_threat = np.zeros(gs, dtype=np.float32)

    num_steps = len(steps_list)
    num_routes = len(routes_list)
    num_spawns = len(spawn_list)
    steps_arr = (CRouteStep * max(1, num_steps))(*steps_list)
    cum_dist_arr = (ctypes.c_float * max(1, num_steps))(*cum_list)
    routes_arr = (CRouteMeta * max(1, num_routes))(*routes_list)
    spawns_arr = (CSpawnSpec * max(1, num_spawns))(*spawn_list)

    sig = (
        stage.stage_id,
        stage.character_limit,
        stage.max_life_point,
        stage.initial_cost,
        stage.max_cost,
        float(stage.cost_increase_time),
        rows,
        cols,
        runes.global_lifepoint,
        runes.global_max_cost,
        float(runes.global_initial_cost_add),
        float(runes.cost_recovery_mul),
        int(runes.global_placable_delta),
        bool(runes.disable_natural_dp),
        runes.forbid_locations,
    )
    return PackedStageSchedule(
        stage_id=stage.stage_id,
        stage_sig=sig,
        schedule=schedule,
        runes=runes,
        rows=rows,
        cols=cols,
        grid_size=gs,
        unsupported_reason=unsupported,
        total_counted_enemies=total_counted,
        high_hp_thresh=float(high_hp_thresh),
        has_distinct_high_hp=has_distinct,
        spawn_names=tuple(spawn_names),
        spawn_ids=tuple(spawn_ids),
        spawn_threat_meta=tuple(spawn_threat_meta),
        stage_ref_threat=float(stage_ref_threat),
        steps_arr=steps_arr,
        cum_dist_arr=cum_dist_arr,
        routes_arr=routes_arr,
        spawns_arr=spawns_arr,
        num_steps=num_steps,
        num_routes=num_routes,
        num_spawns=num_spawns,
        tile_icestr=tile_icestr,
        tile_forbid=tile_forbid,
        tile_buildable=tile_buildable,
        tile_threat=tile_threat,
        tile_def_mult=tile_def_mult,
        tile_regen_hps=tile_regen_hps,
        tile_regen_pct=tile_regen_pct,
        tile_hazard_dps=tile_hazard_dps,
        tile_air_mult=tile_air_mult,
        tile_aspd_bonus=tile_aspd_bonus,
        tile_atk_mult=tile_atk_mult,
        tile_volcano_dmg=tile_volcano_dmg,
        tile_volcano_cd=tile_volcano_cd,
        tile_camo=tile_camo,
        tile_hazard_pen=tile_hazard_pen,
        tile_defup=tile_defup,
        tile_heal=tile_heal,
        tile_gazebo=tile_gazebo,
        level_json=level_json,
        schedule_sig=_schedule_cache_sig(schedule),
    )


def get_packed_stage(
    stage: StageProfile,
    schedule: StageBattleSchedule,
    runes: StageRuneModifiers,
    level_json: dict[str, Any] | None,
    *,
    challenge_mode: bool,
) -> PackedStageSchedule:
    key = ("sched", id(schedule), stage.stage_id, bool(challenge_mode))
    sig_now = (
        stage.stage_id,
        stage.character_limit,
        stage.max_life_point,
        stage.initial_cost,
        stage.max_cost,
        float(stage.cost_increase_time),
        max(1, int(stage.tiles.rows)),
        max(1, int(stage.tiles.cols)),
        runes.global_lifepoint,
        runes.global_max_cost,
        float(runes.global_initial_cost_add),
        float(runes.cost_recovery_mul),
        int(runes.global_placable_delta),
        bool(runes.disable_natural_dp),
        runes.forbid_locations,
    )
    sched_sig = _schedule_cache_sig(schedule)
    cached = _PACKED_STAGE_CACHE.get(key)
    if cached is not None and cached.schedule is schedule and cached.stage_sig == sig_now and cached.runes == runes:
        _PACKED_STAGE_CACHE.move_to_end(key)
        return cached
    lvl_key = ("lvl", stage.stage_id, bool(challenge_mode), id(level_json)) if level_json is not None else None
    if lvl_key is not None:
        cached_lvl = _PACKED_STAGE_CACHE.get(lvl_key)
        if (
            cached_lvl is not None
            and cached_lvl.level_json is level_json
            and cached_lvl.stage_sig == sig_now
            and cached_lvl.runes == runes
            and cached_lvl.schedule_sig == sched_sig
        ):
            _PACKED_STAGE_CACHE.move_to_end(lvl_key)
            _PACKED_STAGE_CACHE[key] = cached_lvl
            while len(_PACKED_STAGE_CACHE) > _PACKED_STAGE_CACHE_MAX:
                _PACKED_STAGE_CACHE.popitem(last=False)
            return cached_lvl
    packed = _build_packed_stage(stage, schedule, runes, level_json)
    _PACKED_STAGE_CACHE[key] = packed
    if lvl_key is not None:
        _PACKED_STAGE_CACHE[lvl_key] = packed
    while len(_PACKED_STAGE_CACHE) > _PACKED_STAGE_CACHE_MAX:
        _PACKED_STAGE_CACHE.popitem(last=False)
    return packed


def explain_cpp_fallback(
    stage: StageProfile,
    placements: Sequence[TilePlacementHint],
    *,
    schedule: StageBattleSchedule,
    runes: StageRuneModifiers,
    roster: UserRoster | None = None,
    challenge_mode: bool = False,
    snapshot_interval: float = 0.60,
    level_json: dict[str, Any] | None = None,
    allies: Sequence["_AllyUnit"] | None = None,
) -> str | None:
    """Return a concise fallback reason string if C++ fast-sim cannot run this call, else None."""
    del snapshot_interval  # ABI=2 supports both headless search and 3D playback frames
    packed = get_packed_stage(stage, schedule, runes, level_json, challenge_mode=challenge_mode)
    if packed.unsupported_reason is not None:
        return packed.unsupported_reason
    if any(h.is_token or h.loadout.operator.char_id in ("trap_012_mine", "trap_018_bomb") for h in placements):
        return "ally_token_or_card"
    if allies is not None:
        for u in allies:
            reason = _check_ally_unsupported(u)
            if reason is not None:
                return reason
    return None


def _build_allies_for_cpp(
    stage: StageProfile,
    placements: Sequence[TilePlacementHint],
    *,
    schedule: StageBattleSchedule,
    runes: StageRuneModifiers,
    roster: UserRoster | None,
    respect_input_order: bool,
    retreat_policies: dict[tuple[int, int], str] | None,
    skill_timings: dict[tuple[int, int], str] | None,
    redeploy_targets: dict[tuple[int, int], TilePlacementHint] | None,
) -> tuple[list["_AllyUnit"], list[str]]:
    from src.sim.battle_sim import (
        _auto_deploy_sort_key,
        _build_ally_unit,
        _estimate_unit_wave_windows,
    )

    pol_map = retreat_policies or {}
    sk_timing_map = skill_timings or {}
    redep_map = redeploy_targets or {}
    allies: list[_AllyUnit] = []
    for hint in placements:
        uid = len(allies)
        if not hint.is_token:
            cache_key = (
                id(hint.loadout),
                id(roster),
                stage.stage_id,
                hint.role_tag,
                bool(hint.pre_deployed),
            )
            cached = _ALLY_TEMPLATE_CACHE.get(cache_key)
            if cached is not None and cached[0] is hint.loadout and cached[1] is roster:
                _ALLY_TEMPLATE_CACHE.move_to_end(cache_key)
                tmpl = cached[2]
                tp = _compute_tile_props(stage, hint.row, hint.col)
                base_c = set(hint.base_range_cells) if hint.base_range_cells else {(int(hint.row), int(hint.col))}
                skill_c = set(hint.skill_range_cells) if hint.skill_range_cells else set(base_c)
                unit = copy.copy(tmpl)
                unit.uid = uid
                unit.hint = hint
                unit.original_rc = (int(hint.row), int(hint.col))
                unit.base_cells = base_c
                unit.skill_cells = skill_c
                unit.hp = float(tmpl.max_hp)
                unit.anchor_origin_hint = hint if getattr(tmpl, "is_anchor_dash_skill", False) else None
                unit.first_hit_eids = set()
                unit.blocked_enemy_ids = []
                unit.tile_def_mult = float(tp[0])
                unit.tile_regen_hps = float(tp[1])
                unit.tile_regen_pct_per_sec = float(tp[2])
                unit.tile_hazard_dps = float(tp[3])
                unit.tile_air_atk_mult = float(tp[4])
                unit.tile_aspd_bonus = float(tp[5])
                unit.tile_atk_mult = float(tp[6])
                unit.tile_volcano_dmg = float(tp[7])
                unit.tile_volcano_cd = float(tp[8])
                unit.tile_camouflage = bool(tp[9])
            else:
                unit = _build_ally_unit(uid, hint, stage, roster)
                if not unit.is_trap:
                    tmpl = copy.copy(unit)
                    tmpl.first_hit_eids = set()
                    tmpl.blocked_enemy_ids = []
                    tmpl.anchor_origin_hint = None
                    _ALLY_TEMPLATE_CACHE[cache_key] = (hint.loadout, roster, tmpl)
                    if len(_ALLY_TEMPLATE_CACHE) > _ALLY_TEMPLATE_CACHE_MAX:
                        _ALLY_TEMPLATE_CACHE.popitem(last=False)
        else:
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
            b_side = "RANGED" if unit.is_ranged else "MELEE"
            for pm_r, bm_r, sc_r in runes.char_cost_rules:
                if (pm_r == "ALL" or pm_r == unit.profession) and (bm_r == "ALL" or bm_r == b_side):
                    unit.deploy_cost = float(max(0, int(round(unit.deploy_cost * sc_r))))
            for pm_r, bm_r, dv_r in runes.char_block_rules:
                if (pm_r == "ALL" or pm_r == unit.profession) and (bm_r == "ALL" or bm_r == b_side):
                    unit.base_block = max(0, unit.base_block + dv_r)
                    unit.active_block = max(0, unit.active_block + dv_r)
            cid_u = hint.loadout.operator.char_id
            if cid_u in schedule.predef_unlock_times and any(
                pu.char_id == cid_u and pu.hidden and not pu.pre_deployed for pu in stage.predefined_units
            ):
                unit.unlock_at_sec = float(schedule.predef_unlock_times[cid_u])
        rc_key = (hint.row, hint.col)
        pol = pol_map.get(rc_key, "auto")
        if pol in _RETREAT_POLICY_MAP:
            unit.retreat_policy = pol
        sk_tm = sk_timing_map.get(rc_key, "auto")
        if sk_tm in _SKILL_TIMING_MAP:
            unit.skill_timing = sk_tm
        if rc_key in redep_map and not hint.is_token:
            unit.redeploy_hint = redep_map[rc_key]
        allies.append(unit)

    if respect_input_order:
        deploy_queue = allies
    else:
        first_arrival, _ = _estimate_unit_wave_windows(allies, schedule)
        valid_arrs = [v for v in first_arrival.values() if v < 9000.0]
        earliest_arr = min(valid_arrs) if valid_arrs else 0.0
        has_ranged_threat = (float(stage.enemies.ranged_enemy_count) / max(1, int(stage.enemies.total_enemies))) >= 0.12
        deploy_queue = sorted(
            allies,
            key=lambda u: _auto_deploy_sort_key(
                u, first_arrival=first_arrival, has_ranged_threat=has_ranged_threat, earliest_arrival=earliest_arr
            ),
        )
    deploy_labels = [u.label for u in deploy_queue if not u.is_token]
    return deploy_queue, deploy_labels


def _format_summary(
    *,
    cleared: bool,
    stars: int,
    t: float,
    killed: int,
    total_enemies: int,
    leaked: int,
    life_points: int,
    max_lp: int,
    ally_deaths: int,
    retreats: int,
    events: Sequence[SimEvent],
) -> str:
    first_leak = next((ev for ev in events if ev.kind == "LEAK"), None)
    first_down = next((ev for ev in events if ev.kind == "ALLY_DOWN"), None)
    ret_txt = f" · 전술퇴각 {retreats}회" if retreats > 0 else ""
    down_note = f" · 전투불능 {ally_deaths}회" if ally_deaths > 0 else ""
    if cleared and stars == 3:
        return f"3★ 클리어 추정 ({t:.0f}초 · 처치 {killed}/{total_enemies} · 누수 0{down_note}{ret_txt})"
    if cleared:
        detail_bits = []
        if leaked > 0 and first_leak:
            detail_bits.append(
                f"LP {life_points}/{max_lp} · 누수 {leaked}체 (최초 {first_leak.time_sec:.0f}초 {first_leak.actor})"
            )
        else:
            detail_bits.append(f"LP {life_points}/{max_lp}")
        if ally_deaths > 0 and first_down:
            detail_bits.append(f"전투불능 {ally_deaths}회 (최초 {first_down.time_sec:.0f}초 {first_down.actor})")
        if retreats > 0:
            detail_bits.append(f"전술퇴각 {retreats}회")
        return f"{stars}★ 클리어 추정 ({t:.0f}초 · {' / '.join(detail_bits)})"
    if life_points <= 0:
        cause = (
            f"방어 목표 HP 0 도달 — {first_leak.time_sec:.0f}초 [{first_leak.actor}] 누수"
            if first_leak
            else "방어 목표 HP 0 도달"
        )
    else:
        cause = "시간 초과 (잔여 적 미처치)"
    down_txt = f" · {first_down.time_sec:.0f}초 [{first_down.actor}] 전투불능" if first_down else ""
    return f"실패 추정 — {cause}{down_txt} (LP {life_points}/{max_lp}, 처치 {killed}/{total_enemies}, 누수 {leaked}{ret_txt})"


def _stage_route_spawn_args(packed: PackedStageSchedule) -> tuple[Any, ...]:
    return (
        packed.steps_arr,
        packed.cum_dist_arr,
        packed.num_steps,
        packed.routes_arr,
        packed.num_routes,
        packed.spawns_arr,
        packed.num_spawns,
    )


def _stage_grid_args(packed: PackedStageSchedule) -> tuple[Any, ...]:
    c_fp = ctypes.POINTER(ctypes.c_float)
    c_u8p = ctypes.POINTER(ctypes.c_uint8)
    return (
        packed.tile_icestr.ctypes.data_as(c_u8p),
        packed.tile_forbid.ctypes.data_as(c_u8p),
        packed.tile_buildable.ctypes.data_as(c_u8p),
        packed.tile_threat.ctypes.data_as(c_fp),
        packed.tile_def_mult.ctypes.data_as(c_fp),
        packed.tile_regen_hps.ctypes.data_as(c_fp),
        packed.tile_regen_pct.ctypes.data_as(c_fp),
        packed.tile_hazard_dps.ctypes.data_as(c_fp),
        packed.tile_air_mult.ctypes.data_as(c_fp),
        packed.tile_aspd_bonus.ctypes.data_as(c_fp),
        packed.tile_atk_mult.ctypes.data_as(c_fp),
        packed.tile_volcano_dmg.ctypes.data_as(c_fp),
        packed.tile_volcano_cd.ctypes.data_as(c_fp),
        packed.tile_camo.ctypes.data_as(c_u8p),
        packed.tile_hazard_pen.ctypes.data_as(c_u8p),
        packed.tile_defup.ctypes.data_as(c_u8p),
        packed.tile_heal.ctypes.data_as(c_u8p),
        packed.tile_gazebo.ctypes.data_as(c_u8p),
    )


def _build_episode_specs(
    packed: PackedStageSchedule,
    stage: StageProfile,
    placements: Sequence[TilePlacementHint],
    *,
    schedule: StageBattleSchedule,
    runes: StageRuneModifiers,
    roster: UserRoster | None,
    respect_input_order: bool,
    retreat_policies: dict[tuple[int, int], str] | None,
    skill_timings: dict[tuple[int, int], str] | None,
    redeploy_targets: dict[tuple[int, int], TilePlacementHint] | None,
    pre_deployed_rcs: set[tuple[int, int]] | None,
    range_cells_flat: list[int],
    range_offsets_flat: list[CRangeOffset],
    dt: float,
    snapshot_interval: float,
    record_frames: bool,
    force_cpp: bool,
) -> tuple[list["_AllyUnit"], list[str], list[CAllySpec], CStageConfig, int] | None:
    deploy_queue, deploy_labels = _build_allies_for_cpp(
        stage,
        placements,
        schedule=schedule,
        runes=runes,
        roster=roster,
        respect_input_order=respect_input_order,
        retreat_policies=retreat_policies,
        skill_timings=skill_timings,
        redeploy_targets=redeploy_targets,
    )

    if not force_cpp:
        for u in deploy_queue:
            if _check_ally_unsupported(u) is not None:
                return None

    cols = packed.cols
    pre_dep_set = set(pre_deployed_rcs or ())
    ally_specs: list[CAllySpec] = []

    def _append_cells(cells: Sequence[tuple[int, int]]) -> tuple[int, int]:
        off = len(range_cells_flat)
        for rr, cc in cells:
            if 0 <= rr < packed.rows and 0 <= cc < cols:
                range_cells_flat.append(rr * cols + cc)
        return off, len(range_cells_flat) - off

    def _append_offsets(offs: Sequence[tuple[int, int]]) -> tuple[int, int]:
        off = len(range_offsets_flat)
        for ro, co in offs:
            range_offsets_flat.append(CRangeOffset(row_off=int(ro), col_off=int(co)))
        return off, len(range_offsets_flat) - off

    for u in deploy_queue:
        h = u.hint
        b_off, b_len = _append_cells(u.base_cells)
        s_off, s_len = _append_cells(u.skill_cells)

        ro_key = (id(h.loadout), id(roster))
        ro_cached = _RANGE_OFFSET_CACHE.get(ro_key)
        if ro_cached is not None and ro_cached[0] is h.loadout and ro_cached[1] is roster:
            _RANGE_OFFSET_CACHE.move_to_end(ro_key)
            b_offs, s_offs = ro_cached[2], ro_cached[3]
        else:
            eff_ph = h.loadout.operator.max_phase
            if roster is not None:
                sp_ro = resolve_operator_spec(h.loadout.operator, roster)
                if sp_ro.available:
                    eff_ph = sp_ro.phase
            raw_b, raw_s, _, _ = get_loadout_range_offsets(h.loadout, phase=eff_ph)
            b_offs = tuple(raw_b)
            s_offs = tuple(raw_s)
            _RANGE_OFFSET_CACHE[ro_key] = (h.loadout, roster, b_offs, s_offs)
            if len(_RANGE_OFFSET_CACHE) > _RANGE_OFFSET_CACHE_MAX:
                _RANGE_OFFSET_CACHE.popitem(last=False)
        bo_off, bo_len = _append_offsets(b_offs)
        so_off, so_len = _append_offsets(s_offs)

        has_redep = 0
        rd_row, rd_col, rd_dir = h.row, h.col, h.direction
        rd_bo, rd_bl, rd_so, rd_sl = 0, 0, 0, 0
        rd_props = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0)
        if u.redeploy_hint is not None:
            has_redep = 1
            rh = u.redeploy_hint
            rd_row, rd_col, rd_dir = rh.row, rh.col, rh.direction
            rd_bo, rd_bl = _append_cells(rh.base_range_cells or ((rh.row, rh.col),))
            rd_so, rd_sl = _append_cells(rh.skill_range_cells or rh.base_range_cells or ((rh.row, rh.col),))
            rd_props = _compute_tile_props(stage, rh.row, rh.col)

        is_excl = (
            h.loadout.operator.char_id in runes.excluded_char_ids
            or u.profession in runes.excluded_professions
        )
        can_high_m = h.loadout.features.get("high_ground_melee", 0.0) >= 0.5
        ally_specs.append(
            CAllySpec(
                row=int(h.row),
                col=int(h.col),
                dir=int(h.direction),
                cost=float(u.deploy_cost),
                max_hp=float(u.max_hp),
                defense=float(u.base_def),
                skill_defense=float(u.active_def),
                res=float(u.res),
                block_cnt=int(u.base_block),
                skill_block_cnt=int(u.active_block),
                base_atk=float(u.base_atk),
                skill_atk=float(u.active_atk),
                base_interval=max(0.20, float(u.base_bat)),
                skill_interval=max(0.20, float(u.active_bat)),
                base_targets=max(1, int(u.base_targets)),
                skill_targets=max(1, int(u.active_targets)),
                skill_hits=max(1, int(u.hit_count)),
                base_dmg_type=_DMG_TYPE_MAP.get(u.damage_type, 0),
                skill_dmg_type=_DMG_TYPE_MAP.get(u.active_damage_type, 0),
                ally_splash_radius=float(u.ally_splash_radius),
                sp_cost=float(u.sp_cost),
                init_sp=float(u.init_sp),
                sp_mode=_SP_MODE_MAP.get(u.sp_type, 0),
                skill_type=_SKILL_TYPE_MAP.get(u.skill_type, 0),
                max_charges=max(1, int(u.max_charges)),
                skill_duration=float(u.duration),
                is_infinite=1 if u.is_infinite else 0,
                is_power_strike=1 if u.is_power_strike else 0,
                is_ammo_skill=1 if u.is_ammo_skill else 0,
                ammo_max=int(u.ammo_max),
                skill_dp_gain=float(u.dp_gen_amount),
                self_hps=float(u.self_hps),
                skill_regen_hps=float(u.skill_regen_hps),
                unblocked_regen_hps=float(u.unblocked_regen_hps),
                global_regen_hps=float(u.global_regen_hps),
                sp_aura_bonus=float(u.sp_aura_bonus),
                respawn_time=float(u.respawn_time),
                squad_respawn_mult=float(u.squad_respawn_mult),
                retreat_refund_ratio=float(u.retreat_refund_ratio),
                dp_on_kill=float(u.dp_on_kill),
                dp_on_hit=float(u.dp_on_hit),
                unlock_at_sec=float(u.unlock_at_sec),
                can_hit_air=0 if u.ground_only else 1,
                air_priority=1 if u.air_priority else 0,
                is_pure_heal=1 if u.is_pure_heal else 0,
                is_hybrid_heal=1 if u.is_hybrid_heal else 0,
                is_ranged=1 if u.is_ranged else 0,
                reveals_stealth=1 if u.can_stealth_reveal else 0,
                is_fast_redeploy=1 if u.is_fast_redeploy else 0,
                is_vanguard=1 if h.role_tag == "뱅가드" else 0,
                can_high_melee=1 if can_high_m else 0,
                cannot_be_healed=1 if u.cannot_be_healed_by_allies else 0,
                no_redeploy_cost_inc=1 if u.no_redeploy_cost_inflation else 0,
                free_first_deploy=1 if u.free_first_deploy else 0,
                uses_deploy_limit=1 if u.uses_deploy_limit else 0,
                pre_deployed=1 if (h.pre_deployed or (h.row, h.col) in pre_dep_set) else 0,
                excluded=1 if is_excl else 0,
                retreat_policy=_RETREAT_POLICY_MAP.get(u.retreat_policy, 0),
                skill_timing=_SKILL_TIMING_MAP.get(u.skill_timing, 0),
                taunt_level=int(u.taunt),
                dmg_reduction=float(u.dmg_reduction),
                skill_dmg_reduction=float(u.skill_dmg_reduction),
                dodge_prob=float(u.dodge_prob),
                frontswing_sec=float(u.frontswing_sec),
                innate_stealth=1 if u.innate_stealth else 0,
                skill_stealth=1 if u.skill_stealth else 0,
                lord_ranged_penalty=1 if u.lord_ranged_penalty else 0,
                skill_stops_attacking=1 if u.skill_stops_attacking else 0,
                lifesteal_flat_per_hit=float(u.lifesteal_flat_per_hit),
                lifesteal_max_targets=max(1, int(u.lifesteal_max_targets)),
                shield_init_stacks=int(u.shield_init_stacks),
                shield_max_stacks=int(u.shield_max_stacks),
                shield_interval=float(u.shield_interval),
                shield_break_heal_ratio=float(u.shield_break_heal_ratio),
                shield_break_sp=float(u.shield_break_sp),
                barrier_on_deploy_ratio=float(u.barrier_on_deploy_ratio),
                barrier_on_kill_ratio=float(u.barrier_on_kill_ratio),
                barrier_max_ratio=float(u.barrier_max_ratio),
                skill_cast_barrier_ratio=float(u.skill_cast_barrier_ratio),
                skill_cast_heal_ratio=float(u.skill_cast_heal_ratio),
                talent_def_ignore_flat=float(u.talent_def_ignore_flat),
                talent_def_ignore_pct=float(u.talent_def_ignore_pct),
                talent_res_ignore_flat=float(u.talent_res_ignore_flat),
                talent_res_ignore_pct=float(u.talent_res_ignore_pct),
                talent_crit_mult=float(u.talent_crit_mult),
                skill_def_shred_flat=float(u.skill_def_shred_flat),
                skill_def_shred_pct=float(u.skill_def_shred_pct),
                skill_res_shred_flat=float(u.skill_res_shred_flat),
                skill_res_shred_pct=float(u.skill_res_shred_pct),
                basic_sluggish_sec=float(u.basic_sluggish_sec),
                skill_sluggish_sec=float(u.skill_sluggish_sec),
                tile_def_mult=float(u.tile_def_mult),
                tile_regen_hps=float(u.tile_regen_hps),
                tile_regen_pct_per_sec=float(u.tile_regen_pct_per_sec),
                tile_hazard_dps=float(u.tile_hazard_dps),
                tile_air_atk_mult=float(u.tile_air_atk_mult),
                tile_aspd_bonus=float(u.tile_aspd_bonus),
                tile_atk_mult=float(u.tile_atk_mult),
                tile_volcano_dmg=float(u.tile_volcano_dmg),
                tile_volcano_cd=float(u.tile_volcano_cd),
                tile_camo=1 if u.tile_camouflage else 0,
                base_range_offset=b_off,
                base_range_len=b_len,
                skill_range_offset=s_off,
                skill_range_len=s_len,
                base_off_offset=bo_off,
                base_off_len=bo_len,
                skill_off_offset=so_off,
                skill_off_len=so_len,
                has_redeploy_target=has_redep,
                redeploy_row=int(rd_row),
                redeploy_col=int(rd_col),
                redeploy_dir=int(rd_dir),
                redeploy_base_off=rd_bo,
                redeploy_base_len=rd_bl,
                redeploy_skill_off=rd_so,
                redeploy_skill_len=rd_sl,
                redeploy_tile_def_mult=float(rd_props[0]),
                redeploy_tile_regen_hps=float(rd_props[1]),
                redeploy_tile_regen_pct=float(rd_props[2]),
                redeploy_tile_hazard_dps=float(rd_props[3]),
                redeploy_tile_air_mult=float(rd_props[4]),
                redeploy_tile_aspd_bonus=float(rd_props[5]),
                redeploy_tile_atk_mult=float(rd_props[6]),
                redeploy_tile_volcano_dmg=float(rd_props[7]),
                redeploy_tile_volcano_cd=float(rd_props[8]),
                redeploy_tile_camo=int(rd_props[9]),
            )
        )

    max_lp = max(1, int(runes.global_lifepoint if runes.global_lifepoint is not None else stage.max_life_point))
    init_dp = max(0.0, float(stage.initial_cost) + float(runes.global_initial_cost_add))
    max_dp = float(runes.global_max_cost if runes.global_max_cost is not None else stage.max_cost)
    dp_rate = (
        0.0
        if runes.disable_natural_dp
        else (1.0 / max(0.1, float(stage.cost_increase_time))) * max(0.1, float(runes.cost_recovery_mul))
    )
    char_limit = max(1, int(stage.character_limit) + int(runes.global_placable_delta))

    cfg = CStageConfig(
        rows=packed.rows,
        cols=packed.cols,
        max_lp=max_lp,
        char_limit=char_limit,
        initial_dp=init_dp,
        max_dp=max_dp,
        dp_rate=dp_rate,
        dt=float(dt),
        max_time=0.0,
        global_kill_dp=float(runes.global_kill_dp_gain),
        global_periodic_true_dps=float(runes.global_periodic_true_dps),
        high_hp_thresh=packed.high_hp_thresh,
        has_distinct_high_hp=packed.has_distinct_high_hp,
        respect_input_order=1 if respect_input_order else 0,
        total_counted_enemies=packed.total_counted_enemies,
        snapshot_interval=float(snapshot_interval),
        record_frames=1 if record_frames else 0,
    )
    return deploy_queue, deploy_labels, ally_specs, cfg, max_lp


def _reconstruct_frames(
    packed: PackedStageSchedule,
    deploy_queue: Sequence["_AllyUnit"],
    frames_arr: Any,
    f_enemies_arr: Any,
    f_allies_arr: Any,
    f_cds_arr: Any,
    f_blasts_arr: Any,
    c_res: CSimResult,
) -> list[SimFrameSnapshot]:
    rows = packed.rows
    cols = packed.cols
    sp_names = packed.spawn_names
    sp_ids = packed.spawn_ids
    sp_meta = packed.spawn_threat_meta
    ref_threat = packed.stage_ref_threat

    ally_meta: list[tuple[str, str, str, tuple[int, int] | None, bool]] = []
    for u in deploy_queue:
        h = u.hint
        icon_id = h.loadout.operator.char_id
        if u.is_token:
            tok_m = next(
                (t for t in h.loadout.operator.tokens if t.name == h.token_name),
                h.loadout.operator.tokens[0] if h.loadout.operator.tokens else None,
            )
            if tok_m is not None:
                icon_id = tok_m.token_id
        ally_meta.append((u.label, h.role_tag, icon_id, h.owner_rc, bool(u.is_token)))

    num_allies = len(deploy_queue)
    num_spawns = packed.num_spawns
    n_frames = max(0, int(c_res.frame_count))
    n_fe_max = max(0, int(c_res.frame_enemy_count))
    n_fa_max = max(0, int(c_res.frame_ally_count))
    n_fc_max = max(0, int(c_res.frame_cd_count))
    n_fb_max = max(0, int(c_res.frame_blast_count))

    f_enemy_cls = SimFrameEnemy
    f_ally_cls = SimFrameAlly
    f_blast_cls = SimFrameBlast
    f_snap_cls = SimFrameSnapshot
    _round = round
    _min = min
    _max = max
    _float = float
    _int = int

    out_frames: list[SimFrameSnapshot] = []
    for fi in range(n_frames):
        fh = frames_arr[fi]
        e_start = _int(fh.enemy_offset)
        e_end = _min(n_fe_max, e_start + _int(fh.enemy_len))
        fr_enemies: list[SimFrameEnemy] = []
        dyn_th: dict[int, float] = {}
        dyn_ex: dict[int, float] = {}
        for ei in range(e_start, e_end):
            fe = f_enemies_arr[ei]
            sp_i = _int(fe.spec_idx)
            e_name = sp_names[sp_i] if 0 <= sp_i < num_spawns else "적"
            e_id = sp_ids[sp_i] if 0 <= sp_i < num_spawns else ""
            fcol = _float(fe.col)
            frow = _float(fe.row)
            fr_enemies.append(
                f_enemy_cls(
                    col=_round(fcol, 2),
                    row=_round(frow, 2),
                    hp_ratio=_round(_float(fe.hp_ratio), 2),
                    is_fly=bool(fe.is_fly),
                    is_boss=bool(fe.is_boss),
                    is_stealth=bool(fe.is_stealth),
                    name=e_name,
                    is_reviving=bool(fe.is_reviving),
                    enemy_id=e_id,
                )
            )
            er = _int(_round(frow))
            ec = _int(_round(fcol))
            if 0 <= er < rows and 0 <= ec < cols and 0 <= sp_i < num_spawns:
                w_e, e_atk_f, p_offs, apply_ok, is_boss = sp_meta[sp_i]
                state_mult = 1.45 if fe.is_waiting else (1.25 if fe.is_blocked else 1.0)
                val_th = w_e * state_mult
                cidx = er * cols + ec
                dyn_th[cidx] = dyn_th.get(cidx, 0.0) + val_th
                sub_th = val_th * 0.28
                if er + 1 < rows:
                    ni = cidx + cols
                    dyn_th[ni] = dyn_th.get(ni, 0.0) + sub_th
                if er > 0:
                    ni = cidx - cols
                    dyn_th[ni] = dyn_th.get(ni, 0.0) + sub_th
                if ec + 1 < cols:
                    ni = cidx + 1
                    dyn_th[ni] = dyn_th.get(ni, 0.0) + sub_th
                if ec > 0:
                    ni = cidx - 1
                    dyn_th[ni] = dyn_th.get(ni, 0.0) + sub_th
                if apply_ok:
                    dyn_ex[cidx] = dyn_ex.get(cidx, 0.0) + e_atk_f * (1.8 if is_boss else 0.9)
                    for dr, dc, mult in p_offs:
                        nr = er + dr
                        nc = ec + dc
                        if 0 <= nr < rows and 0 <= nc < cols:
                            ni = nr * cols + nc
                            dyn_ex[ni] = dyn_ex.get(ni, 0.0) + e_atk_f * mult

        a_start = _int(fh.ally_offset)
        a_end = _min(n_fa_max, a_start + _int(fh.ally_len))
        fr_allies: list[SimFrameAlly] = []
        for ai in range(a_start, a_end):
            fa = f_allies_arr[ai]
            uid = _int(fa.uid)
            lbl, role_tag, icon_id, owner_rc, is_tok = ally_meta[uid] if 0 <= uid < num_allies else ("오퍼레이터", "", "", None, False)
            fr_allies.append(
                f_ally_cls(
                    col=_int(fa.col),
                    row=_int(fa.row),
                    hp_ratio=_round(_float(fa.hp_ratio), 2),
                    skill_active=bool(fa.skill_active),
                    is_token=is_tok,
                    label=lbl,
                    direction=_int(fa.dir),
                    role_tag=role_tag,
                    deploy_order=_int(fa.deploy_order),
                    owner_rc=owner_rc,
                    shield_stacks=_int(fa.shield_stacks),
                    barrier_ratio=_round(_float(fa.barrier_ratio), 2),
                    has_skill=bool(fa.has_skill),
                    sp_ratio=_round(_float(fa.sp_ratio), 2),
                    sp_ready=bool(fa.sp_ready),
                    skill_ratio=_round(_float(fa.skill_ratio), 2),
                    ammo_left=_int(fa.ammo_left),
                    ammo_max=_int(fa.ammo_max),
                    is_infinite_active=bool(fa.is_infinite_active),
                    icon_id=icon_id,
                )
            )

        c_start = _int(fh.cd_offset)
        c_end = _min(n_fc_max, c_start + _int(fh.cd_len))
        cds_list: list[tuple[str, float]] = []
        for ci in range(c_start, c_end):
            fc = f_cds_arr[ci]
            uid = _int(fc.uid)
            lbl = ally_meta[uid][0] if 0 <= uid < num_allies else "오퍼레이터"
            cds_list.append((lbl, _round(_float(fc.cooldown_left), 1)))
        cds_list.sort(key=lambda pair: pair[1])

        b_start = _int(fh.blast_offset)
        b_end = _min(n_fb_max, b_start + _int(fh.blast_len))
        blasts_list: list[SimFrameBlast] = []
        for bi in range(b_start, b_end):
            fb = f_blasts_arr[bi]
            aidx = _int(fb.actor_idx)
            if aidx >= 0:
                b_actor = ally_meta[aidx][0] if aidx < num_allies else "오퍼레이터"
            else:
                sp_i = -(aidx + 1)
                b_actor = sp_names[sp_i] if 0 <= sp_i < num_spawns else "적"
            blasts_list.append(
                f_blast_cls(
                    col=_round(_float(fb.col), 2),
                    row=_round(_float(fb.row), 2),
                    radius=_float(fb.radius),
                    is_arts=bool(fb.is_arts),
                    actor=b_actor,
                )
            )

        danger_list: list[tuple[int, int, float, float]] = []
        if dyn_th or dyn_ex:
            for cidx in dyn_th.keys() | dyn_ex.keys():
                tn = _min(1.0, dyn_th.get(cidx, 0.0) / ref_threat)
                en_v = _min(1.0, dyn_ex.get(cidx, 0.0) / 3.0)
                if _max(tn, en_v) >= 0.24:
                    rr = cidx // cols
                    danger_list.append((rr, cidx - rr * cols, _round(tn, 2), _round(en_v, 2)))

        nw_uid = _int(fh.next_deploy_uid)
        nxt_lbl = ally_meta[nw_uid][0] if 0 <= nw_uid < num_allies else ""
        out_frames.append(
            f_snap_cls(
                time_sec=_round(_float(fh.time_sec), 1),
                dp=_round(_float(fh.dp), 1),
                life_points=_int(fh.life_points),
                killed=_int(fh.killed),
                total_enemies=_int(fh.total_enemies),
                enemies=tuple(fr_enemies),
                allies=tuple(fr_allies),
                deploy_used=_int(fh.deploy_used),
                deploy_limit=_int(fh.deploy_limit),
                next_deploy_label=nxt_lbl,
                next_deploy_cost=_int(fh.next_deploy_cost) if nw_uid >= 0 else 0,
                retreat_count=_int(fh.retreat_count),
                blasts=tuple(blasts_list),
                cooldowns=tuple(cds_list),
                danger_cells=tuple(danger_list),
            )
        )
    return out_frames


def _build_result_from_c(
    stage: StageProfile,
    packed: PackedStageSchedule,
    deploy_queue: Sequence["_AllyUnit"],
    deploy_labels: list[str],
    c_res: CSimResult,
    ev_arr: Any,
    ev_offset: int,
    max_events: int,
    max_lp: int,
    frames: list[SimFrameSnapshot] | None = None,
) -> BattleSimResult:
    num_allies = len(deploy_queue)
    events: list[SimEvent] = []
    ev_n = min(max_events, max(0, int(c_res.event_count)))
    if ev_arr is not None and ev_n > 0:
        for i in range(ev_n):
            ce = ev_arr[ev_offset + i]
            t_ev = round(float(ce.time_sec), 1)
            pos = (int(ce.col), int(ce.row))
            k = int(ce.kind)
            if k == 0:
                actor = deploy_queue[ce.actor_idx].label if 0 <= ce.actor_idx < num_allies else "오퍼레이터"
                detail = "사전 배치 (고정)" if ce.extra != 0 else "배치"
                events.append(SimEvent(t_ev, "DEPLOY", actor, pos, detail))
            elif k == 1:
                actor = deploy_queue[ce.actor_idx].label if 0 <= ce.actor_idx < num_allies else "오퍼레이터"
                detail = f"이동 재배치 ({ce.prev_col},{ce.prev_row})→({ce.col},{ce.row})" if ce.extra != 0 else "재배치"
                events.append(SimEvent(t_ev, "REDEPLOY", actor, pos, detail))
            elif k == 2:
                actor = deploy_queue[ce.actor_idx].label if 0 <= ce.actor_idx < num_allies else "오퍼레이터"
                events.append(SimEvent(t_ev, "RETREAT", actor, pos, f"전술 퇴각 (DP +{int(ce.extra)})"))
            elif k == 3:
                actor = packed.spawn_names[ce.actor_idx] if 0 <= ce.actor_idx < packed.num_spawns else "적"
                events.append(SimEvent(t_ev, "LEAK", actor, pos, f"방어선 돌파 (남은 HP {int(ce.extra)}/{max_lp})"))
            elif k == 4:
                actor = deploy_queue[ce.actor_idx].label if 0 <= ce.actor_idx < num_allies else "오퍼레이터"
                events.append(SimEvent(t_ev, "ALLY_DOWN", actor, pos, "HP 0 퇴각"))
            elif k == 5:
                actor = packed.spawn_names[ce.actor_idx] if 0 <= ce.actor_idx < packed.num_spawns else "보스"
                events.append(SimEvent(t_ev, "BOSS_SPAWN", actor, pos, "보스 출현"))
            elif k == 6:
                actor = packed.spawn_names[ce.actor_idx] if 0 <= ce.actor_idx < packed.num_spawns else "보스"
                events.append(SimEvent(t_ev, "BOSS_KILL", actor, pos, "보스 처치"))
            elif k == 7:
                actor = packed.spawn_names[ce.actor_idx] if 0 <= ce.actor_idx < packed.num_spawns else "보스"
                events.append(SimEvent(t_ev, "REVIVE", actor, pos, f"2페이즈 전환 ({int(ce.extra)}s)"))

    cleared = bool(c_res.cleared)
    stars = int(c_res.stars)
    dur_s = round(float(c_res.duration_sec), 1)
    summary = _format_summary(
        cleared=cleared,
        stars=stars,
        t=dur_s,
        killed=int(c_res.enemies_killed),
        total_enemies=int(c_res.total_enemies),
        leaked=int(c_res.leaked_count),
        life_points=int(c_res.life_points_left),
        max_lp=int(c_res.max_life_points),
        ally_deaths=int(c_res.ally_deaths),
        retreats=int(c_res.retreats),
        events=events,
    )
    return BattleSimResult(
        stage_id=stage.stage_id,
        stage_code=stage.code,
        cleared=cleared,
        stars=stars,
        life_points_left=int(c_res.life_points_left),
        max_life_points=int(c_res.max_life_points),
        enemies_killed=int(c_res.enemies_killed),
        total_enemies=int(c_res.total_enemies),
        leaked_count=int(c_res.leaked_count),
        ally_deaths=int(c_res.ally_deaths),
        duration_sec=dur_s,
        peak_dp_wait_sec=round(float(c_res.peak_dp_wait_sec), 1),
        events=events,
        bottleneck_summary_kr=summary,
        frames=frames if frames is not None else [],
        retreats=int(c_res.retreats),
        deploy_order_labels=deploy_labels,
        unkilled_damage_progress=round(float(c_res.unkilled_damage_progress), 4),
        boss_damage_progress=round(float(c_res.boss_damage_progress), 4),
    )


def try_run_cpp_simulation(
    stage: StageProfile,
    placements: Sequence[TilePlacementHint],
    *,
    schedule: StageBattleSchedule,
    runes: StageRuneModifiers,
    level_json: dict[str, Any] | None = None,
    roster: UserRoster | None = None,
    challenge_mode: bool = False,
    respect_input_order: bool = False,
    retreat_policies: dict[tuple[int, int], str] | None = None,
    skill_timings: dict[tuple[int, int], str] | None = None,
    redeploy_targets: dict[tuple[int, int], TilePlacementHint] | None = None,
    pre_deployed_rcs: set[tuple[int, int]] | None = None,
    dt: float = 0.20,
    snapshot_interval: float = 0.60,
    force_cpp: bool = False,
) -> BattleSimResult | None:
    """Attempt to simulate via the C++17 native engine (headless + 3D frames); returns None to fall back to Python."""
    packed = get_packed_stage(stage, schedule, runes, level_json, challenge_mode=challenge_mode)
    if not force_cpp:
        if packed.unsupported_reason is not None:
            return None
        if any(h.is_token or h.loadout.operator.char_id in ("trap_012_mine", "trap_018_bomb") for h in placements):
            return None

    lib = load_fast_sim_lib(auto_build=True)
    if lib is None:
        if force_cpp:
            raise RuntimeError("C++ fast simulator requested (backend='cpp'), but native library failed to build/load.")
        return None

    record_frames = 0.0 < float(snapshot_interval) < 100.0
    range_cells_flat: list[int] = []
    range_offsets_flat: list[CRangeOffset] = []
    built = _build_episode_specs(
        packed,
        stage,
        placements,
        schedule=schedule,
        runes=runes,
        roster=roster,
        respect_input_order=respect_input_order,
        retreat_policies=retreat_policies,
        skill_timings=skill_timings,
        redeploy_targets=redeploy_targets,
        pre_deployed_rcs=pre_deployed_rcs,
        range_cells_flat=range_cells_flat,
        range_offsets_flat=range_offsets_flat,
        dt=dt,
        snapshot_interval=snapshot_interval,
        record_frames=record_frames,
        force_cpp=force_cpp,
    )
    if built is None:
        return None
    deploy_queue, deploy_labels, ally_specs, cfg, max_lp = built

    num_allies = len(ally_specs)
    allies_arr = (CAllySpec * max(1, num_allies))(*ally_specs)
    num_rc = len(range_cells_flat)
    rc_arr = (ctypes.c_int32 * max(1, num_rc))(*range_cells_flat)
    num_ro = len(range_offsets_flat)
    ro_arr = (CRangeOffset * max(1, num_ro))(*range_offsets_flat)

    max_events = 512
    ev_arr = (CSimEvent * max_events)()
    c_res = CSimResult()

    if record_frames:
        last_st = float(packed.spawns_arr[packed.num_spawns - 1].spawn_time) if packed.num_spawns > 0 else 30.0
        est_max_t = min(900.0, max(120.0, last_st + 200.0))
        max_frames = min(4096, max(128, int(est_max_t / max(0.1, float(snapshot_interval))) + 16))
        max_fe = max_frames * min(128, max(32, packed.num_spawns + 8))
        max_fa = max_frames * max(1, num_allies)
        max_fc = max_frames * max(1, num_allies)
        max_fb = max_frames * 16
        f_hdr_arr = (CFrameHeader * max_frames)()
        f_en_arr = (CFrameEnemy * max_fe)()
        f_al_arr = (CFrameAlly * max_fa)()
        f_cd_arr = (CFrameCooldown * max_fc)()
        f_bl_arr = (CFrameBlast * max_fb)()
    else:
        max_frames = max_fe = max_fa = max_fc = max_fb = 0
        f_hdr_arr = f_en_arr = f_al_arr = f_cd_arr = f_bl_arr = None

    lib.simulate_upstream_battle(
        ctypes.byref(cfg),
        *_stage_route_spawn_args(packed),
        allies_arr,
        num_allies,
        rc_arr,
        num_rc,
        ro_arr,
        num_ro,
        *_stage_grid_args(packed),
        ev_arr,
        max_events,
        f_hdr_arr,
        max_frames,
        f_en_arr,
        max_fe,
        f_al_arr,
        max_fa,
        f_cd_arr,
        max_fc,
        f_bl_arr,
        max_fb,
        ctypes.byref(c_res),
    )

    frames = (
        _reconstruct_frames(packed, deploy_queue, f_hdr_arr, f_en_arr, f_al_arr, f_cd_arr, f_bl_arr, c_res)
        if record_frames
        else []
    )
    return _build_result_from_c(
        stage,
        packed,
        deploy_queue,
        deploy_labels,
        c_res,
        ev_arr,
        0,
        max_events,
        max_lp,
        frames=frames,
    )


def simulate_batch_cpp(
    stage: StageProfile,
    batches: Sequence[
        tuple[
            Sequence[TilePlacementHint],
            dict[tuple[int, int], str] | None,
            dict[tuple[int, int], str] | None,
        ]
    ],
    *,
    level_json: dict[str, Any] | None = None,
    stage_repo: StageRepository | None = None,
    roster: UserRoster | None = None,
    challenge_mode: bool = False,
    respect_input_order: bool = True,
    dt: float = 0.20,
    record_events: bool = True,
    num_threads: int = 0,
    _schedule: StageBattleSchedule | None = None,
) -> list[BattleSimResult] | None:
    """Evaluate a batch of candidate placements in parallel via C++ `std::thread`; returns None if fallback needed."""
    if not batches:
        return []
    from src.sim.battle_sim import _parse_stage_runes, apply_predefined_roster_overlay, extract_battle_schedule

    if _schedule is not None:
        schedule = _schedule
    else:
        if level_json is None and stage_repo is not None:
            level_json = stage_repo.load_level_json_for_stage(stage.stage_id)
        schedule = extract_battle_schedule(stage, level_json, challenge_mode=challenge_mode)

    eff_roster = apply_predefined_roster_overlay(stage, roster)
    runes = (
        _parse_stage_runes(level_json, challenge_mode=challenge_mode, map_rows=stage.tiles.rows)
        if (_schedule is not None and level_json is not None and schedule.runes == StageRuneModifiers())
        else schedule.runes
    )

    packed = get_packed_stage(stage, schedule, runes, level_json, challenge_mode=challenge_mode)
    if packed.unsupported_reason is not None:
        return None

    lib = load_fast_sim_lib(auto_build=True)
    if lib is None:
        return None

    all_ally_specs: list[CAllySpec] = []
    range_cells_flat: list[int] = []
    range_offsets_flat: list[CRangeOffset] = []
    slices: list[CEpisodeSlice] = []
    ep_meta: list[tuple[list["_AllyUnit"], list[str], int]] = []
    per_ep_max_ev = 256 if record_events else 0

    for pl, sk_map, ret_map in batches:
        if any(h.is_token or h.loadout.operator.char_id in ("trap_012_mine", "trap_018_bomb") for h in pl):
            return None
        built = _build_episode_specs(
            packed,
            stage,
            pl,
            schedule=schedule,
            runes=runes,
            roster=eff_roster,
            respect_input_order=respect_input_order,
            retreat_policies=ret_map,
            skill_timings=sk_map,
            redeploy_targets=None,
            pre_deployed_rcs=None,
            range_cells_flat=range_cells_flat,
            range_offsets_flat=range_offsets_flat,
            dt=dt,
            snapshot_interval=9999.0,
            record_frames=False,
            force_cpp=False,
        )
        if built is None:
            return None
        dq, dl, a_specs, cfg, max_lp = built
        ep_idx = len(slices)
        a_off = len(all_ally_specs)
        all_ally_specs.extend(a_specs)
        slices.append(
            CEpisodeSlice(
                cfg=cfg,
                ally_offset=a_off,
                num_allies=len(a_specs),
                ev_offset=ep_idx * per_ep_max_ev,
                max_events=per_ep_max_ev,
            )
        )
        ep_meta.append((dq, dl, max_lp))

    num_ep = len(slices)
    allies_arr = (CAllySpec * max(1, len(all_ally_specs)))(*all_ally_specs)
    num_rc = len(range_cells_flat)
    rc_arr = (ctypes.c_int32 * max(1, num_rc))(*range_cells_flat)
    num_ro = len(range_offsets_flat)
    ro_arr = (CRangeOffset * max(1, num_ro))(*range_offsets_flat)
    slices_arr = (CEpisodeSlice * num_ep)(*slices)
    results_arr = (CSimResult * num_ep)()
    ev_arr = (CSimEvent * (num_ep * per_ep_max_ev))() if per_ep_max_ev > 0 else None

    lib.simulate_upstream_batch(
        packed.rows,
        packed.cols,
        *_stage_route_spawn_args(packed),
        allies_arr,
        rc_arr,
        num_rc,
        ro_arr,
        num_ro,
        *_stage_grid_args(packed),
        slices_arr,
        num_ep,
        ev_arr,
        results_arr,
        int(num_threads),
    )

    return [
        _build_result_from_c(
            stage,
            packed,
            dq,
            dl,
            results_arr[idx],
            ev_arr,
            idx * per_ep_max_ev,
            per_ep_max_ev,
            max_lp,
            frames=[],
        )
        for idx, (dq, dl, max_lp) in enumerate(ep_meta)
    ]


class CppBattleEnv:
    """Step-based RL battle environment backed by persistent C++ `CppEnvHandle`."""

    def __init__(
        self,
        lib: ctypes.CDLL,
        packed: PackedStageSchedule,
        handle: Any,
        num_allies: int,
        ticks_per_step: int,
    ) -> None:
        self._lib = lib
        self._packed = packed
        self._handle = handle
        self._num_allies = int(num_allies)
        self._ticks_per_step = max(1, int(ticks_per_step))
        self._obs_len = 8 + self._num_allies * 10 + 12 * 7
        self._act_len = 1 + 3 * self._num_allies
        self._obs_buf = np.zeros(self._obs_len, dtype=np.float32)
        self._mask_buf = np.zeros(self._act_len, dtype=np.uint8)
        self._rew_buf = (ctypes.c_float * 1)()
        self._done_buf = (ctypes.c_uint8 * 1)()

    def action_space_size(self) -> int:
        return self._act_len

    def obs_size(self) -> int:
        return self._obs_len

    def current_time(self) -> float:
        return float(self._lib.cpp_env_current_time(self._handle)) if self._handle else 0.0

    def is_done(self) -> bool:
        return bool(self._lib.cpp_env_is_done(self._handle)) if self._handle else True

    def reset(self) -> tuple[list[float], list[bool]]:
        self._lib.cpp_env_reset(
            self._handle,
            self._obs_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._mask_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        return self._obs_buf.tolist(), self._mask_buf.astype(bool).tolist()

    def step(self, action: int) -> tuple[list[float], float, bool, list[bool]]:
        self._lib.cpp_env_step(
            self._handle,
            int(action),
            self._ticks_per_step,
            self._obs_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._rew_buf,
            self._done_buf,
            self._mask_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        return (
            self._obs_buf.tolist(),
            float(self._rew_buf[0]),
            bool(self._done_buf[0]),
            self._mask_buf.astype(bool).tolist(),
        )

    def close(self) -> None:
        if self._handle:
            self._lib.cpp_env_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class CppVecEnv:
    """Multi-threaded batch RL environment (`std::thread`) over `CppBattleEnv` handles."""

    def __init__(self, envs: list[CppBattleEnv], num_threads: int = 0) -> None:
        self._envs = envs
        self._num_threads = int(num_threads)
        self._n = len(envs)
        self._lib = envs[0]._lib if envs else None
        self._obs_stride = max((e._obs_len for e in envs), default=92)
        self._mask_stride = max((e._act_len for e in envs), default=1)
        self._handles_arr = (ctypes.c_void_p * max(1, self._n))(*(e._handle for e in envs))
        self._obs_flat = np.zeros((max(1, self._n), self._obs_stride), dtype=np.float32)
        self._masks_flat = np.zeros((max(1, self._n), self._mask_stride), dtype=np.uint8)
        self._rews = np.zeros(max(1, self._n), dtype=np.float32)
        self._dones = np.zeros(max(1, self._n), dtype=np.uint8)
        self._acts = np.zeros(max(1, self._n), dtype=np.int32)
        self._ticks = envs[0]._ticks_per_step if envs else 15

    def num_envs(self) -> int:
        return self._n

    def reset_all(self) -> tuple[list[list[float]], list[list[bool]]]:
        if self._n == 0 or self._lib is None:
            return [], []
        self._lib.cpp_vec_env_reset_batch(
            self._handles_arr,
            self._n,
            self._obs_stride,
            self._mask_stride,
            self._obs_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._masks_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self._num_threads,
        )
        obs = [self._obs_flat[i, : self._envs[i]._obs_len].tolist() for i in range(self._n)]
        masks = [self._masks_flat[i, : self._envs[i]._act_len].astype(bool).tolist() for i in range(self._n)]
        return obs, masks

    def step_all(
        self, actions: Sequence[int]
    ) -> tuple[list[list[float]], list[float], list[bool], list[list[bool]]]:
        if len(actions) != self._n:
            raise ValueError(f"actions len {len(actions)} != num_envs {self._n}")
        if self._n == 0 or self._lib is None:
            return [], [], [], []
        self._acts[:] = [int(a) for a in actions]
        self._lib.cpp_vec_env_step_batch(
            self._handles_arr,
            self._acts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._n,
            self._ticks,
            self._obs_stride,
            self._mask_stride,
            self._obs_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._rews.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._dones.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self._masks_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self._num_threads,
        )
        obs = [self._obs_flat[i, : self._envs[i]._obs_len].tolist() for i in range(self._n)]
        rews = [float(self._rews[i]) for i in range(self._n)]
        dones = [bool(self._dones[i]) for i in range(self._n)]
        masks = [self._masks_flat[i, : self._envs[i]._act_len].astype(bool).tolist() for i in range(self._n)]
        return obs, rews, dones, masks

    def close(self) -> None:
        for env in self._envs:
            env.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def make_cpp_rl_env(
    stage: StageProfile,
    placements: Sequence[TilePlacementHint],
    *,
    level_json: dict[str, Any] | None = None,
    stage_repo: StageRepository | None = None,
    roster: UserRoster | None = None,
    challenge_mode: bool = False,
    dt: float = 1.0 / 30.0,
    ticks_per_step: int = 15,
    _schedule: StageBattleSchedule | None = None,
) -> CppBattleEnv:
    """Create a step-based native C++ RL environment (`CppBattleEnv`)."""
    from src.sim.battle_sim import _parse_stage_runes, apply_predefined_roster_overlay, extract_battle_schedule

    lib = load_fast_sim_lib(auto_build=True)
    if lib is None:
        raise RuntimeError("C++ fast simulator library unavailable.")

    if _schedule is not None:
        schedule = _schedule
    else:
        if level_json is None and stage_repo is not None:
            level_json = stage_repo.load_level_json_for_stage(stage.stage_id)
        schedule = extract_battle_schedule(stage, level_json, challenge_mode=challenge_mode)

    eff_roster = apply_predefined_roster_overlay(stage, roster)
    runes = (
        _parse_stage_runes(level_json, challenge_mode=challenge_mode, map_rows=stage.tiles.rows)
        if (_schedule is not None and level_json is not None and schedule.runes == StageRuneModifiers())
        else schedule.runes
    )
    packed = get_packed_stage(stage, schedule, runes, level_json, challenge_mode=challenge_mode)

    range_cells_flat: list[int] = []
    range_offsets_flat: list[CRangeOffset] = []
    built = _build_episode_specs(
        packed,
        stage,
        placements,
        schedule=schedule,
        runes=runes,
        roster=eff_roster,
        respect_input_order=True,
        retreat_policies=None,
        skill_timings=None,
        redeploy_targets=None,
        pre_deployed_rcs=None,
        range_cells_flat=range_cells_flat,
        range_offsets_flat=range_offsets_flat,
        dt=dt,
        snapshot_interval=9999.0,
        record_frames=False,
        force_cpp=True,
    )
    assert built is not None
    _, _, ally_specs, cfg, _ = built
    num_allies = len(ally_specs)
    allies_arr = (CAllySpec * max(1, num_allies))(*ally_specs)
    num_rc = len(range_cells_flat)
    rc_arr = (ctypes.c_int32 * max(1, num_rc))(*range_cells_flat)
    num_ro = len(range_offsets_flat)
    ro_arr = (CRangeOffset * max(1, num_ro))(*range_offsets_flat)

    handle = lib.cpp_env_create(
        ctypes.byref(cfg),
        *_stage_route_spawn_args(packed),
        allies_arr,
        num_allies,
        rc_arr,
        num_rc,
        ro_arr,
        num_ro,
        *_stage_grid_args(packed),
    )
    if not handle:
        raise RuntimeError("Failed to allocate native C++ RL environment handle.")
    return CppBattleEnv(lib, packed, handle, num_allies, ticks_per_step)


def make_cpp_vec_env(
    stage: StageProfile,
    placements_list: Sequence[Sequence[TilePlacementHint]],
    *,
    level_json: dict[str, Any] | None = None,
    stage_repo: StageRepository | None = None,
    roster: UserRoster | None = None,
    challenge_mode: bool = False,
    dt: float = 1.0 / 30.0,
    ticks_per_step: int = 15,
    num_threads: int = 0,
    _schedule: StageBattleSchedule | None = None,
) -> CppVecEnv:
    """Create a multi-threaded vectorized C++ RL environment (`CppVecEnv`)."""
    envs = [
        make_cpp_rl_env(
            stage,
            pl,
            level_json=level_json,
            stage_repo=stage_repo,
            roster=roster,
            challenge_mode=challenge_mode,
            dt=dt,
            ticks_per_step=ticks_per_step,
            _schedule=_schedule,
        )
        for pl in placements_list
    ]
    return CppVecEnv(envs, num_threads=num_threads)
