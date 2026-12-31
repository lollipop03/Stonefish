"""Python-to-Rust bridge for the native `stonefish_sim` (PyO3 + rayon) combat kernel and RL VecEnv.

Compiles `StageProfile` + `StageBattleSchedule` + `_AllyUnit` specs once into flat Rust structures
(`CompiledStage` / `EpisodeInput`) so 30Hz tactical simulations, evolutionary batches, and
step-based RL rollouts run at native multi-threaded speed while preserving full Python fallback.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Sequence

from src.core.roster import RosterEntry, UserRoster, resolve_operator_spec
from src.ml.active_learner import TilePlacementHint, _classify_unit_role
from src.operators.loadout import OperatorLoadout
from src.sim.battle_sim import (
    _AllyUnit,
    _apply_char_attr_runes,
    _apply_runes_to_enemy_spec,
    _auto_deploy_sort_key,
    _build_ally_unit,
    _build_shieldguard_ally,
    _estimate_unit_wave_windows,
    _lookup_module_attr_bonuses,
    _lookup_potential_bonuses,
    _matches_profession_mask,
    _parse_stage_runes,
    _resolve_phase_talents,
    apply_predefined_roster_overlay,
    extract_battle_schedule,
)
from src.sim.battle_sim_models import (
    CAMOUFLAGE_TILE_KEYS,
    BattleSimResult,
    SimEvent,
    SimFrameAlly,
    SimFrameBlast,
    SimFrameEnemy,
    SimFrameProjectile,
    SimFrameSnapshot,
    StageBattleSchedule,
    StageRuneModifiers,
)
from src.sim.danger_zone import compute_stage_danger_map, score_enemy_threat_weight
from src.sim.stage import HAZARD_TILE_KEYS, StageEnemyEntry, StageProfile, StageRepository, _is_ground_walkable

try:
    import stonefish_sim as _native  # type: ignore[import-not-found]
except Exception:
    _native = None


def is_native_sim_available() -> bool:
    """Return True if the compiled Rust `stonefish_sim` extension is loaded."""
    return _native is not None


def native_engine_info() -> str:
    if _native is None:
        return "unavailable (Python fallback)"
    return str(_native.engine_info())


# Cache compiled stages keyed by (stage_id, challenge_mode)
_COMPILED_STAGE_CACHE: dict[tuple[str, bool], tuple[Any, StageBattleSchedule, StageRuneModifiers]] = {}


def clear_native_stage_cache() -> None:
    _COMPILED_STAGE_CACHE.clear()


# Single Source of Truth (SSOT) for simulator-supported devices & tiles.
# Adding a new device/tile handler here automatically enables it in the simulator
# AND clears the corresponding solid warning in `gimmick_audit`.
SUPPORTED_DEVICE_KINDS: dict[str, str] = {
    "trap_011_ore": "originium_altar",
    "trap_007_ballis": "ballista",
    "trap_012_mine": "mine",
    "trap_018_bomb": "bomb",
    "trap_014_tower": "gramophone",
    "trap_058_gunctrl": "londinium_cannon",
    "trap_050_blizzard": "blizzard",
    "trap_019_electric": "electric",
    "trap_001_crate": "crate",
    "trap_043_dupilr": "pillar",
    "trap_111_wdfarm": "supply",
    "trap_121_gractrl": "gravity_ctrl",
    "trap_141_sheltr": "shelter",
    "trap_247_crfilm": "camera",
    "trap_236_hlnpcs": "npc_turret",
    "trap_186_cnvfwks": "fireworks",
    "trap_060_bouncy": "saints_hand",
    "trap_080_garage": "garage",
    "trap_081_turngear": "turngear",
    "trap_119_rdrepair": "bridge_repair",
    "trap_046_oxygen": "waterproof",
    "trap_267_xdmac1": "avalanche_trig",
    "trap_268_xdmac2": "avalanche_lock",
    "trap_269_xdmac3": "avalanche_shield",
    "trap_139_dhtl": "valve",
    "trap_103_ymdgct": "terrain_dmg_ctrl",
    "trap_265_xdice1": "avalanche_statue",
    "trap_264_xdplat": "avalanche_plat",
    "trap_162_lrctrl": "lr_ctrl",
    "trap_159_lrcore": "lr_core",
    "trap_122_stmpq": "steam_fountain",
    "trap_123_stmbot": "steam_bottle",
    "trap_252_pckstp": "fate_launcher",
    "trap_253_boxnma": "fate_bumper",
    "trap_254_boxmac": "fate_bumper",
    "trap_235_hlnpcm": "sleep_statue",
    "trap_237_hlnpcb": "sleep_healer",
    "trap_250_hlctrl": "sleep_ctrl",
    "trap_270_spawnp": "miner_tunnel",
    "trap_271_fowstn": "pollute_facility",
    "trap_272_nomstn": "crate",
    "trap_020_roadblock": "crate",
    "trap_097_hstone": "shelter",
    "trap_145_edd": "bomb",
    "trap_048_neonlamp": "neon_lamp",
    "trap_328_newlamp": "neon_lamp",
    "trap_061_creep": "creep_ctrl",
    "trap_049_candle": "candle_lamp",
    "trap_062_magicstart": "magic_start",
    "trap_063_magicturn": "magic_turn",
    "trap_064_magiccircle": "magic_circle",
    "trap_040_canoe": "canoe",
    "trap_041_fcanon": "water_cannon",
    "trap_026_inverter": "yinyang_inverter",
    "trap_227_mpweak": "prts_weak",
    "trap_010_frosts": "ice_crystal",
    "trap_042_tidectrl": "tide_ctrl",
    "trap_032_mound": "rubble",
    "trap_036_storm": "sandstorm",
    "trap_034_machst": "reinforce",
    "trap_024_npcsld": "npc_shieldguard",
    "trap_279_pirene": "fountain_basin",
    "trap_134_condtr": "audio_condtr",
    "trap_135_portlent": "portal_entry",
    "trap_136_portlexi": "portal_exit",
    # Wave g12 devices
    "trap_142_barrel": "barrel",
    "trap_181_sgray": "prism_ray",
    "trap_182_sglink": "prism_link",
    "trap_148_amblls": "babel_ballista",
    "trap_147_spblls": "babel_ballista",
    "trap_249_mjcsdw": "mujica_shadow",
    "trap_218_fttree": "forest_tree",
    "trap_219_fttreant": "forest_tree",
    "trap_221_ftshad": "forest_tree",
    "trap_248_crprop": "stage_prop",
    "trap_285_tjggt": "print_type",
    "trap_287_baizi": "print_type",
    "trap_288_zibing": "print_type",
    "trap_289_zicai": "print_type",
    "trap_290_zishi": "print_type",
    "trap_291_zibin": "print_type",
    "trap_292_zishan": "print_type",
    "trap_293_ziren": "print_type",
    "trap_294_ziyou": "print_type",
    "trap_295_ziyin": "print_type",
    "trap_172_trbox": "stage_object",
    "trap_173_slfrut": "stage_object",
    "trap_174_smfrut": "stage_object",
    "trap_175_frfrut": "stage_object",
    "trap_176_frutwn": "stage_object",
    # Wave g13 devices
    "trap_125_bonore": "blood_altar",
    "trap_126_outset": "bomb_outset",
    "trap_140_dhsb": "water_pump",
    "trap_087_allady": "allerdale_guard",
    "trap_117_ltstat": "monastery_statue",
    "trap_156_dsshell": "sea_shell",
    "trap_092_vgctrl": "vendetta_ctrl",
    "trap_184_vtarsn": "arsenal_platform",
    "trap_006_antidr": "anti_drone",
    "trap_078_rmtarms": "power_armor",
    "trap_316_ubtower": "stage_object",
    "trap_317_ubprison": "stage_object",
    "trap_318_ubodst": "stage_object",
    "trap_329_rift": "stage_object",
    "trap_273_pycgp": "stage_object",
    "trap_274_pyctrn": "stage_object",
    "trap_275_pycfly": "stage_object",
    "trap_276_pycstp": "stage_object",
    "trap_281_ctlrol": "stage_object",
    "trap_282_ctlspy": "stage_object",
    # Wave g14 player card & skill devices
    "trap_138_winstone": "flint",
    "trap_045_dublst": "explosive_charge",
    "trap_009_battery": "sp_battery",
    "trap_100_mhlbmb": "originium_barrel",
    "trap_099_mhflsb": "flash_bomb",
    "trap_143_rnfcar": "reinforce",
    "trap_016_peon": "peon",
    "trap_286_tjgsd": "carving_knife",
    "trap_008_farm": "command_terminal",
    "trap_025_prison": "prison_device",
    "trap_033_sbomb": "originium_bomb",
    "trap_211_cjgtow": "flame_tower",
    "trap_171_trpot": "cooking_pot",
    # Wave g15 top missing devices
    "trap_212_cjbtow": "enemy_flame_tower",
    "trap_146_dhdcr": "tianzhu_pillar",
    "trap_098_mire": "mire_ctrl",
    "trap_118_rockfl": "rockfall",
    "trap_157_bounc2": "saints_hand",
    "trap_037_airsup": "air_support",
    "trap_086_larva": "corroded_tree",
    "trap_283_ctlblk": "stage_object",
    "trap_057_wpnsts": "gelato_stop",
    "trap_076_bgarms": "power_armor",
    # Wave g16 top missing devices
    "trap_015_tree": "giant_mushroom",
    "trap_1507_lhukmi": "stage_object",
    "trap_120_rdblock": "stage_object",
    "trap_155_aegiret": "route_beacon",
    "trap_284_ctlzog": "zinogre_charge",
    "trap_038_dsbell": "first_aid_bell",
    "trap_196_cnnon": "blaze_cannon",
    "trap_013_blower": "airflow_blower",
    "trap_124_eradio": "waste_heat_vent",
    "trap_177_tentcl": "stage_object",
    # Wave g17: clear remaining 29 unsupported devices
    "trap_137_winfire": "emergency_heater",
    "trap_005_sensor": "stealth_detector",
    "trap_002_emp": "emp_device",
    "trap_023_ore_friend": "friend_altar",
    "trap_022_frosts_friend": "friend_frost",
    "trap_027_stone": "crate",
    "trap_075_bgarmn": "power_armor",
    "trap_077_rmtarmn": "power_armor",
    "trap_255_pckzhn": "slash_card",
    "trap_127_bldore": "blood_throne",
    "trap_160_lrlgun": "torrent_gun",
    "trap_053_airbomb": "air_bomb",
    "trap_031_sleep": "stage_object",
    "trap_161_lrcage": "stage_object",
    "trap_178_trrbox": "stage_object",
    "trap_288_sunmao": "stage_object",
    "trap_293_suishan": "stage_object",
    "trap_187_arcgacha": "stage_object",
    "trap_188_arcsum1": "stage_object",
    "trap_189_arcsum2": "stage_object",
    "trap_190_arcsum3": "stage_object",
    "trap_191_arcexpd": "stage_object",
    "trap_192_archook": "stage_object",
    "trap_424_pushtw": "stage_object",
    "trap_210_arcgrg": "stage_object",
    "trap_165_muftbl": "stage_object",
    "trap_1528_lhruin": "stage_object",
    "trap_1500_lhgras": "stage_object",
    "trap_277_pycblk": "stage_object",
}

# Devices matched directly by `device_id` in `battle_sim.py` / Rust `engine.rs` (kind="other").
SUPPORTED_DIRECT_DEVICE_IDS: frozenset[str] = frozenset()

SUPPORTED_DEVICE_IDS: frozenset[str] = frozenset(SUPPORTED_DEVICE_KINDS) | SUPPORTED_DIRECT_DEVICE_IDS

# Decorative/non-combat devices that do not alter battle outcomes (reported as soft warnings in CLI).
COSMETIC_DEVICE_IDS: frozenset[str] = frozenset()

# Pure map-controller marker tokens whose mechanics live in env flags / tile logic rather than device ticks.
CONTROLLER_MARKER_DEVICE_KINDS: frozenset[str] = frozenset(
    {
        "lr_ctrl",
        "sleep_ctrl",
        "mire_ctrl",
    }
)

# Registered `DeviceKind` values that have NO real runtime behavior in Rust `engine.rs`
# (empty `{}` tick arm and/or instant self-destruct in `apply_instant_card_device`).
# Guarded by `test_rust_engine_device_kind_ssot_self_consistency`.
STUB_DEVICE_KINDS: frozenset[str] = frozenset(
    {
        "stage_object",
        "peon",
        "fate_bumper",
        "magic_circle",
        "water_cannon",
        "mujica_shadow",
        "forest_tree",
        "stage_prop",
        "print_type",
        "sea_shell",
        "vendetta_ctrl",
        "tianzhu_pillar",
    }
)

STUB_DEVICE_IDS: frozenset[str] = frozenset(
    did for did, kind in SUPPORTED_DEVICE_KINDS.items() if kind in STUB_DEVICE_KINDS
)

# Tiles fully handled by `compile_stage_native` below (structural + combat/buff/hazard).
SUPPORTED_TILE_KEYS: frozenset[str] = frozenset(
    {
        # Structural / pathing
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
        # Buff / camouflage / shift
        "tile_defup",
        "tile_healing",
        "tile_gazebo",
        "tile_bigforce",
        *CAMOUFLAGE_TILE_KEYS,
        # Hazard / event terrain compiled in `compile_stage_native`
        "tile_volcano",
        "tile_volspread",
        "tile_infection",
        "tile_corrosion",
        "tile_corrosion_2",
        "tile_defbreak",
        "tile_poison",
        "tile_icestr",
        "tile_mire",
        "tile_quicksand",
        "tile_toxic",
        "tile_allygoal",
        "tile_enemygoal",
        "tile_football",
        "tile_act27side",
        "tile_toxichill",
        "tile_toxicroad",
        "tile_toxicwall",
        "tile_creep",
        "tile_creepf",
        "tile_deepwater",
        "tile_deepsea",
        "tile_ftplant_road",
        "tile_ftplant_roadf",
        "tile_ftplant_wall",
        "tile_woodrd",
        "tile_ristar_road",
        "tile_ristar_road_forbidden",
        "tile_cnvfuse",
        "tile_cnvfuse_fbd",
        "tile_grvtybtn",
        "tile_bnspck_road",
        "tile_sleep_road",
        "tile_sleep_wall",
        "tile_icetur_lb",
        "tile_icetur_rb",
        "tile_icetur_lt",
        "tile_icetur_rt",
        "tile_pollution_road",
        "tile_pollution_roadf",
        "tile_pollution_wall",
        "tile_passable_wall",
        "tile_passable_wall_forbidden",
        "tile_stairs",
        "tile_yinyang_road",
        "tile_yinyang_wall",
        "tile_merope",
        "tile_rarope",
        "tile_magic_circle",
        "tile_magic_circle_h",
        "tile_yinyang_switch",
        "tile_mpprts_enemy_born",
        "tile_wooden_wall",
        "tile_act48side",
        "tile_character",
        "tile_characterf",
        "tile_balloon",
        "tile_balloon_fbd",
        "tile_sandrope",
        "tile_sandrope_2",
        "tile_green",
        "tile_end_cooperate",
        "tile_start_cooperate",
    }
)

# Visual/UI-hint tiles with zero combat impact (reported as soft warnings in CLI, hidden from GUI).
COSMETIC_TILE_KEYS: frozenset[str] = frozenset(
    {
        "tile_rcm_crate",
        "tile_rcm_operator",
    }
)

# Tiles registered in `SUPPORTED_TILE_KEYS` that have official gameplay mechanics yet zero runtime
# combat handling in `engine.rs` / `battle_sim.py` (reported as stub warnings instead of False Clean).
STUB_TILE_KEYS: frozenset[str] = frozenset(
    {
        "tile_merope",
        "tile_rarope",
        "tile_balloon",
        "tile_balloon_fbd",
        "tile_sleep_road",
        "tile_sleep_wall",
        "tile_act48side",
        "tile_mpprts_enemy_born",
        "tile_green",
        "tile_sandrope",
        "tile_sandrope_2",
        "tile_football",
        "tile_allygoal",
        "tile_enemygoal",
        "tile_act27side",
        "tile_end_cooperate",
        "tile_start_cooperate",
        "tile_wooden_wall",
    }
)


def _device_kind_str(device_id: str) -> str:
    return SUPPORTED_DEVICE_KINDS.get(device_id, "other")


def _elem_str(val: str) -> str:
    up = str(val or "").upper()
    if up in ("NERVOUS", "CORROSION", "BURN", "NECROSIS"):
        return up
    return "NONE"


def _damage_type_str(val: str) -> str:
    up = str(val or "PHYSICAL").upper()
    if up in ("PHYSICAL", "ARTS", "TRUE", "HEAL"):
        return up
    return "PHYSICAL"


def _sp_type_str(val: str) -> str:
    up = str(val or "INCREASE_WITH_TIME").upper()
    if up in ("INCREASE_WITH_TIME", "INCREASE_WHEN_ATTACK", "INCREASE_WHEN_TAKEN_DAMAGE"):
        return up
    return "INCREASE_WITH_TIME"


def _shift_mode_str(val: str) -> str:
    up = str(val or "").upper()
    if up in ("PUSH", "PUSH_RADIAL", "PULL"):
        return up
    return "NONE"


def _skill_type_str(val: str) -> str:
    up = str(val or "MANUAL").upper()
    if up in ("MANUAL", "AUTO", "PASSIVE"):
        return up
    return "MANUAL"


def _serialize_enemy_spec(
    ent: StageEnemyEntry,
    *,
    death_spawn_spec_idx: int | None,
    summon_spec_idx: int | None,
    threat_weight: float,
) -> dict[str, Any]:
    races = list(ent.races or [])
    is_infected = any("감염" in r for r in races)
    dmg_types = [str(d).upper() for d in (ent.damage_types or [])]
    return {
        "enemy_id": ent.enemy_id,
        "name": ent.name,
        "level_type": str(ent.level_type or "NORMAL").upper(),
        "motion": "FLY" if str(ent.motion).upper() == "FLY" else "WALK",
        "apply_way": str(ent.apply_way or "MELEE").upper(),
        "is_infected_creature": is_infected,
        "races": races,
        "has_physic_dmg_type": "PHYSIC" in dmg_types,
        "only_heal_dmg_type": len(dmg_types) == 1 and dmg_types[0] == "HEAL",
        "life_point_reduce": int(ent.life_point_reduce),
        "max_hp": float(ent.max_hp),
        "atk": float(ent.atk),
        "defense": float(ent.defense),
        "magic_resistance": float(ent.magic_resistance),
        "move_speed": float(ent.move_speed),
        "base_attack_time": float(ent.base_attack_time),
        "attack_speed": float(ent.attack_speed),
        "mass_level": int(ent.mass_level),
        "range_radius": float(ent.range_radius),
        "stun_immune": bool(ent.stun_immune),
        "silence_immune": bool(ent.silence_immune),
        "sleep_immune": bool(ent.sleep_immune),
        "frozen_immune": bool(ent.frozen_immune),
        "levitate_immune": bool(ent.levitate_immune),
        "feared_immune": bool(ent.feared_immune),
        "ep_resistance": float(ent.ep_resistance),
        "is_stealth": bool(ent.is_stealth),
        "deals_arts": bool(ent.deals_arts),
        "deals_true_damage": bool(ent.deals_true_damage),
        "has_silenceable_ability": bool(ent.has_silenceable_ability),
        "has_phase_revive": bool(ent.has_phase_revive),
        "phase_revive_duration": float(ent.phase_revive_duration),
        "phase_revive_atk_bonus": float(ent.phase_revive_atk_bonus),
        "splash_radius": float(ent.splash_radius),
        "splash_def_down_pct": float(ent.splash_def_down_pct),
        "enrage_hp_ratio": float(ent.enrage_hp_ratio),
        "enrage_atk_bonus": float(ent.enrage_atk_bonus),
        "aoe_skill_radius": float(ent.aoe_skill_radius),
        "aoe_skill_atk_scale": float(ent.aoe_skill_atk_scale),
        "aoe_skill_cooldown": float(ent.aoe_skill_cooldown),
        "aoe_skill_init_cd": float(ent.aoe_skill_init_cd),
        "taunt_level": int(ent.taunt_level),
        "hp_recovery_per_sec": float(ent.hp_recovery_per_sec),
        "phys_hitrate": float(ent.phys_hitrate),
        "arts_hitrate": float(ent.arts_hitrate),
        "block_cost": int(ent.block_cost),
        "is_untargetable": bool(ent.is_untargetable),
        "unblockable_on_creep": bool(ent.unblockable_on_creep),
        "stealth_on_creep": bool(ent.stealth_on_creep),
        "stealth_on_polluted": bool(ent.stealth_on_polluted),
        "stealth_unblockable_in_dark": bool(ent.stealth_unblockable_in_dark),
        "wake_on_ally_range": bool(ent.wake_on_ally_range),
        "latch_onto_ally": bool(ent.latch_onto_ally),
        "dmg_red_only_dormant": bool(ent.dmg_red_only_dormant),
        "camera_zone_disables_dr": bool(ent.camera_zone_disables_dr),
        "camera_zone_freezes": bool(ent.camera_zone_freezes),
        "dodge_disabled_by_status": bool(ent.dodge_disabled_by_status),
        "evade_only_unblocked": bool(ent.evade_only_unblocked),
        "evade_duration_sec": float(ent.evade_duration_sec),
        "evade_trigger_hp_ratio": float(ent.evade_trigger_hp_ratio),
        "drown_dps": float(ent.drown_dps),
        "dormant_duration_sec": float(ent.dormant_duration_sec),
        "wake_on_vision": bool(ent.wake_on_vision),
        "dormant_awake_speed_mult": float(ent.dormant_awake_speed_mult),
        "is_sentinel": bool(ent.is_sentinel),
        "sentinel_atk_buff": float(ent.sentinel_atk_buff),
        "sentinel_def_buff": float(ent.sentinel_def_buff),
        "barrier_hp": float(ent.barrier_hp),
        "blink_dist": float(ent.blink_dist),
        "blink_cooldown": float(ent.blink_cooldown),
        "stun_on_hit_sec": float(ent.stun_on_hit_sec),
        "stun_skill_cooldown": float(ent.stun_skill_cooldown),
        "multi_target_count": int(ent.multi_target_count),
        "death_boom_atk_scale": ent.unconditional_boom_scale,
        "death_boom_radius": float(ent.death_boom_radius),
        "boom_aura": ent.boom_aura.model_dump() if ent.boom_aura else None,
        "takes_one_damage_per_hit": bool(ent.takes_one_damage_per_hit),
        "charge_speed_bonus": float(ent.charge_speed_bonus),
        "charge_atk_scale": float(ent.charge_atk_scale),
        "aura_dps": float(ent.aura_dps),
        "aura_radius": float(ent.aura_radius),
        "aura_active_during_revive": bool(ent.aura_active_during_revive),
        "refraction_res": float(ent.refraction_res),
        "damage_reduction": float(ent.damage_reduction),
        "dmg_red_only_unblocked": bool(ent.dmg_red_only_unblocked),
        "dmg_red_requires_gems": bool(ent.dmg_red_requires_gems),
        "dmg_red_only_after_revive": bool(ent.dmg_red_only_after_revive),
        "dmg_red_only_with_barrier": bool(ent.dmg_red_only_with_barrier),
        "barrel_disables_dr": bool(ent.barrel_disables_dr),
        "is_crystal_gem": bool(ent.is_crystal_gem),
        "courage_cd": float(ent.courage_cd),
        "courage_init_cd": float(ent.courage_init_cd),
        "courage_dur": float(ent.courage_dur),
        "courage_aspd": float(ent.courage_aspd),
        "courage_ms": float(ent.courage_ms),
        "spin_aoe_cd": float(ent.spin_aoe_cd),
        "spin_aoe_init_cd": float(ent.spin_aoe_init_cd),
        "spin_aoe_dur": float(ent.spin_aoe_dur),
        "spin_aoe_scale": float(ent.spin_aoe_scale),
        "spin_aoe_radius": float(ent.spin_aoe_radius),
        "sky_proj_cd": float(ent.sky_proj_cd),
        "sky_proj_init_cd": float(ent.sky_proj_init_cd),
        "sky_proj_scale": float(ent.sky_proj_scale),
        "grants_blocker_block": bool(ent.grants_blocker_block),
        "death_spawn_count": int(ent.death_spawn_count),
        "death_spawn_consume_on_attack": bool(ent.death_spawn_consume_on_attack),
        "carnival_disables_stealth": bool(ent.carnival_disables_stealth),
        "carnival_disables_dr": bool(ent.carnival_disables_dr),
        "p1_immobile": bool(ent.p1_immobile),
        "ember_hits": int(ent.ember_hits),
        "ember_duration_sec": float(ent.ember_duration_sec),
        "self_destruct_on_attack": bool(ent.self_destruct_on_attack),
        "is_soul_vortex": bool(ent.is_soul_vortex),
        "soul_absorb_max": int(ent.soul_absorb_max),
        "soul_absorb_heal_ratio": float(ent.soul_absorb_heal_ratio),
        "storm_aura_dps": float(ent.storm_aura_dps),
        "storm_aura_radius": float(ent.storm_aura_radius),
        "storm_sp_recover_ratio": float(ent.storm_sp_recover_ratio),
        "is_storm_beacon": bool(ent.is_storm_beacon),
        "highland_hit_dmg": float(ent.highland_hit_dmg),
        "highland_hit_strip_def": bool(ent.highland_hit_strip_def),
        "fly_land_wait_sec": float(ent.fly_land_wait_sec),
        "fly_land_max_cnt": int(ent.fly_land_max_cnt),
        "avalanche_shelter_behind": bool(ent.avalanche_shelter_behind),
        "elk_charge_cd": float(ent.elk_charge_cd),
        "elk_charge_dur": float(ent.elk_charge_dur),
        "elk_charge_stun": float(ent.elk_charge_stun),
        "hole_disguise_sec": float(ent.hole_disguise_sec),
        "stun_after_shift_sec": float(ent.stun_after_shift_sec),
        "shift_breaks_shield_def_pct": float(ent.shift_breaks_shield_def_pct),
        "mcreep_block_cnt": int(ent.mcreep_block_cnt),
        "is_norport_civilian": bool(ent.is_norport_civilian),
        "civilian_max_cost_gain": float(ent.civilian_max_cost_gain),
        "is_norport_spy": bool(ent.is_norport_spy),
        "spy_first_hit_scale": float(ent.spy_first_hit_scale),
        "explode_on_block_scale": float(ent.explode_on_block_scale),
        "explode_on_block_ep_ratio": float(ent.explode_on_block_ep_ratio),
        "death_pink_steam": bool(ent.death_pink_steam),
        "first_hit_boom_steam": bool(ent.first_hit_boom_steam),
        "spreads_creep_on_death": bool(ent.spreads_creep_on_death),
        "enemy_max_ammo": int(ent.enemy_max_ammo),
        "enemy_reload_interval": float(ent.enemy_reload_interval),
        "enemy_stop_to_reload": bool(ent.enemy_stop_to_reload),
        "yin_yang": int(ent.yin_yang),
        "block_same_yinyang_only": bool(ent.block_same_yinyang_only),
        "has_black_fog": bool(ent.has_black_fog),
        "black_fog_radius": float(ent.black_fog_radius),
        "black_fog_aspd": float(ent.black_fog_aspd),
        "black_fog_dmg_res": float(ent.black_fog_dmg_res),
        "barrier_refresh_cd": float(ent.barrier_refresh_cd),
        "barrier_aspd_bonus": float(ent.barrier_aspd_bonus),
        "death_spawn_spec_idx": death_spawn_spec_idx,
        "not_count_in_total": bool(ent.not_count_in_total),
        "elemental_type": _elem_str(ent.elemental_type),
        "ep_damage_ratio": float(ent.ep_damage_ratio),
        "cold_duration": float(ent.cold_duration),
        "freeze_on_death_sec": float(ent.freeze_on_death_sec),
        "skill_aspd_debuff": float(ent.skill_aspd_debuff),
        "skill_aspd_debuff_dur": float(ent.skill_aspd_debuff_dur),
        "frozen_target_atk_mult": float(ent.frozen_target_atk_mult),
        "is_enemy_healer": bool(ent.is_enemy_healer),
        "heal_scale": float(ent.heal_scale),
        "heal_radius": float(ent.heal_radius),
        "heal_targets": int(ent.heal_targets),
        "heal_cooldown": float(ent.heal_cooldown),
        "def_down_flat": float(ent.def_down_flat),
        "def_ignore_pct": float(ent.def_ignore_pct),
        "res_ignore_flat": float(ent.res_ignore_flat),
        "hit_count": int(ent.hit_count),
        "phase1_hit_count": int(ent.phase1_hit_count),
        "power_skill_atk_scale": float(ent.power_skill_atk_scale),
        "power_skill_cooldown": float(ent.power_skill_cooldown),
        "power_skill_init_cd": float(ent.power_skill_init_cd),
        "power_skill_range": float(ent.power_skill_range),
        "power_skill_is_arts": bool(ent.power_skill_is_arts),
        "power_skill_is_physical": bool(ent.power_skill_is_physical),
        "power_skill_target_mode": "farthest_ranged" if ent.power_skill_target_mode == "farthest_ranged" else "aggro",
        "dot_skill_dps": float(ent.dot_skill_dps),
        "dot_skill_duration": float(ent.dot_skill_duration),
        "dot_skill_cooldown": float(ent.dot_skill_cooldown),
        "dot_skill_init_cd": float(ent.dot_skill_init_cd),
        "dot_skill_burst_dmg": float(ent.dot_skill_burst_dmg),
        "phase1_atk_bonus": float(ent.phase1_atk_bonus),
        "phase1_def_bonus": float(ent.phase1_def_bonus),
        "phase1_res_bonus": float(ent.phase1_res_bonus),
        "halfhp_def_bonus": float(ent.halfhp_def_bonus),
        "halfhp_res_bonus": float(ent.halfhp_res_bonus),
        "phase2_hp_ratio": float(ent.phase2_hp_ratio),
        "phase2_def_bonus": float(ent.phase2_def_bonus),
        "phase2_def_flat_bonus": float(ent.phase2_def_flat_bonus),
        "phase2_res_bonus": float(ent.phase2_res_bonus),
        "phase2_aspd_bonus": float(ent.phase2_aspd_bonus),
        "phase2_move_speed_bonus": float(ent.phase2_move_speed_bonus),
        "phase2_bat_delta": float(ent.phase2_bat_delta),
        "phase2_range_radius": float(ent.phase2_range_radius),
        "altar_buff_atk_pct": float(ent.altar_buff_atk_pct),
        "altar_buff_aspd": float(ent.altar_buff_aspd),
        "altar_buff_move_speed": float(ent.altar_buff_move_speed),
        "altar_buff_extra_targets": int(ent.altar_buff_extra_targets),
        "altar_immune_and_arts": bool(ent.altar_immune_and_arts),
        "ally_enemy_atk_buff_pct": float(ent.ally_enemy_atk_buff_pct),
        "ally_enemy_def_buff_flat": float(ent.ally_enemy_def_buff_flat),
        "bind_duration": float(ent.bind_duration),
        "bind_cooldown": float(ent.bind_cooldown),
        "bind_dps_scale": float(ent.bind_dps_scale),
        "bind_range": float(ent.bind_range),
        "enemy_shield_stacks": int(ent.enemy_shield_stacks),
        "enemy_shield_cooldown": float(ent.enemy_shield_cooldown),
        "reflect_damage_scale": float(ent.reflect_damage_scale),
        "summon_spec_idx": summon_spec_idx,
        "summon_count": int(ent.summon_count),
        "summon_cooldown": float(ent.summon_cooldown),
        "summon_init_cd": float(ent.summon_init_cd),
        "can_devour_blocker": bool(ent.can_devour_blocker),
        "devour_def_bonus": float(ent.devour_def_bonus),
        "devour_move_speed_delta": float(ent.devour_move_speed_delta),
        "threat_weight": float(threat_weight),
    }


def compile_stage_native(
    stage: StageProfile,
    *,
    level_json: dict[str, Any] | None = None,
    stage_repo: StageRepository | None = None,
    challenge_mode: bool = False,
    schedule: StageBattleSchedule | None = None,
    use_cache: bool = True,
) -> tuple[Any, StageBattleSchedule, StageRuneModifiers]:
    """Compile a `StageProfile` + schedule into a cached Rust `CompiledStage` handle."""
    if _native is None:
        raise RuntimeError("Native Rust extension `stonefish_sim` is not installed.")

    schedule_was_provided = schedule is not None
    stage_sig = (
        stage.stage_id,
        bool(challenge_mode),
        bool(level_json is not None or stage_repo is not None),
        int(stage.max_life_point),
        int(stage.initial_cost),
        int(stage.max_cost),
        float(stage.cost_increase_time),
        int(stage.character_limit),
        tuple(
            (
                c.tile_key,
                c.buildable_type,
                c.height_type,
                c.passable_mask,
                c.yin_yang,
                tuple(sorted((c.blackboard or {}).items())),
            )
            for row in stage.tile_grid
            for c in row
        ),
        tuple(
            (d.device_id, d.alias, d.row, d.col, d.direction, d.level, d.hidden, d.is_card)
            for d in stage.predefined_devices
        ),
    )
    if use_cache and (not schedule_was_provided) and stage_sig in _COMPILED_STAGE_CACHE:
        return _COMPILED_STAGE_CACHE[stage_sig]

    if schedule is None:
        if level_json is None and stage_repo is not None:
            level_json = stage_repo.load_level_json_for_stage(stage.stage_id)
        schedule = extract_battle_schedule(stage, level_json, challenge_mode=challenge_mode)

    runes = (
        _parse_stage_runes(level_json, challenge_mode=challenge_mode, map_rows=stage.tiles.rows)
        if (level_json is not None and schedule.runes == StageRuneModifiers())
        else schedule.runes
    )
    danger_map = compute_stage_danger_map(stage, level_json)
    threat_by_id = {en.enemy_id: float(score_enemy_threat_weight(en)) for en in stage.enemies.entries}
    stage_ref_threat = max(3.2, max(threat_by_id.values(), default=2.0) * 1.35)

    rows = len(stage.tile_grid)
    cols = len(stage.tile_grid[0]) if rows else 0
    tiles: list[dict[str, Any]] = []
    for r in range(rows):
        for c in range(cols):
            cell = stage.tile_grid[r][c]
            bt = str(cell.buildable_type or "NONE").upper()
            if bt not in ("NONE", "MELEE", "RANGED", "ALL"):
                bt = "NONE"
            tk = cell.tile_key
            tbb_cell = dict(cell.blackboard or {})
            if runes.tile_bb_assign or runes.tile_bb_mul or runes.tile_bb_add:
                for tscope in ("", tk):
                    if tscope in runes.tile_bb_assign:
                        for tbk, tbv in runes.tile_bb_assign[tscope].items():
                            tbb_cell[tbk] = tbv
                    if tscope in runes.tile_bb_mul:
                        for tbk, tbv in runes.tile_bb_mul[tscope].items():
                            if tbk in tbb_cell:
                                tbb_cell[tbk] = float(tbb_cell[tbk]) * tbv
                    if tscope in runes.tile_bb_add:
                        for tbk, tbv in runes.tile_bb_add[tscope].items():
                            tbb_cell[tbk] = float(tbb_cell.get(tbk, 0.0)) + tbv
            if (r, c) in runes.tile_bb_loc_assign:
                for tbk, tbv in runes.tile_bb_loc_assign[(r, c)].items():
                    tbb_cell[tbk] = tbv
            if (r, c) in runes.tile_bb_loc_mul:
                for tbk, tbv in runes.tile_bb_loc_mul[(r, c)].items():
                    if tbk in tbb_cell:
                        tbb_cell[tbk] = float(tbb_cell[tbk]) * tbv
            if (r, c) in runes.tile_bb_loc_add:
                for tbk, tbv in runes.tile_bb_loc_add[(r, c)].items():
                    tbb_cell[tbk] = float(tbb_cell.get(tbk, 0.0)) + tbv
            tile_def_m = (
                1.25
                if tk == "tile_defup"
                else (
                    max(0.25, 1.0 + float(tbb_cell.get("def", -0.25)))
                    if tk in ("tile_corrosion", "tile_corrosion_2", "tile_defbreak")
                    and float(tbb_cell.get("def", -0.25)) < 0.0
                    and abs(float(tbb_cell.get("def", -0.25))) <= 1.0
                    else (0.75 if tk in ("tile_corrosion", "tile_corrosion_2", "tile_defbreak") else 1.0)
                )
            )
            tile_regen_pct = (
                float(tbb_cell.get("HP_RECOVERY_PER_SEC_BY_MAX_HP_RATIO", 0.0))
                if tk == "tile_healing"
                else 0.0
            )
            tile_regen = 0.0 if tile_regen_pct > 0.0 else (45.0 if tk == "tile_healing" else 0.0)
            tile_volc_dmg = float(tbb_cell.get("damage", 0.0)) if tk in ("tile_volcano", "tile_volspread") else 0.0
            tile_volc_cd = (
                0.5 * (float(tbb_cell.get("cd_min", 10.0)) + float(tbb_cell.get("cd_max", 10.0)))
                if tile_volc_dmg > 0.0
                else 0.0
            )
            if tile_volc_dmg > 0.0:
                tile_haz = 0.0
            elif tk == "tile_infection":
                _inf_dmg = float(tbb_cell.get("damage", 0.0))
                tile_haz = min(80.0, _inf_dmg) if _inf_dmg > 0.0 else 35.0
            elif tk == "tile_poison":
                _p_dmg = float(tbb_cell.get("damage", 0.0))
                _p_int = max(0.1, float(tbb_cell.get("interval", 1.0)))
                tile_haz = (_p_dmg / _p_int) if _p_dmg > 0.0 else 30.0
            else:
                _raw_tdmg = float(tbb_cell.get("damage", 0.0)) if tk not in ("tile_volcano", "tile_volspread") else 0.0
                _raw_tint = max(0.1, float(tbb_cell.get("interval", 1.0)))
                tile_haz = (_raw_tdmg / _raw_tint) if _raw_tdmg > 0.0 else 0.0
            tile_air_m = max(1.0, float(tbb_cell.get("atk_scale", 1.20))) if tk == "tile_gazebo" else 1.0
            tile_aspd_b = (
                float(tbb_cell.get("attack_speed", 0.0))
                if tk in ("tile_gazebo", "tile_infection")
                else (-30.0 if tk in ("tile_deepwater", "tile_deepsea") else 0.0)
            )
            tile_atk_m = (
                1.0 + max(0.0, float(tbb_cell.get("atk", 0.0)))
                if tk == "tile_infection"
                else 1.0
            )
            tile_camo = tk in CAMOUFLAGE_TILE_KEYS
            tile_force_b = 1 if tk == "tile_bigforce" else 0
            tiles.append(
                {
                    "row": r,
                    "col": c,
                    "buildable": bt,
                    "is_highland": str(cell.height_type).upper() == "HIGHLAND",
                    "yin_yang": cell.yin_yang,
                    "is_fly_only": str(cell.passable_mask).upper() == "FLY_ONLY",
                    "is_ground_walkable": bool(_is_ground_walkable(cell)),
                    "is_wall": tk in ("tile_wall", "tile_forbidden"),
                    "is_hole": tk == "tile_hole",
                    "is_endpoint": tk in ("tile_start", "tile_end"),
                    "is_start": tk in ("tile_start", "tile_flystart", "tile_ftstart"),
                    "is_creep": tk in ("tile_creep", "tile_creepf"),
                    "creep_init": bool(cell.creep_init) or (tk in ("tile_creep", "tile_creepf") and float(tbb_cell.get("mode", 0.0)) >= 1.0),
                    "creep_spread_cd": float(cell.creep_spread_cd),
                    "is_yinyang_switch": tk == "tile_yinyang_switch",
                    "is_character_tile": tk in ("tile_character", "tile_characterf"),
                    "is_deepwater": tk in ("tile_deepwater", "tile_deepsea"),
                    "is_ice": tk in ("tile_icestr", "tile_ice", "tile_icetur_lb", "tile_icetur_lt", "tile_icetur_rb", "tile_icetur_rt"),
                    "is_passable_wall": tk in ("tile_passable_wall", "tile_passable_wall_forbidden"),
                    "is_stairs": tk == "tile_stairs",
                    "is_polluted_farm": tk in ("tile_ftplant_road", "tile_ftplant_roadf", "tile_ftplant_wall"),
                    "is_broken_woodrd": tk == "tile_woodrd" and float(tbb_cell.get("dynamic", 1.0)) <= 0.0,
                    "tile_slow_pct": (
                        max(0.0, min(0.80, float(tbb_cell.get("move_speed", 0.7))))
                        if tk == "tile_quicksand"
                        else (0.50 if tk == "tile_mire" else 0.0)
                    ),
                    "quicksand_sink_sec": (
                        max(5.0, float(tbb_cell.get("falldown_stack_count", 75.0)) * max(0.05, float(tbb_cell.get("interval", 0.2))))
                        if tk == "tile_quicksand"
                        else 0.0
                    ),
                    "is_ristar_road": tk in ("tile_ristar_road", "tile_ristar_road_forbidden"),
                    "is_cnvfuse": tk in ("tile_cnvfuse", "tile_cnvfuse_fbd"),
                    "cnvfuse_idx": (
                        int(round(float(tbb_cell.get("line_inedex", tbb_cell.get("line_index", -1.0)))))
                        if tk in ("tile_cnvfuse", "tile_cnvfuse_fbd")
                        else -1
                    ),
                    "is_bnspck_road": tk == "tile_bnspck_road",
                    "is_sleep_tile": tk in ("tile_sleep_road", "tile_sleep_wall"),
                    "is_fountain_tile": tk == "tile_act48side",
                    "gravity_btn_dir": (
                        {0: 3, 1: 0, 2: 1, 3: 2}.get(int(round(float(tbb_cell.get("source_direction", 2.0)))), 1)
                        if tk == "tile_grvtybtn"
                        else -1
                    ),
                    "gravity_btn_block": (
                        max(1, int(round(float(tbb_cell.get("activate_block_cnt", 1.0)))))
                        if tk == "tile_grvtybtn"
                        else 0
                    ),
                    "is_forbidden": (r, c) in runes.forbid_locations,
                    "danger_threat": float(danger_map.threat_at(r, c)),
                    "tile_def_mult": float(tile_def_m),
                    "tile_regen_hps": float(tile_regen),
                    "tile_regen_pct_per_sec": float(tile_regen_pct),
                    "tile_hazard_dps": float(tile_haz),
                    "tile_volcano_dmg": float(tile_volc_dmg),
                    "tile_volcano_cd": float(tile_volc_cd),
                    "tile_aspd_bonus": float(tile_aspd_b),
                    "tile_atk_mult": float(tile_atk_m),
                    "tile_air_atk_mult": float(tile_air_m),
                    "tile_camouflage": bool(tile_camo),
                    "tile_force_bonus": int(tile_force_b),
                }
            )

    # Index routes compactly (route_index -> dense 0..R-1)
    route_idx_map: dict[int, int] = {}
    routes_out: list[dict[str, Any]] = []
    for r_key in sorted(schedule.routes.keys()):
        rt = schedule.routes[r_key]
        route_idx_map[r_key] = len(routes_out)
        routes_out.append(
            {
                "route_index": int(r_key),
                "motion": "FLY" if str(rt.motion_mode).upper() == "FLY" else "WALK",
                "steps": [
                    {
                        "col": float(s.col),
                        "row": float(s.row),
                        "wait_sec": float(s.wait_sec),
                        "teleport_jump": bool(s.teleport_jump),
                        "wait_until_play_time": float(s.wait_until_play_time),
                        "is_checkpoint": bool(s.is_checkpoint),
                    }
                    for s in rt.steps
                ],
                "cum_dist_from_end": [float(d) for d in rt.cum_dist_from_end],
                "ends_at_defense_goal": bool(rt.ends_at_defense_goal),
            }
        )

    # Collect unique enemy specs (spawns + branch spawns + spawn pool)
    enemy_entries_list: list[StageEnemyEntry] = []
    enemy_key_to_idx: dict[str, int] = {}

    def _register_enemy(ent: StageEnemyEntry, key: str) -> int:
        idx = enemy_key_to_idx.get(key)
        if idx is not None:
            return idx
        idx = len(enemy_entries_list)
        enemy_entries_list.append(ent)
        enemy_key_to_idx[key] = idx
        return idx

    # Pre-register runed spawn pool entries by enemy_id for death-split & summon lookups
    pool_idx_by_id: dict[str, int] = {}
    for eid, ent in (stage.enemies.spawn_pool or {}).items():
        runed = _apply_runes_to_enemy_spec(ent, runes)
        pool_idx_by_id[eid] = _register_enemy(runed, f"pool:{eid}")
    for ent in stage.enemies.entries:
        if ent.enemy_id not in pool_idx_by_id:
            runed = _apply_runes_to_enemy_spec(ent, runes)
            pool_idx_by_id[ent.enemy_id] = _register_enemy(runed, f"pool:{ent.enemy_id}")

    spawns_out: list[dict[str, Any]] = []
    for sp in schedule.spawns:
        if sp.route_index not in route_idx_map:
            continue
        sp_key = f"spawn:{sp.enemy.enemy_id}:{sp.enemy.max_hp:.1f}:{sp.enemy.atk:.1f}:{sp.enemy.defense:.1f}"
        e_idx = _register_enemy(sp.enemy, sp_key)
        spawns_out.append(
            {
                "spawn_time": float(sp.spawn_time),
                "enemy_spec_idx": e_idx,
                "route_idx": route_idx_map[sp.route_index],
                "wave_idx": int(sp.wave_idx),
                "rel_spawn_time": float(sp.rel_spawn_time),
            }
        )

    branch_out: list[dict[str, Any]] = []
    for b_k, b_evs in schedule.branch_spawns.items():
        b_list: list[dict[str, Any]] = []
        for sp in b_evs:
            if sp.route_index not in route_idx_map:
                continue
            sp_key = f"branch:{sp.enemy.enemy_id}:{sp.enemy.max_hp:.1f}:{sp.enemy.atk:.1f}"
            e_idx = _register_enemy(sp.enemy, sp_key)
            b_list.append(
                {
                    "spawn_time": float(sp.spawn_time),
                    "enemy_spec_idx": e_idx,
                    "route_idx": route_idx_map[sp.route_index],
                    "wave_idx": int(sp.wave_idx),
                    "rel_spawn_time": float(sp.rel_spawn_time),
                }
            )
        if b_list:
            branch_out.append({"key": str(b_k), "spawns": b_list})

    enemy_specs_out: list[dict[str, Any]] = []
    for ent in enemy_entries_list:
        ds_idx = pool_idx_by_id.get(ent.death_spawn_enemy_id) if ent.death_spawn_enemy_id else None
        sum_idx = pool_idx_by_id.get(ent.summon_enemy_id) if ent.summon_enemy_id else None
        tw = threat_by_id.get(ent.enemy_id) or float(score_enemy_threat_weight(ent))
        enemy_specs_out.append(
            _serialize_enemy_spec(
                ent,
                death_spawn_spec_idx=ds_idx,
                summon_spec_idx=sum_idx,
                threat_weight=tw,
            )
        )

    devices_out: list[dict[str, Any]] = []
    for pdev in stage.predefined_devices:
        if pdev.device_id == "trap_024_npcsld":
            continue
        dev_key = pdev.alias or pdev.device_id
        has_unlock = dev_key in schedule.predef_unlock_times
        unl_t = float(schedule.predef_unlock_times.get(dev_key, 0.0))
        uw_pair = schedule.predef_unlock_wave.get(dev_key)
        if pdev.device_id == "trap_050_blizzard":
            init_cd = 0.5
        elif pdev.device_id == "trap_011_ore":
            init_cd = 7.0
        elif pdev.device_id == "trap_007_ballis":
            init_cd = 3.0
        elif pdev.device_id == "trap_019_electric":
            init_cd = 5.0
        elif pdev.device_id == "trap_010_frosts":
            init_cd = 15.0
        elif pdev.device_id == "trap_134_condtr":
            init_cd = 10.0
        elif pdev.device_id == "trap_212_cjbtow":
            init_cd = 25.0
        elif pdev.device_id == "trap_038_dsbell":
            init_cd = 3.0
        elif pdev.device_id == "trap_196_cnnon":
            init_cd = 16.0
        elif pdev.device_id == "trap_023_ore_friend":
            init_cd = 15.0
        elif pdev.device_id == "trap_022_frosts_friend":
            init_cd = 15.0
        elif pdev.device_id == "trap_127_bldore":
            init_cd = 15.0
        else:
            init_cd = 0.0
        bb = pdev.blackboard or {}
        init_hp_ratio = 1.0
        if pdev.device_id == "trap_042_tidectrl":
            dev_val = float(
                bb.get("sea_drown[enemy].damage")
                or (100.0 if (pdev.level >= 2 or float(bb.get("sea_drown[ally].value", 0.0) or 0.0) >= 60.0) else 40.0)
            )
            raw_dur = bb.get("duration")
            if raw_dur is not None and float(raw_dur) > 0.0:
                dev_dur = float(raw_dur)
            elif not pdev.hidden:
                dev_dur = 0.0  # Permanent high tide when initially visible with no duration
            else:
                dev_dur = 20.0
            init_cd = dev_dur
        elif pdev.device_id == "trap_279_pirene":
            dev_val = float(bb.get("value", 0.0) or 0.0)
            dev_dur = float(bb.get("duration", 10.0) or 10.0)
            _hr_f = bb.get("hp_ratio")
            init_hp_ratio = max(0.0, min(1.0, float(_hr_f if _hr_f is not None else 0.5)))
        elif pdev.device_id in ("trap_155_aegiret", "trap_124_eradio", "trap_160_lrlgun"):
            dev_val = float(bb.get("value", 0.0) or 0.0)
            dev_dur = 0.0
        else:
            dev_val = float(bb.get("value", 0.0) or 0.0)
            dev_dur = float(bb.get("duration", 10.0) or 10.0)
        uw_imm = uw_pair is not None and uw_pair[0] == 0 and uw_pair[1] <= 0.0
        is_active = (
            runes.predef_enable_overrides[pdev.alias]
            if (pdev.alias and pdev.alias in runes.predef_enable_overrides)
            else ((not pdev.hidden) or uw_imm or (has_unlock and uw_pair is None and unl_t <= 0.0))
        )
        unl_w_idx = -1
        unl_w_rel = 0.0
        unl_at = 0.0
        if pdev.hidden and not is_active:
            if uw_pair is not None:
                unl_w_idx, unl_w_rel = int(uw_pair[0]), float(uw_pair[1])
                unl_at = unl_t
            elif has_unlock and unl_t > 0.0:
                unl_at = unl_t
        devices_out.append(
            {
                "kind": _device_kind_str(pdev.device_id),
                "device_id": pdev.device_id,
                "alias": pdev.alias or "",
                "row": int(pdev.row),
                "col": int(pdev.col),
                "direction": int(pdev.direction),
                "level": int(pdev.level),
                "active": is_active,
                "unlock_at_sec": unl_at,
                "unlock_wave_idx": unl_w_idx,
                "unlock_rel_sec": unl_w_rel,
                "init_cd": init_cd,
                "value": dev_val,
                "duration": dev_dur,
                "init_hp_ratio": init_hp_ratio,
                "is_card": bool(pdev.is_card),
                "initial_cnt": int(pdev.initial_cnt),
            }
        )

    if schedule.spawns:
        hp_sorted = sorted(float(sp.enemy.max_hp) for sp in schedule.spawns)
        median_hp = hp_sorted[len(hp_sorted) // 2]
        max_hp_stage = hp_sorted[-1]
    else:
        median_hp = 2000.0
        max_hp_stage = 2000.0
    high_hp_thresh = max(2400.0, median_hp * 1.55)

    mcreep_route_idx: int | None = None
    _mc_evs = schedule.branch_spawns.get("mcreep_route") or []
    if _mc_evs and _mc_evs[0].route_index in route_idx_map:
        mcreep_route_idx = route_idx_map[_mc_evs[0].route_index]

    max_lp = max(1, int(runes.global_lifepoint if runes.global_lifepoint is not None else stage.max_life_point))
    initial_dp = max(0.0, float(stage.initial_cost) + float(runes.global_initial_cost_add))
    max_dp = float(
        runes.dynamic_max_cost_init
        if (runes.dynamic_max_cost_ceil > runes.dynamic_max_cost_init > 0.0)
        else (runes.global_max_cost if runes.global_max_cost is not None else stage.max_cost)
    )
    dp_rate = (
        0.0
        if runes.disable_natural_dp
        else (1.0 / max(0.1, float(stage.cost_increase_time))) * max(0.1, float(runes.cost_recovery_mul))
    )
    char_limit = max(1, int(stage.character_limit) + int(runes.global_placable_delta))

    stage_payload = {
        "stage_id": stage.stage_id,
        "stage_code": stage.code,
        "rows": rows,
        "cols": cols,
        "max_lp": max_lp,
        "initial_dp": initial_dp,
        "max_dp": max_dp,
        "dp_rate": dp_rate,
        "char_limit": char_limit,
        "global_periodic_true_dps": float(runes.global_periodic_true_dps),
        "global_kill_dp_gain": float(runes.global_kill_dp_gain),
        "avalanche_env": bool(runes.avalanche_env),
        "avalanche_enemy_dmg": float(runes.avalanche_enemy_dmg),
        "avalanche_char_dmg_fail": float(runes.avalanche_char_dmg_fail),
        "avalanche_char_dmg_ok": float(runes.avalanche_char_dmg_ok),
        "avalanche_stun_sec": float(runes.avalanche_stun_sec),
        "avalanche_char_sp": float(runes.avalanche_char_sp),
        "steam_env": bool(runes.steam_env),
        "steam_ally_dmg_res": float(runes.steam_ally_dmg_res),
        "steam_pink_ally_dps": float(runes.steam_pink_ally_dps),
        "steam_pink_ep": float(runes.steam_pink_ep),
        "steam_pink_enemy_dmg_scale": float(runes.steam_pink_enemy_dmg_scale),
        "carnival_env": bool(runes.carnival_env),
        "fountain_env": bool(runes.fountain_env),
        "audio_phases": [[float(am), float(ad)] for (am, ad) in runes.audio_phases],
        "prism_env": bool(runes.prism_env),
        "prism_enemy_aspd_debuff": float(runes.prism_enemy_aspd_debuff),
        "babel_env": bool(runes.babel_env),
        "babel_stun_sec": float(runes.babel_stun_sec),
        "mujica_light_env": bool(runes.mujica_light_env),
        "mujica_light_duration": float(runes.mujica_light_duration),
        "mujica_ally_aspd_buff": float(runes.mujica_ally_aspd_buff),
        "mujica_enemy_aspd_buff": float(runes.mujica_enemy_aspd_buff),
        "mujica_enemy_ms_buff": float(runes.mujica_enemy_ms_buff),
        "print_env": bool(runes.print_env),
        "print_init_cd": float(runes.print_init_cd),
        "print_cd": float(runes.print_cd),
        "print_enemy_dmg": float(runes.print_enemy_dmg),
        "print_ally_dmg": float(runes.print_ally_dmg),
        "forest_env": bool(runes.forest_env),
        "theater_env": bool(runes.theater_env),
        "theater_speed_scale": float(runes.theater_speed_scale),
        "fate_env": bool(runes.fate_env),
        "fate_init_score": float(runes.fate_init_score),
        "fate_total_score": float(runes.fate_total_score),
        "fate_duration": float(runes.fate_duration),
        "fate_respawn_mult": float(runes.fate_respawn_mult),
        "fate_sp_bonus": float(runes.fate_sp_bonus),
        "fate_cost_delta": float(runes.fate_cost_delta),
        "sleep_env": bool(runes.sleep_env),
        "enemy_cancelable_def_buff": float(runes.enemy_cancelable_def_buff),
        "main16_env": bool(runes.main16_env),
        "farm_pollute_env": bool(runes.farm_pollute_env),
        "farm_regen_hps": float(runes.farm_regen_hps),
        "farm_blight_dps": float(runes.farm_blight_dps),
        "farm_init_polluted": [[int(r_p), int(c_p)] for (r_p, c_p) in runes.farm_init_polluted],
        "dynamic_max_cost_init": float(runes.dynamic_max_cost_init),
        "dynamic_max_cost_ceil": float(runes.dynamic_max_cost_ceil),
        "night_map_env": bool(runes.night_map_env),
        "magic_circuit_env": bool(runes.magic_circuit_env),
        "magic_circuit_out_sp_ratio": float(runes.magic_circuit_out_sp_ratio),
        "magic_circuit_in_sp_ratio": float(runes.magic_circuit_in_sp_ratio),
        "mcreep_route_idx": mcreep_route_idx,
        "tiles": tiles,
        "routes": routes_out,
        "waves": [
            {
                "wave_idx": int(w.wave_idx),
                "pre_delay": float(w.pre_delay),
                "post_delay": float(w.post_delay),
                "max_wait_sec": float(w.max_wait_sec),
            }
            for w in schedule.waves
        ],
        "spawns": spawns_out,
        "branch_spawns": branch_out,
        "enemy_specs": enemy_specs_out,
        "devices": devices_out,
        "median_enemy_hp": median_hp,
        "high_hp_thresh": high_hp_thresh,
        "has_distinct_high_hp": max_hp_stage >= high_hp_thresh,
        "stage_ref_threat": stage_ref_threat,
    }
    compiled = _native.CompiledStage.from_json(json.dumps(stage_payload, ensure_ascii=False))
    if use_cache and (not schedule_was_provided):
        _COMPILED_STAGE_CACHE[stage_sig] = (compiled, schedule, runes)
    return compiled, schedule, runes


def _serialize_auto_spawn(u: _AllyUnit) -> dict[str, Any] | None:
    spec = u.auto_spawn_spec
    if spec is None or spec.trigger == "RETURN_MARKER":
        return None
    from src.core.ranges import get_range_offsets_by_id

    tok = spec.token
    tok_pos = str(tok.position or "MELEE").upper()
    rid = tok.range_id or ("1-1" if (tok_pos == "MELEE" and tok.range_tiles >= 2) else "0-1")
    tok_offs = get_range_offsets_by_id(rid)
    dmg_t = "ARTS" if tok.damage_type == "ARTS" else ("TRUE" if tok.damage_type == "TRUE" else "PHYSICAL")
    return {
        "trigger": str(spec.trigger),
        "spawn_count": int(spec.spawn_count),
        "max_active": int(spec.max_active),
        "spawn_on_deploy_count": int(spec.spawn_on_deploy_count),
        "position_ranged": tok_pos == "RANGED",
        "position_all": tok_pos == "ALL",
        "adjacent_only": bool(spec.adjacent_only),
        "in_owner_range": bool(spec.in_owner_range),
        "prefer_adjacent": bool(spec.prefer_adjacent),
        "persist_after_skill": bool(spec.persist_after_skill),
        "duration_sec": float(spec.duration_sec),
        "is_trap": bool(spec.is_trap),
        "use_owner_range": tok.token_id == "token_10035_wisdel_wward",
        "spawn_aoe_atk_scale": float(spec.spawn_aoe_atk_scale),
        "spawn_aoe_dmg_type": _damage_type_str(spec.spawn_aoe_dmg_type),
        "spawn_stun_sec": float(spec.spawn_stun_sec),
        "trap_atk_scale": float(spec.trap_atk_scale),
        "trap_dmg_type": _damage_type_str(spec.trap_dmg_type),
        "trap_stun_sec": float(spec.trap_stun_sec),
        "trap_sluggish_sec": float(spec.trap_sluggish_sec),
        "token_name": tok.name,
        "token_max_hp": float(max(200, tok.max_hp)),
        "token_atk": float(tok.atk),
        "token_def": float(tok.defense),
        "token_res": float(tok.magic_resistance),
        "token_bat": float(max(0.4, tok.base_attack_time)),
        "token_block": int(tok.block_cnt),
        "token_targets": 3 if tok.is_aoe else 1,
        "token_dmg_type": dmg_t,
        "token_taunt": int(tok.taunt_level),
        "token_ground_only": tok_pos == "MELEE" and tok.range_tiles <= 2 and not tok.is_aoe,
        "range_offsets": [[int(dx), int(dy)] for (dx, dy) in tok_offs],
    }


def _serialize_ally(u: _AllyUnit, *, excluded: bool, pre_deployed_override: bool = False) -> dict[str, Any]:
    from src.core.ranges import get_loadout_range_offsets, resolve_token_deploy_spec

    a_icon_id = u.hint.loadout.operator.char_id
    if u.is_token:
        tok_m = next(
            (t for t in u.hint.loadout.operator.tokens if t.name == u.hint.token_name),
            u.hint.loadout.operator.tokens[0] if u.hint.loadout.operator.tokens else None,
        )
        if tok_m is not None:
            a_icon_id = tok_m.token_id
        tok_spec = resolve_token_deploy_spec(u.hint.loadout)
        b_offs = tok_spec.range_offsets if tok_spec is not None else ((0, 0),)
        s_offs = b_offs
    else:
        b_offs, s_offs, _, _ = get_loadout_range_offsets(u.hint.loadout)
    rm_label = ""
    rm_icon = ""
    if u.auto_spawn_spec is not None and u.auto_spawn_spec.trigger == "RETURN_MARKER":
        rm_label = u.auto_spawn_spec.token.name
        rm_icon = u.auto_spawn_spec.token.token_id
    return {
        "uid": int(u.uid),
        "char_id": u.hint.loadout.operator.char_id,
        "label": u.label,
        "role_tag": u.hint.role_tag or "",
        "icon_id": a_icon_id,
        "owner_rc": [int(u.hint.owner_rc[0]), int(u.hint.owner_rc[1])] if u.hint.owner_rc is not None else None,
        "return_marker_label": rm_label,
        "return_marker_icon_id": rm_icon,
        "profession": u.profession or "",
        "row": int(u.hint.row),
        "col": int(u.hint.col),
        "direction": int(u.hint.direction),
        "skill_slot": int(u.hint.loadout.skill_slot),
        "pre_deployed": bool(u.hint.pre_deployed or pre_deployed_override),
        "bench_only": bool(u.bench_only),
        "is_token": bool(u.is_token),
        "uses_deploy_limit": bool(u.uses_deploy_limit),
        "owner_uid": int(u.owner_uid),
        "deploy_cost": float(u.deploy_cost),
        "max_hp": float(u.max_hp),
        "base_atk": float(u.base_atk),
        "active_atk": float(u.active_atk),
        "base_def": float(u.base_def),
        "active_def": float(u.active_def),
        "res": float(u.res),
        "base_bat": float(u.base_bat),
        "active_bat": float(u.active_bat),
        "base_block": int(u.base_block),
        "active_block": int(u.active_block),
        "base_targets": int(u.base_targets),
        "active_targets": int(u.active_targets),
        "hit_count": int(u.hit_count),
        "damage_type": _damage_type_str(u.damage_type),
        "active_damage_type": _damage_type_str(u.active_damage_type),
        "is_pure_heal": bool(u.is_pure_heal),
        "is_hybrid_heal": bool(u.is_hybrid_heal),
        "is_ranged": bool(u.is_ranged),
        "can_high_ground_melee": bool(u.hint.loadout.features.get("high_ground_melee", 0.0) >= 0.5),
        "can_deploy_melee": bool(u.can_deploy_melee),
        "can_deploy_ranged": bool(u.can_deploy_ranged),
        "ground_only": bool(u.ground_only),
        "air_priority": bool(u.air_priority),
        "can_stealth_reveal": bool(u.can_stealth_reveal),
        "can_silence": bool(u.can_silence),
        "dp_gen_amount": float(u.dp_gen_amount),
        "self_hps": float(u.self_hps),
        "respawn_time": float(u.respawn_time),
        "taunt": int(u.taunt),
        "sp_cost": float(u.sp_cost),
        "init_sp": float(u.init_sp),
        "duration": float(u.duration),
        "is_infinite": bool(u.is_infinite),
        "is_power_strike": bool(u.is_power_strike),
        "is_trap": bool(u.is_trap),
        "trap_stock": int(u.trap_stock),
        "base_cells": [[int(r), int(c)] for (r, c) in u.base_cells],
        "skill_cells": [[int(r), int(c)] for (r, c) in u.skill_cells],
        "base_range_offsets": [[int(ro), int(co)] for (ro, co) in b_offs],
        "skill_range_offsets": [[int(ro), int(co)] for (ro, co) in s_offs],
        "is_ammo_skill": bool(u.is_ammo_skill),
        "ammo_max": int(u.ammo_max),
        "dp_on_hit": float(u.dp_on_hit),
        "dp_on_kill": float(u.dp_on_kill),
        "retreat_refund_ratio": float(u.retreat_refund_ratio),
        "is_fast_redeploy": bool(u.is_fast_redeploy),
        "squad_respawn_mult": float(u.squad_respawn_mult),
        "robot_respawn_mult": float(u.robot_respawn_mult),
        "no_redeploy_cost_inflation": bool(u.no_redeploy_cost_inflation),
        "retreat_policy": u.retreat_policy,
        "skill_timing": u.skill_timing,
        "is_kaltsit": bool(u.is_kaltsit),
        "is_mon3tr": bool(u.is_mon3tr),
        "is_ling_owner": bool(u.is_ling_owner),
        "is_ling_dragon": bool(u.is_ling_dragon),
        "is_skadi2_seaborn": bool(u.is_skadi2_seaborn),
        "token_duration_sec": float(u.token_duration_sec),
        "skill_usage_mode": int(u.skill_usage_mode),
        "skill_times_limit": int(u.skill_times_limit),
        "is_wandering_medic": bool(u.is_wandering_medic),
        "sp_type": _sp_type_str(u.sp_type),
        "cannot_be_healed_by_allies": bool(u.cannot_be_healed_by_allies),
        "lifesteal_flat_per_hit": float(u.lifesteal_flat_per_hit),
        "lifesteal_max_targets": int(u.lifesteal_max_targets),
        "berserk_max_aspd": float(u.berserk_max_aspd),
        "berserk_min_hp_ratio": float(u.berserk_min_hp_ratio),
        "lord_ranged_penalty": bool(u.lord_ranged_penalty),
        "on_kill_aspd_step": float(u.on_kill_aspd_step),
        "on_kill_aspd_max_stacks": int(u.on_kill_aspd_max_stacks),
        "shield_init_stacks": int(u.shield_init_stacks),
        "shield_max_stacks": int(u.shield_max_stacks),
        "shield_interval": float(u.shield_interval),
        "shield_break_heal_ratio": float(u.shield_break_heal_ratio),
        "shield_break_sp": float(u.shield_break_sp),
        "barrier_on_deploy_ratio": float(u.barrier_on_deploy_ratio),
        "barrier_on_kill_ratio": float(u.barrier_on_kill_ratio),
        "barrier_max_ratio": float(u.barrier_max_ratio),
        "barrier_thorns_atk_scale": float(u.barrier_thorns_atk_scale),
        "unblocked_regen_hps": float(u.unblocked_regen_hps),
        "global_regen_hps": float(u.global_regen_hps),
        "sp_aura_bonus": float(u.sp_aura_bonus),
        "dmg_reduction": float(u.dmg_reduction),
        "race_dmg_reduction": float(u.race_dmg_reduction),
        "race_dmg_reduction_tag": u.race_dmg_reduction_tag or "",
        "dodge_prob": float(u.dodge_prob),
        "talent_res_ignore_flat": float(u.talent_res_ignore_flat),
        "talent_def_ignore_flat": float(u.talent_def_ignore_flat),
        "talent_crit_mult": float(u.talent_crit_mult),
        "talent_undying_duration": float(u.talent_undying_duration),
        "talent_undying_heal_ratio": float(u.talent_undying_heal_ratio),
        "skill_stops_attacking": bool(u.skill_stops_attacking),
        "skill_def_shred_flat": float(u.skill_def_shred_flat),
        "skill_def_shred_pct": float(u.skill_def_shred_pct),
        "skill_res_shred_flat": float(u.skill_res_shred_flat),
        "skill_res_shred_pct": float(u.skill_res_shred_pct),
        "skill_regen_hps": float(u.skill_regen_hps),
        "skill_cast_heal_ratio": float(u.skill_cast_heal_ratio),
        "skill_cast_barrier_ratio": float(u.skill_cast_barrier_ratio),
        "skill_dmg_reduction": float(u.skill_dmg_reduction),
        "skill_undying": bool(u.skill_undying),
        "skill_hp_bonus": float(u.skill_hp_bonus),
        "skill_hp_drain_hps": float(u.skill_hp_drain_hps),
        "skill_hp_drain_ramp_sec": float(u.skill_hp_drain_ramp_sec),
        "skill_zone_dps_ratio": float(u.skill_zone_dps_ratio),
        "skill_invuln_startup": float(u.skill_invuln_startup),
        "skill_invuln_slow_pct": float(u.skill_invuln_slow_pct),
        "skill_invuln_wakeup_stun_sec": float(u.skill_invuln_wakeup_stun_sec),
        "skill_attacks_use_base_cells": bool(u.skill_attacks_use_base_cells),
        "skill_end_self_stun_sec": float(u.skill_end_self_stun_sec),
        "skill_cast_aoe_atk_scale": float(u.skill_cast_aoe_atk_scale),
        "skill_cast_aoe_stun_sec": float(u.skill_cast_aoe_stun_sec),
        "skill_cast_aoe_ground_only": bool(u.skill_cast_aoe_ground_only),
        "is_liberator": bool(u.is_liberator),
        "liberator_skill_trait_mult": float(u.liberator_skill_trait_mult),
        "liberator_init_charge": float(u.liberator_init_charge),
        "is_phalanx": bool(u.is_phalanx),
        "is_dollkeeper": bool(u.is_dollkeeper),
        "doll_aura_dps_ratio": float(u.doll_aura_dps_ratio),
        "doll_aura_slow_pct": float(u.doll_aura_slow_pct),
        "is_bard": bool(u.is_bard),
        "bard_passive_regen_ratio": float(u.bard_passive_regen_ratio),
        "bard_skill_regen_ratio": float(u.bard_skill_regen_ratio),
        "bard_insp_atk_ratio": float(u.bard_insp_atk_ratio),
        "bard_insp_def_ratio": float(u.bard_insp_def_ratio),
        "is_merchant": bool(u.is_merchant),
        "merchant_dp_cost": float(u.merchant_dp_cost),
        "is_geek": bool(u.is_geek),
        "is_therapist": bool(u.is_therapist),
        "is_fortress": bool(u.is_fortress),
        "is_chain_caster": bool(u.is_chain_caster),
        "is_chain_medic": bool(u.is_chain_medic),
        "is_mystic_caster": bool(u.is_mystic_caster),
        "mystic_charge_scale": float(u.mystic_charge_scale),
        "is_funnel_caster": bool(u.is_funnel_caster),
        "is_spreadshooter": bool(u.is_spreadshooter),
        "is_deadeye": bool(u.is_deadeye),
        "is_besieger": bool(u.is_besieger),
        "ally_splash_radius": float(u.ally_splash_radius),
        "basic_sluggish_sec": float(u.basic_sluggish_sec),
        "skill_sluggish_sec": float(u.skill_sluggish_sec),
        "basic_cold_sec": float(u.basic_cold_sec),
        "skill_cold_sec": float(u.skill_cold_sec),
        "basic_bind_sec": float(u.basic_bind_sec),
        "first_hit_bind_sec": float(u.first_hit_bind_sec),
        "first_hit_atk_mult": float(u.first_hit_atk_mult),
        "first_hit_sluggish_sec": float(u.first_hit_sluggish_sec),
        "focus_multi_target_on_single": bool(u.focus_multi_target_on_single),
        "on_attack_sp": float(u.on_attack_sp),
        "on_kill_sp": float(u.on_kill_sp),
        "kill_in_range_sp": float(u.kill_in_range_sp),
        "heal_hot_atk_ratio": float(u.heal_hot_atk_ratio),
        "heal_hot_dur": float(u.heal_hot_dur),
        "heal_hot_max_stacks": int(u.heal_hot_max_stacks),
        "skill_range_ally_elem_ratio": float(u.skill_range_ally_elem_ratio),
        "range_ally_elem_dr": float(u.range_ally_elem_dr),
        "skill_stun_sec": float(u.skill_stun_sec),
        "skill_stun_prob": float(u.skill_stun_prob),
        "skill_bind_sec": float(u.skill_bind_sec),
        "skill_levitate_sec": float(u.skill_levitate_sec),
        "range_res_shred_pct": float(u.range_res_shred_pct),
        "range_def_shred_flat": float(u.range_def_shred_flat),
        "range_slow_pct": float(u.range_slow_pct),
        "skill_range_slow_pct": float(u.skill_range_slow_pct),
        "talent_fragile_pct": float(u.talent_fragile_pct),
        "skill_fragile_mult": float(u.skill_fragile_mult),
        "skill_arts_fragile_pct": float(u.skill_arts_fragile_pct),
        "talent_def_ignore_pct": float(u.talent_def_ignore_pct),
        "talent_res_ignore_pct": float(u.talent_res_ignore_pct),
        "ally_elem_type": _elem_str(u.ally_elem_type),
        "ally_ep_per_hit_ratio": float(u.ally_ep_per_hit_ratio),
        "ally_ep_aura_ratio": float(u.ally_ep_aura_ratio),
        "ally_ep_scale": float(u.ally_ep_scale),
        "skill_ep_scale_mult": float(u.skill_ep_scale_mult),
        "skill_enemy_dot_dps": float(u.skill_enemy_dot_dps),
        "skill_enemy_dot_dur": float(u.skill_enemy_dot_dur),
        "talent_enemy_dot_dps": float(u.talent_enemy_dot_dps),
        "talent_enemy_dot_dur": float(u.talent_enemy_dot_dur),
        "talent_on_hit_slow_pct": float(u.talent_on_hit_slow_pct),
        "talent_on_hit_slow_dur": float(u.talent_on_hit_slow_dur),
        "skill_dp_on_hit": float(u.skill_dp_on_hit),
        "skill_dodge_prob": float(u.skill_dodge_prob),
        "skill_dodge_phys_only": bool(u.skill_dodge_phys_only),
        "skill_splash_radius": float(u.skill_splash_radius),
        "skill_evolve_cast_cnt": int(u.skill_evolve_cast_cnt),
        "skill_death_explode_scale": float(u.skill_death_explode_scale),
        "skill_death_explode_radius": float(u.skill_death_explode_radius),
        "skill_end_freeze_shatter_scale": float(u.skill_end_freeze_shatter_scale),
        "on_skill_kill_sp": float(u.on_skill_kill_sp),
        "range_ally_def_flat": float(u.range_ally_def_flat),
        "skill_range_ally_def_pct": float(u.skill_range_ally_def_pct),
        "skill_range_ally_atk_pct": float(u.skill_range_ally_atk_pct),
        "range_ally_res_flat": float(u.range_ally_res_flat),
        "skill_range_ally_res_pct": float(u.skill_range_ally_res_pct),
        "skill_range_ally_arts_dodge": float(u.skill_range_ally_arts_dodge),
        "skill_range_ally_heal_ratio": float(u.skill_range_ally_heal_ratio),
        "squad_prof_atk_pct": float(u.squad_prof_atk_pct),
        "squad_prof_def_pct": float(u.squad_prof_def_pct),
        "squad_prof_atk_target": u.squad_prof_atk_target or "",
        "squad_prof_sp_aura": float(u.squad_prof_sp_aura),
        "squad_prof_sp_target": u.squad_prof_sp_target or "",
        "squad_init_dp_bonus": float(u.squad_init_dp_bonus),
        "squad_prof_init_sp": float(u.squad_prof_init_sp),
        "squad_prof_init_sp_target": u.squad_prof_init_sp_target or "",
        "squad_prof_cost_delta": float(u.squad_prof_cost_delta),
        "squad_prof_cost_target": u.squad_prof_cost_target or "",
        "squad_prof_hp_pct": float(u.squad_prof_hp_pct),
        "squad_prof_hp_target": u.squad_prof_hp_target or "",
        "next_deploy_cost_delta": float(u.next_deploy_cost_delta),
        "deployed_prof_cost_delta": float(u.deployed_prof_cost_delta),
        "deployed_prof_cost_target": u.deployed_prof_cost_target or "",
        "heal_sp_bonus": float(u.heal_sp_bonus),
        "talent_dmg_threshold": float(u.talent_dmg_threshold),
        "skill_dmg_threshold_mult": float(u.skill_dmg_threshold_mult),
        "talent_reflect_atk_scale": float(u.talent_reflect_atk_scale),
        "talent_reflect_is_physical": bool(u.talent_reflect_is_physical),
        "talent_reflect_is_true": bool(u.talent_reflect_is_true),
        "skill_reflect_atk_scale": float(u.skill_reflect_atk_scale),
        "skill_reflect_is_physical": bool(u.skill_reflect_is_physical),
        "skill_reflect_uses_def": bool(u.skill_reflect_uses_def),
        "second_cast_infinite": bool(u.second_cast_infinite),
        "second_cast_atk": float(u.second_cast_atk),
        "second_cast_def": float(u.second_cast_def),
        "second_cast_bat": float(u.second_cast_bat),
        "infinite_dp_per_sec": float(u.infinite_dp_per_sec),
        "heal_barrier_atk_scale": float(u.heal_barrier_atk_scale),
        "heal_counter_atk_scale": float(u.heal_counter_atk_scale),
        "heal_counter_targets": int(u.heal_counter_targets),
        "heal_counter_radius": float(u.heal_counter_radius),
        "ammo_per_attack": int(u.ammo_per_attack),
        "ammo_only_on_status_heal": bool(u.ammo_only_on_status_heal),
        "spreadshooter_full_range_skill": bool(u.spreadshooter_full_range_skill),
        "skill_fragile_pct": float(u.skill_fragile_pct),
        "passive_zone_dps_ratio": float(u.passive_zone_dps_ratio),
        "skill_bonus_true_atk_scale": float(u.skill_bonus_true_atk_scale),
        "talent_revive_once": bool(u.talent_revive_once),
        "talent_revive_hp_mult": float(u.talent_revive_hp_mult),
        "talent_revive_aspd": float(u.talent_revive_aspd),
        "talent_revive_def_pct": float(u.talent_revive_def_pct),
        "talent_revive_freeze_sec": float(u.talent_revive_freeze_sec),
        "talent_on_damaged_cold_sec": float(u.talent_on_damaged_cold_sec),
        "periodic_sp_gain": float(u.periodic_sp_gain),
        "periodic_sp_interval": float(u.periodic_sp_interval),
        "time_stack_interval": float(u.time_stack_interval),
        "time_stack_max": int(u.time_stack_max),
        "time_stack_atk_pct": float(u.time_stack_atk_pct),
        "time_stack_def_pct": float(u.time_stack_def_pct),
        "innate_stealth": bool(u.innate_stealth),
        "skill_stealth": bool(u.skill_stealth),
        "on_deploy_aoe_atk_scale": float(u.on_deploy_aoe_atk_scale),
        "on_deploy_aoe_hits": int(u.on_deploy_aoe_hits),
        "on_deploy_global_heal": float(u.on_deploy_global_heal),
        "on_deploy_fragile_pct": float(u.on_deploy_fragile_pct),
        "on_deploy_fragile_dur": float(u.on_deploy_fragile_dur),
        "on_deploy_stun_sec": float(u.on_deploy_stun_sec),
        "on_deploy_res_shred_pct": float(u.on_deploy_res_shred_pct),
        "on_deploy_barrier_ratio": float(u.on_deploy_barrier_ratio),
        "on_deploy_def_pct": float(u.on_deploy_def_pct),
        "on_deploy_buff_dur": float(u.on_deploy_buff_dur),
        "free_first_deploy": bool(u.free_first_deploy),
        "tile_def_mult": float(u.tile_def_mult),
        "tile_regen_hps": float(u.tile_regen_hps),
        "tile_hazard_dps": float(u.tile_hazard_dps),
        "tile_air_atk_mult": float(u.tile_air_atk_mult),
        "tile_camouflage": bool(u.tile_camouflage),
        "skill_type": _skill_type_str(u.skill_type),
        "max_charges": int(u.max_charges),
        "is_incantation_medic": bool(u.is_incantation_medic),
        "is_abjurer": bool(u.is_abjurer),
        "is_duelist": bool(u.is_duelist),
        "is_hunter": bool(u.is_hunter),
        "hunter_ammo_max": int(u.hunter_ammo_max),
        "is_loopshooter": bool(u.is_loopshooter),
        "skill_sleep_sec": float(u.skill_sleep_sec),
        "skill_fear_sec": float(u.skill_fear_sec),
        "tile_volcano_dmg": float(u.tile_volcano_dmg),
        "tile_volcano_cd": float(u.tile_volcano_cd),
        "tile_aspd_bonus": float(u.tile_aspd_bonus),
        "tile_atk_mult": float(u.tile_atk_mult),
        "tile_regen_pct_per_sec": float(u.tile_regen_pct_per_sec),
        "frontswing_sec": float(u.frontswing_sec),
        "unlock_at_sec": float(u.unlock_at_sec),
        "shift_mode": _shift_mode_str(u.shift_mode),
        "shift_force_level": int(u.shift_force_level),
        "shift_on_cast_instant": bool(u.shift_on_cast_instant),
        "shift_on_deploy": bool(u.shift_on_deploy),
        "shift_wall_stun_sec": float(u.shift_wall_stun_sec),
        "shift_move_true_dmg_per_tile": float(u.shift_move_true_dmg_per_tile),
        "shift_move_true_dmg_dur": float(u.shift_move_true_dmg_dur),
        "shift_global_weightless": bool(u.shift_global_weightless),
        "tile_force_bonus": int(u.tile_force_bonus),
        "shift_race_force_bonus": int(u.shift_race_force_bonus),
        "is_global_skill_range": bool(u.is_global_skill_range),
        "skill_splash_scale": float(u.skill_splash_scale),
        "skill_taunt_delta": int(u.skill_taunt_delta),
        "skill_ignore_dodge": bool(u.skill_ignore_dodge),
        "shift_push_other_in_range": bool(u.shift_push_other_in_range),
        "on_damaged_heal_flat": float(u.on_damaged_heal_flat),
        "on_damaged_heal_low_hp_flat": float(u.on_damaged_heal_low_hp_flat),
        "on_damaged_heal_low_hp_ratio": float(u.on_damaged_heal_low_hp_ratio),
        "skill_on_damaged_heal_mult": float(u.skill_on_damaged_heal_mult),
        "on_kill_hp_flat": float(u.on_kill_hp_flat),
        "on_kill_atk_flat": float(u.on_kill_atk_flat),
        "on_kill_stat_max_stacks": int(u.on_kill_stat_max_stacks),
        "on_kill_abyssal_share": float(u.on_kill_abyssal_share),
        "is_abyssal_hunter": bool(u.is_abyssal_hunter),
        "abyssal_aura_regen_pct": float(u.abyssal_aura_regen_pct),
        "abyssal_aura_dmg_red": float(u.abyssal_aura_dmg_red),
        "skill_lifesteal_ratio": float(u.skill_lifesteal_ratio),
        "is_anchor_dash_skill": bool(u.is_anchor_dash_skill),
        "anchor_impact_atk_scale": float(u.anchor_impact_atk_scale),
        "anchor_impact_stun_sec": float(u.anchor_impact_stun_sec),
        "anchor_impact_radius": float(u.anchor_impact_radius),
        "talent_low_hp_arts_scale": float(u.talent_low_hp_arts_scale),
        "skill_low_hp_arts_mult": float(u.skill_low_hp_arts_mult),
        "talent_low_hp_enemy_atk_pct": float(u.talent_low_hp_enemy_atk_pct),
        "talent_atk_scale_base": float(u.talent_atk_scale_base),
        "talent_atk_scale_crowd": float(u.talent_atk_scale_crowd),
        "talent_atk_scale_crowd_cnt": int(u.talent_atk_scale_crowd_cnt),
        "merchant_cc_negate_dp": float(u.merchant_cc_negate_dp),
        "merchant_cc_counter_stun": float(u.merchant_cc_counter_stun),
        "excluded": bool(excluded),
        "auto_spawn": _serialize_auto_spawn(u),
        "redeploy": None,
    }


def compile_episode_json(
    stage: StageProfile,
    placements: Sequence[TilePlacementHint],
    *,
    schedule: StageBattleSchedule,
    runes: StageRuneModifiers,
    roster: UserRoster | None = None,
    respect_input_order: bool = False,
    retreat_policies: dict[tuple[int, int], str] | None = None,
    skill_timings: dict[tuple[int, int], str] | None = None,
    redeploy_specs: dict[tuple[int, int], dict[str, Any]] | None = None,
    mine_timings: dict[tuple[int, int], tuple[float, int]] | None = None,
    pre_deployed_rcs: set[tuple[int, int]] | None = None,
    dt: float = 0.20,
    snapshot_interval: float = 9999.0,
    manual_control: bool = False,
) -> tuple[str, list[str]]:
    """Build JSON payload for `EpisodeInput` + ordered operator labels."""
    from src.core.ranges import resolve_auto_spawn_token_spec

    eff_roster = apply_predefined_roster_overlay(stage, roster)
    rows = len(stage.tile_grid)
    cols = len(stage.tile_grid[0]) if rows else 0

    stage_card_stock: dict[str, int] = {}
    for pdev in stage.predefined_devices:
        if pdev.is_card and not pdev.hidden and pdev.initial_cnt > 0:
            stage_card_stock[pdev.device_id] = stage_card_stock.get(pdev.device_id, 0) + int(pdev.initial_cnt)
    for t_cid, t_dv in runes.token_cnt_deltas:
        if t_cid in stage_card_stock:
            stage_card_stock[t_cid] = max(0, stage_card_stock[t_cid] + int(t_dv))

    allies: list[_AllyUnit] = []
    owner_uid_by_rc: dict[tuple[int, int], int] = {}
    owner_uid_by_char: dict[str, int] = {}
    card_devices: list[dict[str, Any]] = []
    pol_map = retreat_policies or {}
    sk_map = skill_timings or {}
    redep_map = redeploy_specs or {}
    mine_t_map = mine_timings or {}

    _SUPPORTED_CARD_COSTS = {
        "trap_012_mine": (5.0, 25.0),
        "trap_018_bomb": (5.0, 0.0),
        "trap_145_edd": (5.0, 0.0),
        "trap_001_crate": (5.0, 0.0),
        "trap_060_bouncy": (5.0, 0.0),
        "trap_081_turngear": (5.0, 0.0),
        "trap_119_rdrepair": (10.0, 0.0),
        "trap_046_oxygen": (5.0, 0.0),
        "trap_049_candle": (5.0, 0.0),
        "trap_040_canoe": (5.0, 0.0),
        "trap_026_inverter": (5.0, 0.0),
        "trap_034_machst": (5.0, 0.0),
        "trap_267_xdmac1": (10.0, 0.0),
        "trap_268_xdmac2": (10.0, 0.0),
        "trap_269_xdmac3": (10.0, 0.0),
        "trap_186_cnvfwks": (5.0, 0.0),
    }

    for hint in placements:
        h_cid = hint.loadout.operator.char_id
        if h_cid in _SUPPORTED_CARD_COSTS:
            stock_left = stage_card_stock.get(h_cid, 0)
            if stock_left > 0 and 0 <= hint.row < rows and 0 <= hint.col < cols:
                stage_card_stock[h_cid] = stock_left - 1
                m_min_t, m_min_k = mine_t_map.get((hint.row, hint.col), (0.0, 0))
                c_cost, c_arm = _SUPPORTED_CARD_COSTS[h_cid]
                card_devices.append(
                    {
                        "kind": _device_kind_str(h_cid),
                        "device_id": h_cid,
                        "row": int(hint.row),
                        "col": int(hint.col),
                        "direction": int(hint.direction) % 4,
                        "cost": float(c_cost),
                        "arm_sec": float(c_arm),
                        "min_time_sec": float(m_min_t),
                        "min_kills": int(m_min_k),
                    }
                )
            continue
        if hint.is_token and resolve_auto_spawn_token_spec(hint.loadout) is not None:
            continue
        uid = len(allies)
        unit = _build_ally_unit(uid, hint, stage, eff_roster)
        if not unit.is_trap:
            _apply_char_attr_runes(unit, runes)
            cid_u = hint.loadout.operator.char_id
            if cid_u in schedule.predef_unlock_times and any(
                pu.char_id == cid_u and pu.hidden and not pu.pre_deployed for pu in stage.predefined_units
            ):
                unit.unlock_at_sec = float(schedule.predef_unlock_times[cid_u])
        rc_key = (hint.row, hint.col)
        pol = pol_map.get(rc_key, "auto")
        if pol in ("auto", "keep", "swap_out", "after_skill", "lane_clear"):
            unit.retreat_policy = pol
        sk_tm = sk_map.get(rc_key, "auto")
        if sk_tm in ("auto", "immediate", "save_high_threat", "save_emergency", "wait_boss_p2"):
            unit.skill_timing = sk_tm
        allies.append(unit)
        if not hint.is_token:
            owner_uid_by_rc[rc_key] = uid
            owner_uid_by_char[h_cid] = uid

    for u in allies:
        if u.is_token:
            tok_owner_cid = u.hint.loadout.operator.char_id
            resolved_uid = -1
            if u.hint.owner_rc is not None:
                cand_uid = owner_uid_by_rc.get(u.hint.owner_rc, -1)
                if cand_uid >= 0 and allies[cand_uid].hint.loadout.operator.char_id == tok_owner_cid:
                    resolved_uid = cand_uid
            if resolved_uid < 0:
                resolved_uid = owner_uid_by_char.get(tok_owner_cid, -1)
            u.owner_uid = resolved_uid
            if resolved_uid >= 0 and allies[resolved_uid].token_respawn_delta != 0.0:
                u.respawn_time = max(1.0, u.respawn_time + allies[resolved_uid].token_respawn_delta)

    if respect_input_order:
        ops_q = [u for u in allies if not u.is_token and not u.bench_only]
        toks_q = [u for u in allies if u.is_token and not u.bench_only]
    else:
        first_arrival, _ = _estimate_unit_wave_windows(allies, schedule)
        valid_arrs = [v for v in first_arrival.values() if v < 9000.0]
        earliest_arr = min(valid_arrs) if valid_arrs else 0.0
        has_ranged_threat = (float(stage.enemies.ranged_enemy_count) / max(1, int(stage.enemies.total_enemies))) >= 0.12
        ops_q = sorted(
            [u for u in allies if not u.is_token and not u.bench_only],
            key=lambda u: _auto_deploy_sort_key(
                u, first_arrival=first_arrival, has_ranged_threat=has_ranged_threat, earliest_arrival=earliest_arr
            ),
        )
        toks_q = sorted(
            [u for u in allies if u.is_token and not u.bench_only],
            key=lambda u: _auto_deploy_sort_key(
                u, first_arrival=first_arrival, has_ranged_threat=has_ranged_threat, earliest_arrival=earliest_arr
            ),
        )

    deploy_queue: list[_AllyUnit] = []
    used_t: set[int] = set()
    for op_u in ops_q:
        deploy_queue.append(op_u)
        for tu in toks_q:
            if tu.uid not in used_t and tu.owner_uid == op_u.uid:
                deploy_queue.append(tu)
                used_t.add(tu.uid)

    pre_dep_set = set(pre_deployed_rcs or ())
    if allies:
        _sg_base_lo = allies[0].hint.loadout
        _sg_rows = len(stage.tile_grid)
        _sg_cols = len(stage.tile_grid[0]) if _sg_rows else 0
        for _pdev_sg in stage.predefined_devices:
            if _pdev_sg.device_id == "trap_024_npcsld" and not _pdev_sg.hidden and 0 <= _pdev_sg.row < _sg_rows and 0 <= _pdev_sg.col < _sg_cols:
                _sg_u = _build_shieldguard_ally(len(allies), _pdev_sg, _sg_rows, _sg_cols, _sg_base_lo)
                allies.append(_sg_u)
                deploy_queue.append(_sg_u)
    allies_json = []
    for u in allies:
        aj = _serialize_ally(
            u,
            excluded=(
                (not u.is_token)
                and (
                    u.hint.loadout.operator.char_id in runes.excluded_char_ids
                    or u.profession in runes.excluded_professions
                )
            ),
            pre_deployed_override=((u.hint.row, u.hint.col) in pre_dep_set),
        )
        if not u.is_token and (u.hint.row, u.hint.col) in redep_map:
            aj["redeploy"] = redep_map[(u.hint.row, u.hint.col)]
        allies_json.append(aj)
    rec_frames = bool(0.0 < float(snapshot_interval) < 900.0)
    payload = {
        "allies": allies_json,
        "deploy_order_uids": [int(u.uid) for u in deploy_queue],
        "card_devices": card_devices,
        "respect_input_order": bool(respect_input_order),
        "dt": float(dt),
        "snapshot_interval": float(snapshot_interval),
        "record_frames": rec_frames,
        "manual_control": bool(manual_control),
    }
    labels = [u.label for u in deploy_queue if not u.is_token]
    return json.dumps(payload, ensure_ascii=False), labels


def _native_res_to_battle_sim_result(
    stage: StageProfile,
    nres: Any,
    deploy_order_labels: list[str],
) -> BattleSimResult:
    events = [
        SimEvent(
            time_sec=float(ev.time_sec),
            kind=str(ev.kind),
            actor=str(ev.actor),
            pos=(int(ev.col), int(ev.row)),
            detail=str(ev.detail),
        )
        for ev in (nres.events or [])
    ]
    cleared = bool(nres.cleared)
    stars = int(nres.stars)
    lp = int(nres.life_points_left)
    max_lp = int(nres.max_life_points)
    killed = int(nres.enemies_killed)
    total_e = int(nres.total_enemies)
    leaked = int(nres.leaked_count)
    deaths = int(nres.ally_deaths)
    retreats = int(nres.retreats)
    dur = float(nres.duration_sec)
    if cleared and stars == 3:
        summary = f"3★ 클리어 추정 ({dur:.0f}초 · 처치 {killed}/{total_e} · 누수 0)"
    elif cleared:
        summary = f"{stars}★ 클리어 추정 ({dur:.0f}초 · LP {lp}/{max_lp} · 누수 {leaked})"
    elif lp > 0:
        summary = f"실패 추정 — 시간 초과 (잔여 적 미처치) (LP {lp}/{max_lp}, 처치 {killed}/{total_e}, 누수 {leaked})"
    else:
        summary = f"실패 추정 (LP {lp}/{max_lp}, 처치 {killed}/{total_e}, 누수 {leaked})"

    frames: list[SimFrameSnapshot] = []
    fjson = getattr(nres, "frames_json", "") or ""
    if fjson:
        for fr in json.loads(fjson):
            frames.append(
                SimFrameSnapshot(
                    time_sec=float(fr["time_sec"]),
                    dp=float(fr["dp"]),
                    life_points=int(fr["life_points"]),
                    killed=int(fr["killed"]),
                    total_enemies=int(fr["total_enemies"]),
                    enemies=tuple(
                        SimFrameEnemy(
                            col=float(e["col"]),
                            row=float(e["row"]),
                            hp_ratio=float(e["hp_ratio"]),
                            is_fly=bool(e["is_fly"]),
                            is_boss=bool(e["is_boss"]),
                            is_stealth=bool(e["is_stealth"]),
                            name=str(e["name"]),
                            is_reviving=bool(e["is_reviving"]),
                            enemy_id=str(e["enemy_id"]),
                            uid=int(e.get("uid", -1)),
                        )
                        for e in fr.get("enemies") or ()
                    ),
                    allies=tuple(
                        SimFrameAlly(
                            col=int(a["col"]),
                            row=int(a["row"]),
                            hp_ratio=float(a["hp_ratio"]),
                            skill_active=bool(a["skill_active"]),
                            is_token=bool(a["is_token"]),
                            label=str(a["label"]),
                            direction=int(a["direction"]),
                            role_tag=str(a["role_tag"]),
                            deploy_order=int(a["deploy_order"]),
                            owner_rc=(int(a["owner_rc"][0]), int(a["owner_rc"][1])) if a.get("owner_rc") is not None else None,
                            shield_stacks=int(a["shield_stacks"]),
                            barrier_ratio=float(a["barrier_ratio"]),
                            has_skill=bool(a["has_skill"]),
                            sp_ratio=float(a["sp_ratio"]),
                            sp_ready=bool(a["sp_ready"]),
                            skill_ratio=float(a["skill_ratio"]),
                            ammo_left=int(a["ammo_left"]),
                            ammo_max=int(a["ammo_max"]),
                            is_infinite_active=bool(a["is_infinite_active"]),
                            icon_id=str(a["icon_id"]),
                        )
                        for a in fr.get("allies") or ()
                    ),
                    deploy_used=int(fr["deploy_used"]),
                    deploy_limit=int(fr["deploy_limit"]),
                    next_deploy_label=str(fr["next_deploy_label"]),
                    next_deploy_cost=int(fr["next_deploy_cost"]),
                    retreat_count=int(fr["retreat_count"]),
                    blasts=tuple(
                        SimFrameBlast(
                            col=float(b["col"]),
                            row=float(b["row"]),
                            radius=float(b["radius"]),
                            is_arts=bool(b["is_arts"]),
                            actor=str(b["actor"]),
                            shape=str(b.get("shape") or "circle"),
                            id=int(b.get("id", 0)),
                            progress=float(b.get("progress", 0.0)),
                            dur=float(b.get("dur", 0.8)),
                        )
                        for b in fr.get("blasts") or ()
                    ),
                    projectiles=tuple(
                        SimFrameProjectile(
                            from_col=float(p["from_col"]),
                            from_row=float(p["from_row"]),
                            from_z=float(p.get("from_z", 0.2)),
                            to_col=float(p["to_col"]),
                            to_row=float(p["to_row"]),
                            to_z=float(p.get("to_z", 0.14)),
                            progress=float(p["progress"]),
                            kind=str(p["kind"]),
                            skill_boost=bool(p.get("skill_boost", False)),
                            id=int(p.get("id", 0)),
                            dur=float(p.get("dur", 0.40)),
                        )
                        for p in fr.get("projectiles") or ()
                    ),
                    cooldowns=tuple((str(c[0]), float(c[1])) for c in fr.get("cooldowns") or ()),
                    danger_cells=tuple((int(d[0]), int(d[1]), float(d[2]), float(d[3])) for d in fr.get("danger_cells") or ()),
                )
            )

    return BattleSimResult(
        stage_id=stage.stage_id,
        stage_code=stage.code,
        cleared=cleared,
        stars=stars,
        life_points_left=lp,
        max_life_points=max_lp,
        enemies_killed=killed,
        total_enemies=total_e,
        leaked_count=leaked,
        ally_deaths=deaths,
        duration_sec=dur,
        peak_dp_wait_sec=float(nres.peak_dp_wait_sec),
        events=events,
        bottleneck_summary_kr=summary,
        frames=frames,
        retreats=retreats,
        deploy_order_labels=deploy_order_labels,
        unkilled_damage_progress=float(nres.unkilled_damage_progress),
        boss_damage_progress=float(nres.boss_damage_progress),
    )


def simulate_stage_battle_native(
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
    redeploy_specs: dict[tuple[int, int], dict[str, Any]] | None = None,
    mine_timings: dict[tuple[int, int], tuple[float, int]] | None = None,
    pre_deployed_rcs: set[tuple[int, int]] | None = None,
    dt: float = 0.20,
    snapshot_interval: float = 9999.0,
    record_events: bool = True,
    _schedule: StageBattleSchedule | None = None,
) -> BattleSimResult:
    """Run one battle simulation using the native Rust kernel (`stonefish_sim`)."""
    compiled, sched, runes = compile_stage_native(
        stage,
        level_json=level_json,
        stage_repo=stage_repo,
        challenge_mode=challenge_mode,
        schedule=_schedule,
    )
    ep_json, labels = compile_episode_json(
        stage,
        placements,
        schedule=sched,
        runes=runes,
        roster=roster,
        respect_input_order=respect_input_order,
        retreat_policies=retreat_policies,
        skill_timings=skill_timings,
        redeploy_specs=redeploy_specs,
        mine_timings=mine_timings,
        pre_deployed_rcs=pre_deployed_rcs,
        dt=dt,
        snapshot_interval=snapshot_interval,
    )
    nres = _native.run_episode(compiled, ep_json, record_events=record_events)
    return _native_res_to_battle_sim_result(stage, nres, labels)


def simulate_batch_native(
    stage: StageProfile,
    batches: Sequence[tuple],
    *,
    level_json: dict[str, Any] | None = None,
    stage_repo: StageRepository | None = None,
    roster: UserRoster | None = None,
    challenge_mode: bool = False,
    respect_input_order: bool = True,
    dt: float = 0.20,
    record_events: bool = False,
    _schedule: StageBattleSchedule | None = None,
) -> list[BattleSimResult]:
    """Evaluate a batch of candidate placements in parallel across CPU cores via Rust `rayon`."""
    compiled, sched, runes = compile_stage_native(
        stage,
        level_json=level_json,
        stage_repo=stage_repo,
        challenge_mode=challenge_mode,
        schedule=_schedule,
    )
    ep_jsons: list[str] = []
    labels_list: list[list[str]] = []
    for item in batches:
        pl = item[0]
        sk_map = item[1] if len(item) > 1 else None
        ret_map = item[2] if len(item) > 2 else None
        redep_map = item[3] if len(item) > 3 else None
        mine_t_map = item[4] if len(item) > 4 else None
        ej, lbs = compile_episode_json(
            stage,
            pl,
            schedule=sched,
            runes=runes,
            roster=roster,
            respect_input_order=respect_input_order,
            retreat_policies=ret_map,
            skill_timings=sk_map,
            redeploy_specs=redep_map,
            mine_timings=mine_t_map,
            dt=dt,
        )
        ep_jsons.append(ej)
        labels_list.append(lbs)
    nres_list = _native.run_batch_episodes(compiled, ep_jsons, record_events=record_events)
    return [
        _native_res_to_battle_sim_result(stage, nr, lbs)
        for nr, lbs in zip(nres_list, labels_list)
    ]


# ------------------------------------------------------------------ Zero-JSON Loadout Pool & Gene Batch API
SKILL_TIMING_TO_ID: dict[str, int] = {
    "auto": 0,
    "immediate": 1,
    "save_high_threat": 2,
    "save_emergency": 3,
    "wait_boss_p2": 4,
}

RETREAT_POLICY_TO_ID: dict[str, int] = {
    "auto": 0,
    "keep": 1,
    "swap_out": 2,
    "after_skill": 3,
    "lane_clear": 4,
}


@dataclass(frozen=True)
class NativePoolEntrySpec:
    """One precompiled operator/token/card template in a Rust `CompiledLoadoutPool`."""

    key: str
    loadout: OperatorLoadout | None = None
    phase: int | None = None  # Explicit promotion phase override (0/1/2), or None for roster default
    is_token: bool = False
    token_name: str = ""
    token_index: int = 1
    token_total: int = 1
    uses_deploy_limit: bool = False
    role_tag: str = ""
    card_device_id: str = ""  # "trap_012_mine" | "trap_018_bomb"
    build_stat_curve: bool = False


def _build_phase_stat_curve(
    lo: OperatorLoadout,
    unit: _AllyUnit,
    *,
    phase: int,
    roster: UserRoster | None,
    runes: StageRuneModifiers,
) -> dict[str, Any] | None:
    """Extract exact linear interpolation curve for `(phase, level, favor_percent)` scaling in Rust."""
    op = lo.operator
    if not op.phases:
        return None
    try:
        pspec = op.get_phase_spec(phase)
    except ValueError:
        return None

    spec = resolve_operator_spec(op, roster)
    bonus_hp = 0.0
    bonus_atk = 0.0
    bonus_def = 0.0
    bonus_res = 0.0
    if spec.potential_rank > 0:
        pbon = _lookup_potential_bonuses(op.char_id, spec.potential_rank)
        bonus_hp += pbon.get("MAX_HP", 0.0)
        bonus_atk += pbon.get("ATK", 0.0)
        bonus_def += pbon.get("DEF", 0.0)
        bonus_res += pbon.get("MAGIC_RESISTANCE", 0.0)
    if spec.equip_id and spec.equip_level > 0:
        ebon = _lookup_module_attr_bonuses(spec.equip_id, spec.equip_level)
        bonus_hp += ebon.get("max_hp", 0.0)
        bonus_atk += ebon.get("atk", 0.0)
        bonus_def += ebon.get("def", 0.0)
        bonus_res += ebon.get("magic_resistance", 0.0)

    tal_hp_mul = 1.0
    tal_atk_mul = 1.0
    tal_def_mul = 1.0
    active_talents = _resolve_phase_talents(op, phase, pspec.max_level, spec.potential_rank)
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
            tal_atk_mul *= 1.0 + float(tbb_p["atk"])
        if 0.0 < float(tbb_p.get("max_hp", 0.0)) <= 0.35 and "HP" in td_p:
            tal_hp_mul *= 1.0 + float(tbb_p["max_hp"])
        if 0.0 < float(tbb_p.get("def", 0.0)) <= 0.40 and "방어력" in td_p:
            tal_def_mul *= 1.0 + float(tbb_p["def"])

    return {
        "phase": int(phase),
        "max_level": int(max(1, pspec.max_level)),
        "min_hp": float(pspec.min_hp),
        "max_hp": float(pspec.max_hp),
        "min_atk": float(pspec.min_atk),
        "max_atk": float(pspec.max_atk),
        "min_def": float(pspec.min_def),
        "max_def": float(pspec.max_def),
        "min_res": float(pspec.min_magic_resistance),
        "max_res": float(pspec.max_magic_resistance),
        "favor_hp": float(op.favor_max_hp),
        "favor_atk": float(op.favor_atk),
        "favor_def": float(op.favor_def),
        "favor_res": float(op.favor_magic_resistance),
        "bonus_hp": float(bonus_hp),
        "bonus_atk": float(bonus_atk),
        "bonus_def": float(bonus_def),
        "bonus_res": float(bonus_res),
        "tal_hp_mul": float(tal_hp_mul),
        "tal_atk_mul": float(tal_atk_mul),
        "tal_def_mul": float(tal_def_mul),
        "ref_hp": float(max(1.0, unit.max_hp)),
        "ref_base_atk": float(max(1.0, unit.base_atk)),
        "ref_base_def": float(max(0.0, unit.base_def)),
        "rune_hp_mul": float(runes.char_hp_mul),
        "rune_atk_mul": float(runes.char_atk_mul),
        "rune_def_mul": float(runes.char_def_mul),
    }


def compile_loadout_pool_native(
    stage: StageProfile,
    entries: Sequence[NativePoolEntrySpec],
    *,
    schedule: StageBattleSchedule,
    runes: StageRuneModifiers,
    roster: UserRoster | None = None,
) -> tuple[Any, dict[str, int], list[str]]:
    """Precompile a pool of operator/token/card templates into a Rust `CompiledLoadoutPool` ONCE."""
    if _native is None:
        raise RuntimeError("Native Rust extension `stonefish_sim` is not installed.")
    from src.core.ranges import get_loadout_range_offsets, resolve_token_deploy_spec

    eff_roster = apply_predefined_roster_overlay(stage, roster)
    stage_card_stocks: dict[str, int] = {}
    for pdev in stage.predefined_devices:
        if pdev.is_card and not pdev.hidden and pdev.initial_cnt > 0:
            stage_card_stocks[pdev.device_id] = stage_card_stocks.get(pdev.device_id, 0) + int(pdev.initial_cnt)

    templates_out: list[dict[str, Any]] = []
    key_to_idx: dict[str, int] = {}
    labels_by_idx: list[str] = []

    for ent in entries:
        if ent.key in key_to_idx:
            continue
        idx = len(templates_out)
        key_to_idx[ent.key] = idx

        if ent.card_device_id in ("trap_012_mine", "trap_018_bomb", "trap_001_crate"):
            templates_out.append(
                {
                    "is_card_device": True,
                    "card_kind": _device_kind_str(ent.card_device_id),
                    "card_device_id": ent.card_device_id,
                    "card_cost": 5.0,
                    "card_arm_sec": 25.0 if ent.card_device_id == "trap_012_mine" else 0.0,
                    "base_offsets": [],
                    "skill_offsets": [],
                }
            )
            labels_by_idx.append(
                "방해지뢰"
                if ent.card_device_id == "trap_012_mine"
                else ("도로 장애물" if ent.card_device_id == "trap_001_crate" else "폭탄")
            )
            continue

        lo = ent.loadout
        assert lo is not None, f"NativePoolEntrySpec '{ent.key}' missing loadout"
        op = lo.operator

        # Build phase-overridden roster if an explicit promotion phase was requested
        unit_roster = eff_roster
        eff_phase = op.max_phase
        if ent.phase is not None:
            clamped_ph = max(0, min(op.max_phase, int(ent.phase)))
            eff_phase = clamped_ph
            try:
                ph_max_lv = op.get_phase_spec(clamped_ph).max_level
            except ValueError:
                ph_max_lv = op.max_level
            base_r = eff_roster.model_copy(deep=True) if eff_roster is not None else UserRoster()
            prev_e = base_r.entries.get(op.char_id)
            base_r.entries[op.char_id] = RosterEntry(
                char_id=op.char_id,
                owned=True,
                phase=clamped_ph,
                level=ph_max_lv,
                favor_percent=prev_e.favor_percent if prev_e is not None else 100,
                skill_level=prev_e.skill_level if prev_e is not None else None,
                potential_rank=prev_e.potential_rank if prev_e is not None else 0,
                equip_id=(prev_e.equip_id if (prev_e is not None and clamped_ph >= 2) else ""),
                equip_level=(prev_e.equip_level if (prev_e is not None and clamped_ph >= 2) else 0),
                skill_slot_override=prev_e.skill_slot_override if prev_e is not None else None,
            )
            unit_roster = base_r
        elif eff_roster is not None:
            eff_phase, _ = eff_roster.effective_phase_level(op)

        if ent.is_token:
            tok_spec = resolve_token_deploy_spec(lo)
            b_offs = tok_spec.range_offsets if tok_spec is not None else ((0, 0),)
            s_offs = b_offs
        else:
            b_offs, s_offs, _, _ = get_loadout_range_offsets(lo, phase=eff_phase)

        dummy_hint = TilePlacementHint(
            row=0,
            col=0,
            direction=0,
            loadout=lo,
            role_tag=ent.role_tag or ("소환수" if ent.is_token else _classify_unit_role(lo)),
            reason="pool_template",
            base_range_cells=((0, 0),),
            skill_range_cells=((0, 0),),
            is_token=ent.is_token,
            token_name=ent.token_name,
            token_index=ent.token_index,
            token_total=ent.token_total,
            uses_deploy_limit=ent.uses_deploy_limit,
        )
        unit = _build_ally_unit(0, dummy_hint, stage, unit_roster)

        # Apply stage-wide runes once into the template
        if not unit.is_trap:
            _apply_char_attr_runes(unit, runes)
            if op.char_id in schedule.predef_unlock_times and any(
                pu.char_id == op.char_id and pu.hidden and not pu.pre_deployed for pu in stage.predefined_units
            ):
                unit.unlock_at_sec = float(schedule.predef_unlock_times[op.char_id])

        excluded = (
            op.char_id in runes.excluded_char_ids
            or unit.profession in runes.excluded_professions
        )
        ally_dict = _serialize_ally(unit, excluded=excluded)
        stat_curve = (
            _build_phase_stat_curve(lo, unit, phase=eff_phase, roster=unit_roster, runes=runes)
            if (ent.build_stat_curve and not ent.is_token)
            else None
        )
        base_ling_cost = float(unit.deploy_cost)
        if unit.is_ling_dragon:
            tok_m = op.token_for_skill(lo.skill_slot)
            if tok_m is not None:
                base_ling_cost = float(tok_m.cost)

        templates_out.append(
            {
                "is_card_device": False,
                "ally": ally_dict,
                "base_offsets": [[int(ro), int(co)] for (ro, co) in b_offs],
                "skill_offsets": [[int(ro), int(co)] for (ro, co) in s_offs],
                "stat_curve": stat_curve,
                "base_ling_dragon_cost": base_ling_cost,
                "token_respawn_delta": float(unit.token_respawn_delta),
            }
        )
        labels_by_idx.append(unit.label)

    payload = {
        "templates": templates_out,
        "stage_card_stocks": stage_card_stocks,
    }
    compiled_pool = _native.CompiledLoadoutPool.from_json(json.dumps(payload, ensure_ascii=False))
    return compiled_pool, key_to_idx, labels_by_idx


def simulate_batch_genes_native(
    stage: StageProfile,
    compiled_stage: Any,
    compiled_pool: Any,
    episodes: Sequence[tuple[float, bool, list[tuple[Any, ...]]]],
    *,
    labels_by_idx: Sequence[str] = (),
    record_events: bool = True,
) -> list[BattleSimResult]:
    """Run a batch of compact gene episodes in Rust `rayon` with ZERO per-episode JSON overhead."""
    if _native is None:
        raise RuntimeError("Native Rust extension `stonefish_sim` is not installed.")
    nres_list = _native.run_batch_genes(
        compiled_stage,
        compiled_pool,
        list(episodes),
        record_events=record_events,
    )
    out: list[BattleSimResult] = []
    for nr, ep in zip(nres_list, episodes):
        lbs = [
            labels_by_idx[u[0]]
            for u in ep[2]
            if 0 <= u[0] < len(labels_by_idx)
        ]
        out.append(_native_res_to_battle_sim_result(stage, nr, lbs))
    return out


RL_EVENT_MASK_CHANGE: int = 1 << 0
RL_EVENT_ENEMY_SPAWN: int = 1 << 1
RL_EVENT_ALLY_DOWN: int = 1 << 2
RL_EVENT_LEAK: int = 1 << 3
RL_EVENT_SKILL_READY: int = 1 << 4
RL_EVENT_ALLY_LOW_HP: int = 1 << 5
RL_EVENT_ALL: int = (
    RL_EVENT_MASK_CHANGE
    | RL_EVENT_ENEMY_SPAWN
    | RL_EVENT_ALLY_DOWN
    | RL_EVENT_LEAK
    | RL_EVENT_SKILL_READY
    | RL_EVENT_ALLY_LOW_HP
)


def make_native_rl_env(
    stage: StageProfile,
    placements: Sequence[TilePlacementHint],
    *,
    level_json: dict[str, Any] | None = None,
    stage_repo: StageRepository | None = None,
    roster: UserRoster | None = None,
    challenge_mode: bool = False,
    dt: float = 1.0 / 30.0,
    ticks_per_step: int = 15,
) -> Any:
    """Create a step-based 30Hz Rust `NativeBattleEnv` for RL training."""
    compiled, sched, runes = compile_stage_native(
        stage, level_json=level_json, stage_repo=stage_repo, challenge_mode=challenge_mode
    )
    ep_json, _ = compile_episode_json(
        stage,
        placements,
        schedule=sched,
        runes=runes,
        roster=roster,
        respect_input_order=True,
        dt=dt,
        manual_control=True,
    )
    return _native.NativeBattleEnv(compiled, ep_json, dt=dt, ticks_per_step=ticks_per_step)


def make_native_vec_env(
    stage: StageProfile,
    placement_batches: Sequence[Sequence[TilePlacementHint]],
    *,
    level_json: dict[str, Any] | None = None,
    stage_repo: StageRepository | None = None,
    roster: UserRoster | None = None,
    challenge_mode: bool = False,
    dt: float = 1.0 / 30.0,
    ticks_per_step: int = 15,
) -> Any:
    """Create a GIL-free multi-threaded Rust `NativeVecEnv` for parallel RL rollouts."""
    compiled, sched, runes = compile_stage_native(
        stage, level_json=level_json, stage_repo=stage_repo, challenge_mode=challenge_mode
    )
    ep_jsons = [
        compile_episode_json(
            stage,
            pl,
            schedule=sched,
            runes=runes,
            roster=roster,
            respect_input_order=True,
            dt=dt,
            manual_control=True,
        )[0]
        for pl in placement_batches
    ]
    return _native.NativeVecEnv(compiled, ep_jsons, dt=dt, ticks_per_step=ticks_per_step)


def compile_full_action_episode_json(
    stage: StageProfile,
    record: dict[str, Any],
    *,
    eng: Any,
    schedule: StageBattleSchedule,
    runes: StageRuneModifiers,
    roster: UserRoster | None = None,
    dt: float = 0.20,
    snapshot_interval: float = 9999.0,
) -> tuple[str, list[str]]:
    """Compile a full-action MAA Copilot record (ops + tokens + traps + Retreat/Skill triggers) for Rust."""
    from src.core.ranges import (
        get_loadout_range_offsets,
        get_range_offsets_by_id,
        project_range_to_grid,
        resolve_auto_spawn_token_spec,
        resolve_token_deploy_spec,
    )
    from src.core.roster import RosterEntry
    from src.ml.active_learner import create_manual_placement_hint

    rows = len(stage.tile_grid)
    cols = len(stage.tile_grid[0]) if rows else 0

    squad_raw = record.get("squad") or []
    actions_raw = record.get("actions") or []

    # Build roster from squad if not supplied
    if roster is None:
        r_entries: dict[str, RosterEntry] = {}
        for m in squad_raw:
            cid = str(m.get("char_id") or "")
            if not cid:
                continue
            r_entries[cid] = RosterEntry(
                char_id=cid,
                owned=True,
                phase=max(0, min(2, int(m.get("phase", 2)))),
                level=max(1, min(90, int(m.get("level", 90)))),
                favor_percent=100,
                skill_level=10,
            )
        roster = UserRoster(restrict_to_owned=False, default_max_level=True, entries=r_entries)
    eff_roster = apply_predefined_roster_overlay(stage, roster)

    def _get_loadout(cid: str, skill_slot: int):
        items = eng._char_to_loadouts.get(cid)
        if not items:
            return None
        los = [it[1] if isinstance(it, tuple) else it for it in items]
        for lo in los:
            if lo.skill_slot == skill_slot:
                return lo
        return los[0]

    squad_meta: dict[str, dict[str, Any]] = {}
    for m in squad_raw:
        cid = str(m.get("char_id") or "")
        if cid and cid not in squad_meta:
            squad_meta[cid] = m

    # Find initial deploy coordinates for each playable operator
    first_op_deploy: dict[str, tuple[int, int, int]] = {}
    for act in actions_raw:
        if act.get("kind") == "deploy" and not act.get("is_token") and not act.get("is_trap"):
            cid = str(act.get("unit_id") or "")
            r0 = act.get("row")
            c0 = act.get("col")
            if cid and r0 is not None and c0 is not None and cid not in first_op_deploy:
                rr, cc = int(r0), int(c0)
                if 0 <= rr < rows and 0 <= cc < cols:
                    first_op_deploy[cid] = (rr, cc, int(act.get("direction", 0)) % 4)

    stage_card_stock: dict[str, int] = {}
    for pdev in stage.predefined_devices:
        if pdev.is_card and not pdev.hidden and pdev.initial_cnt > 0:
            stage_card_stock[pdev.device_id] = stage_card_stock.get(pdev.device_id, 0) + int(pdev.initial_cnt)
    for t_cid, t_dv in runes.token_cnt_deltas:
        if t_cid in stage_card_stock:
            stage_card_stock[t_cid] = max(0, stage_card_stock[t_cid] + int(t_dv))

    def _apply_runes_to_ally(unit: _AllyUnit) -> None:
        if unit.is_trap:
            return
        _apply_char_attr_runes(unit, runes)
        cid_u = unit.hint.loadout.operator.char_id
        if cid_u in schedule.predef_unlock_times and any(
            pu.char_id == cid_u and pu.hidden and not pu.pre_deployed for pu in stage.predefined_units
        ):
            unit.unlock_at_sec = float(schedule.predef_unlock_times[cid_u])

    allies: list[_AllyUnit] = []
    op_uid_by_cid: dict[str, int] = {}
    op_loadout_by_cid: dict[str, Any] = {}
    op_offsets_by_cid: dict[str, tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]] = {}
    card_devices: list[dict[str, Any]] = []

    # 1) Create one `_AllyUnit` per deployed playable operator
    for cid, (r0, c0, d0) in first_op_deploy.items():
        m = squad_meta.get(cid) or {}
        lo = _get_loadout(cid, int(m.get("skill_slot", 1)))
        if lo is None:
            continue
        hint = create_manual_placement_hint(stage, lo, r0, c0, d0)
        uid = len(allies)
        unit = _build_ally_unit(uid, hint, stage, eff_roster)
        _apply_runes_to_ally(unit)
        unit.skill_usage_mode = int(m.get("skill_usage", -1))
        unit.skill_times_limit = max(1, int(m.get("skill_times", 1)))
        unit.retreat_policy = "keep"  # Scripted mode controls retreats explicitly
        allies.append(unit)
        op_uid_by_cid[cid] = uid
        op_loadout_by_cid[cid] = lo
        b_off, s_off, _, _ = get_loadout_range_offsets(lo)
        op_offsets_by_cid[cid] = (b_off, s_off)

    # 1b) Include undeployed squad-passive bearers (Texas +2 DP, Bagpipe +VG SP, Zima -VG cost, Nian +DEF HP, SilverAsh -respawn)
    for cid_b, mb in squad_meta.items():
        if cid_b in op_uid_by_cid:
            continue
        lo_b = _get_loadout(cid_b, int(mb.get("skill_slot", 1)))
        if lo_b is None:
            continue
        if not any(
            ("편성 시" in (t.description or "") or "모든 아군" in (t.description or ""))
            for t in lo_b.operator.talents
        ):
            continue
        bhint = TilePlacementHint(
            row=0,
            col=0,
            direction=0,
            loadout=lo_b,
            role_tag="편성패시브",
            reason="",
            base_range_cells=((0, 0),),
            skill_range_cells=((0, 0),),
            bench_only=True,
        )
        buid = len(allies)
        bunit = _build_ally_unit(buid, bhint, stage, eff_roster)
        bunit.bench_only = True
        bunit.permanently_retired = True
        allies.append(bunit)

    # 1c) Auto-inject pre-deployed story units (`predefines.characterInsts`) at t=0 for 0 DP
    for pu in stage.predefined_units:
        if not pu.pre_deployed or pu.char_id in op_uid_by_cid:
            continue
        if not (0 <= pu.row < rows and 0 <= pu.col < cols):
            continue
        pu_key = pu.alias or pu.char_id
        pu_unl_t = float(schedule.predef_unlock_times.get(pu_key, schedule.predef_unlock_times.get(pu.char_id, 0.0)))
        if pu.hidden and (pu_key not in schedule.predef_unlock_times and pu.char_id not in schedule.predef_unlock_times or pu_unl_t > 0.0):
            continue
        lo_pu = _get_loadout(pu.char_id, int(pu.skill_slot or 1))
        if lo_pu is None:
            continue
        pu_hint = create_manual_placement_hint(stage, lo_pu, pu.row, pu.col, int(pu.direction) % 4)
        pu_hint = TilePlacementHint(
            row=pu_hint.row,
            col=pu_hint.col,
            direction=pu_hint.direction,
            loadout=pu_hint.loadout,
            role_tag=pu_hint.role_tag,
            reason="사전 배치 (스토리)",
            base_range_cells=pu_hint.base_range_cells,
            skill_range_cells=pu_hint.skill_range_cells,
            is_token=False,
            uses_deploy_limit=False,
            pre_deployed=True,
        )
        puid = len(allies)
        punit = _build_ally_unit(puid, pu_hint, stage, eff_roster)
        _apply_runes_to_ally(punit)
        punit.uses_deploy_limit = False
        punit.retreat_policy = "keep"
        punit.skill_usage_mode = -1
        allies.append(punit)
        op_uid_by_cid[pu.char_id] = puid
        op_loadout_by_cid[pu.char_id] = lo_pu

    # 1d) Auto-inject Ursus Shieldguards (`trap_024_npcsld`) as pre-deployed unhealable blockers
    if allies:
        _base_lo_ref = allies[0].hint.loadout
        for pdev_s in stage.predefined_devices:
            if pdev_s.device_id != "trap_024_npcsld" or pdev_s.hidden or not (0 <= pdev_s.row < rows and 0 <= pdev_s.col < cols):
                continue
            allies.append(_build_shieldguard_ally(len(allies), pdev_s, rows, cols, _base_lo_ref))

    # Single-instance tokens (reuse same uid across retreats/redeploys)
    _SINGLE_INSTANCE_TOKENS = {
        "token_10002_kalts_mon3tr",
        "token_10017_skadi2_dedant",
        "token_10007_phatom_twin",
    }
    single_tok_uid: dict[tuple[str, str], int] = {}
    last_tok_uid_by_id: dict[str, int] = {}
    script_actions: list[dict[str, Any]] = []

    for act in actions_raw:
        kind = str(act.get("kind") or "")
        uid_s = str(act.get("unit_id") or "")
        owner_cid = str(act.get("owner_char_id") or "")
        is_tok = bool(act.get("is_token", False))
        is_trp = bool(act.get("is_trap", False))
        row_v = act.get("row")
        col_v = act.get("col")
        rr = int(row_v) if row_v is not None else -1
        cc = int(col_v) if col_v is not None else -1
        dd = int(act.get("direction", 0)) % 4
        min_kills = int(act.get("kills") or 0)
        min_dp = float(act.get("costs") or 0.0)
        cost_changes = float(act.get("cost_changes") or 0.0)
        pre_delay = float(act.get("pre_delay_sec") or 0.0)
        rear_delay = float(act.get("rear_delay_sec") or 0.0)

        if kind == "deploy":
            if not (0 <= rr < rows and 0 <= cc < cols):
                continue
            if is_trp:
                _card_specs = {
                    "trap_012_mine": (5.0, 25.0, False),
                    "trap_018_bomb": (5.0, 0.0, False),
                    "trap_145_edd": (5.0, 0.0, True),
                    "trap_001_crate": (5.0, 0.0, False),
                    "trap_060_bouncy": (5.0, 0.0, True),
                    "trap_081_turngear": (5.0, 0.0, True),
                    "trap_119_rdrepair": (10.0, 0.0, True),
                    "trap_046_oxygen": (5.0, 0.0, True),
                    "trap_049_candle": (5.0, 0.0, True),
                    "trap_040_canoe": (5.0, 0.0, True),
                    "trap_026_inverter": (5.0, 0.0, True),
                    "trap_034_machst": (5.0, 0.0, False),
                    "trap_267_xdmac1": (10.0, 0.0, True),
                    "trap_268_xdmac2": (10.0, 0.0, True),
                    "trap_269_xdmac3": (10.0, 0.0, True),
                    "trap_186_cnvfwks": (5.0, 0.0, True),
                    # Wave g14 card devices
                    "trap_123_stmbot": (5.0, 0.0, True),
                    "trap_135_portlent": (5.0, 0.0, True),
                    "trap_138_winstone": (5.0, 0.0, True),
                    "trap_140_dhsb": (10.0, 0.0, True),
                    "trap_139_dhtl": (5.0, 3.0, True),
                    "trap_318_ubodst": (5.0, 0.0, True),
                    "trap_045_dublst": (5.0, 0.0, True),
                    "trap_016_peon": (5.0, 0.0, True),
                    "trap_173_slfrut": (5.0, 0.0, True),
                    "trap_286_tjgsd": (20.0, 0.0, True),
                    "trap_143_rnfcar": (2.0, 0.0, True),
                    "trap_009_battery": (10.0, 0.0, True),
                    "trap_181_sgray": (25.0, 0.0, True),
                    "trap_182_sglink": (2.0, 0.0, True),
                    "trap_100_mhlbmb": (2.0, 0.0, True),
                    "trap_006_antidr": (40.0, 0.0, True),
                    "trap_099_mhflsb": (5.0, 0.0, True),
                    "trap_157_bounc2": (5.0, 0.0, True),
                    "trap_283_ctlblk": (5.0, 0.0, True),
                    # Wave g16 card devices
                    "trap_120_rdblock": (5.0, 0.0, True),
                    "trap_284_ctlzog": (0.0, 0.0, True),
                    # Wave g17 card devices
                    "trap_005_sensor": (5.0, 0.0, True),
                    "trap_255_pckzhn": (5.0, 0.0, True),
                    "trap_053_airbomb": (5.0, 0.0, True),
                    "trap_031_sleep": (5.0, 0.0, True),
                    "trap_188_arcsum1": (0.0, 0.0, True),
                    "trap_189_arcsum2": (0.0, 0.0, True),
                    "trap_190_arcsum3": (0.0, 0.0, True),
                    "trap_191_arcexpd": (0.0, 0.0, True),
                    "trap_424_pushtw": (5.0, 0.0, True),
                    "trap_165_muftbl": (0.0, 0.0, True),
                }
                if uid_s in _card_specs:
                    c_cost, c_arm, allow_zero_stock = _card_specs[uid_s]
                    stock_left = stage_card_stock.get(uid_s, 0)
                    if stock_left > 0 or allow_zero_stock:
                        if stock_left > 0:
                            stage_card_stock[uid_s] = stock_left - 1
                        c_idx = len(card_devices)
                        card_devices.append(
                            {
                                "kind": _device_kind_str(uid_s),
                                "device_id": uid_s,
                                "row": rr,
                                "col": cc,
                                "direction": dd,
                                "cost": float(c_cost),
                                "arm_sec": float(c_arm),
                                "scripted": True,
                            }
                        )
                        script_actions.append(
                            {
                                "kind": "deploy_card_device",
                                "uid": -1,
                                "card_idx": c_idx,
                                "row": rr,
                                "col": cc,
                                "direction": dd,
                                "min_kills": min_kills,
                                "min_dp": min_dp,
                                "cost_changes": cost_changes,
                                "pre_delay": pre_delay,
                                "rear_delay": rear_delay,
                            }
                        )
                continue

            if is_tok:
                owner_uid = op_uid_by_cid.get(owner_cid, -1)
                owner_lo = op_loadout_by_cid.get(owner_cid)
                if owner_uid < 0 or owner_lo is None:
                    continue
                if resolve_auto_spawn_token_spec(owner_lo) is not None:
                    continue
                tok = next((t for t in owner_lo.operator.tokens if t.token_id == uid_s), None)
                if tok is None:
                    tok = owner_lo.operator.token_for_skill(owner_lo.skill_slot)
                if tok is None:
                    continue
                tok_spec = resolve_token_deploy_spec(owner_lo)
                rid = tok.range_id or ("1-1" if (tok.position == "MELEE" and tok.range_tiles >= 2) else "0-1")
                tok_offs = get_range_offsets_by_id(rid)
                proj_cells = project_range_to_grid(rr, cc, dd, tok_offs, rows, cols) or [(rr, cc)]
                uses_lim = tok_spec.uses_deploy_limit if tok_spec is not None else (tok.kind == "COMBAT_SUMMON")

                t_key = (owner_cid, tok.token_id)
                if tok.token_id in _SINGLE_INSTANCE_TOKENS and t_key in single_tok_uid:
                    tuid = single_tok_uid[t_key]
                else:
                    owner_u = allies[owner_uid]
                    thint = TilePlacementHint(
                        row=rr,
                        col=cc,
                        direction=dd,
                        loadout=owner_lo,
                        role_tag="소환수",
                        reason="",
                        base_range_cells=tuple(proj_cells),
                        skill_range_cells=tuple(proj_cells),
                        is_token=True,
                        token_name=tok.token_id,
                        owner_rc=(owner_u.hint.row, owner_u.hint.col),
                        uses_deploy_limit=uses_lim,
                    )
                    tuid = len(allies)
                    tunit = _build_ally_unit(tuid, thint, stage, eff_roster)
                    tunit.owner_uid = owner_uid
                    if owner_u.token_respawn_delta != 0.0:
                        tunit.respawn_time = max(1.0, tunit.respawn_time + owner_u.token_respawn_delta)
                    tunit.retreat_policy = "keep"
                    allies.append(tunit)
                    if tok.token_id in _SINGLE_INSTANCE_TOKENS:
                        single_tok_uid[t_key] = tuid
                last_tok_uid_by_id[tok.token_id] = tuid
                script_actions.append(
                    {
                        "kind": "deploy",
                        "uid": tuid,
                        "card_idx": -1,
                        "row": rr,
                        "col": cc,
                        "direction": dd,
                        "min_kills": min_kills,
                        "min_dp": min_dp,
                        "cost_changes": cost_changes,
                        "pre_delay": pre_delay,
                        "rear_delay": rear_delay,
                        "base_cells": [[int(r), int(c)] for (r, c) in proj_cells],
                        "skill_cells": [[int(r), int(c)] for (r, c) in proj_cells],
                    }
                )
                continue

            # Normal playable operator deploy
            op_uid = op_uid_by_cid.get(uid_s, -1)
            if op_uid < 0:
                continue
            b_off, s_off = op_offsets_by_cid[uid_s]
            b_cells = project_range_to_grid(rr, cc, dd, b_off, rows, cols) or [(rr, cc)]
            s_cells = project_range_to_grid(rr, cc, dd, s_off, rows, cols) or b_cells
            script_actions.append(
                {
                    "kind": "deploy",
                    "uid": op_uid,
                    "card_idx": -1,
                    "row": rr,
                    "col": cc,
                    "direction": dd,
                    "min_kills": min_kills,
                    "min_dp": min_dp,
                    "cost_changes": cost_changes,
                    "pre_delay": pre_delay,
                    "rear_delay": rear_delay,
                    "base_cells": [[int(r), int(c)] for (r, c) in b_cells],
                    "skill_cells": [[int(r), int(c)] for (r, c) in s_cells],
                }
            )
        elif kind == "retreat":
            if is_trp:
                if rr < 0 or cc < 0:
                    continue
                script_actions.append(
                    {
                        "kind": "retreat",
                        "uid": -1,
                        "card_idx": -1,
                        "row": rr,
                        "col": cc,
                        "direction": 0,
                        "min_kills": min_kills,
                        "min_dp": min_dp,
                        "cost_changes": cost_changes,
                        "pre_delay": pre_delay,
                        "rear_delay": rear_delay,
                    }
                )
                continue
            target_uid = -1
            if is_tok:
                if uid_s in _SINGLE_INSTANCE_TOKENS:
                    target_uid = single_tok_uid.get((owner_cid, uid_s), -1)
                elif rr >= 0 and cc >= 0:
                    # Multi-instance tokens (e.g., Ling dragons): match exact (row, col) tile instead of last deployed UID
                    target_uid = -1
                else:
                    target_uid = last_tok_uid_by_id.get(uid_s, -1)
            elif uid_s:
                target_uid = op_uid_by_cid.get(uid_s, -1)
            if target_uid < 0 and (rr < 0 or cc < 0):
                continue
            script_actions.append(
                {
                    "kind": "retreat",
                    "uid": target_uid,
                    "card_idx": -1,
                    "row": rr,
                    "col": cc,
                    "direction": 0,
                    "min_kills": min_kills,
                    "min_dp": min_dp,
                    "cost_changes": cost_changes,
                    "pre_delay": pre_delay,
                    "rear_delay": rear_delay,
                }
            )
        elif kind == "skill":
            if is_trp:
                if uid_s in {
                    "trap_080_garage",
                    "trap_126_outset",
                    "trap_008_farm",
                    "trap_117_ltstat",
                    "trap_048_neonlamp",
                    "trap_159_lrcore",
                    "trap_252_pckstp",
                    "trap_025_prison",
                    "trap_134_condtr",
                    "trap_211_cjgtow",
                    "trap_171_trpot",
                    "trap_100_mhlbmb",
                    "trap_033_sbomb",
                    "trap_237_hlnpcb",
                    "trap_227_mpweak",
                    "trap_270_spawnp",
                    "trap_184_vtarsn",
                    "trap_155_aegiret",
                    "trap_124_eradio",
                    "trap_196_cnnon",
                    "trap_002_emp",
                    "trap_160_lrlgun",
                    "trap_005_sensor",
                } or (uid_s in SUPPORTED_DEVICE_IDS and rr >= 0 and cc >= 0):
                    script_actions.append(
                        {
                            "kind": "skill",
                            "uid": -1,
                            "card_idx": -1,
                            "row": rr,
                            "col": cc,
                            "direction": dd,
                            "min_kills": min_kills,
                            "min_dp": min_dp,
                            "cost_changes": cost_changes,
                            "pre_delay": pre_delay,
                            "rear_delay": rear_delay,
                        }
                    )
                continue
            if is_tok:
                if uid_s in _SINGLE_INSTANCE_TOKENS and (rr < 0 or cc < 0):
                    target_uid = single_tok_uid.get((owner_cid, uid_s), -1)
                else:
                    target_uid = -1
            else:
                target_uid = op_uid_by_cid.get(uid_s, -1) if uid_s else -1
            if target_uid < 0 and (rr < 0 or cc < 0):
                continue
            script_actions.append(
                {
                    "kind": "skill",
                    "uid": target_uid,
                    "card_idx": -1,
                    "row": rr,
                    "col": cc,
                    "direction": 0,
                    "min_kills": min_kills,
                    "min_dp": min_dp,
                    "cost_changes": cost_changes,
                    "pre_delay": pre_delay,
                    "rear_delay": rear_delay,
                }
            )
        elif kind == "skill_usage":
            target_uid = op_uid_by_cid.get(uid_s, -1)
            if target_uid < 0:
                continue
            script_actions.append(
                {
                    "kind": "skill_usage",
                    "uid": target_uid,
                    "card_idx": -1,
                    "row": -1,
                    "col": -1,
                    "direction": 0,
                    "min_kills": min_kills,
                    "min_dp": min_dp,
                    "cost_changes": cost_changes,
                    "pre_delay": pre_delay,
                    "rear_delay": rear_delay,
                    "skill_usage": int(act.get("skill_usage") or 0),
                    "skill_times": max(1, int(act.get("skill_times") or 1)),
                }
            )
        elif kind == "skill_daemon":
            script_actions.append(
                {
                    "kind": "skill_daemon",
                    "uid": -1,
                    "card_idx": -1,
                    "row": -1,
                    "col": -1,
                    "direction": 0,
                    "min_kills": min_kills,
                    "min_dp": min_dp,
                    "cost_changes": cost_changes,
                    "pre_delay": pre_delay,
                    "rear_delay": rear_delay,
                }
            )

    allies_json = [
        _serialize_ally(
            u,
            excluded=(
                (not u.is_token)
                and (
                    u.hint.loadout.operator.char_id in runes.excluded_char_ids
                    or u.profession in runes.excluded_professions
                )
            ),
            pre_deployed_override=False,
        )
        for u in allies
    ]
    rec_frames = bool(0.0 < float(snapshot_interval) < 900.0)
    payload = {
        "allies": allies_json,
        "deploy_order_uids": [int(u.uid) for u in allies if not u.bench_only],
        "card_devices": card_devices,
        "script_actions": script_actions,
        "respect_input_order": True,
        "dt": float(dt),
        "snapshot_interval": float(snapshot_interval),
        "record_frames": rec_frames,
        "manual_control": False,
    }
    labels = [u.label for u in allies if not u.is_token and not u.bench_only]
    return json.dumps(payload, ensure_ascii=False), labels


def simulate_full_action_record_native(
    stage: StageProfile,
    record: dict[str, Any],
    *,
    eng: Any,
    level_json: dict[str, Any] | None = None,
    stage_repo: StageRepository | None = None,
    roster: UserRoster | None = None,
    dt: float = 0.20,
    snapshot_interval: float = 9999.0,
    record_events: bool = True,
) -> BattleSimResult:
    """Replay one full-action MAA Copilot record through the native Rust kernel."""
    challenge_mode = bool(record.get("challenge_mode", False))
    compiled, sched, runes = compile_stage_native(
        stage,
        level_json=level_json,
        stage_repo=stage_repo,
        challenge_mode=challenge_mode,
    )
    ep_json, labels = compile_full_action_episode_json(
        stage,
        record,
        eng=eng,
        schedule=sched,
        runes=runes,
        roster=roster,
        dt=dt,
        snapshot_interval=snapshot_interval,
    )
    nres = _native.run_episode(compiled, ep_json, record_events=record_events)
    return _native_res_to_battle_sim_result(stage, nres, labels)
