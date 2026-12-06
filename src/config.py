"""Central configuration, tactical stat groups, and filesystem paths for Stonefish."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

LOCK_FILE = PROJECT_ROOT / "gamedata.lock.json"
DATA_DIR = PROJECT_ROOT / "data"
MAP_CACHE_DIR = DATA_DIR / "maps"
MAP_IMAGE_BASE_URL = "https://raw.githubusercontent.com/yuanyan3060/ArknightsGameResource/main/map"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
USER_ROSTER_FILE = DATA_DIR / "user_roster.json"
FAST_SIM_SO = PROJECT_ROOT / "src" / "libstonefish_sim.so"

OPERATORS_ARTIFACT = ARTIFACTS_DIR / "operators.json"
VECTORS_ARTIFACT = ARTIFACTS_DIR / "vectors.npz"
LOADOUTS_ARTIFACT = ARTIFACTS_DIR / "loadouts.npz"
METADATA_ARTIFACT = ARTIFACTS_DIR / "metadata.json"

SUPPORTED_SERVERS = ("kr", "cn", "en", "jp", "tw")

DEFAULT_EXCEL_TABLES = (
    "character_table.json",
    "range_table.json",
    "skill_table.json",
    "uniequip_table.json",
    "battle_equip_table.json",
    "stage_table.json",
    "zone_table.json",
    "enemy_handbook_table.json",
)

DEFAULT_EXTRA_GAMEDATA_FILES = (
    "levels/enemydata/enemy_database.json",
)

# Right-skewed or outlier-heavy stats transformed via log1p(x) prior to z-score scaling.
LOG_TRANSFORM_FEATURES: tuple[str, ...] = (
    "effective_hp",
    "effective_atk",
    "effective_def",
    "dps_raw",
    "dps_per_cost",
    "hp_per_cost",
    "respawn_time",
    "kit.avg_sp_cost",
    "kit.min_sp_cost",
    "kit.helidrop_time",
    "kit.max_duration",
    "kit.skill_range_expansion",
    "kit.peak_skill_dps",
    "kit.peak_skill_total_dps",
)

# Tactical stat & kit groups with within-group feature weights.
# Each group is L2-normalized independently before cross-group combination so
# differences in feature count per group never distort overall similarity.
STAT_GROUPS: dict[str, dict[str, float]] = {
    "offense": {
        "effective_atk": 1.3,
        "base_attack_time": 1.0,
        "dps_raw": 1.3,
        "is_arts_basic": 1.2,
        "is_heal_basic": 1.2,
        "range_tiles": 0.9,
        "range_max_forward": 0.7,
        "range_lateral_width": 0.7,
        "range_back_reach": 0.7,
        "range_has_blind_spot": 0.6,
    },
    "survivability": {
        "effective_hp": 1.2,
        "effective_def": 1.1,
        "effective_magic_resistance": 1.0,
        "block_cnt": 1.1,
        "taunt_level": 0.7,
    },
    "utility": {
        "cost": 1.0,
        "respawn_time": 1.0,
        "dps_per_cost": 0.8,
        "hp_per_cost": 0.8,
        "is_ranged": 1.3,
    },
    "kit": {
        # Skill cycle & burst structure
        "kit.avg_sp_cost": 0.8,
        "kit.min_sp_cost": 0.6,
        "kit.max_init_sp_ratio": 0.9,
        "kit.helidrop_time": 1.0,
        "kit.best_uptime": 1.0,
        "kit.max_duration": 0.7,
        "kit.skill_range_expansion": 1.0,
        "kit.max_atk_multiplier": 1.0,
        "kit.max_target_count": 1.0,
        "kit.peak_skill_dps": 1.3,
        "kit.peak_skill_total_dps": 1.2,
        "kit.has_manual_skill": 0.5,
        "kit.has_auto_skill": 0.5,
        "kit.has_passive_skill": 0.7,
        "kit.has_infinite_skill": 1.1,
        "kit.has_ammo_skill": 1.0,
        "kit.has_multi_charge": 0.8,
        "kit.has_attack_sp": 0.9,
        "kit.has_defensive_sp": 0.9,
        # Tactical capabilities
        "kit.cap_arts_damage": 1.2,
        "kit.cap_true_damage": 1.2,
        "kit.cap_elemental": 1.3,
        "kit.cap_healing": 1.3,
        "kit.cap_aoe": 1.1,
        "kit.cap_crowd_control": 1.2,
        "kit.cap_slow": 1.0,
        "kit.cap_debuff": 1.1,
        "kit.cap_buff_support": 1.1,
        "kit.cap_dp_gen": 1.3,
        "kit.cap_fast_redeploy": 1.2,
        "kit.cap_shift": 1.3,
        "kit.cap_summon": 1.3,
        "kit.cap_stealth_reveal": 1.0,
        "kit.cap_survivability_kit": 1.0,
        "kit.module_count": 0.5,
    },
}

PURE_STAT_GROUP_NAMES: tuple[str, ...] = ("offense", "survivability", "utility")
NUMERIC_GROUP_NAMES: tuple[str, ...] = tuple(STAT_GROUPS.keys())
ALL_GROUP_NAMES: tuple[str, ...] = (*NUMERIC_GROUP_NAMES, "role")

# Cross-group weights used when combining unit-normalized sub-vectors.
# Combined cosine similarity equals the exact weighted average of group similarities.
DEFAULT_GROUP_WEIGHTS: dict[str, float] = {
    "offense": 1.0,
    "survivability": 1.0,
    "utility": 0.8,
    "kit": 1.1,
    "role": 0.8,
}

# Within the categorical 'role' group: relative weight of profession vs sub-profession.
DEFAULT_PROFESSION_WEIGHT: float = 1.0
DEFAULT_SUBPROFESSION_WEIGHT: float = 0.75

# Flattened default feature weights for convenience / backward reference.
DEFAULT_FEATURE_WEIGHTS: dict[str, float] = {
    feat: weight
    for group_feats in STAT_GROUPS.values()
    for feat, weight in group_feats.items()
}

# Linear combat/deployment stat weights used for E0/E1/E2 surface distance calculations.
# Rarity is intentionally omitted so lower-level high-rarity operators can match
# higher-level lower-rarity operators purely on in-game stats.
SURFACE_FEATURE_WEIGHTS: dict[str, float] = {
    "hp": 1.2,
    "atk": 1.3,
    "defense": 1.1,
    "magic_resistance": 1.0,
    "dps_raw": 1.1,
    "cost": 0.9,
    "block_cnt": 1.1,
    "base_attack_time": 1.0,
    "respawn_time": 0.7,
    "range_tiles": 1.0,
    "range_max_forward": 0.8,
    "is_ranged": 1.5,
}

# Loadout-level (Operator x Equipped Skill) tactical groups and weights.
# Pure intrinsic operator/skill stats only — no assumed enemy DEF/RES/ATK.
# Explicitly separates off-skill (inactive) baseline, on-skill (active) burst,
# and cycle-averaged sustained performance (including power-strike & ammo cycles).
LOADOUT_LOG_FEATURES: tuple[str, ...] = (
    "inactive_single_dps",
    "inactive_multi_dps",
    "active_atk_per_hit",
    "active_single_dps",
    "active_multi_dps",
    "cycle_single_dps",
    "cycle_multi_dps",
    "token_cycle_dps",
    "combined_cycle_dps",
    "active_hp",
    "inactive_def",
    "active_def",
    "token_hp",
    "token_def",
    "trait_self_hps",
    "dps_per_cost",
    "hp_per_cost",
    "respawn_time",
    "token_cost",
    "sp_cost",
    "first_cast_sec",
    "cycle_sec",
    "active_duration_sec",
    "range_expansion",
    "elemental_injury_dps",
)

LOADOUT_GROUPS: dict[str, dict[str, float]] = {
    "offense": {
        "inactive_single_dps": 1.0,
        "inactive_multi_dps": 0.9,
        "active_atk_per_hit": 1.2,
        "active_single_dps": 1.2,
        "active_multi_dps": 1.1,
        "cycle_single_dps": 1.4,
        "cycle_multi_dps": 1.2,
        "token_cycle_dps": 1.3,
        "combined_cycle_dps": 1.4,
        "skill_dps_dependency": 1.2,
        "off_skill_disabled": 1.4,
        "active_interval": 0.9,
        "hit_count": 0.9,
        "max_targets": 1.1,
        "active_range_tiles": 1.0,
        "range_lateral_width": 0.5,
        "range_back_reach": 0.5,
        "range_has_blind_spot": 0.5,
        "active_is_arts": 1.3,
        "active_is_true": 1.3,
        "active_is_elemental": 1.2,
        "active_is_heal": 1.4,
        "stops_attacking": 1.2,
        "ground_only_attack": 0.9,
        "air_priority": 0.7,
        "charge_storage": 0.8,
    },
    "survivability": {
        "active_hp": 1.2,
        "inactive_def": 0.8,
        "active_def": 1.1,
        "inactive_res": 0.7,
        "active_res": 1.0,
        "inactive_block": 1.0,
        "active_block": 1.1,
        "token_hp": 1.1,
        "token_def": 0.9,
        "token_res": 0.8,
        "token_block": 1.2,
        "taunt_level": 0.7,
        "cannot_be_healed": 1.3,
        "trait_self_hps": 1.0,
        "trait_evasion": 1.0,
        "has_substitute": 1.2,
        "self_hp_drain": 1.0,
    },
    "utility": {
        "cost": 1.0,
        "respawn_time": 1.0,
        "dps_per_cost": 0.8,
        "hp_per_cost": 0.8,
        "is_ranged": 1.3,
        "ongoing_dp_drain": 1.3,
        "dp_refund_ratio": 0.8,
        "high_ground_melee": 1.0,
        "can_takeoff": 0.9,
        "uses_deployed_unit": 1.0,
        "token_cost": 0.9,
        "has_combat_summon": 1.3,
        "has_trap_token": 1.3,
        "has_support_device": 1.1,
    },
    "skill": {
        "sp_cost": 0.8,
        "init_sp_ratio": 0.8,
        "first_cast_sec": 1.2,
        "cycle_sec": 1.1,
        "active_duration_sec": 0.9,
        "uptime": 1.2,
        "max_charge": 0.8,
        "range_expansion": 1.0,
        "is_manual": 0.5,
        "is_auto": 0.6,
        "is_passive": 0.8,
        "is_infinite": 1.3,
        "is_ammo": 1.2,
        "is_power_strike": 1.2,
        "is_attack_sp": 1.0,
        "is_defensive_sp": 1.0,
        "sp_requires_block": 1.2,
        "cap_arts_damage": 1.1,
        "cap_true_damage": 1.2,
        "cap_elemental": 1.3,
        "cap_healing": 1.3,
        "hybrid_healer": 1.2,
        "cap_elemental_heal": 1.2,
        "cap_self_heal": 1.3,
        "cap_aoe": 1.2,
        "cap_crowd_control": 1.2,
        "cap_slow": 1.1,
        "cap_debuff": 1.2,
        "cap_buff_support": 1.2,
        "cap_dp_gen": 1.4,
        "cap_fast_redeploy": 1.2,
        "cap_shift": 1.3,
        "cap_summon": 1.3,
        "cap_stealth_reveal": 1.0,
        "cap_survivability_kit": 1.2,
        "enemy_def_shred": 1.0,
        "enemy_res_shred": 1.0,
        "elemental_injury_dps": 1.1,
        "has_zone_dot": 1.0,
        "has_overcharge": 1.0,
        "has_stacking_ramp": 0.9,
        "has_chain_spawn": 1.1,
        "has_execute": 1.0,
    },
}

LOADOUT_GROUP_WEIGHTS: dict[str, float] = {
    "offense": 1.1,
    "survivability": 1.0,
    "utility": 0.7,
    "skill": 1.2,
    "role": 0.7,
}

SCHEMA_VERSION = "4.6.0"
