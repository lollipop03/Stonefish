"""Stage tile & enemy parser, on-demand level fetcher, and stage tactical vectorization.

Downloads and caches `stage_table.json`, `enemy_database.json`, and individual
`levels/<levelId>.json` files on demand at the commit SHA pinned in `gamedata.lock.json`.
"""

from __future__ import annotations

import heapq
import json
import math
import re
import threading
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import requests
from pydantic import BaseModel, ConfigDict, Field

from src.core.config import DATA_DIR, LOCK_FILE, MAP_CACHE_DIR, MAP_IMAGE_BASE_URL
from src.core.parser import clean_rich_text
from src.roguelike.roguelike import (
    RoguelikeDifficultyMod,
    RoguelikeStageInfo,
    RoguelikeTable,
    apply_roguelike_scaling_to_profile,
)
from src.core.sync import load_lock

REQUEST_TIMEOUT = 45

_THREAD_LOCAL = threading.local()
_LOCK_CACHE_GUARD = threading.Lock()
_LOCK_CACHE: dict[tuple[Path, int], dict[str, Any]] = {}


def _get_http_session() -> requests.Session:
    """Return a thread-local keep-alive `requests.Session` to avoid repeated TLS handshakes."""
    sess = getattr(_THREAD_LOCAL, "http_session", None)
    if sess is None:
        sess = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        _THREAD_LOCAL.http_session = sess
    return sess


def _load_lock_cached(lock_file: Path) -> dict[str, Any]:
    mtime = lock_file.stat().st_mtime_ns if lock_file.exists() else 0
    key = (lock_file, mtime)
    with _LOCK_CACHE_GUARD:
        cached = _LOCK_CACHE.get(key)
        if cached is not None:
            return cached
    data = load_lock(lock_file)
    with _LOCK_CACHE_GUARD:
        _LOCK_CACHE.clear()
        _LOCK_CACHE[key] = data
    return data

HAZARD_TILE_KEYS: frozenset[str] = frozenset(
    {
        "tile_volcano",
        "tile_volcano_emp",
        "tile_volcano_strife",
        "tile_volspread",
        "tile_steam",
        "tile_corrosion",
        "tile_corrosion_2",
        "tile_defbreak",
        "tile_infection",
        "tile_pollution_road",
        "tile_pollution_roadf",
        "tile_toxic",
        "tile_toxichill",
        "tile_toxicroad",
        "tile_toxicwall",
        "tile_poison",
        "tile_mire",
        "tile_quicksand",
        "tile_icef",
        "tile_icestr",
        "tile_icetur_lb",
        "tile_icetur_lt",
        "tile_icetur_rb",
        "tile_icetur_rt",
        "tile_deepsea",
        "tile_creep",
        "tile_creepf",
        "tile_ftplant_road",
        "tile_ftplant_roadf",
        "tile_ftplant_wall",
    }
)

BUFF_TILE_KEYS: frozenset[str] = frozenset(
    {
        "tile_healing",
        "tile_defup",
        "tile_gazebo",
        "tile_bigforce",
        "tile_grass",
        "tile_smog",
        "tile_reed",
        "tile_reedf",
        "tile_reedw",
        "tile_telin",
        "tile_telout",
        "tile_rcm_crate",
        "tile_rcm_operator",
        "tile_sp_recovery",
        "tile_magic_circle",
        "tile_magic_circle_h",
        "tile_yinyang_road",
        "tile_yinyang_wall",
        "tile_yinyang_switch",
        "tile_passable_wall",
        "tile_grvtybtn",
        "tile_balloon",
        "tile_balloon_fbd",
    }
)


class StageTileSummary(BaseModel):
    """Spatial and terrain summary extracted from `mapData.tiles`."""

    model_config = ConfigDict(extra="forbid")

    rows: int = Field(ge=1)
    cols: int = Field(ge=1)
    total_tiles: int = Field(ge=1)
    melee_tiles: int = Field(default=0, ge=0)
    ranged_tiles: int = Field(default=0, ge=0)
    all_buildable_tiles: int = Field(default=0, ge=0)
    hole_tiles: int = Field(default=0, ge=0)
    hazard_tiles: int = Field(default=0, ge=0)
    buff_tiles: int = Field(default=0, ge=0)
    spawn_tiles: int = Field(default=0, ge=0)
    goal_tiles: int = Field(default=0, ge=0)
    special_tile_counts: dict[str, int] = Field(default_factory=dict)

    @property
    def total_deployable(self) -> int:
        return self.melee_tiles + self.ranged_tiles + self.all_buildable_tiles

    @property
    def melee_ratio(self) -> float:
        denom = max(1, self.total_deployable)
        return round((self.melee_tiles + self.all_buildable_tiles) / denom, 4)

    @property
    def ranged_ratio(self) -> float:
        denom = max(1, self.total_deployable)
        return round((self.ranged_tiles + self.all_buildable_tiles) / denom, 4)


class EnemyAbilityItem(BaseModel):
    """One structured ability/gimmick bullet from `enemy_handbook_table.json`."""

    model_config = ConfigDict(extra="forbid")

    text: str
    text_format: str = "NORMAL"  # TITLE | NORMAL | SILENCE


class BoomAura(BaseModel):
    """Contact-triggered Arts blast. Scales are absolute (neutral, same, opposite)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    prefab_key: str
    trigger_radius: float = Field(gt=0.0)
    pair_radius: float = Field(ge=0.0)
    yin_yang: int | None
    normal: tuple[float, float, float]
    strong: tuple[float, float, float]
    delay_sec: float = 0.5


class StageEnemyEntry(BaseModel):
    """Resolved enemy statistics, official handbook gimmicks, and spawn count in a stage."""

    model_config = ConfigDict(extra="forbid")

    enemy_id: str
    name: str
    description: str = ""
    level_type: str = "NORMAL"  # NORMAL | ELITE | BOSS
    motion: str = "WALK"  # WALK | FLY
    apply_way: str = "MELEE"  # MELEE | RANGED | ALL | NONE
    races: list[str] = Field(default_factory=list)
    damage_types: list[str] = Field(default_factory=list)  # PHYSIC | MAGIC | HEAL | NO_DAMAGE
    life_point_reduce: int = Field(default=1, ge=0)
    count: int = Field(default=1, ge=0)
    max_hp: float = Field(default=0.0, ge=0.0)
    atk: float = Field(default=0.0, ge=0.0)
    defense: float = Field(default=0.0, ge=0.0)
    magic_resistance: float = Field(default=0.0, ge=0.0, le=100.0)
    move_speed: float = Field(default=1.0, ge=0.0)
    base_attack_time: float = Field(default=2.0, gt=0.0)
    mass_level: int = Field(default=0)
    range_radius: float = Field(default=0.0, ge=0.0)
    stun_immune: bool = False
    silence_immune: bool = False
    sleep_immune: bool = False
    frozen_immune: bool = False
    levitate_immune: bool = False
    feared_immune: bool = False
    disarmed_immune: bool = False
    palsy_immune: bool = False
    ep_resistance: float = Field(default=0.0, ge=0.0, le=100.0)
    is_stealth: bool = False
    deals_arts: bool = False
    deals_true_damage: bool = False
    deals_elemental: bool = False
    has_silenceable_ability: bool = False
    has_phase_revive: bool = False
    phase_revive_duration: float = Field(default=0.0, ge=0.0)
    phase_revive_atk_bonus: float = Field(default=0.25, ge=0.0)
    splash_radius: float = Field(default=0.0, ge=0.0)
    splash_def_down_pct: float = Field(default=0.0, ge=0.0, le=1.0)
    enrage_hp_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    enrage_atk_bonus: float = Field(default=0.0, ge=0.0)
    aoe_skill_radius: float = Field(default=0.0, ge=0.0)
    aoe_skill_atk_scale: float = Field(default=0.0, ge=0.0)
    aoe_skill_cooldown: float = Field(default=0.0, ge=0.0)
    # Extended authentic Arknights enemy traits & skills
    taunt_level: int = Field(default=0)
    hp_recovery_per_sec: float = Field(default=0.0, ge=-10000.0)
    phys_hitrate: float = Field(default=1.0, ge=0.1, le=1.0)
    arts_hitrate: float = Field(default=1.0, ge=0.1, le=1.0)
    block_cost: int = Field(default=1, ge=0, le=5)  # 0 = unblockable (Wraith), 2/3 = heavy multi-block
    is_untargetable: bool = False  # Friendly NPCs (civilians) & non-combat env hazards/storms/debris
    unblockable_on_creep: bool = False  # SN Predators: unblockable ONLY while standing on tile_creep/tile_creepf
    stealth_on_creep: bool = False  # SN Reapers: stealthed ONLY while standing on uncleaned tile_creep/tile_creepf
    stealth_on_polluted: bool = False  # HS act31side: stealthed ONLY while standing on tile_ftplant_*
    stealth_unblockable_in_dark: bool = False  # act45side Wolf's Silhouette: invisible & unblockable outside moonlight
    wake_on_ally_range: bool = False  # act41side 'Midpoint': disguised until hit or ally covers its tile
    latch_onto_ally: bool = False  # act31side Tianzhu Beta drone: latches onto nearby ally and attacks
    dmg_red_only_dormant: bool = False  # act45side Sleep2Wake: DR stripped once awakened
    camera_zone_disables_dr: bool = False  # AD act43side: camera zone strips DR
    camera_zone_freezes: bool = False  # AD act43side: camera zone immobilizes & applies Fragile
    dodge_disabled_by_status: bool = False  # SN Predators: evasion disabled while Stunned/Frozen/Bound/Sleeping/Silenced
    evade_only_unblocked: bool = False  # DH Outlaws: physical dodge only while unblocked
    evade_duration_sec: float = Field(default=0.0, ge=0.0)  # IC Durins: timed physical dodge duration
    evade_trigger_hp_ratio: float = Field(default=0.0, ge=0.0, le=1.0)  # IC Durin Lifeguard: triggers below 50% HP
    drown_dps: float = Field(default=0.0, ge=0.0)  # DH Water Erosion (Drown.damage) on deepwater / High Tide
    dormant_duration_sec: float = Field(default=0.0, ge=0.0)  # DM Sarkaz dormant sleep (revive.unmove_duration / unmovable_duration / sleepbuff.sleep_duration)
    wake_on_vision: bool = False  # Near Light (`sleepbuff.sleep_duration`): wakes immediately when in lamp/ally vision
    dormant_awake_speed_mult: float = Field(default=1.0, ge=0.5, le=4.0)  # DM Sarkaz awake speed multiplier (revive.move_speed)
    is_sentinel: bool = False  # DM Sarkaz Sentinel (warn.hp_ratio): alerts all dormant enemies on damage
    sentinel_atk_buff: float = Field(default=0.0, ge=0.0)
    sentinel_def_buff: float = Field(default=0.0, ge=0.0)
    barrier_hp: float = Field(default=0.0, ge=0.0)
    blink_dist: float = Field(default=0.0, ge=0.0)
    blink_cooldown: float = Field(default=0.0, ge=0.0)
    stun_on_hit_sec: float = Field(default=0.0, ge=0.0)
    stun_skill_cooldown: float = Field(default=0.0, ge=0.0)
    multi_target_count: int = Field(default=1, ge=1, le=5)
    death_boom_atk_scale: float = Field(default=0.0, ge=0.0)
    death_boom_radius: float = Field(default=1.45, ge=0.0)
    boom_aura: BoomAura | None = None
    takes_one_damage_per_hit: bool = False
    charge_speed_bonus: float = Field(default=0.0, ge=0.0)
    charge_atk_scale: float = Field(default=1.0, ge=1.0)
    aura_dps: float = Field(default=0.0, ge=0.0)
    aura_radius: float = Field(default=0.0, ge=0.0)
    refraction_res: float = Field(default=0.0, ge=0.0)
    damage_reduction: float = Field(default=0.0, ge=0.0, le=0.95)
    dmg_red_only_unblocked: bool = False
    dmg_red_requires_gems: bool = False  # act35side sgactr: gems.damage_resistance only while sggem alive
    dmg_red_only_after_revive: bool = False  # act22side duskld: aura.damage_resistance only after revive
    dmg_red_only_with_barrier: bool = False  # main_16 fearpj / act27side shpkg: DR active only while barrier_hp > 0
    barrel_disables_dr: bool = False  # act32side bolicp: trap_142_barrel strips damage_reduction
    is_crystal_gem: bool = False  # act35side enemy_10009_sggem
    courage_cd: float = Field(default=0.0, ge=0.0)  # enemy_8014_mcnelp courage skill
    courage_init_cd: float = Field(default=0.0, ge=0.0)
    courage_dur: float = Field(default=0.0, ge=0.0)
    courage_aspd: float = Field(default=0.0, ge=0.0)
    courage_ms: float = Field(default=0.0, ge=0.0)
    spin_aoe_cd: float = Field(default=0.0, ge=0.0)  # enemy_10116_ymgtop SwitchModeTrigger
    spin_aoe_init_cd: float = Field(default=0.0, ge=0.0)
    spin_aoe_dur: float = Field(default=0.0, ge=0.0)
    spin_aoe_scale: float = Field(default=0.0, ge=0.0)
    spin_aoe_radius: float = Field(default=0.0, ge=0.0)
    sky_proj_cd: float = Field(default=0.0, ge=0.0)  # enemy_10123_uareap SkyProjectile
    sky_proj_init_cd: float = Field(default=0.0, ge=0.0)
    sky_proj_scale: float = Field(default=0.0, ge=0.0)
    grants_blocker_block: bool = False
    death_spawn_count: int = Field(default=0, ge=0, le=4)
    death_spawn_consume_on_attack: bool = False  # IW Shinxing (DeadSpawn.cnt_add < 0): consumes 1 stack per attack (min 1)
    carnival_disables_stealth: bool = False  # act38side Carnival Time disables stealth
    carnival_disables_dr: bool = False  # act38side Carnival Time disables damage reduction
    p1_immobile: bool = False  # act38side cnvlap: Phase 1 does not move until revive
    ember_hits: int = Field(default=0, ge=0)  # act22side duskls/duskld: hit-count ember revive
    ember_duration_sec: float = Field(default=0.0, ge=0.0)
    self_destruct_on_attack: bool = False
    # Wave g6 P0 event/chapter traits
    is_soul_vortex: bool = False  # Ch.14 enemy_1428_lrsoul
    soul_absorb_max: int = Field(default=0, ge=0)  # Ch.14 lrwzrd/lrmzrd (3), lrtsia (999)
    soul_absorb_heal_ratio: float = Field(default=0.0, ge=0.0)  # Ch.14 lrtsia heal per soul
    storm_aura_dps: float = Field(default=0.0, ge=0.0)  # Ch.14 enemy_1420_lrmm StormAura.damage
    storm_aura_radius: float = Field(default=0.0, ge=0.0)  # Ch.14 enemy_1420_lrmm StormAura.range_radius
    storm_sp_recover_ratio: float = Field(default=0.0)  # Ch.14 enemy_1420_lrmm StormAura.sp_recover_ratio
    is_storm_beacon: bool = False  # Ch.14 enemy_1421_lrchld
    highland_hit_dmg: float = Field(default=0.0, ge=0.0)  # act46side xdsnow hitWall.value
    highland_hit_strip_def: bool = False  # act46side xdturt
    fly_land_wait_sec: float = Field(default=0.0, ge=0.0)  # act46side xdbird wait.wait_duration
    fly_land_max_cnt: int = Field(default=0, ge=0)  # act46side xdbird land_trigger.land_cnt_max
    avalanche_shelter_behind: bool = False  # act46side xdmush
    elk_charge_cd: float = Field(default=0.0, ge=0.0)  # act46side xdelk
    elk_charge_dur: float = Field(default=0.0, ge=0.0)
    elk_charge_stun: float = Field(default=0.0, ge=0.0)
    hole_disguise_sec: float = Field(default=0.0, ge=0.0)  # act44side ymghol EndHole.duration
    stun_after_shift_sec: float = Field(default=0.0, ge=0.0)  # act44side ymgds StunAfterUnbalance.stun
    shift_breaks_shield_def_pct: float = Field(default=0.0, ge=0.0, le=1.0)  # act44side ymgsld DefDesc.def
    mcreep_block_cnt: int = Field(default=0, ge=0)  # Ch.16 BlockMcreep.block_mcreep_cnt
    is_norport_civilian: bool = False  # Ch.12 enemy_1313_wdfmr
    civilian_max_cost_gain: float = Field(default=0.0, ge=0.0)
    is_norport_spy: bool = False  # Ch.12 enemy_1314_wdnjd
    spy_first_hit_scale: float = Field(default=1.0, ge=1.0)
    explode_on_block_scale: float = Field(default=0.0, ge=0.0)  # act38side cnvpcar
    explode_on_block_ep_ratio: float = Field(default=0.0, ge=0.0)
    death_pink_steam: bool = False  # act27side ddlamb/tplamb/rllamb
    first_hit_boom_steam: bool = False  # act27side rllamb
    # Wave g7 P0/P1 event traits
    spreads_creep_on_death: bool = False  # act17side reef/fish/mussel creep spread on death
    enemy_max_ammo: int = Field(default=0, ge=0)  # act42side hlsnip ammo count
    enemy_reload_interval: float = Field(default=0.0, ge=0.0)  # act42side AddBulletTrigger.interval
    enemy_stop_to_reload: bool = False  # act42side hlsnip reloads in place
    yin_yang: int = Field(default=-1, ge=-1, le=1)  # act16d5 yinyang.dynamic (-1 none, 0 hui, 1 ming)
    block_same_yinyang_only: bool = False  # act16d5 same-color block rule
    # Wave g9 boss & event enemy traits
    has_black_fog: bool = False  # WD-EX Emperor's Blade Dominion
    black_fog_radius: float = Field(default=1.8, ge=0.0)
    black_fog_aspd: float = Field(default=-50.0, le=0.0)
    black_fog_dmg_res: float = Field(default=0.5, ge=0.0, le=0.95)
    barrier_refresh_cd: float = Field(default=0.0, ge=0.0)  # Mudrock RefreshShield
    barrier_aspd_bonus: float = Field(default=0.0, ge=0.0)  # Mudrock shield ASPD bonus
    # Full data-driven enemy attributes, stances, elemental/cold/heal/bind/summon skills
    attack_speed: float = Field(default=100.0, gt=0.0)
    not_count_in_total: bool = False
    elemental_type: str = ""  # "" | "NERVOUS" | "CORROSION" | "BURN" | "NECROSIS"
    ep_damage_ratio: float = Field(default=0.0, ge=0.0)
    cold_duration: float = Field(default=0.0, ge=0.0)
    freeze_on_death_sec: float = Field(default=0.0, ge=0.0)
    skill_aspd_debuff: float = Field(default=0.0, le=0.0)
    skill_aspd_debuff_dur: float = Field(default=0.0, ge=0.0)
    frozen_target_atk_mult: float = Field(default=1.0, ge=1.0)
    is_enemy_healer: bool = False
    heal_scale: float = Field(default=1.0, ge=0.0)
    heal_radius: float = Field(default=0.0, ge=0.0)
    heal_targets: int = Field(default=1, ge=1, le=6)
    heal_cooldown: float = Field(default=0.0, ge=0.0)
    def_down_flat: float = Field(default=0.0, ge=0.0)
    def_ignore_pct: float = Field(default=0.0, ge=0.0, le=1.0)
    res_ignore_flat: float = Field(default=0.0, ge=0.0, le=100.0)
    hit_count: int = Field(default=1, ge=1, le=6)
    phase1_hit_count: int = Field(default=1, ge=1, le=6)
    aoe_skill_init_cd: float = Field(default=0.0, ge=0.0)
    power_skill_atk_scale: float = Field(default=0.0, ge=0.0)
    power_skill_cooldown: float = Field(default=0.0, ge=0.0)
    power_skill_init_cd: float = Field(default=0.0, ge=0.0)
    power_skill_range: float = Field(default=0.0, ge=0.0)
    power_skill_is_arts: bool = False
    power_skill_is_physical: bool = False
    power_skill_target_mode: str = "aggro"  # "aggro" | "farthest_ranged"
    dot_skill_dps: float = Field(default=0.0, ge=0.0)
    dot_skill_duration: float = Field(default=0.0, ge=0.0)
    dot_skill_cooldown: float = Field(default=0.0, ge=0.0)
    dot_skill_init_cd: float = Field(default=0.0, ge=0.0)
    dot_skill_burst_dmg: float = Field(default=0.0, ge=0.0)
    phase1_atk_bonus: float = Field(default=0.0, ge=0.0)
    phase1_def_bonus: float = Field(default=0.0, ge=0.0)
    phase1_res_bonus: float = Field(default=0.0, ge=0.0)
    halfhp_def_bonus: float = Field(default=0.0, ge=0.0)
    halfhp_res_bonus: float = Field(default=0.0, ge=0.0)
    phase2_hp_ratio: float = Field(default=1.0, gt=0.0, le=2.5)
    phase2_def_bonus: float = Field(default=0.0)
    phase2_def_flat_bonus: float = Field(default=0.0)
    phase2_res_bonus: float = Field(default=0.0)
    phase2_aspd_bonus: float = Field(default=0.0)
    phase2_move_speed_bonus: float = Field(default=0.0)
    phase2_bat_delta: float = Field(default=0.0)
    phase2_range_radius: float = Field(default=0.0, ge=0.0)
    aura_active_during_revive: bool = False
    # Originium Altar (`trap_011_ore`) enhancement & global allied-enemy aura (e.g., Patriot +20% ATK / +200 DEF)
    altar_buff_atk_pct: float = Field(default=0.0, ge=0.0)
    altar_buff_aspd: float = Field(default=0.0, ge=0.0)
    altar_buff_move_speed: float = Field(default=0.0, ge=0.0)
    altar_buff_extra_targets: int = Field(default=0, ge=0, le=3)
    altar_immune_and_arts: bool = False
    ally_enemy_atk_buff_pct: float = Field(default=0.0, ge=0.0)
    ally_enemy_def_buff_flat: float = Field(default=0.0, ge=0.0)
    bind_duration: float = Field(default=0.0, ge=0.0)
    bind_cooldown: float = Field(default=0.0, ge=0.0)
    bind_dps_scale: float = Field(default=0.0, ge=0.0)
    bind_range: float = Field(default=0.0, ge=0.0)
    enemy_shield_stacks: int = Field(default=0, ge=0, le=25)
    enemy_shield_cooldown: float = Field(default=0.0, ge=0.0)
    reflect_damage_scale: float = Field(default=0.0, ge=0.0, le=2.0)
    death_spawn_enemy_id: str = ""
    summon_enemy_id: str = ""
    summon_count: int = Field(default=0, ge=0, le=6)
    summon_cooldown: float = Field(default=0.0, ge=0.0)
    summon_init_cd: float = Field(default=0.0, ge=0.0)
    can_devour_blocker: bool = False
    devour_def_bonus: float = Field(default=0.0, ge=0.0)
    devour_move_speed_delta: float = Field(default=0.0)
    abilities: list[EnemyAbilityItem] = Field(default_factory=list)
    gimmick_tags: list[str] = Field(default_factory=list)
    # Automatically tracked by `_resolve_stage_enemy_entry` (SSOT: no manual enemy list needed)
    unhandled_skills: list[str] = Field(default_factory=list)
    unhandled_talents: list[str] = Field(default_factory=list)
    stub_skills: list[str] = Field(default_factory=list)

    @property
    def unconditional_boom_scale(self) -> float:
        # BoomAura only explodes on contact. Only data-driven death explosion scales explode on death!
        if self.boom_aura is not None:
            return 0.0
        return self.death_boom_atk_scale


class StageEnemySummary(BaseModel):
    """Aggregated enemy wave, defense, and threat statistics for a stage."""

    model_config = ConfigDict(extra="forbid")

    total_enemies: int = Field(default=0, ge=0)
    elite_count: int = Field(default=0, ge=0)
    boss_count: int = Field(default=0, ge=0)
    aerial_count: int = Field(default=0, ge=0)
    ranged_enemy_count: int = Field(default=0, ge=0)
    stealth_count: int = Field(default=0, ge=0)
    arts_enemy_count: int = Field(default=0, ge=0)
    elemental_enemy_count: int = Field(default=0, ge=0)
    silenceable_enemy_count: int = Field(default=0, ge=0)
    revive_boss_count: int = Field(default=0, ge=0)
    dual_tank_count: int = Field(default=0, ge=0)  # DEF >= 800 AND RES >= 50
    light_enemy_count: int = Field(default=0, ge=0)  # massLevel <= 3
    cc_vulnerable_elite_ratio: float = Field(default=1.0, ge=0.0, le=1.0)
    avg_def: float = Field(default=0.0, ge=0.0)
    p90_def: float = Field(default=0.0, ge=0.0)
    max_def: float = Field(default=0.0, ge=0.0)
    avg_res: float = Field(default=0.0, ge=0.0)
    p90_res: float = Field(default=0.0, ge=0.0)
    max_res: float = Field(default=0.0, ge=0.0)
    max_hp: float = Field(default=0.0, ge=0.0)
    total_hp: float = Field(default=0.0, ge=0.0)
    p90_atk: float = Field(default=0.0, ge=0.0)
    max_atk: float = Field(default=0.0, ge=0.0)
    peak_spawn_rate: float = Field(default=0.0, ge=0.0)  # enemies / sec in densest burst
    early_rush_count: int = Field(default=0, ge=0)  # enemies spawning within first 25s
    entries: list[StageEnemyEntry] = Field(default_factory=list)
    spawn_pool: dict[str, StageEnemyEntry] = Field(default_factory=dict)


class StageTileCell(BaseModel):
    """Single tile cell inside the stage's top-down 2D map grid."""

    model_config = ConfigDict(extra="forbid")

    row: int = Field(ge=0)
    col: int = Field(ge=0)
    tile_key: str = ""
    buildable_type: str = "NONE"  # MELEE | RANGED | ALL | NONE
    height_type: str = "LOWLAND"  # LOWLAND | HIGHLAND
    passable_mask: str = "ALL"  # ALL | FLY_ONLY | NONE
    blackboard: dict[str, float] = Field(default_factory=dict)
    creep_init: bool = False
    creep_spread_cd: float = Field(default=0.0, ge=0.0)

    @property
    def yin_yang(self) -> int | None:
        if self.tile_key in ("tile_yinyang_road", "tile_yinyang_wall"):
            value = self.blackboard.get("dynamic")
            if value in (0, 1):
                return int(value)
        return None


class StageRoutePreview(BaseModel):
    """Simplified enemy route polyline in top-down display `(col, row)` coordinates."""

    model_config = ConfigDict(extra="forbid")

    motion_mode: str = "WALK"  # WALK | FLY
    points: list[tuple[int, int]] = Field(default_factory=list)


class StageListEntry(BaseModel):
    """Lightweight stage index entry for GUI/CLI stage browsing."""

    model_config = ConfigDict(extra="forbid")

    stage_id: str
    code: str
    name: str
    stage_type: str = "MAIN"
    zone_id: str = ""
    danger_level: str = ""
    level_id: str = ""


class StagePredefinedDevice(BaseModel):
    """One battlefield gimmick/device from `predefines.tokenInsts` or `tokenCards` (Altar, Ballista, Mine, Crate, Gramophone, etc.)."""

    model_config = ConfigDict(extra="forbid")

    device_id: str
    alias: str = ""
    level: int = Field(default=1, ge=1)
    row: int = Field(default=-1, ge=-1)
    col: int = Field(default=-1, ge=-1)
    direction: int = Field(default=0, ge=0, le=3)
    hidden: bool = False
    is_card: bool = False
    initial_cnt: int = Field(default=0, ge=0)
    blackboard: dict[str, float] = Field(default_factory=dict)


class StageMapLayout(BaseModel):
    """Lightweight tile-grid, route & gimmick-device layout parsed solely from `level_*.json`."""

    model_config = ConfigDict(extra="forbid")

    stage_id: str
    code: str
    name: str
    rows: int = Field(ge=1)
    cols: int = Field(ge=1)
    melee_tiles: int = Field(default=0, ge=0)
    ranged_tiles: int = Field(default=0, ge=0)
    all_buildable_tiles: int = Field(default=0, ge=0)
    hole_tiles: int = Field(default=0, ge=0)
    hazard_tiles: int = Field(default=0, ge=0)
    buff_tiles: int = Field(default=0, ge=0)
    tile_grid: list[list[StageTileCell]] = Field(default_factory=list)
    routes_preview: list[StageRoutePreview] = Field(default_factory=list)
    devices: list[StagePredefinedDevice] = Field(default_factory=list)


class StagePredefinedUnit(BaseModel):
    """One fixed story/tutorial operator from `level_*.json` (`predefines.characterCards` or `characterInsts`)."""

    model_config = ConfigDict(extra="forbid")

    char_id: str
    phase: int = Field(default=0, ge=0, le=2)
    level: int = Field(default=1, ge=1)
    skill_slot: int = Field(default=1, ge=0, le=3)
    main_skill_lvl: int = Field(default=1, ge=1, le=10)
    potential_rank: int = Field(default=0, ge=0, le=5)
    favor_percent: int = Field(default=0, ge=0, le=100)
    equip_id: str = Field(default="")
    equip_level: int = Field(default=0, ge=0, le=3)
    pre_deployed: bool = False  # True when from `characterInsts` (starts on map at t=0)
    row: int = Field(default=-1, ge=-1)  # top-down display row (if pre_deployed)
    col: int = Field(default=-1, ge=-1)
    direction: int = Field(default=0, ge=0, le=3)  # 0=RIGHT, 1=DOWN, 2=LEFT, 3=UP
    hidden: bool = False
    alias: str = ""


class StageProfile(BaseModel):
    """Complete tactical profile of one Arknights stage."""

    model_config = ConfigDict(extra="forbid")

    stage_id: str
    code: str
    name: str
    level_id: str
    danger_level: str = ""
    character_limit: int = Field(default=8, ge=1)
    max_life_point: int = Field(default=3, ge=1)
    initial_cost: int = Field(default=10, ge=0)
    max_cost: int = Field(default=99, ge=0)
    cost_increase_time: float = Field(default=1.0, gt=0.0)
    route_count: int = Field(default=1, ge=0)
    fly_route_count: int = Field(default=0, ge=0)
    is_predefined: bool = False
    is_hard_predefined: bool = False
    is_skill_selectable_predefined: bool = False
    predefined_units: list[StagePredefinedUnit] = Field(default_factory=list)
    predefined_devices: list[StagePredefinedDevice] = Field(default_factory=list)
    tiles: StageTileSummary
    enemies: StageEnemySummary
    tile_grid: list[list[StageTileCell]] = Field(default_factory=list)
    routes_preview: list[StageRoutePreview] = Field(default_factory=list)

    def to_map_layout(self) -> StageMapLayout:
        """Return lightweight `StageMapLayout` view for the interactive map renderer."""
        return StageMapLayout(
            stage_id=self.stage_id,
            code=self.code,
            name=self.name,
            rows=self.tiles.rows,
            cols=self.tiles.cols,
            melee_tiles=self.tiles.melee_tiles,
            ranged_tiles=self.tiles.ranged_tiles,
            all_buildable_tiles=self.tiles.all_buildable_tiles,
            hole_tiles=self.tiles.hole_tiles,
            hazard_tiles=self.tiles.hazard_tiles,
            buff_tiles=self.tiles.buff_tiles,
            tile_grid=self.tile_grid,
            routes_preview=self.routes_preview,
            devices=self.predefined_devices,
        )

    def to_feature_vector(self) -> np.ndarray:
        """Convert stage tactical demands into a normalized numeric vector for similarity & ML."""
        e = self.enemies
        t = self.tiles
        tot = max(1, e.total_enemies)
        raw = np.array(
            [
                t.melee_ratio,
                t.ranged_ratio,
                min(1.0, t.hole_tiles / 4.0),
                min(1.0, t.hazard_tiles / 8.0),
                min(1.0, t.buff_tiles / 6.0),
                min(1.0, self.character_limit / 12.0),
                max(0.0, min(1.0, (20.0 - self.initial_cost) / 20.0)),  # DP tightness
                min(2.0, self.cost_increase_time) / 2.0,  # slower DP regen -> higher
                math.log1p(e.total_enemies) / 5.0,
                1.0 if e.boss_count > 0 else 0.0,
                min(1.0, e.elite_count / max(1.0, tot * 0.3)),
                e.aerial_count / tot,
                e.ranged_enemy_count / tot,
                e.stealth_count / tot,
                e.arts_enemy_count / tot,
                1.0 if e.elemental_enemy_count > 0 else 0.0,
                e.dual_tank_count / tot,
                min(1.0, e.avg_def / 1000.0),
                min(1.0, e.p90_def / 1500.0),
                min(1.0, e.avg_res / 70.0),
                min(1.0, e.p90_res / 80.0),
                min(1.0, math.log1p(e.max_hp) / 12.0),
                min(1.0, e.max_atk / 2500.0),
                min(1.0, e.peak_spawn_rate / 2.0),
                min(1.0, e.early_rush_count / 10.0),
                e.cc_vulnerable_elite_ratio,
            ],
            dtype=np.float64,
        )
        norm = float(np.linalg.norm(raw))
        return raw / norm if norm > 1e-12 else raw


def _fetch_and_cache_gamedata_file(
    rel_path: str,
    *,
    data_dir: Path = DATA_DIR,
    lock_file: Path = LOCK_FILE,
    server: str | None = None,
    force: bool = False,
) -> Path:
    """Download a single gamedata file at the pinned lock SHA if not cached locally."""
    lock = _load_lock_cached(lock_file)
    repo = lock["repo"]
    sha = lock["commit_sha"]
    target_server = (server or lock.get("server", "kr")).strip().lower()
    full_rel = rel_path if rel_path.startswith(f"{target_server}/") else f"{target_server}/gamedata/{rel_path}"
    dest = data_dir / full_rel
    if dest.exists() and not force:
        return dest

    url = f"https://raw.githubusercontent.com/{repo}/{sha}/{full_rel}"
    resp = _get_http_session().get(url, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f"{dest.name}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_bytes(resp.content)
    try:
        tmp.replace(dest)
    except OSError:
        tmp.unlink(missing_ok=True)
        if not dest.exists():
            dest.write_bytes(resp.content)
    return dest


def _extract_mval(node: Any, default: Any = None) -> Any:
    if isinstance(node, dict) and "m_defined" in node:
        return node.get("m_value") if node.get("m_defined") else default
    return default if node is None else node


def _merge_enemy_data(base_ed: dict[str, Any], override_ed: dict[str, Any] | None) -> dict[str, Any]:
    """Overlay delta level or stage `overwrittenData` onto base `enemy_database.json` entry.

    Arknights `enemy_database.json` stores `level >= 1` as sparse deltas over `level 0`,
    and `level_*.json` `overwrittenData` as a further sparse delta on top. Preserves
    inherited `m_defined` attributes, `talentBlackboard` entries, and `skills`.
    """
    merged = dict(base_ed)
    base_attrs = dict(base_ed.get("attributes") or {})
    if override_ed:
        for k, v in override_ed.items():
            if k == "attributes" and isinstance(v, dict):
                for ak, av in v.items():
                    if isinstance(av, dict) and av.get("m_defined"):
                        base_attrs[ak] = av
            elif k == "talentBlackboard" and isinstance(v, list) and v:
                # Merge talentBlackboard entries by key so higher levels update specific keys
                tb_by_key: dict[str, dict[str, Any]] = {}
                for item in (merged.get("talentBlackboard") or []):
                    if isinstance(item, dict) and item.get("key"):
                        tb_by_key[str(item["key"])] = dict(item)
                for item in v:
                    if isinstance(item, dict) and item.get("key"):
                        tb_by_key[str(item["key"])] = dict(item)
                merged["talentBlackboard"] = list(tb_by_key.values())
            elif k == "skills" and isinstance(v, list) and v:
                # Merge skills by prefabKey (preserving base blackboard keys if omitted)
                sk_by_key: dict[str, dict[str, Any]] = {}
                for sk in (merged.get("skills") or []):
                    if isinstance(sk, dict) and sk.get("prefabKey"):
                        sk_by_key[str(sk["prefabKey"])] = dict(sk)
                for sk in v:
                    if isinstance(sk, dict) and sk.get("prefabKey"):
                        pk = str(sk["prefabKey"])
                        if pk in sk_by_key and not sk.get("blackboard"):
                            updated = dict(sk)
                            updated["blackboard"] = sk_by_key[pk].get("blackboard")
                            sk_by_key[pk] = updated
                        else:
                            sk_by_key[pk] = dict(sk)
                merged["skills"] = list(sk_by_key.values())
            elif isinstance(v, dict) and v.get("m_defined"):
                merged[k] = v
    merged["attributes"] = base_attrs
    return merged


def _is_ground_walkable(cell: StageTileCell) -> bool:
    """Return True if a ground (`WALK`) enemy can legally traverse `cell`."""
    if cell.passable_mask != "ALL":
        return False
    if cell.tile_key in ("tile_wall", "tile_forbidden", "tile_empty"):
        return False
    return True


def _tile_step_penalty(cell: StageTileCell) -> float:
    """Arknights SPFA-style extra traversal cost (holes have +1,000,000 so enemies route around them)."""
    if cell.tile_key == "tile_hole":
        return 1_000_000.0
    return 0.0


def _find_ground_path(
    tile_grid: list[list[StageTileCell]],
    start_xy: tuple[int, int],
    goal_xy: tuple[int, int],
    *,
    allow_diagonal: bool = True,
    extra_blocked: frozenset[tuple[int, int]] | set[tuple[int, int]] | None = None,
) -> list[tuple[int, int]]:
    """Compute Arknights-faithful shortest walkable path `(col, row)` avoiding highlands & holes.

    - Strictly forbids crossing `HIGHLAND` / `tile_wall` / `tile_forbidden` (`passable_mask != "ALL"`).
    - Assigns +1,000,000 penalty to `tile_hole` so ground enemies route around pits unless forced.
    - Diagonal moves (`sqrt(2)`) are allowed ONLY when BOTH adjacent orthogonal tiles are walkable
      and neither is a `tile_hole` (prevents corner-clipping through highland walls!).
    """
    rows = len(tile_grid)
    cols = len(tile_grid[0]) if rows else 0
    if rows == 0 or cols == 0 or start_xy == goal_xy:
        return [start_xy]

    sc, sr = start_xy
    gc, gr = goal_xy
    if not (0 <= sr < rows and 0 <= sc < cols and 0 <= gr < rows and 0 <= gc < cols):
        return [start_xy, goal_xy]

    walkable = [
        [_is_ground_walkable(tile_grid[r][c]) for c in range(cols)] for r in range(rows)
    ]
    if extra_blocked:
        for br, bc in extra_blocked:
            if 0 <= br < rows and 0 <= bc < cols:
                walkable[br][bc] = False
    is_hole = [
        [tile_grid[r][c].tile_key == "tile_hole" for c in range(cols)] for r in range(rows)
    ]
    is_endpoint = [
        [tile_grid[r][c].tile_key in ("tile_start", "tile_end") for c in range(cols)] for r in range(rows)
    ]
    is_pw = [
        [tile_grid[r][c].tile_key in ("tile_passable_wall", "tile_passable_wall_forbidden") for c in range(cols)]
        for r in range(rows)
    ]
    is_stairs = [
        [tile_grid[r][c].tile_key == "tile_stairs" for c in range(cols)]
        for r in range(rows)
    ]
    has_pw = any(any(row) for row in is_pw)
    penalties = [
        [_tile_step_penalty(tile_grid[r][c]) for c in range(cols)] for r in range(rows)
    ]
    walkable[sr][sc] = True
    walkable[gr][gc] = True

    # Authentic Arknights ground pathfinding (SPFA): 4-directional orthogonal shortest distance
    # computed backward from `goal_xy`, traced forward with cardinal tie-break (R, D, L, U).
    ortho_dirs = ((0, 1), (1, 0), (0, -1), (-1, 0))

    def _run_spfa_backward(enforce_elev: bool) -> list[tuple[int, int]] | None:
        def _elev_ok(r0: int, c0: int, r1: int, c1: int) -> bool:
            if not enforce_elev:
                return True
            return is_pw[r0][c0] == is_pw[r1][c1] or is_stairs[r0][c0] or is_stairs[r1][c1]

        dist_l: dict[tuple[int, int], float] = {(gr, gc): 0.0}
        pq_l: list[tuple[float, int, int]] = [(0.0, gr, gc)]
        while pq_l:
            d_cur, r, c = heapq.heappop(pq_l)
            if d_cur > dist_l.get((r, c), 1e18) + 1e-9:
                continue
            for dr, dc in ortho_dirs:
                nr, nc = r + dr, c + dc
                if not (0 <= nr < rows and 0 <= nc < cols) or not walkable[nr][nc]:
                    continue
                if not _elev_ok(nr, nc, r, c):
                    continue
                nd = d_cur + 1.0 + penalties[r][c]
                if nd < dist_l.get((nr, nc), 1e18) - 1e-9:
                    dist_l[(nr, nc)] = nd
                    heapq.heappush(pq_l, (nd, nr, nc))

        if (sr, sc) not in dist_l:
            return None

        path_out: list[tuple[int, int]] = [(sc, sr)]
        cur_r, cur_c = sr, sc
        max_steps = rows * cols + 2
        while (cur_r != gr or cur_c != gc) and len(path_out) < max_steps:
            best_rc: tuple[int, int] | None = None
            best_val = 1e18
            for dr, dc in ortho_dirs:
                nr, nc = cur_r + dr, cur_c + dc
                if not (0 <= nr < rows and 0 <= nc < cols) or not walkable[nr][nc]:
                    continue
                if not _elev_ok(cur_r, cur_c, nr, nc):
                    continue
                d_n = dist_l.get((nr, nc))
                if d_n is None:
                    continue
                cand_val = d_n + 1.0 + penalties[nr][nc]
                if cand_val < best_val - 1e-9:
                    best_val = cand_val
                    best_rc = (nr, nc)
            if best_rc is None:
                return None
            cur_r, cur_c = best_rc
            path_out.append((cur_c, cur_r))
        return path_out if (cur_r == gr and cur_c == gc) else None

    pts = _run_spfa_backward(has_pw)
    if pts is None and has_pw:
        pts = _run_spfa_backward(False)
    if pts is None:
        return [start_xy, goal_xy]
    return pts


def _compress_collinear_points(pts: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Collapse strictly collinear consecutive grid steps into crisp corner-to-corner segments."""
    if len(pts) <= 2:
        return pts
    out: list[tuple[int, int]] = [pts[0]]
    for pt in pts[1:]:
        if pt == out[-1]:
            continue
        if len(out) >= 2:
            x0, y0 = out[-2]
            x1, y1 = out[-1]
            x2, y2 = pt
            dx1, dy1 = x1 - x0, y1 - y0
            dx2, dy2 = x2 - x1, y2 - y1
            if dx1 * dy2 == dy1 * dx2 and (dx1 * dx2 + dy1 * dy2) > 0:
                out[-1] = pt
                continue
        out.append(pt)
    return out


def infer_ground_routes_from_grid(
    tile_grid: list[list[StageTileCell]],
) -> list[StageRoutePreview]:
    """Synthesize expected obstacle-avoiding ground routes from `tile_start` to `tile_end`
    when a brand-new / unseen map provides tile geometry without explicit `routes` JSON."""
    rows = len(tile_grid)
    cols = len(tile_grid[0]) if rows else 0
    if rows == 0 or cols == 0:
        return []
    starts: list[tuple[int, int]] = []
    goals: list[tuple[int, int]] = []
    for r in range(rows):
        for c in range(cols):
            tk = tile_grid[r][c].tile_key
            if tk in ("tile_start", "tile_ftstart", "tile_start_cooperate", "tile_act6fun_start"):
                starts.append((c, r))
            elif tk in ("tile_end", "tile_end_cooperate", "tile_act6fun_end"):
                goals.append((c, r))
    if not starts or not goals:
        return []

    routes: list[StageRoutePreview] = []
    seen: set[tuple[tuple[int, int], ...]] = set()
    for sp in starts:
        best_path: list[tuple[int, int]] | None = None
        for gp in goals:
            path = _find_ground_path(tile_grid, sp, gp, allow_diagonal=True)
            if len(path) >= 2 and (best_path is None or len(path) < len(best_path)):
                best_path = path
        if best_path:
            comp = _compress_collinear_points(best_path)
            key = tuple(comp)
            if len(comp) >= 2 and key not in seen:
                seen.add(key)
                routes.append(StageRoutePreview(motion_mode="WALK", points=comp))
    return routes


def _extract_tiles_and_routes(
    level_json: dict[str, Any],
) -> tuple[StageTileSummary, list[list[StageTileCell]], list[StageRoutePreview], int, int]:
    """Parse tile summary, 2D top-down tile grid, and deduplicated route polylines."""
    map_data = level_json.get("mapData") or {}
    raw_grid = map_data.get("map")
    if isinstance(raw_grid, dict) and "matrix_data" in raw_grid:
        r_sz = max(1, int(raw_grid.get("row_size") or 1))
        c_sz = max(1, int(raw_grid.get("column_size") or 1))
        flat = list(raw_grid.get("matrix_data") or [])
        grid: list[list[Any]] = [flat[i * c_sz : (i + 1) * c_sz] for i in range(r_sz)]
    elif isinstance(raw_grid, list) and raw_grid:
        grid = raw_grid
    else:
        grid = [[0]]
    rows = max(1, len(grid))
    cols = max(1, len(grid[0]) if grid and isinstance(grid[0], list) else 1)
    tiles_raw = map_data.get("tiles") or []

    melee_t = ranged_t = all_t = hole_t = hazard_t = buff_t = spawn_t = goal_t = 0
    special_counts: dict[str, int] = {}
    for tile in tiles_raw:
        tkey = str(tile.get("tileKey") or "")
        btype = str(tile.get("buildableType") or "NONE")
        if btype == "MELEE":
            melee_t += 1
        elif btype == "RANGED":
            ranged_t += 1
        elif btype == "ALL":
            all_t += 1

        if tkey == "tile_hole":
            hole_t += 1
            special_counts[tkey] = special_counts.get(tkey, 0) + 1
        elif tkey in ("tile_start", "tile_flystart"):
            spawn_t += 1
        elif tkey == "tile_end":
            goal_t += 1
        elif tkey in HAZARD_TILE_KEYS:
            hazard_t += 1
            special_counts[tkey] = special_counts.get(tkey, 0) + 1
        elif tkey in BUFF_TILE_KEYS:
            buff_t += 1
            special_counts[tkey] = special_counts.get(tkey, 0) + 1

    tile_summary = StageTileSummary(
        rows=rows,
        cols=cols,
        total_tiles=max(1, len(tiles_raw)),
        melee_tiles=melee_t,
        ranged_tiles=ranged_t,
        all_buildable_tiles=all_t,
        hole_tiles=hole_t,
        hazard_tiles=hazard_t,
        buff_tiles=buff_t,
        spawn_tiles=spawn_t,
        goal_tiles=goal_t,
        special_tile_counts=special_counts,
    )

    tile_grid: list[list[StageTileCell]] = []
    if tiles_raw and isinstance(grid, list) and grid and isinstance(grid[0], list):
        for r_idx, row_vals in enumerate(grid):
            row_cells: list[StageTileCell] = []
            for c_idx, t_idx in enumerate(row_vals):
                if isinstance(t_idx, int) and 0 <= t_idx < len(tiles_raw):
                    t_obj = tiles_raw[t_idx]
                    t_bb: dict[str, float] = {}
                    for b_it in t_obj.get("blackboard") or []:
                        if isinstance(b_it, dict) and b_it.get("key") is not None and b_it.get("value") is not None:
                            try:
                                t_bb[str(b_it["key"])] = float(b_it["value"])
                            except (TypeError, ValueError):
                                pass
                    _t_key_str = str(t_obj.get("tileKey") or "")
                    _creep_init = _t_key_str in ("tile_creep", "tile_creepf") and float(t_bb.get("mode", 0.0)) >= 1.0
                    _creep_cd = float(t_bb.get("cooldown", 0.0)) if _creep_init else 0.0
                    row_cells.append(
                        StageTileCell(
                            row=r_idx,
                            col=c_idx,
                            tile_key=_t_key_str,
                            buildable_type=str(t_obj.get("buildableType") or "NONE"),
                            height_type=str(t_obj.get("heightType") or "LOWLAND"),
                            passable_mask=str(t_obj.get("passableMask") or "ALL"),
                            blackboard=t_bb,
                            creep_init=_creep_init,
                            creep_spread_cd=max(0.0, _creep_cd),
                        )
                    )
                else:
                    row_cells.append(StageTileCell(row=r_idx, col=c_idx))
            tile_grid.append(row_cells)

    routes = level_json.get("routes") or []
    fly_routes = 0
    routes_preview: list[StageRoutePreview] = []
    seen_route_keys: set[tuple[str, tuple[tuple[int, int], ...]]] = set()
    path_memo: dict[tuple[tuple[int, int], tuple[int, int], bool], list[tuple[int, int]]] = {}

    def _expand_segment(
        seg_pts: list[tuple[int, int]], *, is_fly: bool, allow_diag: bool
    ) -> list[tuple[int, int]]:
        if is_fly or not tile_grid or len(seg_pts) < 2:
            return seg_pts
        expanded: list[tuple[int, int]] = [seg_pts[0]]
        for i in range(len(seg_pts) - 1):
            a, b = seg_pts[i], seg_pts[i + 1]
            if a == b:
                continue
            mkey = (a, b, allow_diag)
            sub = path_memo.get(mkey)
            if sub is None:
                sub = _find_ground_path(tile_grid, a, b, allow_diagonal=allow_diag)
                path_memo[mkey] = sub
            expanded.extend(sub[1:])
        return _compress_collinear_points(expanded)

    for rt in routes:
        if not isinstance(rt, dict):
            continue
        mm = str(rt.get("motionMode") or "")
        if mm in ("E_NUM", ""):
            continue
        is_fly = mm in ("FLY", "E_FLY")
        if is_fly:
            fly_routes += 1
        allow_diag = bool(rt.get("allowDiagonalMove", True))

        # Split into separate continuous segments across DISAPPEAR -> APPEAR_AT_POS teleports
        # so we never draw fake straight lines cutting through walls between portals!
        segments: list[list[tuple[int, int]]] = []
        cur_seg: list[tuple[int, int]] = []
        sp = rt.get("startPosition")
        if isinstance(sp, dict) and "col" in sp and "row" in sp:
            cur_seg.append((int(sp["col"]), (rows - 1) - int(sp["row"])))

        disappeared = False
        for cp in rt.get("checkpoints") or []:
            if not isinstance(cp, dict):
                continue
            ctype = str(cp.get("type") or "")
            if ctype == "DISAPPEAR":
                if len(cur_seg) >= 2:
                    segments.append(cur_seg)
                cur_seg = []
                disappeared = True
                continue
            if ctype == "APPEAR_AT_POS":
                pos = cp.get("position")
                if isinstance(pos, dict) and "col" in pos and "row" in pos:
                    pt = (int(pos["col"]), (rows - 1) - int(pos["row"]))
                    if len(cur_seg) >= 2:
                        segments.append(cur_seg)
                    cur_seg = [pt]
                    disappeared = False
                continue
            if ctype not in ("MOVE", "PATROL_MOVE", ""):
                continue
            pos = cp.get("position")
            if isinstance(pos, dict) and "col" in pos and "row" in pos:
                pt = (int(pos["col"]), (rows - 1) - int(pos["row"]))
                if disappeared:
                    cur_seg = [pt]
                    disappeared = False
                elif not cur_seg or cur_seg[-1] != pt:
                    cur_seg.append(pt)

        ep = rt.get("endPosition")
        if isinstance(ep, dict) and "col" in ep and "row" in ep:
            ept = (int(ep["col"]), (rows - 1) - int(ep["row"]))
            if not cur_seg or cur_seg[-1] != ept:
                cur_seg.append(ept)
        if len(cur_seg) >= 2:
            segments.append(cur_seg)

        mode_norm = "FLY" if is_fly else "WALK"
        for seg in segments:
            resolved = _expand_segment(seg, is_fly=is_fly, allow_diag=allow_diag)
            if len(resolved) >= 2:
                rkey = (mode_norm, tuple(resolved))
                if rkey not in seen_route_keys:
                    seen_route_keys.add(rkey)
                    routes_preview.append(StageRoutePreview(motion_mode=mode_norm, points=resolved))

    return tile_summary, tile_grid, routes_preview, len(routes), fly_routes


def _extract_predefined_devices(level_json: dict[str, Any], rows: int) -> list[StagePredefinedDevice]:
    """Parse battlefield gimmick devices (`predefines.tokenInsts` & `tokenCards`) from `level_*.json`."""
    pre_raw = level_json.get("predefines") or {}
    if not isinstance(pre_raw, dict):
        return []
    dir_map_d = {"RIGHT": 0, "DOWN": 1, "LEFT": 2, "UP": 3}
    out: list[StagePredefinedDevice] = []

    def _parse_dev_list(raw_devs: Any, *, is_card: bool) -> None:
        if not isinstance(raw_devs, list):
            return
        for item in raw_devs:
            if not isinstance(item, dict):
                continue
            inst = item.get("inst") or {}
            did = str(inst.get("characterKey") or "")
            if not did:
                continue
            r_d, c_d, d_d = -1, -1, 0
            if not is_card:
                pos = item.get("position") or {}
                if isinstance(pos, dict) and "row" in pos and "col" in pos:
                    u_r = int(pos["row"])
                    c_d = int(pos["col"])
                    r_d = max(0, min(max(1, rows) - 1, (max(1, rows) - 1) - u_r))
                d_d = dir_map_d.get(str(item.get("direction") or "RIGHT").upper(), 0)
            dev_bb: dict[str, float] = {}
            for b_it in item.get("overrideSkillBlackboard") or []:
                if isinstance(b_it, dict) and b_it.get("key") is not None and b_it.get("value") is not None:
                    try:
                        dev_bb[str(b_it["key"])] = float(b_it["value"])
                    except (TypeError, ValueError):
                        pass
            out.append(
                StagePredefinedDevice(
                    device_id=did,
                    alias=str(item.get("alias") or ""),
                    level=max(1, int(inst.get("level") or 1)),
                    row=r_d,
                    col=c_d,
                    direction=d_d,
                    hidden=bool(item.get("hidden", False)),
                    is_card=is_card,
                    initial_cnt=max(0, int(item.get("initialCnt") or 0)),
                    blackboard=dev_bb,
                )
            )

    _parse_dev_list(pre_raw.get("tokenInsts"), is_card=False)
    _parse_dev_list(pre_raw.get("tokenCards"), is_card=True)
    return out


def parse_stage_layout_from_level_json(
    stage_meta: dict[str, Any],
    level_json: dict[str, Any],
) -> StageMapLayout:
    """Parse lightweight tile grid, routes & gimmick devices from `level_*.json` without loading enemy DB."""
    tile_summary, tile_grid, routes_preview, _, _ = _extract_tiles_and_routes(level_json)
    devices = _extract_predefined_devices(level_json, tile_summary.rows)
    return StageMapLayout(
        stage_id=str(stage_meta.get("stageId") or ""),
        code=str(stage_meta.get("code") or stage_meta.get("stageId") or ""),
        name=str(stage_meta.get("name") or ""),
        rows=tile_summary.rows,
        cols=tile_summary.cols,
        melee_tiles=tile_summary.melee_tiles,
        ranged_tiles=tile_summary.ranged_tiles,
        all_buildable_tiles=tile_summary.all_buildable_tiles,
        hole_tiles=tile_summary.hole_tiles,
        hazard_tiles=tile_summary.hazard_tiles,
        buff_tiles=tile_summary.buff_tiles,
        tile_grid=tile_grid,
        routes_preview=routes_preview,
        devices=devices,
    )


class _TrackedDict(dict):
    """Lightweight dict wrapper that records which existing keys were read by the parser."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.consumed: set[str] = set()

    def mark(self, key: str) -> None:
        if super().__contains__(key):
            self.consumed.add(key)

    def __getitem__(self, key: str) -> Any:
        val = super().__getitem__(key)
        self.consumed.add(key)
        return val

    def get(self, key: str, default: Any = None) -> Any:
        if super().__contains__(key):
            self.consumed.add(key)
            return super().__getitem__(key)
        return default

    def __contains__(self, key: object) -> bool:
        hit = super().__contains__(key)
        if hit and isinstance(key, str):
            self.consumed.add(key)
        return hit


def _resolve_stage_enemy_entry(
    eid: str,
    cnt: int,
    lvl_idx: int,
    ov_data: dict[str, Any] | None,
    enemy_database: dict[str, Any],
    hb_enemies: dict[str, Any],
    hb_races: dict[str, Any],
) -> StageEnemyEntry:
    """Resolve one enemy's complete stats, stances, elemental/cold/heal/bind/summon skills from raw DB + handbook."""
    db_levels = enemy_database.get(eid) or []
    base_ed: dict[str, Any] = {}
    if db_levels:
        # Arknights enemy_database levels are sparse deltas over level 0 -> fold sequentially!
        sorted_levels = sorted(db_levels, key=lambda item: int(item.get("level") or 0))
        for item in sorted_levels:
            lv = int(item.get("level") or 0)
            ed = item.get("enemyData") or {}
            if lv == 0 or not base_ed:
                base_ed = _merge_enemy_data({}, ed)
            elif lv <= lvl_idx:
                base_ed = _merge_enemy_data(base_ed, ed)
    merged = _merge_enemy_data(base_ed, ov_data)
    attrs = merged.get("attributes") or {}
    prefab_key = str(_extract_mval(merged.get("prefabKey"), "") or "")
    hb_entry = hb_enemies.get(eid) or (hb_enemies.get(prefab_key) if prefab_key else None) or {}

    e_name = str(_extract_mval(merged.get("name"), hb_entry.get("name") or eid) or eid)
    db_desc = clean_rich_text(str(_extract_mval(merged.get("description"), "") or ""))
    hb_desc = clean_rich_text(str(hb_entry.get("description") or ""))
    e_desc = hb_desc or db_desc
    e_type = str(_extract_mval(merged.get("levelType"), hb_entry.get("enemyLevel") or "NORMAL") or "NORMAL")
    e_motion = str(_extract_mval(merged.get("motion"), "WALK") or "WALK")
    not_count = bool(_extract_mval(merged.get("notCountInTotal"), False))
    _lp_raw = merged.get("lifePointReduce")
    _lp_default = 0 if not_count else 1
    lp_reduce = max(0, int(_extract_mval(_lp_raw, _lp_default) or 0))
    _aw_raw = merged.get("applyWay")
    _aw_fallback = (
        "NONE"
        if (
            (not_count and lp_reduce == 0 and _aw_raw is None)
            or (isinstance(_aw_raw, dict) and (not _aw_raw.get("m_defined")) and str(_aw_raw.get("m_value") or "").upper() == "NONE")
        )
        else "MELEE"
    )
    e_apply = str(_extract_mval(_aw_raw, _aw_fallback) or _aw_fallback)
    e_hp = max(0.0, float(_extract_mval(attrs.get("maxHp"), 1000.0) or 0.0))
    e_atk = max(0.0, float(_extract_mval(attrs.get("atk"), 200.0) or 0.0))
    e_def = max(0.0, float(_extract_mval(attrs.get("def"), 0.0) or 0.0))
    e_res = min(100.0, max(0.0, float(_extract_mval(attrs.get("magicResistance"), 0.0) or 0.0)))
    e_spd = max(0.0, float(_extract_mval(attrs.get("moveSpeed"), 1.0) or 1.0))
    e_bat = max(0.1, float(_extract_mval(attrs.get("baseAttackTime"), 2.0) or 2.0))
    e_aspd = max(10.0, float(_extract_mval(attrs.get("attackSpeed"), 100.0) or 100.0))
    e_mass = int(_extract_mval(attrs.get("massLevel"), 0) or 0)
    raw_rng = float(_extract_mval(merged.get("rangeRadius"), 0.0) or 0.0)
    if raw_rng < 0.0:
        e_rng = 2.5 if e_apply in ("RANGED", "ALL") else 0.0
    else:
        e_rng = raw_rng
    stun_imm = bool(_extract_mval(attrs.get("stunImmune"), False))
    sil_imm = bool(_extract_mval(attrs.get("silenceImmune"), False))
    slp_imm = bool(_extract_mval(attrs.get("sleepImmune"), False))
    frz_imm = bool(_extract_mval(attrs.get("frozenImmune"), False))
    lev_imm = bool(_extract_mval(attrs.get("levitateImmune"), False))
    fear_imm = bool(_extract_mval(attrs.get("fearedImmune"), False))
    disarm_imm = bool(_extract_mval(attrs.get("disarmedCombatImmune"), False))
    palsy_imm = bool(_extract_mval(attrs.get("palsyImmune"), False))
    ep_res = min(100.0, max(0.0, float(_extract_mval(attrs.get("epResistance"), 0.0) or 0.0)))

    # Parse official handbook abilities (TITLE / NORMAL / SILENCE)
    abilities: list[EnemyAbilityItem] = []
    raw_al = hb_entry.get("abilityList")
    if isinstance(raw_al, list):
        for item in raw_al:
            if not isinstance(item, dict):
                continue
            txt = clean_rich_text(str(item.get("text") or "")).strip()
            if txt:
                abilities.append(
                    EnemyAbilityItem(
                        text=txt,
                        text_format=str(item.get("textFormat") or "NORMAL"),
                    )
                )
    elif hb_entry.get("ability"):
        txt = clean_rich_text(str(hb_entry["ability"])).strip()
        if txt:
            abilities.append(EnemyAbilityItem(text=txt, text_format="NORMAL"))

    # Resolve official Korean race names from enemyTags + raceData
    raw_tags = _extract_mval(merged.get("enemyTags"), None)
    races: list[str] = []
    if isinstance(raw_tags, list):
        for tag in raw_tags:
            t_str = str(tag)
            r_obj = hb_races.get(t_str)
            races.append(str(r_obj.get("raceName") or t_str) if isinstance(r_obj, dict) else t_str)
    elif hb_entry.get("enemyRace"):
        r_str = str(hb_entry["enemyRace"])
        r_obj = hb_races.get(r_str)
        races.append(str(r_obj.get("raceName") or r_str) if isinstance(r_obj, dict) else r_str)

    dmg_types = [str(d) for d in (hb_entry.get("damageType") or []) if d]

    # Inspect combined official ability + description + talentBlackboard + skills for tactical gimmicks
    ability_text = " ".join(a.text for a in abilities)
    combined_text = f"{e_name} {db_desc} {hb_desc} {ability_text}"
    bb_map: _TrackedDict = _TrackedDict()
    bb_str_map: _TrackedDict = _TrackedDict()
    for b in (merged.get("talentBlackboard") or []):
        if isinstance(b, dict) and b.get("key") is not None:
            kl = str(b["key"]).lower()
            try:
                dict.__setitem__(bb_map, kl, float(b.get("value") or 0.0))
            except (TypeError, ValueError):
                pass
            if b.get("valueStr"):
                dict.__setitem__(bb_str_map, kl, str(b["valueStr"]).strip())
    bb_keys = set(bb_map.keys()) | set(bb_str_map.keys())

    has_sil_ability = any(a.text_format == "SILENCE" for a in abilities)
    stealth_on_creep = "명흔 위에서 은신 효과 획득" in ability_text
    stealth_on_polluted = "논밭에서 은신 효과 획득" in ability_text
    # Match genuine permanent self-stealth from official abilityList (avoiding lore text, anti-stealth scouts,
    # temporary InvisibleShield buffs like Tanghuang, smoke/timed stealth like Mateo, and conditional creep/polluted stealth!)
    is_stealth = any(
        k in ("invisible", "stealth") or k.endswith(".invisible") or k.endswith(".stealth")
        for k in bb_keys
    )
    if not is_stealth:
        for ab_item in abilities:
            ab_clean = re.sub(r"<[^>]+>", "", ab_item.text or "")
            if "은신" not in ab_clean:
                continue
            if any(
                neg in ab_clean
                for neg in (
                    "일시적인",
                    "일시적으로",
                    "초기 일정 시간",
                    "주변 적군에",
                    "잔불",
                    "잿불",
                    "물속에서",
                    "드론 유닛이 존재하면",
                    "연막탄",
                    "초간 은신",
                    "초 동안 은신",
                    "명흔 위에서 은신",
                    "논밭에서 은신",
                    "적으로 변한 후 은신 효과 무효화",
                )
            ):
                continue
            if ("은신 상태 무효화" in ab_clean or "은신 무효화" in ab_clean or "은신 효과 무효화" in ab_clean) and not re.search(
                r"은신\s*(?:효과[를]?\s*)?획득", ab_clean
            ):
                continue
            if re.search(r"은신\s*(?:효과[를]?\s*)?획득|항상\s*은신|은신\s*상태로\s*등장", ab_clean):
                is_stealth = True
                break
    if not is_stealth and not abilities and db_desc:
        db_clean = re.sub(r"<[^>]+>", "", db_desc)
        if re.search(r"은신\s*(?:효과[를]?\s*)?획득|은신\s*상태\s*유지|항상\s*은신", db_clean):
            is_stealth = True
    if stealth_on_creep or stealth_on_polluted or "적으로 변한 후 은신 효과 무효화" in ability_text:
        is_stealth = False
    # Originium Altar (`trap_011_ore`) shockwave-triggered enemy buffs (Ch.7 Guerrilla units)
    altar_immune_and_arts = (
        "sotidm" in eid.lower()
        or ("충격파" in ability_text and "대미지를 받지 않" in ability_text and "마법" in ability_text)
    )
    # Official handbook `damageType` (`MAGIC` vs `PHYSIC` vs `NO_DAMAGE`) is the primary truth;
    # only fall back to Korean text when handbook `damageType` is absent, and NEVER match incoming-damage resistance text!
    if "MAGIC" in dmg_types:
        deals_arts = True
    elif dmg_types or altar_immune_and_arts:
        deals_arts = False
    else:
        cleaned_arts_txt = re.sub(
            r"(?:받는\s*(?:물리\s*및\s*)?마법\s*(?:대미지|피해)|마법\s*(?:대미지|피해)를\s*받)",
            "",
            combined_text,
        )
        deals_arts = any(k in cleaned_arts_txt for k in ("마법 대미지", "마법 피해", "마법 공격"))

    cleaned_true_txt = re.sub(
        r"(?:받는\s*트루\s*(?:대미지|피해)|트루\s*(?:대미지|피해)를?\s*(?:받|100%\s*차단|\d+회\s*피격)|자신(?:은|에게)[^.。\n]{0,20}트루\s*(?:대미지|피해))",
        "",
        ability_text,
    )
    deals_true = bool(
        ("부활 단계" in cleaned_true_txt and "트루 대미지" in cleaned_true_txt)
        or re.search(
            r"(?:공격으로|공격\s*시|경로상의\s*모든\s*아군[^.。\n]{0,16}|목표에|주변(?:의)?\s*아군[^.。\n]{0,16}|아군\s*유닛(?:에게|에)[^.。\n]{0,20})트루\s*(?:대미지|피해)",
            cleaned_true_txt,
        )
    )

    # Elemental damage (Nervous Impairment / Corrosion / Burn / Necrosis)
    elem_type = ""
    if "신경 손상" in combined_text:
        elem_type = "NERVOUS"
    elif "침식 손상" in combined_text:
        elem_type = "CORROSION"
    elif "소각 손상" in combined_text:
        elem_type = "BURN"
    elif "쇠약 손상" in combined_text:
        elem_type = "NECROSIS"
    ep_ratio = 0.0
    for bk, bv in bb_map.items():
        if ("ep_damage_ratio" in bk or "epdamage" in bk) and "ratio" in bk and bv > 0.0:
            ep_ratio = max(ep_ratio, min(3.0, bv))
            bb_map.mark(bk)
    deals_elem = bool(elem_type) or ep_ratio > 0.0 or any(
        k in combined_text for k in ("원소 손상", "원소 피해")
    )
    if deals_elem and not elem_type:
        elem_type = "NERVOUS"
    if deals_elem and ep_ratio <= 0.0:
        ep_ratio = 0.25  # Conservative Arknights baseline when handbook specifies elemental without explicit ratio

    # Phase 2 revive & Phase 1 / Phase 2 / Half-HP stat stances
    # Note: NORMAL enemies with `Revive`/`reborn` blackboard keys for sleep-wake or track-respawn (e.g. Hornbeast, Cargo Cart)
    # must NOT be treated as 2-phase reviving bosses unless their ability text explicitly describes resurrection!
    has_revive_text = any(k in ability_text for k in ("부활", "HP가 0이 되면", "두 번째 형태", "2단계", "섬멸 모드"))
    has_revive_bb = any("reborn" in k or "revive" in k for k in bb_keys)
    has_revive = has_revive_text or (e_type != "NORMAL" and has_revive_bb)
    phase_revive_duration = 0.0
    phase_revive_atk_bonus = 0.25
    phase2_hp_ratio = 1.0
    phase2_def_bonus = 0.0
    phase2_def_flat_bonus = 0.0
    phase2_res_bonus = 0.0
    phase2_aspd_bonus = 0.0
    phase2_move_speed_bonus = 0.0
    phase2_bat_delta = 0.0
    phase2_range_radius = 0.0
    phase1_hit_count = 1
    aura_active_during_revive = False
    if has_revive:
        invuln_dur = 0.0
        reborn_dur = 0.0
        has_explicit_p2_atk = False
        for bk, bv in bb_map.items():
            if "reborn" in bk or "revive" in bk:
                bb_map.mark(bk)
            if ("reborn_invincible" in bk or "revive_invincible" in bk) and "duration" in bk and bv > 0.0:
                invuln_dur = max(invuln_dur, bv)
            elif ("reborn" in bk or "revive" in bk) and bk.endswith("duration") and bv > 0.0:
                reborn_dur = max(reborn_dur, bv)
            elif ("reborn" in bk or "revive" in bk) and bk.endswith(".atk") and bv > 0.0:
                phase_revive_atk_bonus = max(phase_revive_atk_bonus, min(2.0, bv))
                has_explicit_p2_atk = True
            elif ("reborn" in bk or "revive" in bk) and bk.endswith(".hp_ratio") and bv > 0.0:
                phase2_hp_ratio = max(0.25, min(2.5, bv))
            elif ("reborn" in bk or "revive" in bk) and bk.endswith(".def"):
                phase2_def_bonus = bv
            elif ("reborn" in bk or "revive" in bk) and bk.endswith(".magic_resistance"):
                phase2_res_bonus = bv
            elif ("reborn" in bk or "revive" in bk) and bk.endswith(".attack_speed"):
                phase2_aspd_bonus = bv
            elif ("reborn" in bk or "revive" in bk) and bk.endswith(".move_speed"):
                phase2_move_speed_bonus = bv
        # Patriot Ruin Stance (`immo_trigger[rage].*`): authentic Phase 2 ATK +20%, DEF +200, move_speed +0.1, BAT -0.4
        if "immo_trigger[rage].atk" in bb_map and not has_explicit_p2_atk:
            phase_revive_atk_bonus = max(0.0, min(2.0, float(bb_map["immo_trigger[rage].atk"])))
        if "immo_trigger[rage].def" in bb_map:
            phase2_def_flat_bonus = float(bb_map["immo_trigger[rage].def"])
        if "immo_trigger[rage].move_speed" in bb_map:
            phase2_move_speed_bonus = float(bb_map["immo_trigger[rage].move_speed"])
        if "immo_trigger[rage].base_attack_time" in bb_map:
            phase2_bat_delta = float(bb_map["immo_trigger[rage].base_attack_time"])
        if "4연격" in ability_text:
            phase1_hit_count = 4
        if e_apply == "MELEE" and ("원거리 공격 가능" in ability_text or "섬멸 모드" in ability_text):
            phase2_range_radius = 2.2
        skills_peek = merged.get("skills") or []
        if any("immo_trigger[reborning]" in str(sk.get("prefabKey") or "").lower() for sk in skills_peek) or (
            "부활 단계" in ability_text and "트루 대미지" in ability_text
        ):
            aura_active_during_revive = True
        if invuln_dur > 0.0:
            phase_revive_duration = min(30.0, invuln_dur)
        elif reborn_dur > 0.0:
            phase_revive_duration = min(30.0, reborn_dur)
        else:
            phase_revive_duration = 5.0

    # Allied-enemy global buff aura (Patriot `strength.atk=+20%`, `strength.def=+200`; Guerrilla Herald `enemy_1080_sotidp` +10% ATK / +100 DEF) vs Altar-enhanced guerrilla units
    ally_enemy_atk_buff_pct = 0.0
    ally_enemy_def_buff_flat = 0.0
    altar_buff_atk_pct = 0.0
    altar_buff_aspd = 0.0
    altar_buff_move_speed = 0.0
    altar_buff_extra_targets = 0
    is_global_enemy_buffer = (
        (e_type == "BOSS" and ("적의 공격력과 방어력" in ability_text or "patrt" in eid.lower()))
        or ("sotidp" in eid.lower())
        or (
            any(k in ability_text for k in ("모든 적", "다른 적", "적의 공격력과 방어력"))
            and "공격력" in ability_text
            and "방어력" in ability_text
            and float(bb_map.get("strength.def") or 0.0) > 0.0
        )
    )
    if is_global_enemy_buffer:
        if float(bb_map.get("strength.atk") or 0.0) > 0.0:
            ally_enemy_atk_buff_pct = min(1.5, float(bb_map["strength.atk"]))
        if float(bb_map.get("strength.def") or 0.0) > 0.0:
            ally_enemy_def_buff_flat = min(1000.0, float(bb_map["strength.def"]))
    else:
        if float(bb_map.get("strength.atk") or 0.0) > 0.0:
            altar_buff_atk_pct = min(2.0, float(bb_map["strength.atk"]))
        if float(bb_map.get("strength.attack_speed") or 0.0) > 0.0:
            altar_buff_aspd = min(200.0, float(bb_map["strength.attack_speed"]))
        if float(bb_map.get("strength.move_speed") or 0.0) > 0.0:
            altar_buff_move_speed = min(2.0, float(bb_map["strength.move_speed"]))
        if "sotisp" in eid.lower() or ("강화를 받을 시" in ability_text and "추가로 1명의 목표" in ability_text):
            altar_buff_extra_targets = 1

    # Phase 1 Shield stance (e.g., Patriot Marching Stance: shield.def=2.0 (+200% DEF), shield.magic_resistance=1.0)
    phase1_atk_bonus = 0.0
    phase1_def_bonus = 0.0
    phase1_res_bonus = 0.0
    if has_revive:
        if float(bb_map.get("shield.def") or 0.0) > 0.0:
            phase1_def_bonus = min(4.0, float(bb_map["shield.def"]))
        if float(bb_map.get("shield.magic_resistance") or 0.0) > 0.0:
            phase1_res_bonus = min(2.0, float(bb_map["shield.magic_resistance"]))
        if float(bb_map.get("shield.atk") or 0.0) > 0.0:
            phase1_atk_bonus = min(2.0, float(bb_map["shield.atk"]))

    # Half-HP defensive stance (e.g., Talulah halfhp.def=1.0, halfhp.magic_resistance=0.8)
    halfhp_def_bonus = max(0.0, min(3.0, float(bb_map.get("halfhp.def") or 0.0)))
    halfhp_res_bonus = max(0.0, min(2.0, float(bb_map.get("halfhp.magic_resistance") or 0.0)))

    # Splash / AoE basic-attack radius
    splash_radius = 0.0
    if e_apply in ("RANGED", "ALL"):
        eid_low = eid.lower()
        is_3x3_splash = (
            any(k in eid_low for k in ("skulsr", "mortar", "soticn", "bombd", "bcast", "artil", "grenad"))
            or any(
                k in combined_text
                for k in (
                    "주변 8칸",
                    "주위 유닛",
                    "유탄",
                    "박격포",
                    "포병",
                    "폭탄새",
                    "광역 물리",
                    "광역 마법",
                    "광역 대미지",
                    "범위 물리",
                    "범위 마법",
                    "원거리 포격",
                )
            )
        )
        if is_3x3_splash:
            splash_radius = 1.45  # Standard Arknights 3x3 (target + 8 adjacent tiles)
        elif any(k in ability_text for k in ("주변의 아군", "주변 아군", "주위의 아군", "범위 공격")):
            splash_radius = 1.15  # Narrow cross-4 splash

    # DEF-down debuff: distinguish percentage (<=1.0, e.g. -0.35) vs flat (>1.0, e.g. Acid Slug -10/-15 DEF!)
    splash_def_down_pct = 0.0
    def_down_flat = 0.0
    for bk, bv in bb_map.items():
        if ("defdown" in bk or "def_down" in bk or "def_debuff" in bk) and "def" in bk and bv < 0.0:
            bb_map.mark(bk)
            val = abs(bv)
            if val <= 1.0:
                splash_def_down_pct = max(splash_def_down_pct, min(0.85, val))
            else:
                def_down_flat = max(def_down_flat, min(400.0, val))

    # DEF/RES penetration & multi-hit basic attacks
    def_ignore_pct = 0.0
    res_ignore_flat = 0.0
    if "방어력" in ability_text and "무시" in ability_text:
        for bk, bv in bb_map.items():
            if "def" in bk and "penetrate" in bk and 0.0 < bv <= 1.0:
                def_ignore_pct = max(def_ignore_pct, bv)
                bb_map.mark(bk)
        if def_ignore_pct <= 0.0:
            def_ignore_pct = 0.5 if "50%" in ability_text else (0.3 if "30%" in ability_text else 0.4)
    if "마법 저항" in ability_text and "무시" in ability_text:
        for bk, bv in bb_map.items():
            if "magic_resist" in bk and "penetrate" in bk and bv > 0.0:
                res_ignore_flat = max(res_ignore_flat, min(100.0, bv))
                bb_map.mark(bk)
        if res_ignore_flat <= 0.0:
            res_ignore_flat = 20.0

    # Authentic multi-hit basic attacks only — NEVER confuse counter-based CC ("2회 공격 후, 다음 공격 시 기절") with 2x basic hits!
    cleaned_hit_txt = re.sub(r"[2-4]회\s*공격\s*(?:후|할\s*때마다|마다)", "", ability_text)
    hit_count = 1
    if any(k in cleaned_hit_txt for k in ("4연타", "4연 공격", "연속 4회 공격")):
        hit_count = 4
    elif any(k in cleaned_hit_txt for k in ("3연타", "3연 공격", "연속 3회 공격")):
        hit_count = 3
    elif any(k in cleaned_hit_txt for k in ("2연타", "2연 공격", "연속 2회 공격", "두 번 공격")):
        hit_count = 2

    enrage_hp_ratio = 0.0
    enrage_atk_bonus = 0.0
    if "atkup.hp_ratio" in bb_map and "atkup.atk" in bb_map:
        enrage_hp_ratio = max(0.0, min(0.95, bb_map["atkup.hp_ratio"]))
        enrage_atk_bonus = max(0.0, bb_map["atkup.atk"])
    elif any("atkup" in k and k.endswith(".atk") for k in bb_map):
        for bk, bv in bb_map.items():
            if "atkup" in bk and bk.endswith(".atk") and bv > 0.0:
                enrage_atk_bonus = max(enrage_atk_bonus, bv)
                enrage_hp_ratio = max(enrage_hp_ratio, 0.5)
                bb_map.mark(bk)

    # Cold / Freeze / Death-freeze / Frozen bonus damage
    cold_duration = 0.0
    freeze_on_death_sec = max(0.0, min(5.0, float(bb_map.get("boom.freeze") or 0.0)))
    frozen_target_atk_mult = 1.0
    if "빙결된" in ability_text and ("대미지" in ability_text or "공격력" in ability_text):
        frozen_target_atk_mult = 2.5 if "3배" not in ability_text else 3.0
    if "냉기" in ability_text and "공격 시" in ability_text:
        cold_duration = 5.0

    # Skill parsing (AoE, PowerAttack, CrossAttack, Spear, Cold, Heal, DoT/DragonFire, Bind/Lasso, Shield, Summon)
    aoe_skill_radius = 0.0
    aoe_skill_atk_scale = 0.0
    aoe_skill_cooldown = 0.0
    aoe_skill_init_cd = 0.0
    skill_aspd_debuff = 0.0
    skill_aspd_debuff_dur = 0.0
    power_skill_atk_scale = 0.0
    power_skill_cooldown = 0.0
    power_skill_init_cd = 0.0
    power_skill_range = 0.0
    power_skill_is_arts = False
    power_skill_is_physical = False
    power_skill_target_mode = "aggro"
    dot_skill_dps = 0.0
    dot_skill_duration = 0.0
    dot_skill_cooldown = 0.0
    dot_skill_init_cd = 0.0
    dot_skill_burst_dmg = 0.0
    bind_duration = 0.0
    bind_cooldown = 0.0
    bind_dps_scale = 0.0
    bind_range = 0.0
    enemy_shield_stacks = 0
    enemy_shield_cooldown = 0.0
    barrier_refresh_cd = 0.0
    barrier_aspd_bonus = 0.0
    barrier_refresh_hp = 0.0
    is_enemy_healer = "HEAL" in dmg_types
    heal_scale = 1.0
    heal_radius = e_rng if is_enemy_healer else 0.0
    heal_targets = 1
    heal_cooldown = 0.0
    blink_dist = 0.0
    blink_cooldown = 0.0
    stun_on_hit_sec = 0.0
    stun_skill_cooldown = 0.0
    multi_target_count = 1
    death_boom_atk_scale = max(
        float(bb_map.get("boom.atk_scale") or 0.0),
        float(bb_map.get("boomb.atk_scale") or 0.0),
        float(bb_map.get("killed.atk_scale") or 0.0),
        float(bb_map.get("deadboom.atk_scale") or 0.0),
    )
    death_boom_radius = float(bb_map.get("boom.range_radius") or 1.45)
    boom_aura = None
    if bb_map.get("boomaura.range_radius", 0.0) > 0.0:
        # Liang's projectile radius and delay are separate from the two contact radii.
        # https://prts.wiki/w/梁
        death_boom_radius = bb_map.get("boom.range_radius", 1.25)
        color = bb_map.get("yinyang.dynamic")

        def boom_scales(suffix: str) -> tuple[float, float, float]:
            base = bb_map.get("boom.atk_scale" + suffix, 0.0)
            return (
                base,
                bb_map.get("boomtosame.atk_scale" + suffix, base),
                bb_map.get("boomtodiff.atk_scale" + suffix, base),
            )

        boom_aura = BoomAura(
            prefab_key=str(_extract_mval(merged.get("prefabKey"), eid) or eid),
            trigger_radius=bb_map["boomaura.range_radius"],
            pair_radius=max(0.0, bb_map.get("boomaura[yinyang].range_radius", 0.0)),
            yin_yang=int(color) if color in (0, 1) else None,
            normal=boom_scales(""),
            strong=boom_scales("_2"),
        )
        has_sil_ability = not sil_imm
    takes_one_damage_per_hit = (
        0.0 < e_hp <= 100.0
        and (
            "일정 횟수의 대미지를 받을 시 파괴" in ability_text
            or "受到一定次数的伤害后被摧毁" in ability_text
            or "수차례 공격받으면 쓰러" in ability_text
            or bool(re.search(r"\d+회\s*피격\s*시\s*쓰러", ability_text))
            or bool(re.search(r"공격을\s*\d+회\s*받아야\s*쓰러", ability_text))
        )
    )
    charge_speed_bonus = float(bb_map.get("speedup.move_speed") or 0.0)
    charge_atk_scale = 1.0
    summon_enemy_id = ""
    summon_count = 0
    summon_cooldown = 0.0
    summon_init_cd = 0.0
    courage_cd = 0.0
    courage_init_cd = 0.0
    courage_dur = 0.0
    courage_aspd = 0.0
    courage_ms = 0.0
    spin_aoe_cd = 0.0
    spin_aoe_init_cd = 0.0
    spin_aoe_dur = 0.0
    spin_aoe_scale = 0.0
    spin_aoe_radius = 0.0
    sky_proj_cd = 0.0
    sky_proj_init_cd = 0.0
    sky_proj_scale = 0.0

    unhandled_skills: list[str] = []
    unhandled_passive_skills: list[str] = []
    stub_skills: list[str] = []

    def _mark_stub_skill(pk: str) -> None:
        if pk and pk not in stub_skills:
            stub_skills.append(pk)
    for sk in (merged.get("skills") or []):
        if not isinstance(sk, dict):
            continue
        pkey = str(sk.get("prefabKey") or "").lower()
        is_phase2_sk_variant = any(tag in pkey for tag in ("[half]", "[phase2]", "[rage]"))
        cd = float(sk.get("cooldown") or 0.0)
        init_cd = float(sk.get("initCooldown") or 0.0)
        sk_handled = any(
            tok in pkey
            for tok in ("immo_trigger[reborning]", "immo[rage]", "devour")
        ) or pkey == "awake"
        s_bb: dict[str, float] = {}
        s_str: dict[str, str] = {}
        for item in (sk.get("blackboard") or []):
            if isinstance(item, dict) and item.get("key") is not None:
                sk_k = str(item["key"]).lower()
                try:
                    s_bb[sk_k] = float(item.get("value") or 0.0)
                except (TypeError, ValueError):
                    pass
                if item.get("valueStr"):
                    s_str[sk_k] = str(item["valueStr"]).strip()

        if "ep_damage_ratio" in s_bb and s_bb["ep_damage_ratio"] > 0.0:
            ep_ratio = max(ep_ratio, min(3.0, s_bb["ep_damage_ratio"]))
            deals_elem = True
            if not elem_type:
                elem_type = "NERVOUS"
            sk_handled = True

        if "blink" in pkey:
            blink_dist = max(blink_dist, float(s_bb.get("dist") or 1.5))
            blink_cooldown = max(blink_cooldown, cd if cd > 0.5 else 15.0)
            sk_handled = True
        if "stun" in pkey or (s_bb.get("stun", 0.0) > 0.0 and cd > 0.5):
            s_dur = float(s_bb.get("stun") or s_bb.get("duration") or 2.5)
            if s_dur > 0.0:
                stun_on_hit_sec = max(stun_on_hit_sec, min(10.0, s_dur))
                stun_skill_cooldown = max(stun_skill_cooldown, cd if cd > 0.5 else 8.0)
                sk_handled = True
        if "cold" in pkey or "freeze" in s_bb:
            f_dur = float(s_bb.get("freeze") or s_bb.get("duration") or 5.0)
            if f_dur > 0.0:
                cold_duration = max(cold_duration, min(5.0, f_dur))
                sk_handled = True
        if "multiattack" in pkey:
            multi_target_count = max(multi_target_count, int(round(float(s_bb.get("max_target") or 2.0))))
            sk_handled = True
        if pkey in ("boom", "boomb") or "boom" in pkey:
            b_sc = float(s_bb.get("atk_scale") or 0.0)
            if b_sc > 0.0:
                death_boom_atk_scale = max(death_boom_atk_scale, b_sc)
            if float(s_bb.get("range_radius") or 0.0) > 0.0:
                death_boom_radius = max(death_boom_radius, float(s_bb["range_radius"]))
            if float(s_bb.get("freeze") or 0.0) > 0.0:
                freeze_on_death_sec = max(freeze_on_death_sec, min(5.0, float(s_bb["freeze"])))
            sk_handled = True
        if "charge" in pkey and (
            float(s_bb.get("move_speed") or 0.0) > 0.0
            or float(s_bb.get("atk_scale") or 0.0) > 1.0
            or any(k in ability_text for k in ("돌진", "가속", "충돌"))
        ):
            charge_speed_bonus = max(charge_speed_bonus, float(s_bb.get("move_speed") or 0.6))
            charge_atk_scale = max(charge_atk_scale, float(s_bb.get("atk_scale") or 1.6))
            sk_handled = True
        if "heal" in pkey or float(s_bb.get("heal_scale") or 0.0) > 0.0:
            is_enemy_healer = True
            if float(s_bb.get("heal_scale") or 0.0) > 0.0:
                heal_scale = max(heal_scale, float(s_bb["heal_scale"]))
            if float(s_bb.get("range_radius") or 0.0) > 0.0:
                heal_radius = max(heal_radius, float(s_bb["range_radius"]))
            if float(s_bb.get("max_target") or 0.0) > 0.0:
                heal_targets = max(heal_targets, min(6, int(round(float(s_bb["max_target"])))))
            if cd > 0.5:
                heal_cooldown = max(heal_cooldown, cd)
            sk_handled = True
        if "lasso" in pkey or "bind" in pkey:
            b_dur = float(s_bb.get("hit_duration") or s_bb.get("duration") or 8.0)
            if b_dur > 0.0:
                bind_duration = max(bind_duration, min(20.0, b_dur))
                bind_cooldown = max(bind_cooldown, cd if cd > 0.5 else 15.0)
                bind_dps_scale = max(bind_dps_scale, float(s_bb.get("atk_scale") or 0.45))
                bind_range = max(bind_range, float(s_bb.get("range_radius") or e_rng or 2.8))
                sk_handled = True
        if "shield" in pkey and float(s_bb.get("max_cnt") or 0.0) > 0.0:
            enemy_shield_stacks = max(enemy_shield_stacks, min(20, int(round(float(s_bb["max_cnt"])))))
            if cd > 1.0:
                enemy_shield_cooldown = max(enemy_shield_cooldown, cd)
            sk_handled = True
        if "dragon_fire.basedamage" in s_bb and 0.5 < cd < 600.0:
            # Periodic burning DoT skill (e.g., Talulah DragonFire); do not let [Half] overwrite Phase-1 CDs!
            if dot_skill_dps <= 0.0 or ((not is_phase2_sk_variant) and cd < dot_skill_cooldown):
                dot_skill_dps = max(dot_skill_dps, float(s_bb.get("dragon_fire.basedamage") or 50.0))
                dot_skill_duration = max(dot_skill_duration, min(35.0, float(s_bb.get("dragon_fire.duration") or 15.0)))
                dot_skill_burst_dmg = max(dot_skill_burst_dmg, float(s_bb.get("dragon_fire.addondamage") or 0.0))
                dot_skill_cooldown = cd if (dot_skill_cooldown <= 0.0 or not is_phase2_sk_variant) else dot_skill_cooldown
                dot_skill_init_cd = (init_cd if init_cd > 0.0 else cd) if (dot_skill_init_cd <= 0.0 or not is_phase2_sk_variant) else dot_skill_init_cd
            sk_handled = True
        if ("summon" in pkey or pkey == "spawn") and s_str.get("enemy_key") and 1.0 < cd < 600.0:
            summon_enemy_id = s_str["enemy_key"]
            summon_count = max(1, min(4, int(round(float(s_bb.get("cnt") or 1.0)))))
            summon_cooldown = cd
            summon_init_cd = init_cd if init_cd > 0.0 else cd
            sk_handled = True

        # Wave g9 explicit boss & event enemy skill handlers
        if pkey == "swallow":
            sk_handled = True
            # Endspeaker devours allied seaborn & heals
            is_enemy_healer = True
            heal_scale = max(heal_scale, float(s_bb.get("hp_ratio") or 1.0))
        elif pkey == "backstab":
            sk_handled = True
            if float(s_bb.get("atk_scale") or 0.85) > power_skill_atk_scale:
                power_skill_atk_scale = max(power_skill_atk_scale, float(s_bb.get("atk_scale") or 0.85))
                power_skill_cooldown = cd if cd > 0.5 else 15.0
                power_skill_init_cd = init_cd if init_cd > 0.0 else power_skill_cooldown
                power_skill_is_physical = True
        elif pkey in ("reborntoprev", "reborntonext", "grabbegin", "grabend", "click", "angry", "timeupdoom", "dragonbreath", "occupy"):
            sk_handled = True
        elif pkey in ("bloodpool", "bloodpool2"):
            sk_handled = True
            st_bp = float(s_bb.get("stun") or 10.0)
            stun_on_hit_sec = max(stun_on_hit_sec, min(10.0, st_bp))
            stun_skill_cooldown = max(stun_skill_cooldown, cd if cd > 0.5 else 15.0)
            bp_dmg = float(s_bb.get("damage") or 200.0)
            bp_int = max(0.5, float(s_bb.get("interval") or 1.0))
            if dot_skill_dps <= 0.0:
                dot_skill_dps = bp_dmg / bp_int
                dot_skill_duration = min(15.0, st_bp)
                dot_skill_cooldown = cd if cd > 0.5 else 15.0
                dot_skill_init_cd = init_cd if init_cd > 0.0 else dot_skill_cooldown
        elif pkey in ("summonbldbld", "summonbldbld2"):
            sk_handled = True
            if cd > 0.5:
                summon_cooldown = max(summon_cooldown, cd)
                summon_init_cd = max(summon_init_cd, init_cd if init_cd > 0.0 else cd)
            if not summon_enemy_id and "enemy_1186_bldbld" in enemy_database:
                summon_enemy_id = "enemy_1186_bldbld"
                summon_count = max(summon_count, 1)
        elif pkey == "fourdirattack":
            sk_handled = True
            fd_sc = max(1.0, float(s_bb.get("atk_scale") or 1.5))
            if fd_sc > aoe_skill_atk_scale:
                aoe_skill_atk_scale = fd_sc
                aoe_skill_radius = max(aoe_skill_radius, 2.0)
                aoe_skill_cooldown = cd if cd > 0.5 else 20.0
                aoe_skill_init_cd = init_cd if init_cd > 0.0 else aoe_skill_cooldown
        elif pkey in ("thunders1", "thunders2", "thunders3"):
            sk_handled = True
            th_sc = max(0.13, float(s_bb.get("atk_scale") or 0.2))
            if th_sc > aoe_skill_atk_scale:
                aoe_skill_atk_scale = max(aoe_skill_atk_scale, th_sc)
                aoe_skill_radius = max(aoe_skill_radius, 1.5)
                aoe_skill_cooldown = cd if cd > 0.5 else 20.0
                aoe_skill_init_cd = init_cd if init_cd > 0.0 else aoe_skill_cooldown
        elif pkey in ("powerslashs2", "powerslashs3"):
            sk_handled = True
            ps_sc = max(1.2, float(s_bb.get("atk_scale") or 1.2))
            if ps_sc > power_skill_atk_scale:
                power_skill_atk_scale = ps_sc
                power_skill_cooldown = cd if cd > 0.5 else 18.0
                power_skill_init_cd = init_cd if init_cd > 0.0 else power_skill_cooldown
        elif pkey in ("blackringp1", "blackringp2"):
            sk_handled = True
            br_sc = max(0.5, float(s_bb.get("atk_scale") or 1.0))
            if br_sc > aoe_skill_atk_scale:
                aoe_skill_atk_scale = br_sc
                aoe_skill_radius = max(aoe_skill_radius, float(bb_map.get("blackfog.range_radius") or 1.8))
                aoe_skill_cooldown = cd if cd > 0.5 else 20.0
                aoe_skill_init_cd = init_cd if init_cd > 0.0 else aoe_skill_cooldown
        elif pkey == "refreshshield":
            sk_handled = True
            barrier_refresh_cd = max(barrier_refresh_cd, cd if cd > 0.5 else 17.0)
            barrier_refresh_hp = max(barrier_refresh_hp, float(s_bb.get("dynamic") or 0.0))
            barrier_aspd_bonus = max(barrier_aspd_bonus, float(s_bb.get("attack_speed") or 0.0))
        elif pkey == "summonfireball":
            sk_handled = True
            fb_sc = max(0.8, float(s_bb.get("atk_scale") or 1.0))
            if fb_sc > aoe_skill_atk_scale:
                aoe_skill_atk_scale = fb_sc
                aoe_skill_radius = max(aoe_skill_radius, 1.5)
                aoe_skill_cooldown = cd if cd > 0.5 else 15.0
                aoe_skill_init_cd = init_cd if init_cd > 0.0 else aoe_skill_cooldown
            multi_target_count = max(multi_target_count, min(5, int(round(float(s_bb.get("max_projectile_count") or 3.0)))))

        if 0.5 < cd < 600.0:
            s_rad = max(
                float(s_bb.get("range_radius") or 0.0),
                float(s_bb.get("projectile_range") or 0.0),
            )
            s_scale = max(float(s_bb.get("atk_scale") or 0.0), float(s_bb.get("magic_atk_scale") or 0.0))
            if s_rad >= 0.8 and s_scale >= 0.5:
                sk_handled = True
                if s_scale > aoe_skill_atk_scale or (
                    s_scale == aoe_skill_atk_scale
                    and (aoe_skill_cooldown <= 0.0 or ((not is_phase2_sk_variant) and cd < aoe_skill_cooldown))
                ):
                    aoe_skill_radius = s_rad
                    aoe_skill_atk_scale = s_scale
                    aoe_skill_cooldown = cd
                    aoe_skill_init_cd = init_cd if init_cd > 0.0 else cd
                    if float(s_bb.get("attack_speed") or 0.0) < 0.0:
                        skill_aspd_debuff = min(skill_aspd_debuff, float(s_bb["attack_speed"]))
                        skill_aspd_debuff_dur = max(skill_aspd_debuff_dur, float(s_bb.get("duration") or 6.0))
            elif s_scale >= 1.15 and any(k in pkey for k in ("power", "bigattack", "heavy", "spear", "cross", "slash", "snipe")):
                sk_handled = True
                if s_scale > power_skill_atk_scale:
                    power_skill_atk_scale = s_scale
                    power_skill_cooldown = cd
                    power_skill_init_cd = init_cd if init_cd > 0.0 else cd
                    is_patriot_spear = ("spear" in pkey) or ("가장 먼 곳의 고지대" in ability_text)
                    power_skill_target_mode = "farthest_ranged" if is_patriot_spear else "aggro"
                    power_skill_range = 99.0 if is_patriot_spear else max(s_rad, 0.0)
                    power_skill_is_physical = is_patriot_spear and ("물리 대미지" in ability_text or "magic" not in pkey)
                    power_skill_is_arts = (not power_skill_is_physical) and (
                        ("magic" in pkey) or ("magic_atk_scale" in s_bb) or deals_arts
                    )

        # Wave g12 high-frequency enemy & boss skills
        if pkey == "courage" and cd > 0.5:
            sk_handled = True
            courage_cd = cd
            courage_init_cd = init_cd if init_cd > 0.0 else cd
            courage_dur = max(1.0, float(s_bb.get("duration") or 4.0))
            courage_aspd = max(0.0, float(s_bb.get("attack_speed") or 80.0))
            courage_ms = max(0.0, float(s_bb.get("move_speed") or 1.0))
        elif pkey == "shield" and float(s_bb.get("shield_break") or 0.0) > 0.0:
            sk_handled = True
            _sh_hp = float(s_bb.get("shield_break") or 700.0)
            barrier_refresh_hp = max(barrier_refresh_hp, _sh_hp)
            barrier_refresh_cd = max(barrier_refresh_cd, max(8.0, cd * 4.0))
        elif pkey == "skyprojectile" and cd > 0.5:
            sk_handled = True
            sky_proj_cd = cd
            sky_proj_init_cd = init_cd if init_cd > 0.0 else cd
            sky_proj_scale = max(0.3, float(s_bb.get("atk_scale") or 0.7))
        elif pkey == "switchmodetrigger" and eid.startswith("enemy_10116_ymgtop"):
            sk_handled = True
            spin_aoe_cd = cd if cd > 0.5 else 60.0
            spin_aoe_init_cd = init_cd if init_cd > 0.0 else 10.0
            spin_aoe_dur = max(5.0, float(bb_map.get("endrotate.rotate_duration") or 60.0))
            spin_aoe_scale = max(0.5, float(bb_map.get("rotatedamage.attack@atk_scale") or 1.2))
            spin_aoe_radius = max(0.8, float(bb_map.get("rotatedamage.attack@range_radius") or 1.0))
        elif pkey == "skill" and eid.startswith("enemy_10144_xdelk"):
            sk_handled = True
        elif pkey == "wakeup" and eid.startswith("enemy_10103_mjcppp"):
            sk_handled = True
        elif pkey == "born" and eid.startswith("enemy_10071_ftprg"):
            sk_handled = True
        elif pkey == "bigattack" and eid.startswith("enemy_10039_cnvber"):
            sk_handled = True
            if 1.5 > power_skill_atk_scale:
                power_skill_atk_scale = 1.5
                power_skill_cooldown = cd if cd > 0.5 else 15.0
                power_skill_init_cd = init_cd if init_cd > 0.0 else 5.0
        elif eid.startswith("enemy_1551_bolicp") and pkey in ("crossattack", "callbdguad", "smokebomb", "shotgun"):
            sk_handled = True
            if pkey == "crossattack" and 2.0 > power_skill_atk_scale:
                power_skill_atk_scale = 2.0
                power_skill_cooldown = cd if cd > 0.5 else 8.0
                power_skill_init_cd = init_cd if init_cd > 0.0 else 4.0
        elif eid.startswith("enemy_1560_cnvlap") and pkey in ("aoe", "mute", "blink", "lock", "lockfire", "lockfirework"):
            sk_handled = True
            if pkey == "aoe" and aoe_skill_cooldown <= 0.0:
                aoe_skill_radius = 2.0
                aoe_skill_atk_scale = 1.0
                aoe_skill_cooldown = cd if cd > 0.5 else 20.0
                aoe_skill_init_cd = init_cd if init_cd > 0.0 else 5.0
            elif pkey == "mute":
                skill_aspd_debuff = min(skill_aspd_debuff, -30.0)
                skill_aspd_debuff_dur = max(skill_aspd_debuff_dur, float(s_bb.get("mute_duration") or 10.0))
        elif eid.startswith("enemy_1558_sgactr") and pkey in ("bigattack", "fourdirattack", "block", "bigattack2"):
            sk_handled = True
            if pkey in ("bigattack", "fourdirattack") and aoe_skill_cooldown <= 0.0:
                aoe_skill_radius = 2.2
                aoe_skill_atk_scale = max(0.5, float(s_bb.get("atk_scale") or 0.8))
                aoe_skill_cooldown = cd if cd > 0.5 else 20.0
                aoe_skill_init_cd = init_cd if init_cd > 0.0 else 10.0
        elif eid.startswith("enemy_1552_mmamiy") and pkey in ("devilparticel", "summonamblls", "triggerdevilparticel", "rotateamblls", "amyeffect"):
            sk_handled = True
            _mark_stub_skill(pkey)
        elif eid.startswith("enemy_1536_ncrmcr") and pkey in ("chain_1", "chain_2", "sacrifice_1", "sacrifice_2", "arson"):
            sk_handled = True
            if pkey in ("chain_1", "chain_2") and aoe_skill_cooldown <= 0.0:
                aoe_skill_radius = max(aoe_skill_radius, float(s_bb.get("range_radius") or 2.0))
                aoe_skill_atk_scale = max(aoe_skill_atk_scale, 1.0)
                aoe_skill_cooldown = cd if cd > 0.5 else 30.0
                aoe_skill_init_cd = init_cd if init_cd > 0.0 else 5.0
                skill_aspd_debuff = min(skill_aspd_debuff, -20.0)
                skill_aspd_debuff_dur = max(skill_aspd_debuff_dur, 4.0)
            elif pkey in ("sacrifice_1", "sacrifice_2"):
                barrier_refresh_cd = cd if cd > 0.5 else 60.0
                barrier_refresh_hp = max(barrier_refresh_hp, round(e_hp * 0.25, 1))
        elif eid.startswith("enemy_1568_dirctr") and pkey in ("control", "control2", "s3", "replace", "replace2"):
            sk_handled = True
            _mark_stub_skill(pkey)
        elif eid.startswith("enemy_1545_shpkg") and pkey in ("ray", "burst", "burst_2", "falldawn_a", "falldawn_b"):
            sk_handled = True
            if pkey == "burst":
                aoe_skill_radius = max(aoe_skill_radius, 1.4)
                aoe_skill_atk_scale = max(aoe_skill_atk_scale, 0.5)
                aoe_skill_cooldown = 50.0
                aoe_skill_init_cd = 50.0
        elif eid.startswith(("enemy_1369_bmbcar1", "enemy_1370_bmbcar2")) and pkey == "explosion":
            sk_handled = True
            if eid.startswith("enemy_1369_bmbcar1"):
                death_boom_atk_scale = max(death_boom_atk_scale, 2.5)
        elif eid.startswith("enemy_1273_stmgun") and pkey == "cannon":
            sk_handled = True
            aoe_skill_radius = max(aoe_skill_radius, 1.0)
            aoe_skill_atk_scale = max(aoe_skill_atk_scale, float(s_bb.get("atk_scale") or 0.55))
            aoe_skill_cooldown = cd if cd > 0.5 else 25.0
            aoe_skill_init_cd = init_cd if init_cd > 0.0 else 10.0
        elif eid.startswith("enemy_1543_cstlrs") and pkey in ("becomestar", "reborning", "becomestar2", "boomall", "ristarattacktrigger"):
            sk_handled = True
            _mark_stub_skill(pkey)
        elif eid.startswith("enemy_1417_mmdudu") and pkey == "rockyou":
            sk_handled = True
            aoe_skill_radius = max(aoe_skill_radius, 1.4)
            aoe_skill_atk_scale = max(aoe_skill_atk_scale, 0.35)
            aoe_skill_cooldown = cd if cd > 0.5 else 25.0
        elif eid.startswith("enemy_10085_hllevi") and pkey == "roar":
            sk_handled = True
            skill_aspd_debuff = min(skill_aspd_debuff, float(s_bb.get("attack_speed") or -30.0))
            skill_aspd_debuff_dur = max(skill_aspd_debuff_dur, float(s_bb.get("duration") or 15.0))
            aoe_skill_radius = max(aoe_skill_radius, 3.0)
            aoe_skill_atk_scale = max(aoe_skill_atk_scale, 0.5)
            aoe_skill_cooldown = cd if cd > 0.5 else 40.0
            aoe_skill_init_cd = init_cd if init_cd > 0.0 else 20.0
        # Wave g15 top missing enemy skills
        elif eid.startswith("enemy_10079_mpmage") and pkey == "stopcost":
            sk_handled = True
            skill_aspd_debuff = min(skill_aspd_debuff, -25.0)
            skill_aspd_debuff_dur = max(skill_aspd_debuff_dur, 10.0)
        elif eid.startswith("enemy_1104_lfkght") and pkey == "atkdesweaken":
            sk_handled = True
            skill_aspd_debuff = min(skill_aspd_debuff, -35.0)
            skill_aspd_debuff_dur = max(skill_aspd_debuff_dur, 15.0)
        elif eid.startswith("enemy_1567_pope") and pkey in ("m1rangeprojectile", "m2rangeprojectile", "m1attack", "m2attack"):
            sk_handled = True
            if pkey in ("m1rangeprojectile", "m2rangeprojectile") and aoe_skill_cooldown <= 0.0:
                aoe_skill_radius = max(aoe_skill_radius, 2.5)
                aoe_skill_atk_scale = max(aoe_skill_atk_scale, 0.5)
                aoe_skill_cooldown = cd if cd > 0.5 else 20.0
                aoe_skill_init_cd = init_cd if init_cd > 0.0 else 13.0
        elif eid.startswith("enemy_1517_xi") and pkey in ("crossattack", "shieldburst", "shieldburstreborn", "crossattackmark", "crossattackmarkreborn"):
            sk_handled = True
            if pkey == "crossattack" and aoe_skill_cooldown <= 0.0:
                aoe_skill_radius = max(aoe_skill_radius, 2.0)
                aoe_skill_atk_scale = max(aoe_skill_atk_scale, 1.0)
                aoe_skill_cooldown = cd if cd > 0.5 else 30.0
                aoe_skill_init_cd = init_cd if init_cd > 0.0 else 15.0
            elif pkey == "shieldburst":
                barrier_refresh_cd = cd if cd > 0.5 else 70.0
                barrier_refresh_hp = max(barrier_refresh_hp, 2500.0)
        elif eid.startswith("enemy_1548_ltniak") and pkey in ("blinks1", "blinks2", "rebuilds1", "rebuilds2", "deathmarks1", "deathmarks2", "switchaudiotype", "suicide", "suicide_1"):
            sk_handled = True
            if pkey == "deathmarks1" and aoe_skill_cooldown <= 0.0:
                aoe_skill_radius = max(aoe_skill_radius, 2.0)
                aoe_skill_atk_scale = max(aoe_skill_atk_scale, 1.0)
                aoe_skill_cooldown = cd if cd > 0.5 else 45.0
                aoe_skill_init_cd = init_cd if init_cd > 0.0 else 10.0
        elif eid.startswith("enemy_1542_wdslm") and pkey in ("syncattackp1", "syncattackp2", "syncattackwithsummon", "halfhpsummon"):
            sk_handled = True
            if pkey == "syncattackp1" and aoe_skill_cooldown <= 0.0:
                aoe_skill_radius = max(aoe_skill_radius, 1.8)
                aoe_skill_atk_scale = max(aoe_skill_atk_scale, 0.45)
                aoe_skill_cooldown = cd if cd > 0.5 else 35.0
                aoe_skill_init_cd = init_cd if init_cd > 0.0 else 20.0
        elif eid.startswith("enemy_10027_vtsk") and pkey in ("appear", "multicombat"):
            sk_handled = True
            if pkey == "multicombat" and 2.2 > power_skill_atk_scale:
                power_skill_atk_scale = 2.2
                power_skill_cooldown = cd if cd > 0.5 else 15.0
                power_skill_init_cd = init_cd if init_cd > 0.0 else 10.0
        elif eid.startswith("enemy_1559_vtlionk") and pkey in ("equip", "equipa", "store", "storea", "suicide"):
            sk_handled = True
            if pkey == "equip" and 2.0 > power_skill_atk_scale:
                power_skill_atk_scale = 2.0
                power_skill_cooldown = cd if cd > 0.5 else 20.0
                power_skill_init_cd = init_cd if init_cd > 0.0 else 10.0
            elif pkey == "store":
                barrier_refresh_hp = max(barrier_refresh_hp, 5000.0)
        elif eid.startswith("enemy_1321_wdarft") and pkey == "bornbugs":
            sk_handled = True
            summon_cooldown = cd if cd > 0.5 else 10.0
            summon_init_cd = init_cd if init_cd > 0.0 else 10.0
            summon_count = max(summon_count, 2)
        # Wave g16 top missing enemy skills
        elif eid.startswith("enemy_1530_white") and pkey in (
            "p1_resonance",
            "p2_resonance",
            "p1_crazy",
            "p2_crazy",
            "p1_crazy_end",
            "p2_crazy_end",
            "rebornendinvincible",
        ):
            sk_handled = True
            if pkey == "p1_resonance" and aoe_skill_cooldown <= 0.0:
                aoe_skill_radius = max(aoe_skill_radius, 2.0)
                aoe_skill_atk_scale = max(aoe_skill_atk_scale, 0.8)
                aoe_skill_cooldown = cd if cd > 0.5 else 30.0
                aoe_skill_init_cd = init_cd if init_cd > 0.0 else 10.0
        elif eid.startswith("enemy_1531_bbrain") and pkey in ("attackudlr", "attacklr", "blink", "aoe", "aoem2"):
            sk_handled = True
            if pkey == "aoe" and aoe_skill_cooldown <= 0.0:
                aoe_skill_radius = max(aoe_skill_radius, 4.0)
                aoe_skill_atk_scale = max(aoe_skill_atk_scale, 1.2)
                aoe_skill_cooldown = cd if cd > 0.5 else 30.0
                aoe_skill_init_cd = init_cd if init_cd > 0.0 else 15.0
        elif eid.startswith("enemy_10025_vtmstr") and pkey == "getequip":
            sk_handled = True
            barrier_refresh_hp = max(barrier_refresh_hp, 2000.0)
            barrier_refresh_cd = cd if cd > 0.5 else 20.0
        elif eid.startswith("enemy_1513_dekght") and pkey == "tripleattack":
            sk_handled = True
            if aoe_skill_cooldown <= 0.0:
                aoe_skill_radius = max(aoe_skill_radius, 2.0)
                aoe_skill_atk_scale = max(aoe_skill_atk_scale, 1.4)
                aoe_skill_cooldown = cd if cd > 0.5 else 22.0
                aoe_skill_init_cd = init_cd if init_cd > 0.0 else 22.0
        elif eid.startswith("enemy_1300_ymmir") and pkey == "guide":
            sk_handled = True
            if 1.8 > power_skill_atk_scale:
                power_skill_atk_scale = 1.8
                power_skill_cooldown = cd if cd > 0.5 else 35.0
                power_skill_init_cd = init_cd if init_cd > 0.0 else 10.0
        elif eid.startswith("enemy_10163_mnctur") and pkey in ("rush", "rushendnormal", "rushendadvance"):
            sk_handled = True
            if pkey == "rush":
                charge_speed_bonus = max(charge_speed_bonus, 0.8)
                if 1.6 > power_skill_atk_scale:
                    power_skill_atk_scale = 1.6
                    power_skill_cooldown = cd if cd > 0.5 else 15.0
                    power_skill_init_cd = init_cd if init_cd > 0.0 else 5.0
        elif eid.startswith("enemy_1209_sfden") and pkey == "invisibleshield":
            sk_handled = True
            barrier_refresh_hp = max(barrier_refresh_hp, 1500.0)
            barrier_refresh_cd = cd if cd > 0.5 else 15.0
        elif eid.startswith("enemy_10101_crgun") and pkey == "biu":
            sk_handled = True
            if aoe_skill_cooldown <= 0.0:
                aoe_skill_radius = max(aoe_skill_radius, 1.5)
                aoe_skill_atk_scale = max(aoe_skill_atk_scale, 0.9)
                aoe_skill_cooldown = cd if cd > 0.5 else 9.0
                aoe_skill_init_cd = init_cd if init_cd > 0.0 else 5.0
        elif eid.startswith("enemy_1570_ymgscm") and pkey in ("m0advancesuddenly", "m2advancesuddenly", "boomcard"):
            sk_handled = True
            if pkey == "m0advancesuddenly":
                blink_cooldown = cd if cd > 0.5 else 20.0
                blink_dist = max(blink_dist, 1.5)
            elif pkey == "boomcard" and aoe_skill_cooldown <= 0.0:
                aoe_skill_radius = max(aoe_skill_radius, 1.5)
                aoe_skill_atk_scale = max(aoe_skill_atk_scale, 1.0)
                aoe_skill_cooldown = cd if cd > 0.5 else 20.0
                aoe_skill_init_cd = init_cd if init_cd > 0.0 else 10.0
        # Wave g17: top 37 remaining unsupported enemy prefixes
        elif eid.startswith("enemy_1574_xdagt") and pkey in ("p1_hurt", "triggeraoe", "summon", "p2_lock", "summon2", "doom"):
            sk_handled = True
            if pkey == "doom" and aoe_skill_cooldown <= 0.0:
                aoe_skill_radius = max(aoe_skill_radius, 2.5)
                aoe_skill_atk_scale = max(aoe_skill_atk_scale, 1.2)
                aoe_skill_cooldown = cd if cd > 0.5 else 30.0
                aoe_skill_init_cd = init_cd if init_cd > 0.0 else 30.0
        elif eid.startswith("enemy_1575_xdmon") and pkey in ("start", "p2_sheild", "summon", "aoe"):
            sk_handled = True
            if pkey == "p2_sheild":
                barrier_refresh_hp = max(barrier_refresh_hp, 3000.0)
                barrier_refresh_cd = cd if cd > 0.5 else 20.0
        elif eid.startswith("enemy_1576_spbell") and pkey in ("pray", "hurt", "big_attack"):
            sk_handled = True
            _mark_stub_skill(pkey)
        elif eid.startswith("enemy_10016_sggint") and pkey == "block":
            sk_handled = True
            barrier_refresh_hp = max(barrier_refresh_hp, 2000.0)
            barrier_refresh_cd = cd if cd > 0.5 else 15.0
        elif eid.startswith("enemy_2018_csdoll") and pkey in ("shield", "doom"):
            sk_handled = True
            if pkey == "shield":
                barrier_refresh_hp = max(barrier_refresh_hp, 3000.0)
                barrier_refresh_cd = cd if cd > 0.5 else 45.0
        elif eid.startswith("enemy_2019_cshost") and pkey == "summon":
            sk_handled = True
            _mark_stub_skill(pkey)
        elif eid.startswith("enemy_2020_cswrtr") and pkey in ("aoe", "dot", "aoe[rage]", "dot[rage]"):
            sk_handled = True
            if pkey == "aoe" and aoe_skill_cooldown <= 0.0:
                aoe_skill_radius = max(aoe_skill_radius, 2.5)
                aoe_skill_atk_scale = max(aoe_skill_atk_scale, 0.8)
                aoe_skill_cooldown = cd if cd > 0.5 else 20.0
                aoe_skill_init_cd = init_cd if init_cd > 0.0 else 10.0
        elif eid.startswith("enemy_1572_folchr") and pkey in ("rangeattack", "powerattack", "summonfearpj", "m2aoe"):
            sk_handled = True
            if pkey == "rangeattack" and aoe_skill_cooldown <= 0.0:
                aoe_skill_radius = max(aoe_skill_radius, 2.0)
                aoe_skill_atk_scale = max(aoe_skill_atk_scale, 0.5)
                aoe_skill_cooldown = cd if cd > 0.5 else 20.0
                aoe_skill_init_cd = init_cd if init_cd > 0.0 else 10.0
        elif eid.startswith("enemy_1368_spilot") and pkey == "charge":
            sk_handled = True
            skill_aspd_debuff = min(skill_aspd_debuff, -40.0)
            skill_aspd_debuff_dur = max(skill_aspd_debuff_dur, 10.0)
        elif eid.startswith(("enemy_1379_ltncdt", "enemy_1378_ltnmst")) and pkey == "charge":
            sk_handled = True
            _mark_stub_skill(pkey)
        elif eid.startswith("enemy_10058_cjfrog") and pkey == "prey":
            sk_handled = True
            _mark_stub_skill(pkey)
        elif eid.startswith("enemy_8010_mcnist") and pkey in ("get_shield", "multiattack", "fake_revive", "shield_advance", "reborn_like"):
            sk_handled = True
            if pkey == "get_shield":
                barrier_refresh_hp = max(barrier_refresh_hp, 2500.0)
                barrier_refresh_cd = cd if cd > 0.5 else 15.0
            elif pkey == "multiattack" and aoe_skill_cooldown <= 0.0:
                aoe_skill_radius = max(aoe_skill_radius, 2.0)
                aoe_skill_atk_scale = max(aoe_skill_atk_scale, 0.8)
                aoe_skill_cooldown = cd if cd > 0.5 else 30.0
                aoe_skill_init_cd = init_cd if init_cd > 0.0 else 15.0
        elif eid.startswith("enemy_1356_egun") and pkey == "addenergy":
            sk_handled = True
            _mark_stub_skill(pkey)
        elif eid.startswith("enemy_1217_rescar") and pkey == "borncar":
            sk_handled = True
            _mark_stub_skill(pkey)
        elif eid.startswith("enemy_1535_wlfmster") and pkey in ("wildcalling", "fearcage"):
            sk_handled = True
            if pkey == "wildcalling" and aoe_skill_cooldown <= 0.0:
                aoe_skill_radius = max(aoe_skill_radius, 2.5)
                aoe_skill_atk_scale = max(aoe_skill_atk_scale, 0.9)
                aoe_skill_cooldown = cd if cd > 0.5 else 40.0
                aoe_skill_init_cd = init_cd if init_cd > 0.0 else 15.0
        elif eid.startswith("enemy_10051_cjmag") and pkey == "summon":
            sk_handled = True
            _mark_stub_skill(pkey)
        elif eid.startswith("enemy_1429_lrwzrd") and pkey == "laser":
            sk_handled = True
            if 1.4 > power_skill_atk_scale:
                power_skill_atk_scale = 1.4
                power_skill_cooldown = cd if cd > 0.5 else 15.0
                power_skill_init_cd = init_cd if init_cd > 0.0 else 5.0
        elif eid.startswith("enemy_10020_sgcat") and pkey in ("bigattack", "bigattack2"):
            sk_handled = True
            if 1.8 > power_skill_atk_scale:
                power_skill_atk_scale = 1.8
                power_skill_cooldown = cd if cd > 0.5 else 10.0
                power_skill_init_cd = init_cd if init_cd > 0.0 else 5.0
        elif eid.startswith("enemy_10090_hlgrd") and pkey == "damageorsp":
            sk_handled = True
            if aoe_skill_cooldown <= 0.0:
                aoe_skill_radius = max(aoe_skill_radius, 1.8)
                aoe_skill_atk_scale = max(aoe_skill_atk_scale, 0.5)
                aoe_skill_cooldown = cd if cd > 0.5 else 10.0
                aoe_skill_init_cd = init_cd if init_cd > 0.0 else 5.0
        elif eid.startswith("enemy_10006_trsmgi") and pkey == "startrun":
            sk_handled = True
            charge_speed_bonus = max(charge_speed_bonus, 0.8)
        elif eid.startswith("enemy_1522_captan") and pkey in ("summonfcanon", "summonbmbmot", "watercannon", "whirlwind", "burstshoot"):
            sk_handled = True
            if pkey == "burstshoot" and aoe_skill_cooldown <= 0.0:
                aoe_skill_radius = max(aoe_skill_radius, 2.0)
                aoe_skill_atk_scale = max(aoe_skill_atk_scale, 0.6)
                aoe_skill_cooldown = cd if cd > 0.5 else 18.0
                aoe_skill_init_cd = init_cd if init_cd > 0.0 else 6.0
        elif eid.startswith("enemy_1205_sfpin") and pkey == "powerattack":
            sk_handled = True
            if 1.5 > power_skill_atk_scale:
                power_skill_atk_scale = 1.5
                power_skill_cooldown = cd if cd > 0.5 else 10.0
                power_skill_init_cd = init_cd if init_cd > 0.0 else 5.0
        elif eid.startswith("enemy_1532_minima") and pkey in ("refreshshield", "s2", "s3"):
            sk_handled = True
            if pkey == "refreshshield":
                barrier_refresh_hp = max(barrier_refresh_hp, 3333.0)
                barrier_refresh_cd = cd if cd > 0.5 else 80.0
            elif pkey == "s2" and aoe_skill_cooldown <= 0.0:
                aoe_skill_radius = max(aoe_skill_radius, 2.0)
                aoe_skill_atk_scale = max(aoe_skill_atk_scale, 1.0)
                aoe_skill_cooldown = cd if cd > 0.5 else 31.0
                aoe_skill_init_cd = init_cd if init_cd > 0.0 else 20.0
        elif eid.startswith("enemy_10107_mjcdog") and pkey == "getchar":
            sk_handled = True
            _mark_stub_skill(pkey)
        elif eid.startswith("enemy_1085_sotiwz") and pkey in ("immo", "immo[rage]"):
            sk_handled = True
            if aoe_skill_cooldown <= 0.0:
                aoe_skill_radius = max(aoe_skill_radius, 1.5)
                aoe_skill_atk_scale = max(aoe_skill_atk_scale, 1.0)
                aoe_skill_cooldown = cd if cd > 0.5 else 10.0
                aoe_skill_init_cd = init_cd if init_cd > 0.0 else 5.0
        elif eid.startswith("enemy_1311_mhkryk") and pkey in ("dropshield", "shieldup"):
            sk_handled = True
            barrier_refresh_hp = max(barrier_refresh_hp, 1500.0)
            barrier_refresh_cd = cd if cd > 0.5 else 15.0
        elif eid.startswith("enemy_1509_mousek") and pkey in ("driftsand", "sandstorm", "mark"):
            sk_handled = True
            if pkey == "driftsand" and aoe_skill_cooldown <= 0.0:
                aoe_skill_radius = max(aoe_skill_radius, 2.5)
                aoe_skill_atk_scale = max(aoe_skill_atk_scale, 1.0)
                aoe_skill_cooldown = cd if cd > 0.5 else 15.0
                aoe_skill_init_cd = init_cd if init_cd > 0.0 else 20.0
        elif eid.startswith("enemy_1538_ymmons") and pkey in ("summonfake1", "reborning", "transporttrigger", "fakecall", "aoe", "call"):
            sk_handled = True
            _mark_stub_skill(pkey)
        elif eid.startswith("enemy_1544_cledub") and pkey in ("m1ridicule", "m1maketrouble", "m1activerockfl", "m2maketrouble", "m2ridicule", "m2summonenemy", "m2start"):
            sk_handled = True
            if pkey == "m1maketrouble":
                skill_aspd_debuff = min(skill_aspd_debuff, -35.0)
                skill_aspd_debuff_dur = max(skill_aspd_debuff_dur, 15.0)
        elif eid.startswith("enemy_1562_cjtaot") and pkey in (
            "summondragon",
            "damagefield",
            "summonfood",
            "damagefieldreborn",
            "draw",
            "summondragonreborn",
            "summonfoodreborn",
            "summondoor",
        ):
            sk_handled = True
            if pkey == "damagefield" and aoe_skill_cooldown <= 0.0:
                aoe_skill_radius = max(aoe_skill_radius, 2.0)
                aoe_skill_atk_scale = max(aoe_skill_atk_scale, 0.6)
                aoe_skill_cooldown = cd if cd > 0.5 else 45.0
                aoe_skill_init_cd = init_cd if init_cd > 0.0 else 45.0
        elif eid.startswith("enemy_1519_bgball") and pkey in (
            "switchtomode2",
            "switchtomode3",
            "m1attackwarning",
            "m1effect",
            "m1realattack",
            "m2attackwarning",
            "m2effect",
            "m2realattack",
            "m3attackwarning",
            "m3effect",
            "m3realattack",
        ):
            sk_handled = True
            if pkey == "m1attackwarning" and aoe_skill_cooldown <= 0.0:
                aoe_skill_radius = max(aoe_skill_radius, 4.0)
                aoe_skill_atk_scale = max(aoe_skill_atk_scale, 0.8)
                aoe_skill_cooldown = cd if cd > 0.5 else 32.0
                aoe_skill_init_cd = init_cd if init_cd > 0.0 else 32.0
        elif eid.startswith("enemy_1537_mhrors") and pkey in (
            "landswingtail",
            "landswingtail_cut",
            "landfireball",
            "roar",
            "flyattack",
            "flyswingtail",
            "flyswingtail_cut",
            "flyfirecircle",
            "flyfirelane",
        ):
            sk_handled = True
            if pkey == "landswingtail" and aoe_skill_cooldown <= 0.0:
                aoe_skill_radius = max(aoe_skill_radius, 2.0)
                aoe_skill_atk_scale = max(aoe_skill_atk_scale, 1.2)
                aoe_skill_cooldown = cd if cd > 0.5 else 10.0
                aoe_skill_init_cd = init_cd if init_cd > 0.0 else 10.0
        elif eid.startswith("enemy_1549_windoc") and pkey in ("extingushwinfire", "extingushwinfire[s2]", "inspireenemy", "nova"):
            sk_handled = True
            _mark_stub_skill(pkey)
        elif eid.startswith("enemy_1557_trcerb") and pkey in ("powerattack", "p2skill", "p3skill", "starteat"):
            sk_handled = True
            if pkey == "p3skill" and aoe_skill_cooldown <= 0.0:
                aoe_skill_radius = max(aoe_skill_radius, 2.0)
                aoe_skill_atk_scale = max(aoe_skill_atk_scale, 1.0)
                aoe_skill_cooldown = cd if cd > 0.5 else 20.0
                aoe_skill_init_cd = init_cd if init_cd > 0.0 else 10.0
        elif eid.startswith("enemy_1561_crzjdg") and pkey in ("reinforcedcannon", "m0multirangedattack", "m1multirangedattack", "summoncnnon", "advancesuddenly"):
            sk_handled = True
            if pkey == "advancesuddenly":
                blink_cooldown = cd if cd > 0.5 else 15.0
                blink_dist = max(blink_dist, 1.5)
            elif pkey == "m0multirangedattack" and aoe_skill_cooldown <= 0.0:
                aoe_skill_radius = max(aoe_skill_radius, 2.5)
                aoe_skill_atk_scale = max(aoe_skill_atk_scale, 0.5)
                aoe_skill_cooldown = cd if cd > 0.5 else 20.0
                aoe_skill_init_cd = init_cd if init_cd > 0.0 else 10.0
        elif eid.startswith("enemy_2039_syskad") and pkey in ("change", "berserkcorrupt", "corrupt"):
            sk_handled = True
            if pkey == "corrupt" and aoe_skill_cooldown <= 0.0:
                aoe_skill_radius = max(aoe_skill_radius, 2.5)
                aoe_skill_atk_scale = max(aoe_skill_atk_scale, 0.8)
                aoe_skill_cooldown = cd if cd > 0.5 else 30.0
                aoe_skill_init_cd = init_cd if init_cd > 0.0 else 8.0
        elif eid.startswith("enemy_1515_bsnake") and pkey in ("summonflame", "ignite", "dragonfireexplode", "screenattack"):
            sk_handled = True
            if pkey == "dragonfireexplode" and aoe_skill_cooldown <= 0.0:
                aoe_skill_radius = max(aoe_skill_radius, 2.5)
                aoe_skill_atk_scale = max(aoe_skill_atk_scale, 1.0)
                aoe_skill_cooldown = cd if cd > 0.5 else 35.0
                aoe_skill_init_cd = init_cd if init_cd > 0.0 else 35.0
        # Wave g18: final 4 former special scripts + 25 remaining enemy prefixes (100% zero unsupported!)
        elif eid.startswith("enemy_1504_cqbw") and pkey == "c4":
            sk_handled = True
            if aoe_skill_cooldown <= 0.0:
                aoe_skill_radius = max(aoe_skill_radius, 2.5)
                aoe_skill_atk_scale = max(aoe_skill_atk_scale, 1.5)
                aoe_skill_cooldown = cd if cd > 0.5 else 20.0
                aoe_skill_init_cd = init_cd if init_cd > 0.0 else 9.0
        elif eid.startswith("enemy_1508_faust") and pkey in ("criticalhit", "summonballis"):
            sk_handled = True
            if pkey == "criticalhit" and 2.0 > power_skill_atk_scale:
                power_skill_atk_scale = 2.0
                power_skill_cooldown = cd if cd > 0.5 else 17.0
                power_skill_init_cd = init_cd if init_cd > 0.0 else 17.0
            elif pkey == "summonballis" and aoe_skill_cooldown <= 0.0:
                aoe_skill_radius = max(aoe_skill_radius, 2.5)
                aoe_skill_atk_scale = max(aoe_skill_atk_scale, 0.6)
                aoe_skill_cooldown = cd if cd > 0.5 else 30.0
                aoe_skill_init_cd = init_cd if init_cd > 0.0 else 15.0
        elif eid.startswith("enemy_10211_murad") and pkey in ("hideroundlaser", "roundlaser", "levelup"):
            sk_handled = True
            if pkey == "hideroundlaser" and aoe_skill_cooldown <= 0.0:
                aoe_skill_radius = max(aoe_skill_radius, 2.5)
                aoe_skill_atk_scale = max(aoe_skill_atk_scale, 0.8)
                aoe_skill_cooldown = cd if cd > 0.5 else 12.0
                aoe_skill_init_cd = init_cd if init_cd > 0.0 else 6.0
        elif eid.startswith("enemy_1547_blord") and pkey in ("bloodfog", "bloodfountain", "bloodfog2", "bloodfountain2"):
            sk_handled = True
            if pkey == "bloodfog" and aoe_skill_cooldown <= 0.0:
                aoe_skill_radius = max(aoe_skill_radius, 2.0)
                aoe_skill_atk_scale = max(aoe_skill_atk_scale, 0.6)
                aoe_skill_cooldown = cd if cd > 0.5 else 25.0
                aoe_skill_init_cd = init_cd if init_cd > 0.0 else 10.0
        elif eid.startswith("enemy_1512_mcmstr") and pkey in ("cuttree", "cut_tree", "bomb[reborning]"):
            sk_handled = True
            if pkey in ("cuttree", "cut_tree") and aoe_skill_cooldown <= 0.0:
                aoe_skill_radius = max(aoe_skill_radius, 2.0)
                aoe_skill_atk_scale = max(aoe_skill_atk_scale, 0.8)
                aoe_skill_cooldown = cd if cd > 0.5 else 30.0
                aoe_skill_init_cd = init_cd if init_cd > 0.0 else 30.0
        elif eid.startswith("enemy_1527_martyr") and pkey in ("bounceattackp1", "bounceattackp2", "noonarrived"):
            sk_handled = True
            _mark_stub_skill(pkey)
        elif eid.startswith("enemy_1521_dslily") and pkey in (
            "tidewater",
            "rockfall",
            "summontentac",
            "tidewaterg1",
            "rockfallg1",
            "summontentacg1",
            "tidewaterg2",
            "rockfallg2",
            "summontentacg2",
            "doom",
        ):
            sk_handled = True
            if pkey == "rockfall" and aoe_skill_cooldown <= 0.0:
                aoe_skill_radius = max(aoe_skill_radius, 2.5)
                aoe_skill_atk_scale = max(aoe_skill_atk_scale, 0.8)
                aoe_skill_cooldown = cd if cd > 0.5 else 40.0
                aoe_skill_init_cd = init_cd if init_cd > 0.0 else 37.0
        elif eid.startswith("enemy_1556_dsbish") and pkey in ("1", "p2s1", "p2s2"):
            sk_handled = True
            if pkey == "p2s1" and aoe_skill_cooldown <= 0.0:
                aoe_skill_radius = max(aoe_skill_radius, 2.5)
                aoe_skill_atk_scale = max(aoe_skill_atk_scale, 0.8)
                aoe_skill_cooldown = cd if cd > 0.5 else 55.0
                aoe_skill_init_cd = init_cd if init_cd > 0.0 else 28.0
        elif eid.startswith("enemy_10008_trbbox") and pkey == "scream":
            sk_handled = True
            skill_aspd_debuff = min(skill_aspd_debuff, -25.0)
            skill_aspd_debuff_dur = max(skill_aspd_debuff_dur, 8.0)
        elif eid.startswith("enemy_1580_mnchrn") and pkey == "moveup":
            sk_handled = True
            _mark_stub_skill(pkey)
        elif eid.startswith("enemy_1581_mnchrs") and pkey == "skill":
            sk_handled = True
            if aoe_skill_cooldown <= 0.0:
                aoe_skill_radius = max(aoe_skill_radius, 2.0)
                aoe_skill_atk_scale = max(aoe_skill_atk_scale, 0.8)
                aoe_skill_cooldown = cd if cd > 0.5 else 60.0
                aoe_skill_init_cd = init_cd if init_cd > 0.0 else 10.0
        elif eid.startswith("enemy_10171_ssttz") and pkey in ("triggerpartialprint", "sacrificeenemy"):
            sk_handled = True
            _mark_stub_skill(pkey)
        elif eid.startswith("enemy_1523_mandra") and pkey in (
            "petrifiedray",
            "reborn",
            "summondupilr",
            "summonstoneskin_2",
            "summonstoneskin",
            "selfstun",
        ):
            sk_handled = True
            if pkey == "summonstoneskin":
                barrier_refresh_hp = max(barrier_refresh_hp, 2000.0)
                barrier_refresh_cd = 25.0
        elif eid.startswith("enemy_1553_lrdead") and pkey in ("laser", "lasers1", "suicide", "laserhalfhp"):
            sk_handled = True
            if pkey == "laser" and aoe_skill_cooldown <= 0.0:
                aoe_skill_radius = max(aoe_skill_radius, 2.5)
                aoe_skill_atk_scale = max(aoe_skill_atk_scale, 0.7)
                aoe_skill_cooldown = cd if cd > 0.5 else 20.0
                aoe_skill_init_cd = init_cd if init_cd > 0.0 else 12.0
        elif eid.startswith("enemy_1554_lrtsia") and pkey in ("duplicatelrccon", "doom", "duplicatelrcconp2", "doomp2", "duplicatelrcconp3"):
            sk_handled = True
            _mark_stub_skill(pkey)
        elif eid.startswith("enemy_8007_eltrsm") and pkey in (
            "hurldivinerapier",
            "transtomp1m2",
            "transtop1m2",
            "recycledr",
            "hurldivinerapierp2",
            "transfor",
            "transtop2m2",
            "recycledrp2",
            "transform2",
        ):
            sk_handled = True
            if pkey == "hurldivinerapier" and aoe_skill_cooldown <= 0.0:
                aoe_skill_radius = max(aoe_skill_radius, 2.5)
                aoe_skill_atk_scale = max(aoe_skill_atk_scale, 0.9)
                aoe_skill_cooldown = cd if cd > 0.5 else 40.0
                aoe_skill_init_cd = init_cd if init_cd > 0.0 else 20.0
        elif eid.startswith("enemy_1569_ldevil") and pkey in (
            "summon",
            "allyline",
            "enemyline",
            "ride",
            "summonadvance",
            "enemylineadvance",
            "allylineadvance",
            "rideadvance",
        ):
            sk_handled = True
            if pkey == "ride" and aoe_skill_cooldown <= 0.0:
                aoe_skill_radius = max(aoe_skill_radius, 2.0)
                aoe_skill_atk_scale = max(aoe_skill_atk_scale, 0.8)
                aoe_skill_cooldown = cd if cd > 0.5 else 20.0
                aoe_skill_init_cd = init_cd if init_cd > 0.0 else 20.0
        elif eid.startswith("enemy_10137_pycvol") and pkey == "pollute":
            sk_handled = True
            if aoe_skill_cooldown <= 0.0:
                aoe_skill_radius = max(aoe_skill_radius, 2.0)
                aoe_skill_atk_scale = max(aoe_skill_atk_scale, 0.5)
                aoe_skill_cooldown = cd if cd > 0.5 else 20.0
                aoe_skill_init_cd = init_cd if init_cd > 0.0 else 10.0
        elif eid.startswith("enemy_1573_pyczog") and pkey in (
            "roar1",
            "slap1",
            "charge",
            "chargetwice",
            "electrify",
            "electricball1",
            "rush1",
            "roar2",
            "slap2",
            "rush2",
            "electricball2",
            "electrifyend",
            "reinrush",
            "hitwall",
            "hitdown",
            "rushstop",
            "downend",
            "ridebegin",
            "rideend",
        ):
            sk_handled = True
            if pkey == "electricball1" and aoe_skill_cooldown <= 0.0:
                aoe_skill_radius = max(aoe_skill_radius, 2.0)
                aoe_skill_atk_scale = max(aoe_skill_atk_scale, 0.8)
                aoe_skill_cooldown = cd if cd > 0.5 else 45.0
                aoe_skill_init_cd = init_cd if init_cd > 0.0 else 12.0
        elif eid.startswith("enemy_1565_mpprme") and pkey in (
            "fireball",
            "startflyp1",
            "cardboom",
            "land",
            "startflyp2",
            "startflyray",
            "landp2",
            "skill_4_end",
        ):
            sk_handled = True
            if pkey == "fireball" and aoe_skill_cooldown <= 0.0:
                aoe_skill_radius = max(aoe_skill_radius, 2.0)
                aoe_skill_atk_scale = max(aoe_skill_atk_scale, 0.7)
                aoe_skill_cooldown = cd if cd > 0.5 else 15.0
                aoe_skill_init_cd = init_cd if init_cd > 0.0 else 12.0
        elif eid.startswith("enemy_10209_mubag") and pkey == "atkup":
            sk_handled = True
            if 1.4 > power_skill_atk_scale:
                power_skill_atk_scale = 1.4
                power_skill_cooldown = cd if cd > 0.5 else 15.0
                power_skill_init_cd = init_cd if init_cd > 0.0 else 5.0
        elif eid.startswith("enemy_5503_arcslma") and pkey == "summon":
            sk_handled = True
            _mark_stub_skill(pkey)
        elif eid.startswith("enemy_18008_lhbbos") and pkey in ("spawn", "aoeattack", "rebuild"):
            sk_handled = True
            _mark_stub_skill(pkey)
        elif eid.startswith("enemy_1539_reid") and pkey == "rush":
            sk_handled = True
            charge_speed_bonus = max(charge_speed_bonus, 0.8)
        elif eid.startswith("enemy_4012_mumssi") and pkey in ("passtheball", "slapshot"):
            sk_handled = True
            _mark_stub_skill(pkey)
        elif eid.startswith("enemy_1579_nstmom") and pkey in ("raytile", "raytilem2"):
            sk_handled = True
            if pkey == "raytile" and aoe_skill_cooldown <= 0.0:
                aoe_skill_radius = max(aoe_skill_radius, 2.0)
                aoe_skill_atk_scale = max(aoe_skill_atk_scale, 0.8)
                aoe_skill_cooldown = cd if cd > 0.5 else 40.0
                aoe_skill_init_cd = init_cd if init_cd > 0.0 else 30.0
        elif eid.startswith("enemy_1587_ubbplwq") and pkey in ("bomb", "destroy", "skill_speech"):
            sk_handled = True
            if pkey == "bomb" and aoe_skill_cooldown <= 0.0:
                aoe_skill_radius = max(aoe_skill_radius, 2.5)
                aoe_skill_atk_scale = max(aoe_skill_atk_scale, 1.0)
                aoe_skill_cooldown = cd if cd > 0.5 else 45.0
                aoe_skill_init_cd = init_cd if init_cd > 0.0 else 45.0
        elif eid.startswith("enemy_10210_muwiz") and pkey in ("getshield", "lockdamage"):
            sk_handled = True
            if pkey == "getshield":
                barrier_refresh_hp = max(barrier_refresh_hp, 2000.0)
                barrier_refresh_cd = 15.0

        if not sk_handled and pkey:
            if 0.5 < cd < 600.0:
                if pkey not in unhandled_skills:
                    unhandled_skills.append(pkey)
            else:
                tag = f"skill:{pkey}"
                if tag not in unhandled_passive_skills:
                    unhandled_passive_skills.append(tag)

    # Wave g18: mark former special script talentBlackboard tags cleanly
    if eid.startswith("enemy_3001_upeopl"):
        bb_map.mark("dead.value")
        lp_reduce = 0
    elif eid.startswith("enemy_1508_faust"):
        bb_map.mark("invincible.duration")
    elif eid.startswith("enemy_10211_murad"):
        for _mk in list(bb_map.keys()):
            if _mk.startswith("checkappear."):
                bb_map.mark(_mk)
    # Extended authentic enemy attributes & talentBlackboard traits
    e_taunt = int(round(float(_extract_mval(attrs.get("tauntLevel"), 0) or 0)))
    for bk, bv in bb_map.items():
        if "taunt_level" in bk and bv != 0.0:
            e_taunt = max(e_taunt, int(round(bv)))
            bb_map.mark(bk)
    e_hp_rec = float(_extract_mval(attrs.get("hpRecoveryPerSec"), 0.0) or 0.0)
    # Self-HP-draining enemies (Possessed Soldiers/Throwers, Bloodwitches, Sarkaz Drones):
    # `talentBlackboard.periodic_damage.damage` drains their own HP every second!
    is_self_hp_drain = False
    pd_self_dmg = float(bb_map.get("periodic_damage.damage") or 0.0)
    if (
        pd_self_dmg > 0.0
        and "musqrl" not in eid.lower()
        and (
            any(k in combined_text for k in ("지속적으로", "HP를 잃", "HP가 감소", "체력을 잃"))
            or any(k in eid.lower() for k in ("rager", "rageth", "ltlntc", "dair", "dqger", "mugnfu"))
        )
    ):
        pd_int = max(0.5, float(bb_map.get("periodic_damage.interval") or 1.0))
        e_hp_rec -= pd_self_dmg / pd_int
        is_self_hp_drain = True
    # Self-bleed enemies (e.g. `enemy_1164_bmbmot*` 4-5% max HP/s, `enemy_10014_sgrich*` 500-625 HP/s);
    # excludes `unbalanced_bleed.*` and `crash_bleed.*` which only trigger on shift/crash.
    bleed_hp_r = float(bb_map.get("bleed.hp_ratio") or 0.0)
    bleed_dmg = float(bb_map.get("bleed.damage") or 0.0)
    bleed_int = max(0.5, float(bb_map.get("bleed.interval") or 1.0))
    if bleed_hp_r > 0.0:
        e_hp_rec -= (e_hp * bleed_hp_r) / bleed_int
        is_self_hp_drain = True
    elif bleed_dmg > 0.0:
        e_hp_rec -= bleed_dmg / bleed_int
        is_self_hp_drain = True
    # Mannequin lifetime HP decay (`act43side` enemy_10100_crrol / crrol_2: 2% max HP/s)
    crrol_life_r = float(bb_map.get("mode.enemy_crrol[lifetime].hp_ratio") or 0.0)
    if crrol_life_r > 0.0:
        crrol_life_int = max(0.5, float(bb_map.get("mode.enemy_crrol[lifetime].interval") or 1.0))
        e_hp_rec -= (e_hp * crrol_life_r) / crrol_life_int
        is_self_hp_drain = True
    # Ch.13 Blood Amber (`enemy_1367_dseed`) HP decay & stationary crystal
    if eid.startswith("enemy_1367_dseed"):
        e_spd = 0.0
        if e_hp_rec == 0.0:
            _ds_hr = float(bb_map.get("passive.hp_ratio") or 0.0)
            if _ds_hr > 0.0:
                e_hp_rec = -e_hp * _ds_hr
                is_self_hp_drain = True
    # '각성' (`enemy_1531_bbrain`): stationary boss ('이동 불가')
    if eid.startswith("enemy_1531_bbrain"):
        e_spd = 0.0
    # BB-10 'Amiya' (`enemy_1552_mmamiy`): mark bleeding/chosemode keys and model shadow-rift survival HP decay
    if eid.startswith("enemy_1552_mmamiy"):
        for _mk in ("bleeding.interval", "bleeding.hp_ratio", "chosemode.mode"):
            bb_map.mark(_mk)
        if e_hp_rec == 0.0:
            e_hp_rec = -e_hp * 0.012
            is_self_hp_drain = True
    raw_p_hit = float(_extract_mval(attrs.get("damageHitratePhysical"), 1.0) or 1.0)
    raw_m_hit = float(_extract_mval(attrs.get("damageHitrateMagical"), 1.0) or 1.0)
    raw_evade = max(0.0, float(bb_map.get("evade.prob") or 0.0))
    evade_p = min(0.85, raw_evade) if raw_evade > 0.0 else 0.0
    evade_dur = max(0.0, float(bb_map.get("evade.duration") or 0.0))
    evade_hp_trig = max(0.0, min(1.0, float(bb_map.get("evade.hp_ratio") or 0.0)))
    evade_phys_only = (
        ("물리 회피" in ability_text or "물리 공격을 회피" in ability_text)
        and ("마법 회피" not in ability_text)
        and ("물리 및 마법" not in ability_text)
    )
    evade_only_unblocked = ("저지당하고 있지 않을 때" in ability_text) and evade_p > 0.0
    dodge_disabled_by_status = (
        evade_p > 0.0
        and (
            evade_dur > 0.0
            or ("상태 이상" in ability_text and "무효" in ability_text)
            or evade_phys_only
        )
    )
    phys_hitrate = max(0.10, min(1.0, (raw_p_hit if 0.0 < raw_p_hit <= 1.0 else 1.0) * (1.0 - evade_p)))
    arts_hitrate = max(
        0.10,
        min(1.0, (raw_m_hit if 0.0 < raw_m_hit <= 1.0 else 1.0) * (1.0 if evade_phys_only else (1.0 - evade_p))),
    )

    # Dossoles Holiday Water Erosion (Drown.damage on deepwater / High Tide)
    drown_dps = max(0.0, float(bb_map.get("drown.damage") or 0.0))

    # Darknights Memoir / Hornbeast / Near Light / Burdenbeast / Sleep2Wake dormant sleep
    sleep_vis_dur = max(0.0, float(bb_map.get("sleepbuff.sleep_duration") or 0.0))
    unmov_dur = max(0.0, float(bb_map.get("revive.unmovable_duration") or 0.0))
    winfrz_sleep = max(0.0, float(bb_map.get("sleep.interval") or 0.0))
    sleepwalk_dur = max(0.0, float(bb_map.get("sleepwalking.unmove_duration") or 0.0))
    s2w_warn = float(bb_map.get("sleep2wake.sp_warning") or 0.0)
    s2w_sp = max(1.0, float(bb_map.get("sleep2wake.sp") or 1.0))
    s2w_dur = (s2w_warn / s2w_sp) if s2w_warn > 0.0 else 0.0
    dmg_red_only_dormant = eid.startswith("enemy_10103_mjcppp") or ("sleep2wake.damage_resistance" in bb_map)
    # act41side 'Midpoint' (`enemy_10071_ftprg*`) disguises at spawn while summoning waves until hit / ally enters range
    ftprg_disguise_dur = 0.0
    wake_on_ally_range = False
    if eid.startswith("enemy_10071_ftprg"):
        wake_on_ally_range = True
        for _sp_i in (1, 2, 3):
            _pref = f"spawn_{_sp_i}"
            _st = float(bb_map.get(f"{_pref}.summon_start") or 0.0)
            _iv = float(bb_map.get(f"{_pref}.summon_interval") or 0.0)
            _cnt = int(round(float(bb_map.get(f"{_pref}.summon_cnt") or 0.0)))
            if _st > 0.0 or _cnt > 0:
                ftprg_disguise_dur = max(ftprg_disguise_dur, _st + max(0, _cnt - 1) * _iv)
            for _sub in ("summon_start", "summon_interval", "action_index", "summon_cnt", "branch_id", "enemy_key"):
                bb_map.mark(f"{_pref}.{_sub}")
        if ftprg_disguise_dur <= 0.0:
            ftprg_disguise_dur = 60.0
    dormant_dur = max(
        0.0,
        float(bb_map.get("revive.unmove_duration") or 0.0),
        unmov_dur,
        sleep_vis_dur,
        winfrz_sleep,
        sleepwalk_dur,
        s2w_dur,
        ftprg_disguise_dur,
    )
    wake_on_vision = sleep_vis_dur > 0.0
    dormant_spd_mult = max(
        float(bb_map.get("revive.move_speed") or 1.0),
        float(bb_map.get("wake2sleep.move_speed") or 1.0),
    )
    if dormant_dur <= 0.0 or not (0.5 <= dormant_spd_mult <= 4.0):
        dormant_spd_mult = 1.0
    is_sentinel = float(bb_map.get("warn.hp_ratio") or 0.0) > 0.0 or ("경보를 울려" in ability_text)
    sentinel_atk_buff = 0.0
    sentinel_def_buff = 0.0
    if is_sentinel:
        for sk_s in (merged.get("skills") or []):
            if str(sk_s.get("prefabKey") or "").lower() == "awake":
                s_bb_s = {str(b.get("key") or "").lower(): float(b.get("value") or 0.0) for b in (sk_s.get("blackboard") or [])}
                sentinel_atk_buff = max(sentinel_atk_buff, s_bb_s.get("atk", 0.0))
                sentinel_def_buff = max(sentinel_def_buff, s_bb_s.get("def", 0.0))
        if sentinel_atk_buff <= 0.0 and sentinel_def_buff <= 0.0:
            sentinel_atk_buff, sentinel_def_buff = 0.35, 0.35

    # Devour-blocker enemies (e.g., Sarkaz Rot Eater `enemy_1271_nhkodo`: swallows first blocker, gains +DEF & -move_speed until killed)
    can_devour_blocker = (
        any("devour" in str(sk.get("prefabKey") or "").lower() for sk in (merged.get("skills") or []))
        or ("삼켜버리고" in ability_text)
        or ("삼킨다" in ability_text)
    )
    devour_def_bonus = max(0.0, min(3000.0, float(bb_map.get("stronger.def") or 0.0))) if can_devour_blocker else 0.0
    devour_move_speed_delta = max(-0.85, min(1.0, float(bb_map.get("stronger.move_speed") or 0.0))) if can_devour_blocker else 0.0

    # Block cost: 0 = unblockable (Wraiths, friendly NPCs & lp=0 non-combat hazards), 2 or 3 = heavy multi-block enemies
    _friendly_prefixes = (
        "enemy_3001_upeopl",
        "enemy_3002_ftrtal",
        "enemy_3003_alymot",
        "enemy_3004_speople",
        "enemy_3005_lpeopl",
        "enemy_3006_tersia",
        "enemy_3007_lrssia",
        "enemy_3008_lramiy",
        "enemy_3009_mpprss",
        "enemy_3010_mcreep",
        "enemy_3011_dyegrd",
        "enemy_3012_tjgcb",
        "enemy_3013_tjglb",
        "enemy_3014_wangw",
        "enemy_3015_ubstb",
        "enemy_3016_ubstg",
        "enemy_1313_wdfmr",
        "enemy_10232_aglina",
        "enemy_10021_vtcar",
        "enemy_18001_lhship",
        "enemy_2062_smcar",
        "enemy_7059_xbrokz",
        "enemy_9038_achest",
    )
    _is_friendly_npc = eid.startswith(_friendly_prefixes) or (
        any(
            a.text.startswith(("우호 유닛", "비행 우호 유닛", "友好单位", "飞行友好单位", "友方单位"))
            for a in abilities
        )
        and "초기에는 우호 유닛" not in ability_text
        and "初始为友好单位" not in ability_text
    )
    if _is_friendly_npc:
        not_count = True
        lp_reduce = 0
        e_apply = "NONE"

    _noncombat_explicit_ids = {
        "enemy_1420_lrmm",
        "enemy_1421_lrchld",
        "enemy_1334_ristar",
        "enemy_10092_hlslp",
        "enemy_10092_hlslp_1",
        "enemy_10092_hlslp_2",
        "enemy_10092_hlslp_3",
        "enemy_10111_ymgpck",
        "enemy_10111_ymgpck_2",
        "enemy_1265_durcar",
        "enemy_1343_ltrock",
        "enemy_1343_ltrock_2",
        "enemy_1294_duchns",
        "enemy_1294_duchns_2",
        "enemy_1177_dufrbl_2",
        "enemy_1211_msfsui",
        "enemy_1312_ymillu",
        "enemy_1400_dhtbgj",
        "enemy_1400_dhtbgj_2",
    }
    _is_noncombat_env = (
        eid in _noncombat_explicit_ids
        or eid.startswith("enemy_10091_hlsttu")
        or (
            not_count
            and lp_reduce == 0
            and (
                e_apply == "NONE"
                or "stormaura.damage" in bb_map
                or any(k in ability_text for k in ("공격 불가", "공격할 수 없", "无法被攻击", "永久无敌"))
            )
        )
    )
    if _is_noncombat_env:
        not_count = True
        lp_reduce = 0
    is_untargetable = _is_friendly_npc or _is_noncombat_env

    block_cost = 1
    unblockable_on_creep = "명흔 위에서 저지 불가" in ability_text
    stealth_unblockable_in_dark = eid.startswith("enemy_10109_mjcgst") or (
        "달빛 아래에 있지 않을 시" in ability_text and "저지 불가" in ability_text
    )
    if stealth_unblockable_in_dark:
        is_stealth = False
    latch_onto_ally = eid.startswith("enemy_1399_dhtb")
    _cond_unblk_only = (
        unblockable_on_creep
        or stealth_unblockable_in_dark
        or ("달빛 아래에 있지 않을 시" in ability_text)
        or ("존재할 시 자신은 저지되지 않고" in ability_text)
        or ("일정 시간 동안 저지 불가" in ability_text)
        or ("강제 이동 시" in ability_text and "저지 불가로 변경" in ability_text)
    )
    if is_untargetable:
        block_cost = 0
    elif (not _cond_unblk_only) and any(k in ability_text for k in ("저지 불가", "저지할 수 없", "저지되지 않")):
        block_cost = 0
    elif "저지 가능 수가 3" in ability_text or ("3 이상의" in ability_text and "저지" in ability_text):
        block_cost = 3
    elif "저지 가능 수가 2" in ability_text or ("2 이상의" in ability_text and "저지" in ability_text):
        block_cost = 2

    if multi_target_count == 1:
        m_mt = re.search(
            r"(?:동시에|최대)\s*(?:([2-6])\s*(?:명|개의?\s*목표)|(?:목표|아군|대상|적)\s*([2-6])\s*(?:명|개))",
            ability_text,
        )
        if m_mt:
            multi_target_count = min(5, int(m_mt.group(1) or m_mt.group(2)))

    e_barrier_hp = max(barrier_refresh_hp, float(bb_map.get("shield.dynamic") or 0.0))
    if barrier_aspd_bonus <= 0.0 and float(bb_map.get("shield.attack_speed") or 0.0) > 0.0:
        barrier_aspd_bonus = float(bb_map.get("shield.attack_speed") or 0.0)
    has_black_fog = float(bb_map.get("blackfog.range_radius") or 0.0) > 0.0 or float(bb_map.get("blackfogtriggerp1.hp_ratio") or 0.0) > 0.0
    black_fog_radius = max(0.0, float(bb_map.get("blackfog.range_radius") or 1.8)) if has_black_fog else 0.0
    black_fog_aspd = min(0.0, float(bb_map.get("blackfog.attack_speed") or -50.0)) if has_black_fog else 0.0
    black_fog_dmg_res = max(0.0, min(0.95, float(bb_map.get("blackfog.damage_resistance") or 0.5))) if has_black_fog else 0.0
    if has_black_fog:
        for _bfk in ("blackfog.range_radius", "blackfog.attack_speed", "blackfog.damage_resistance", "blackfogtriggerp1.hp_ratio", "blackfogtriggerp2.hp_ratio"):
            bb_map.mark(_bfk)
    if enemy_shield_stacks == 0 and float(bb_map.get("rechargeshield.shield") or 0.0) >= 1.0:
        enemy_shield_stacks = min(20, int(round(float(bb_map["rechargeshield.shield"]))))
    reflect_scale = max(0.0, min(1.5, float(bb_map.get("rechargeshield.inverse_damage_scale") or 0.0)))
    if reflect_scale <= 0.0 and "반사" in ability_text:
        reflect_scale = 0.25

    # Only interpret `periodic_damage.damage` as an ally-damaging AoE aura when it truly is an aura
    # (NOT self-HP-draining units like Possessed mobs or Musbeast Supply Carriers `musqrl`!)
    has_ally_aura_cue = ("aura.range_radius" in bb_map) or any(
        k in combined_text for k in ("주변 아군", "주변의 아군", "주위 아군", "범위 내 아군")
    )
    aura_dps = (
        max(0.0, float(bb_map.get("periodic_damage.damage") or 0.0))
        if ((not is_self_hp_drain) and "musqrl" not in eid.lower() and has_ally_aura_cue)
        else 0.0
    )
    aura_radius = max(0.0, float(bb_map.get("aura.range_radius") or (1.5 if aura_dps > 0.0 else 0.0)))
    # Patriot Phase 2 & Revive burning aura (`immo_trigger[rage].interval` + `Immo[Rage]` atk_scale=0.0521 -> ~125 True DPS)
    if aura_dps <= 0.0 and "immo_trigger[rage].interval" in bb_map:
        immo_iv = max(0.2, float(bb_map.get("immo_trigger[rage].interval") or 0.8))
        immo_scale = 0.0
        for sk in (merged.get("skills") or []):
            if "immo[rage]" in str(sk.get("prefabKey") or "").lower():
                for sb in sk.get("blackboard") or []:
                    if str(sb.get("key") or "").lower() == "atk_scale":
                        immo_scale = max(immo_scale, float(sb.get("value") or 0.0))
        if immo_scale > 0.0:
            aura_dps = max(40.0, e_atk * (1.0 + phase_revive_atk_bonus) * immo_scale / immo_iv)
        else:
            aura_dps = max(60.0, e_atk * 0.08)
        aura_radius = 1.6
    refraction_res = max(0.0, float(bb_map.get("refracting.magic_resistance") or 0.0))
    grants_blocker_block = float(bb_map.get("buff_to_blocker.block_cnt") or 0.0) > 0.0
    dmg_red_only_unblocked = (
        grants_blocker_block
        or ("저지당하고 있지 않을 시" in ability_text)
        or ("저지당하고 있지 않을 때" in ability_text)
    )
    camera_zone_disables_dr = (
        ("카메라 존 밖의" in ability_text)
        or ("카메라를 마주 보지 못함" in ability_text)
        or eid.startswith("enemy_1568_dirctr")
    )
    camera_zone_freezes = "카메라 존에 있을 시 이동 불가" in ability_text
    dmg_red_requires_gems = eid.startswith("enemy_1558_sgactr") or ("gems.damage_resistance" in bb_map)
    dmg_red_only_after_revive = eid.startswith("enemy_1292_duskld") and ("aura.damage_resistance" in bb_map)
    dmg_red_only_with_barrier = eid.startswith("enemy_10128_fearpj") or eid.startswith("enemy_1545_shpkg")
    if eid.startswith("enemy_10128_fearpj"):
        barrier_refresh_hp = max(barrier_refresh_hp, round(e_hp * 0.10, 1))
        e_barrier_hp = max(e_barrier_hp, barrier_refresh_hp)
    elif eid.startswith("enemy_1545_shpkg"):
        barrier_refresh_hp = max(barrier_refresh_hp, 1200.0)
        e_barrier_hp = max(e_barrier_hp, barrier_refresh_hp)
    elif eid.startswith("enemy_1266_nhapos"):
        _nh_dps = float(bb_map.get("pollutedarea.polluted_damage_low") or 0.0)
        if _nh_dps > 0.0:
            aura_dps = max(aura_dps, max(50.0, _nh_dps))
        else:
            aura_dps = max(aura_dps, 50.0)
        aura_radius = max(aura_radius, float(bb_map.get("pollutedarea.range_radius") or 1.1), 1.1)
    barrel_disables_dr = eid.startswith("enemy_1551_bolicp")
    is_crystal_gem = eid.startswith("enemy_10009_sggem")
    if is_crystal_gem or eid.startswith("enemy_1367_dseed") or eid.startswith("enemy_1370_bmbcar2"):
        block_cost = 0
    dmg_red = min(0.80, max(0.0, float(bb_map.get("weakness.damage_resistance") or 0.0)))
    for bk, bv in bb_map.items():
        if bk.endswith(".damage_resistance") and 0.0 < bv < 0.95:
            cap_dr = 0.90 if dmg_red_only_unblocked else 0.80
            dmg_red = max(dmg_red, min(cap_dr, bv))
            bb_map.mark(bk)
    if (
        not dmg_red_only_unblocked
        and dmg_red > 0.50
        and any(k in ability_text for k in ("무효화", "특정 방향", "방화벽", "휴식 상태"))
    ):
        dmg_red = 0.40
    if (
        not dmg_red_only_unblocked
        and not camera_zone_disables_dr
        and dmg_red > 0.30
        and any(k in ability_text for k in ("실드 방향으로부터", "지휘관의 명령을 받을 시"))
    ):
        dmg_red = 0.30

    death_spawn_enemy_id = (
        bb_str_map.get("deadspawn.enemy_key")
        or bb_str_map.get("deathrattle.enemy_key")
        or bb_str_map.get("boom[ddlamb].enemy_key")
        or bb_str_map.get("boom[tplamb].enemy_key")
        or ""
    )
    death_spawn_cnt = min(
        4,
        max(
            0,
            int(round(float(bb_map.get("deadspawn.cnt") or bb_map.get("deathrattle.cnt") or 0.0))),
        ),
    )
    if death_spawn_cnt == 0 and death_spawn_enemy_id:
        if "boom[ddlamb].enemy_key" in bb_str_map:
            death_spawn_cnt = 1
        else:
            m_dc = re.search(r"([2-4])\s*(?:마리|체|기|개)", ability_text)
            death_spawn_cnt = int(m_dc.group(1)) if m_dc else 1
    death_spawn_consume_on_attack = float(bb_map.get("deadspawn.cnt_add") or 0.0) < 0.0
    carnival_disables_stealth = "광란의 시간이 되면 은신 무효화" in ability_text
    carnival_disables_dr = ("광란의 시간이 되면 무효화" in ability_text) and not carnival_disables_stealth
    p1_immobile = eid.startswith("enemy_1560_cnvlap") or ("제1형태" in ability_text and "이동하지 않음" in ability_text)
    ember_hits = max(0, int(round(float(bb_map.get("revive[trigger].prop_max_hp") or 0.0))))
    ember_duration_sec = max(0.0, float(bb_map.get("revive[trigger].interval") or 10.0)) if ember_hits > 0 else 0.0
    if ember_hits > 0:
        has_revive = False
        is_stealth = False
    self_destruct_on_attack = (
        "접근 시 자폭" in ability_text
        or "접촉 시 자폭" in ability_text
        or (
            "자폭하여" in ability_text
            and not any(k in ability_text for k in ("쓰러질 때", "사망 시", "처치 시", "격파 시"))
        )
    )
    if charge_speed_bonus > 0.0 and charge_atk_scale <= 1.0:
        charge_atk_scale = 1.65

    # Wave g6 P0 event/chapter enemy traits
    # Ch.14 Soul Vortex & Active Originium Storm
    is_soul_vortex = eid == "enemy_1428_lrsoul"
    soul_absorb_max = 0
    soul_absorb_heal_ratio = 0.0
    if eid.startswith(("enemy_1429_lrwzrd", "enemy_1431_lrmzrd")):
        soul_absorb_max = 3
    elif eid.startswith("enemy_1554_lrtsia"):
        soul_absorb_max = 999
        soul_absorb_heal_ratio = 0.05
    elif "영혼의 소용돌이를" in ability_text and "흡수" in ability_text:
        m_sa = re.search(r"최대\s*(\d+)", ability_text)
        soul_absorb_max = int(m_sa.group(1)) if m_sa else 3
        if "회복" in ability_text:
            soul_absorb_heal_ratio = 0.05
    storm_aura_dps = max(0.0, float(bb_map.get("stormaura.damage") or 0.0))
    storm_aura_radius = max(0.0, float(bb_map.get("stormaura.range_radius") or 0.0))
    storm_sp_recover_ratio = float(bb_map.get("stormaura.sp_recover_ratio") or 0.0)
    is_storm_beacon = eid == "enemy_1421_lrchld"
    # Kjerag Avalanche (act46side)
    highland_hit_dmg = max(0.0, float(bb_map.get("hitwall.value") or 0.0))
    highland_hit_strip_def = "고지대에 부딪힐 시 모든 방어력과 마법 저항 상실" in ability_text
    fly_land_wait_sec = max(0.0, float(bb_map.get("wait.wait_duration") or 0.0)) if eid.startswith("enemy_10140_xdbird") or "고지대에 착륙" in ability_text else 0.0
    fly_land_max_cnt = max(0, int(round(float(bb_map.get("land_trigger.land_cnt_max") or 0.0)))) if fly_land_wait_sec > 0.0 else 0
    avalanche_shelter_behind = "눈사태의 영향으로부터 면역" in ability_text
    elk_charge_cd = 0.0
    elk_charge_dur = 0.0
    elk_charge_stun = 0.0
    if eid.startswith("enemy_10144_xdelk") or "각력 대결" in ability_text:
        elk_charge_stun = max(0.0, float(bb_map.get("data.attack@fail_duration") or 5.0))
        elk_charge_cd = 20.0
        elk_charge_dur = 8.0
        for sk_el in (merged.get("skills") or []):
            if str(sk_el.get("prefabKey") or "").lower() == "skill":
                cd_el = float(sk_el.get("cooldown") or 0.0)
                if cd_el > 0.0:
                    elk_charge_cd = cd_el
                for sb_el in (sk_el.get("blackboard") or []):
                    if str(sb_el.get("key") or "").lower() == "duration":
                        elk_charge_dur = max(1.0, float(sb_el.get("value") or 8.0))
    # Ato / Fate (act44side)
    hole_disguise_sec = max(0.0, float(bb_map.get("endhole.duration") or 0.0))
    stun_after_shift_sec = max(0.0, float(bb_map.get("stunafterunbalance.stun") or 0.0))
    _def_desc = float(bb_map.get("defdesc.def") or 0.0)
    shift_breaks_shield_def_pct = min(0.95, max(0.0, abs(_def_desc))) if _def_desc < 0.0 else 0.0
    # Ch.16 Miner Guerrilla block count
    mcreep_block_cnt = max(0, int(round(float(bb_map.get("blockmcreep.block_mcreep_cnt") or 0.0))))
    # Ch.12 Norport civilian / spy
    is_norport_civilian = eid == "enemy_1313_wdfmr"
    civilian_max_cost_gain = max(0.0, float(bb_map.get("civiliantalent.max_cost") or (2.0 if is_norport_civilian else 0.0)))
    is_norport_spy = eid.startswith("enemy_1314_wdnjd")
    spy_first_hit_scale = max(1.0, float(bb_map.get("enhancedattack.atk_scale") or 1.0)) if is_norport_spy else 1.0
    # Carnevale (act38side) snack cart explode on block
    explode_on_block_scale = 0.0
    explode_on_block_ep_ratio = 0.0
    if "저지당하면 폭발" in ability_text or eid.startswith("enemy_10037_cnvpcar"):
        explode_on_block_scale = max(0.5, float(bb_map.get("killed.atk_scale") or 1.0))
        explode_on_block_ep_ratio = max(0.0, float(bb_map.get("killed.ep_damage_ratio") or 0.2))
        death_boom_atk_scale = 0.0  # avoid double-explosion on kill
    # Volcano / Steam (act27side)
    death_pink_steam = (
        eid.startswith(("enemy_1344_ddlamb", "enemy_1345_tplamb", "enemy_1348_rllamb"))
        or "처치당한 곳에 분홍 증기 생성" in ability_text
    )
    first_hit_boom_steam = eid.startswith("enemy_1348_rllamb") or "첫 공격 시 폭발을 일으켜" in ability_text
    # Wave g7 P0/P1 traits: Stultifera Navis creep spread, Laterano enemy ammo/reload, Who is Real yinyang
    spreads_creep_on_death = (
        ("명흔" in ability_text and any(k in ability_text for k in ("생성", "남김", "퍼뜨")))
        or eid.startswith(("enemy_1229_dsreef", "enemy_1230_dsfsh", "enemy_1232_dsmssl"))
    )
    enemy_reload_interval = max(0.0, float(bb_map.get("addbullettrigger.interval") or 0.0))
    _ammo_m = re.search(r"최대\s*탄약\s*[:：]?\s*(\d+)", ability_text)
    enemy_max_ammo = int(_ammo_m.group(1)) if _ammo_m else (1 if enemy_reload_interval > 0.0 else 0)
    enemy_stop_to_reload = (
        "탄약이 없을 시 그 자리에서 장전" in ability_text
        or eid.startswith("enemy_10088_hlsnip")
    )
    if enemy_stop_to_reload and enemy_max_ammo <= 0:
        enemy_max_ammo = 1
    if enemy_stop_to_reload and enemy_reload_interval <= 0.0:
        enemy_reload_interval = 8.0
    _yy_raw = bb_map.get("yinyang.dynamic")
    enemy_yin_yang = int(round(_yy_raw)) if _yy_raw in (0, 1, 0.0, 1.0) else -1
    block_same_yinyang_only = "같은 속성의 아군 유닛만 막을 수 있다" in ability_text

    # Build concise Korean tactical gimmick tags for quick scanning in UI & CLI
    g_tags: list[str] = []
    if splash_radius > 0.0 or aoe_skill_radius > 0.0:
        g_tags.append("광역/스플래시")
    if splash_def_down_pct >= 0.15:
        g_tags.append(f"방깎-{int(round(splash_def_down_pct*100))}%")
    elif def_down_flat >= 5.0:
        g_tags.append(f"방깎-{int(round(def_down_flat))}")
    if enrage_atk_bonus >= 0.2:
        g_tags.append("광폭화")
    if has_sil_ability:
        g_tags.append("침묵가능")
    if is_stealth:
        g_tags.append("은신")
    if has_revive:
        g_tags.append("부활/2페이즈")
    if deals_true:
        g_tags.append("트루딜")
    if deals_arts:
        g_tags.append("마법딜")
    if deals_elem:
        el_kr = {"NERVOUS": "신경손상", "CORROSION": "침식손상", "BURN": "소각손상", "NECROSIS": "쇠약손상"}.get(elem_type, "원소손상")
        g_tags.append(el_kr)
    if cold_duration > 0.0 or freeze_on_death_sec > 0.0:
        g_tags.append("냉기/빙결")
    if is_enemy_healer:
        g_tags.append("적치유")
    if bind_duration > 0.0:
        g_tags.append("속박/채널링")
    if summon_enemy_id:
        g_tags.append("소환")
    if any(k in ability_text for k in ("저지 불가", "저지할 수 없", "저지되지 않", "저지당하면", "뒤로 고속 이동", "통과")):
        g_tags.append("저지회피/돌파")
    if any(k in ability_text for k in ("자폭", "쓰러질 때", "처치 시", "사망 시")) or death_boom_atk_scale > 0.0:
        g_tags.append("사망효과")
    if any(k in ability_text for k in ("보호막", "실드", "대미지 반사", "회피")) or enemy_shield_stacks > 0 or e_barrier_hp > 0.0:
        g_tags.append("방어/보호막")
    if any(k in ability_text for k in ("가속", "돌진", "이동 속도")) or charge_speed_bonus > 0.0:
        g_tags.append("돌진/가속")
    if lp_reduce >= 2:
        g_tags.append(f"목표HP-{lp_reduce}")

    return StageEnemyEntry(
        enemy_id=eid,
        name=e_name,
        description=e_desc,
        level_type=e_type,
        motion=e_motion,
        apply_way=e_apply,
        races=races,
        damage_types=dmg_types,
        life_point_reduce=lp_reduce,
        count=cnt,
        max_hp=e_hp,
        atk=e_atk,
        defense=e_def,
        magic_resistance=min(100.0, max(0.0, e_res)),
        move_speed=e_spd,
        base_attack_time=e_bat,
        mass_level=e_mass,
        range_radius=e_rng,
        stun_immune=stun_imm,
        silence_immune=sil_imm,
        sleep_immune=slp_imm,
        frozen_immune=frz_imm,
        levitate_immune=lev_imm,
        feared_immune=fear_imm,
        disarmed_immune=disarm_imm,
        palsy_immune=palsy_imm,
        ep_resistance=round(ep_res, 1),
        is_stealth=is_stealth,
        deals_arts=deals_arts,
        deals_true_damage=deals_true,
        deals_elemental=deals_elem,
        has_silenceable_ability=has_sil_ability,
        has_phase_revive=has_revive,
        phase_revive_duration=round(phase_revive_duration, 1),
        phase_revive_atk_bonus=round(phase_revive_atk_bonus, 3),
        splash_radius=round(splash_radius, 2),
        splash_def_down_pct=round(splash_def_down_pct, 3),
        enrage_hp_ratio=round(enrage_hp_ratio, 3),
        enrage_atk_bonus=round(enrage_atk_bonus, 3),
        aoe_skill_radius=round(aoe_skill_radius, 2),
        aoe_skill_atk_scale=round(aoe_skill_atk_scale, 3),
        aoe_skill_cooldown=round(aoe_skill_cooldown, 2),
        taunt_level=e_taunt,
        hp_recovery_per_sec=round(e_hp_rec, 1),
        phys_hitrate=round(phys_hitrate, 3),
        arts_hitrate=round(arts_hitrate, 3),
        block_cost=block_cost,
        is_untargetable=is_untargetable,
        unblockable_on_creep=unblockable_on_creep,
        stealth_on_creep=stealth_on_creep,
        stealth_on_polluted=stealth_on_polluted,
        stealth_unblockable_in_dark=stealth_unblockable_in_dark,
        wake_on_ally_range=wake_on_ally_range,
        latch_onto_ally=latch_onto_ally,
        dmg_red_only_dormant=dmg_red_only_dormant,
        camera_zone_disables_dr=camera_zone_disables_dr,
        camera_zone_freezes=camera_zone_freezes,
        dodge_disabled_by_status=dodge_disabled_by_status,
        evade_only_unblocked=evade_only_unblocked,
        evade_duration_sec=round(evade_dur, 1),
        evade_trigger_hp_ratio=round(evade_hp_trig, 3),
        drown_dps=round(drown_dps, 1),
        dormant_duration_sec=round(dormant_dur, 1),
        wake_on_vision=wake_on_vision,
        dormant_awake_speed_mult=round(dormant_spd_mult, 3),
        is_sentinel=is_sentinel,
        sentinel_atk_buff=round(sentinel_atk_buff, 3),
        sentinel_def_buff=round(sentinel_def_buff, 3),
        barrier_hp=round(e_barrier_hp, 1),
        blink_dist=round(blink_dist, 2),
        blink_cooldown=round(blink_cooldown, 1),
        stun_on_hit_sec=round(stun_on_hit_sec, 1),
        stun_skill_cooldown=round(stun_skill_cooldown, 1),
        multi_target_count=multi_target_count,
        death_boom_atk_scale=round(death_boom_atk_scale, 3),
        death_boom_radius=round(death_boom_radius, 2),
        boom_aura=boom_aura,
        takes_one_damage_per_hit=takes_one_damage_per_hit,
        charge_speed_bonus=round(charge_speed_bonus, 2),
        charge_atk_scale=round(charge_atk_scale, 2),
        aura_dps=round(aura_dps, 1),
        aura_radius=round(aura_radius, 2),
        refraction_res=round(refraction_res, 1),
        damage_reduction=round(dmg_red, 3),
        dmg_red_only_unblocked=dmg_red_only_unblocked,
        dmg_red_requires_gems=dmg_red_requires_gems,
        dmg_red_only_after_revive=dmg_red_only_after_revive,
        dmg_red_only_with_barrier=dmg_red_only_with_barrier,
        barrel_disables_dr=barrel_disables_dr,
        is_crystal_gem=is_crystal_gem,
        courage_cd=round(courage_cd, 2),
        courage_init_cd=round(courage_init_cd, 2),
        courage_dur=round(courage_dur, 2),
        courage_aspd=round(courage_aspd, 1),
        courage_ms=round(courage_ms, 2),
        spin_aoe_cd=round(spin_aoe_cd, 2),
        spin_aoe_init_cd=round(spin_aoe_init_cd, 2),
        spin_aoe_dur=round(spin_aoe_dur, 2),
        spin_aoe_scale=round(spin_aoe_scale, 2),
        spin_aoe_radius=round(spin_aoe_radius, 2),
        sky_proj_cd=round(sky_proj_cd, 2),
        sky_proj_init_cd=round(sky_proj_init_cd, 2),
        sky_proj_scale=round(sky_proj_scale, 2),
        grants_blocker_block=grants_blocker_block,
        death_spawn_count=death_spawn_cnt,
        death_spawn_consume_on_attack=death_spawn_consume_on_attack,
        carnival_disables_stealth=carnival_disables_stealth,
        carnival_disables_dr=carnival_disables_dr,
        p1_immobile=p1_immobile,
        ember_hits=ember_hits,
        ember_duration_sec=round(ember_duration_sec, 1),
        self_destruct_on_attack=self_destruct_on_attack,
        is_soul_vortex=is_soul_vortex,
        soul_absorb_max=soul_absorb_max,
        soul_absorb_heal_ratio=round(soul_absorb_heal_ratio, 3),
        storm_aura_dps=round(storm_aura_dps, 1),
        storm_aura_radius=round(storm_aura_radius, 2),
        storm_sp_recover_ratio=round(storm_sp_recover_ratio, 3),
        is_storm_beacon=is_storm_beacon,
        highland_hit_dmg=round(highland_hit_dmg, 1),
        highland_hit_strip_def=highland_hit_strip_def,
        fly_land_wait_sec=round(fly_land_wait_sec, 1),
        fly_land_max_cnt=fly_land_max_cnt,
        avalanche_shelter_behind=avalanche_shelter_behind,
        elk_charge_cd=round(elk_charge_cd, 1),
        elk_charge_dur=round(elk_charge_dur, 1),
        elk_charge_stun=round(elk_charge_stun, 1),
        hole_disguise_sec=round(hole_disguise_sec, 1),
        stun_after_shift_sec=round(stun_after_shift_sec, 1),
        shift_breaks_shield_def_pct=round(shift_breaks_shield_def_pct, 3),
        mcreep_block_cnt=mcreep_block_cnt,
        is_norport_civilian=is_norport_civilian,
        civilian_max_cost_gain=round(civilian_max_cost_gain, 1),
        is_norport_spy=is_norport_spy,
        spy_first_hit_scale=round(spy_first_hit_scale, 2),
        explode_on_block_scale=round(explode_on_block_scale, 3),
        explode_on_block_ep_ratio=round(explode_on_block_ep_ratio, 3),
        death_pink_steam=death_pink_steam,
        first_hit_boom_steam=first_hit_boom_steam,
        spreads_creep_on_death=spreads_creep_on_death,
        enemy_max_ammo=enemy_max_ammo,
        enemy_reload_interval=round(enemy_reload_interval, 2),
        enemy_stop_to_reload=enemy_stop_to_reload,
        yin_yang=enemy_yin_yang,
        block_same_yinyang_only=block_same_yinyang_only,
        has_black_fog=has_black_fog,
        black_fog_radius=round(black_fog_radius, 2),
        black_fog_aspd=round(black_fog_aspd, 1),
        black_fog_dmg_res=round(black_fog_dmg_res, 3),
        barrier_refresh_cd=round(barrier_refresh_cd, 2),
        barrier_aspd_bonus=round(barrier_aspd_bonus, 1),
        attack_speed=round(e_aspd, 1),
        not_count_in_total=not_count,
        elemental_type=elem_type,
        ep_damage_ratio=round(ep_ratio, 3),
        cold_duration=round(cold_duration, 1),
        freeze_on_death_sec=round(freeze_on_death_sec, 1),
        skill_aspd_debuff=round(skill_aspd_debuff, 1),
        skill_aspd_debuff_dur=round(skill_aspd_debuff_dur, 1),
        frozen_target_atk_mult=round(frozen_target_atk_mult, 2),
        is_enemy_healer=is_enemy_healer,
        heal_scale=round(heal_scale, 3),
        heal_radius=round(heal_radius, 2),
        heal_targets=heal_targets,
        heal_cooldown=round(heal_cooldown, 2),
        def_down_flat=round(def_down_flat, 1),
        def_ignore_pct=round(def_ignore_pct, 3),
        res_ignore_flat=round(res_ignore_flat, 1),
        hit_count=hit_count,
        phase1_hit_count=phase1_hit_count,
        aoe_skill_init_cd=round(aoe_skill_init_cd, 2),
        power_skill_atk_scale=round(power_skill_atk_scale, 3),
        power_skill_cooldown=round(power_skill_cooldown, 2),
        power_skill_init_cd=round(power_skill_init_cd, 2),
        power_skill_range=round(power_skill_range, 2),
        power_skill_is_arts=power_skill_is_arts,
        power_skill_is_physical=power_skill_is_physical,
        power_skill_target_mode=power_skill_target_mode,
        dot_skill_dps=round(dot_skill_dps, 1),
        dot_skill_duration=round(dot_skill_duration, 1),
        dot_skill_cooldown=round(dot_skill_cooldown, 2),
        dot_skill_init_cd=round(dot_skill_init_cd, 2),
        dot_skill_burst_dmg=round(dot_skill_burst_dmg, 1),
        phase1_atk_bonus=round(phase1_atk_bonus, 3),
        phase1_def_bonus=round(phase1_def_bonus, 3),
        phase1_res_bonus=round(phase1_res_bonus, 3),
        halfhp_def_bonus=round(halfhp_def_bonus, 3),
        halfhp_res_bonus=round(halfhp_res_bonus, 3),
        phase2_hp_ratio=round(phase2_hp_ratio, 3),
        phase2_def_bonus=round(phase2_def_bonus, 3),
        phase2_def_flat_bonus=round(phase2_def_flat_bonus, 1),
        phase2_res_bonus=round(phase2_res_bonus, 3),
        phase2_aspd_bonus=round(phase2_aspd_bonus, 1),
        phase2_move_speed_bonus=round(phase2_move_speed_bonus, 3),
        phase2_bat_delta=round(phase2_bat_delta, 3),
        phase2_range_radius=round(phase2_range_radius, 2),
        aura_active_during_revive=aura_active_during_revive,
        altar_buff_atk_pct=round(altar_buff_atk_pct, 3),
        altar_buff_aspd=round(altar_buff_aspd, 1),
        altar_buff_move_speed=round(altar_buff_move_speed, 3),
        altar_buff_extra_targets=altar_buff_extra_targets,
        altar_immune_and_arts=altar_immune_and_arts,
        ally_enemy_atk_buff_pct=round(ally_enemy_atk_buff_pct, 3),
        ally_enemy_def_buff_flat=round(ally_enemy_def_buff_flat, 1),
        bind_duration=round(bind_duration, 1),
        bind_cooldown=round(bind_cooldown, 1),
        bind_dps_scale=round(bind_dps_scale, 3),
        bind_range=round(bind_range, 2),
        enemy_shield_stacks=enemy_shield_stacks,
        enemy_shield_cooldown=round(enemy_shield_cooldown, 1),
        reflect_damage_scale=round(reflect_scale, 3),
        death_spawn_enemy_id=death_spawn_enemy_id,
        summon_enemy_id=summon_enemy_id,
        summon_count=summon_count,
        summon_cooldown=round(summon_cooldown, 1),
        summon_init_cd=round(summon_init_cd, 1),
        can_devour_blocker=can_devour_blocker,
        devour_def_bonus=round(devour_def_bonus, 1),
        devour_move_speed_delta=round(devour_move_speed_delta, 3),
        abilities=abilities,
        gimmick_tags=g_tags,
        unhandled_skills=unhandled_skills,
        unhandled_talents=sorted(
            {
                k.split(".", 1)[0]
                for k in (bb_keys - bb_map.consumed - bb_str_map.consumed)
                if k
            }
        )
        + unhandled_passive_skills,
        stub_skills=stub_skills,
    )


def parse_stage_from_level_json(
    stage_meta: dict[str, Any],
    level_json: dict[str, Any],
    enemy_database: dict[str, Any],
    enemy_handbook: dict[str, Any] | None = None,
) -> StageProfile:
    """Parse a raw Arknights level JSON + enemy_database (+ enemy_handbook) into StageProfile."""
    opts = level_json.get("options") or {}
    tile_summary, tile_grid, routes_preview, total_routes, fly_routes = _extract_tiles_and_routes(
        level_json
    )

    # Index stage enemy definitions (base DB + stage overrides)
    db_refs: dict[str, tuple[int, dict[str, Any] | None]] = {}
    for ref in level_json.get("enemyDbRefs") or []:
        eid = str(ref.get("id") or "")
        if eid:
            db_refs[eid] = (int(ref.get("level") or 0), ref.get("overwrittenData"))

    # Count enemy spawns, peak spawn rate, and early rush count across waves
    spawn_counts: dict[str, int] = {}
    peak_rate = 0.0
    early_rush = 0
    elapsed_wave_est = 0.0
    for wave in level_json.get("waves") or []:
        elapsed_wave_est += float(wave.get("preDelay") or 0.0)
        frag_t = elapsed_wave_est
        for frag in wave.get("fragments") or []:
            frag_t += float(frag.get("preDelay") or 0.0)
            for act in frag.get("actions") or []:
                if str(act.get("actionType") or "") != "SPAWN":
                    continue
                if act.get("isUnharmfulAndAlwaysCountAsKilled"):
                    continue
                ekey = str(act.get("key") or "")
                cnt = max(1, int(act.get("count") or 1))
                interval = max(0.5, float(act.get("interval") or 1.0))
                act_pre = float(act.get("preDelay") or 0.0)
                if ekey:
                    spawn_counts[ekey] = spawn_counts.get(ekey, 0) + cnt
                if cnt >= 2:
                    peak_rate = max(peak_rate, 1.0 / interval)
                spawn_start = frag_t + act_pre
                if spawn_start <= 25.0:
                    # Estimate how many enemies from this action spawn within first 25s
                    in_early = min(cnt, 1 + int(max(0.0, 25.0 - spawn_start) / interval))
                    early_rush += in_early

    # Build resolved StageEnemyEntry list (merging enemy_database + enemy_handbook_table)
    hb_enemies: dict[str, Any] = (enemy_handbook or {}).get("enemyData") or {}
    hb_races: dict[str, Any] = (enemy_handbook or {}).get("raceData") or {}

    all_eids = list(dict.fromkeys([*spawn_counts.keys(), *db_refs.keys()]))
    entries: list[StageEnemyEntry] = []
    def_samples: list[float] = []
    res_samples: list[float] = []
    atk_samples: list[float] = []

    total_enemies = elite_cnt = boss_cnt = aerial_cnt = ranged_cnt = 0
    stealth_cnt = arts_cnt = elem_cnt = dual_tank_cnt = light_cnt = 0
    silenceable_cnt = revive_boss_cnt = 0
    elite_total_for_cc = elite_cc_vuln = 0
    max_hp = total_hp = max_def = max_res = max_atk = 0.0

    for eid in all_eids:
        cnt = spawn_counts.get(eid, 0)
        if cnt == 0 and eid not in db_refs:
            continue
        lvl_idx, ov_data = db_refs.get(eid, (0, None))
        entry = _resolve_stage_enemy_entry(
            eid,
            cnt,
            lvl_idx,
            ov_data,
            enemy_database,
            hb_enemies,
            hb_races,
        )
        entries.append(entry)

        if cnt <= 0:
            continue
        e_type = entry.level_type
        e_motion = entry.motion
        e_apply = entry.apply_way
        e_rng = entry.range_radius
        e_def = entry.defense
        e_res = entry.magic_resistance
        e_mass = entry.mass_level
        e_hp = entry.max_hp
        e_atk = entry.atk
        total_enemies += cnt
        if e_type == "ELITE":
            elite_cnt += cnt
        elif e_type == "BOSS":
            boss_cnt += cnt
        if e_motion == "FLY":
            aerial_cnt += cnt
        if e_apply == "RANGED" or e_rng > 1.2:
            ranged_cnt += cnt
        if entry.is_stealth:
            stealth_cnt += cnt
        if entry.deals_arts:
            arts_cnt += cnt
        if entry.deals_elemental:
            elem_cnt += cnt
        if entry.has_silenceable_ability:
            silenceable_cnt += cnt
        if entry.has_phase_revive and e_type in ("BOSS", "ELITE"):
            revive_boss_cnt += cnt
        if e_def >= 800.0 and e_res >= 50.0:
            dual_tank_cnt += cnt
        if e_mass <= 3 and e_motion != "FLY":
            light_cnt += cnt
        if e_type in ("ELITE", "BOSS"):
            elite_total_for_cc += cnt
            if not (entry.stun_immune and entry.frozen_immune and entry.sleep_immune):
                elite_cc_vuln += cnt

        max_hp = max(max_hp, e_hp)
        total_hp += e_hp * cnt
        max_def = max(max_def, e_def)
        max_res = max(max_res, e_res)
        max_atk = max(max_atk, e_atk)
        def_samples.extend([e_def] * min(cnt, 50))
        res_samples.extend([e_res] * min(cnt, 50))
        atk_samples.extend([e_atk] * min(cnt, 50))

    entries.sort(key=lambda x: (0 if x.level_type == "BOSS" else (1 if x.level_type == "ELITE" else 2), -x.max_hp))

    # Resolve exact child enemy entries referenced by death-split / periodic summon skills
    entry_ids = {e.enemy_id for e in entries}
    spawn_pool: dict[str, StageEnemyEntry] = {}
    for ent in entries:
        for child_id in (ent.death_spawn_enemy_id, ent.summon_enemy_id):
            if not child_id or child_id in spawn_pool:
                continue
            if child_id in entry_ids:
                spawn_pool[child_id] = next(x for x in entries if x.enemy_id == child_id)
            elif child_id in enemy_database:
                c_lvl, c_ov = db_refs.get(child_id, (0, None))
                spawn_pool[child_id] = _resolve_stage_enemy_entry(
                    child_id,
                    0,
                    c_lvl,
                    c_ov,
                    enemy_database,
                    hb_enemies,
                    hb_races,
                )

    enemy_summary = StageEnemySummary(
        total_enemies=total_enemies,
        elite_count=elite_cnt,
        boss_count=boss_cnt,
        aerial_count=aerial_cnt,
        ranged_enemy_count=ranged_cnt,
        stealth_count=stealth_cnt,
        arts_enemy_count=arts_cnt,
        elemental_enemy_count=elem_cnt,
        silenceable_enemy_count=silenceable_cnt,
        revive_boss_count=revive_boss_cnt,
        dual_tank_count=dual_tank_cnt,
        light_enemy_count=light_cnt,
        cc_vulnerable_elite_ratio=round(
            elite_cc_vuln / elite_total_for_cc if elite_total_for_cc > 0 else 1.0, 4
        ),
        avg_def=round(float(np.mean(def_samples)), 1) if def_samples else 0.0,
        p90_def=round(float(np.percentile(def_samples, 90)), 1) if def_samples else 0.0,
        max_def=round(max_def, 1),
        avg_res=round(float(np.mean(res_samples)), 1) if res_samples else 0.0,
        p90_res=round(float(np.percentile(res_samples, 90)), 1) if res_samples else 0.0,
        max_res=round(max_res, 1),
        max_hp=round(max_hp, 1),
        total_hp=round(total_hp, 1),
        p90_atk=round(float(np.percentile(atk_samples, 90)), 1) if atk_samples else 0.0,
        max_atk=round(max_atk, 1),
        peak_spawn_rate=round(peak_rate, 3),
        early_rush_count=early_rush,
        entries=entries,
        spawn_pool=spawn_pool,
    )

    # Parse official fixed/predefined story squad (`predefines.characterCards` & `characterInsts`)
    predefined_units: list[StagePredefinedUnit] = []
    pre_raw = level_json.get("predefines") or {}
    if isinstance(pre_raw, dict):
        dir_map = {"RIGHT": 0, "DOWN": 1, "LEFT": 2, "UP": 3}

        def _parse_phase(val: Any) -> int:
            if isinstance(val, int):
                return max(0, min(2, val))
            s = str(val or "PHASE_0").upper()
            if s.endswith("2"):
                return 2
            if s.endswith("1"):
                return 1
            return 0

        def _parse_predef_list(raw_items: Any, *, pre_deployed: bool) -> None:
            if not isinstance(raw_items, list):
                return
            for item in raw_items:
                if not isinstance(item, dict):
                    continue
                inst = item.get("inst") or {}
                cid = str(inst.get("characterKey") or "")
                if not cid or not cid.startswith("char_"):
                    continue
                ph = _parse_phase(inst.get("phase"))
                lv = max(1, int(inst.get("level") or 1))
                sk_raw = item.get("skillIndex")
                sk_slot = max(0, min(3, int(sk_raw) + 1)) if sk_raw is not None and int(sk_raw) >= 0 else 0
                sk_lvl = max(1, min(10, int(item.get("mainSkillLvl") or 1)))
                pot = max(0, min(5, int(inst.get("potentialRank") or 0)))
                fp_raw = max(0, int(inst.get("favorPoint") or 0))
                # In Arknights level_*.json predefines, favorPoint (0..100/200) is ALREADY trust percent;
                # only divide by 100 if a raw favorPoint (>200) is ever encountered.
                if fp_raw <= 0:
                    favor_pct = 0
                elif fp_raw <= 200:
                    favor_pct = min(100, fp_raw)
                else:
                    favor_pct = min(100, int(round(fp_raw / 100.0)))
                eq_id = ""
                eq_lv = 0
                raw_eqs = item.get("uniEquipIds")
                if isinstance(raw_eqs, list):
                    for eq in raw_eqs:
                        if isinstance(eq, dict) and eq.get("key"):
                            lv_cand = max(0, min(3, int(eq.get("level") or 0)))
                            if lv_cand > eq_lv or not eq_id:
                                eq_id = str(eq["key"])
                                eq_lv = lv_cand
                hid = bool(item.get("hidden", False))
                r_top, c_top, d_idx = -1, -1, 0
                if pre_deployed:
                    pos = item.get("position") or {}
                    if isinstance(pos, dict) and "row" in pos and "col" in pos:
                        u_r = int(pos["row"])
                        c_top = int(pos["col"])
                        r_top = max(0, min(tile_summary.rows - 1, (tile_summary.rows - 1) - u_r))
                    d_idx = dir_map.get(str(item.get("direction") or "RIGHT").upper(), 0)
                predefined_units.append(
                    StagePredefinedUnit(
                        char_id=cid,
                        phase=ph,
                        level=lv,
                        skill_slot=sk_slot,
                        main_skill_lvl=sk_lvl,
                        potential_rank=pot,
                        favor_percent=favor_pct,
                        equip_id=eq_id,
                        equip_level=eq_lv,
                        pre_deployed=pre_deployed,
                        row=r_top,
                        col=c_top,
                        direction=d_idx,
                        hidden=hid,
                        alias=str(item.get("alias") or ""),
                    )
                )

        _parse_predef_list(pre_raw.get("characterInsts"), pre_deployed=True)
        _parse_predef_list(pre_raw.get("characterCards"), pre_deployed=False)

    # Parse battlefield gimmick devices (`predefines.tokenInsts` & `tokenCards`)
    predefined_devices = _extract_predefined_devices(level_json, tile_summary.rows)

    has_predef_cards = any(not pu.pre_deployed for pu in predefined_units)
    is_hard_predef_flag = bool(stage_meta.get("isHardPredefined", False))
    # Some event fixed-squad stages (e.g. SE-S-1/2, KR-S-1/2, TW-S-1/2) omit `isPredefined=True` in stage_table
    # despite providing fixed `characterCards` or `isHardPredefined=True`!
    is_predef_flag = bool(stage_meta.get("isPredefined", False)) or is_hard_predef_flag or has_predef_cards
    is_skill_sel_predef = bool(stage_meta.get("isSkillSelectablePredefined", False))

    return StageProfile(
        stage_id=str(stage_meta.get("stageId") or ""),
        code=str(stage_meta.get("code") or stage_meta.get("stageId") or ""),
        name=str(stage_meta.get("name") or ""),
        level_id=str(stage_meta.get("levelId") or ""),
        danger_level=str(stage_meta.get("dangerLevel") or ""),
        character_limit=max(1, int(opts.get("characterLimit") or 8)),
        max_life_point=max(1, int(opts.get("maxLifePoint") or 3)),
        initial_cost=max(0, int(opts.get("initialCost") or 10)),
        max_cost=max(0, int(opts.get("maxCost") or 99)),
        cost_increase_time=max(0.1, float(opts.get("costIncreaseTime") or 1.0)),
        route_count=total_routes,
        fly_route_count=fly_routes,
        is_predefined=is_predef_flag,
        is_hard_predefined=is_hard_predef_flag,
        is_skill_selectable_predefined=is_skill_sel_predef,
        predefined_units=predefined_units,
        predefined_devices=predefined_devices,
        tiles=tile_summary,
        enemies=enemy_summary,
        tile_grid=tile_grid,
        routes_preview=routes_preview,
    )


def map_image_candidates(stage_id: str, level_id: str = "") -> list[str]:
    """Return prioritized PNG filenames in `yuanyan3060/ArknightsGameResource/main/map`."""
    base_sid = stage_id.split("#", 1)[0].strip()
    cands: list[str] = []
    if base_sid:
        cands.append(base_sid)
    if level_id:
        stem = level_id.replace("\\", "/").rsplit("/", 1)[-1]
        if stem.lower().startswith("level_"):
            stem = stem[6:]
        if stem:
            cands.append(stem)

    expanded: list[str] = []
    for name in cands:
        expanded.append(name)
        low = name.lower()
        if low.startswith("easy_sub_"):
            expanded.append("sub_" + name[len("easy_sub_") :])
        elif low.startswith("easy_"):
            expanded.append("main_" + name[len("easy_") :])
        elif low.startswith("tough_"):
            expanded.append("main_" + name[len("tough_") :])
        if "_rep_" in low:
            expanded.append(low.replace("_rep_", "_"))
        if "_perm_" in low:
            expanded.append(low.replace("_perm_", "_"))

    out: list[str] = []
    seen: set[str] = set()
    for name in expanded:
        fname = f"{name.lower()}.png"
        if fname not in seen:
            seen.add(fname)
            out.append(fname)
    return out


STAGE_TYPE_ORDER: dict[str, int] = {
    "MAIN": 0,
    "SUB": 1,
    "DAILY": 2,
    "CAMPAIGN": 3,
    "ACTIVITY": 4,
    "ROGUELIKE": 5,
    "CLIMB_TOWER": 6,
}


class StageRepository:
    """Lazy-loading stage metadata, enemy DB, map image cache, and level JSON parser."""

    def __init__(
        self,
        *,
        data_dir: Path = DATA_DIR,
        lock_file: Path = LOCK_FILE,
        map_cache_dir: Path = MAP_CACHE_DIR,
        server: str | None = None,
    ):
        self.data_dir = data_dir
        self.lock_file = lock_file
        self.map_cache_dir = map_cache_dir
        self.server = server.strip().lower() if server else None
        self._stage_table: dict[str, dict[str, Any]] | None = None
        self._stage_code_index: dict[str, dict[str, Any]] | None = None
        self._stage_name_index: dict[str, dict[str, Any]] | None = None
        self._roguelike_table: RoguelikeTable | None = None
        self._roguelike_checked: bool = False
        self._tile_info: dict[str, dict[str, Any]] | None = None
        self._trap_info: dict[str, tuple[str, str]] | None = None
        self._zone_names: dict[str, str] | None = None
        self._enemy_db: dict[str, Any] | None = None
        self._enemy_handbook: dict[str, Any] | None = None
        self._profile_cache: dict[str, StageProfile] = {}
        self._layout_cache: dict[str, StageMapLayout] = {}
        self._missing_map_keys: set[str] = set()

    def get_roguelike_table(self) -> RoguelikeTable | None:
        """Lazily load official `roguelike_topic_table.json` (IS2~IS6 themes, stages, difficulties, relics)."""
        if not self._roguelike_checked:
            self._roguelike_checked = True
            try:
                rl_path = _fetch_and_cache_gamedata_file(
                    "excel/roguelike_topic_table.json",
                    data_dir=self.data_dir,
                    lock_file=self.lock_file,
                    server=self.server,
                )
                self._roguelike_table = RoguelikeTable.from_file(rl_path)
            except Exception:
                self._roguelike_table = None
        return self._roguelike_table

    def get_roguelike_stage_info(self, stage_id: str) -> RoguelikeStageInfo | None:
        rl = self.get_roguelike_table()
        return rl.get_stage(stage_id) if rl is not None else None

    def get_roguelike_difficulty_mod(
        self,
        stage_id: str,
        grade: int = 0,
    ) -> RoguelikeDifficultyMod | None:
        rl = self.get_roguelike_table()
        if rl is None:
            return None
        info = rl.get_stage(stage_id)
        if info is None:
            return None
        lvl_json = self.load_level_json_for_stage(stage_id) if info.is_elite else None
        return rl.compute_difficulty_mod(
            info.topic_id,
            grade,
            floor=info.floor,
            is_emergency=info.is_elite,
            level_json=lvl_json,
        )

    def _ensure_stage_table(self) -> None:
        if self._stage_table is None:
            st_path = _fetch_and_cache_gamedata_file(
                "excel/stage_table.json",
                data_dir=self.data_dir,
                lock_file=self.lock_file,
                server=self.server,
            )
            raw = json.loads(st_path.read_text(encoding="utf-8"))
            self._stage_table = dict(raw.get("stages") or {})
            raw_ti = raw.get("tileInfo") or {}
            self._tile_info = {
                str(k): {
                    "tileKey": str(v.get("tileKey") or k),
                    "name": clean_rich_text(str(v.get("name") or k)),
                    "description": clean_rich_text(str(v.get("description") or "")),
                    "isFunctional": bool(v.get("isFunctional", False)),
                }
                for k, v in raw_ti.items()
                if isinstance(v, dict)
            }
            # Merge Integrated Strategies (IS2~IS6) playable stages from roguelike_topic_table.json
            rl = self.get_roguelike_table()
            if rl is not None:
                for info in rl.stages():
                    if info.stage_id in self._stage_table:
                        continue
                    tag_parts = [info.theme_short, f"{info.floor}층"]
                    if info.is_elite:
                        tag_parts.append("긴급")
                    if info.is_boss:
                        tag_parts.append("보스")
                    self._stage_table[info.stage_id] = {
                        "stageId": info.stage_id,
                        "code": info.code,
                        "name": info.name,
                        "stageType": "ROGUELIKE",
                        "zoneId": info.zone_id,
                        "levelId": info.level_id,
                        "dangerLevel": " · ".join(tag_parts),
                        "roguelikeTopicId": info.topic_id,
                        "roguelikeFloor": info.floor,
                        "roguelikeIsElite": info.is_elite,
                        "roguelikeIsBoss": info.is_boss,
                    }

    def get_tile_info(self) -> dict[str, dict[str, Any]]:
        """Return official game `tileInfo` dictionary from `stage_table.json`."""
        self._ensure_stage_table()
        return self._tile_info or {}

    def get_trap_info(self) -> dict[str, tuple[str, str]]:
        """Return official Korean `(name, description)` map for all `trap_*` gimmick devices."""
        if self._trap_info is None:
            out: dict[str, tuple[str, str]] = {}
            try:
                ct_path = _fetch_and_cache_gamedata_file(
                    "excel/character_table.json",
                    data_dir=self.data_dir,
                    lock_file=self.lock_file,
                    server=self.server,
                )
                raw = json.loads(ct_path.read_text(encoding="utf-8"))
                for k, v in raw.items():
                    if not isinstance(v, dict):
                        continue
                    ks = str(k)
                    if not (ks.startswith("trap_") or str(v.get("profession") or "") == "TRAP"):
                        continue
                    name = str(v.get("name") or ks).strip()
                    desc = clean_rich_text(str(v.get("description") or "")).strip()
                    out[ks] = (name, desc)
            except Exception:
                pass
            if self.server != "cn":
                cn_ct = self.data_dir / "cn" / "gamedata" / "excel" / "character_table.json"
                if cn_ct.exists():
                    try:
                        cn_raw = json.loads(cn_ct.read_text(encoding="utf-8"))
                        for k, v in cn_raw.items():
                            if not isinstance(v, dict):
                                continue
                            ks = str(k)
                            if ks in out:
                                continue
                            if not (ks.startswith("trap_") or str(v.get("profession") or "") == "TRAP"):
                                continue
                            name = str(v.get("name") or ks).strip()
                            desc = clean_rich_text(str(v.get("description") or "")).strip()
                            out.setdefault(ks, (name, desc))
                    except Exception:
                        pass
            self._trap_info = out
        return self._trap_info

    def get_zone_names(self) -> dict[str, str]:
        """Return official Korean zone/chapter labels from `zone_table.json`."""
        if self._zone_names is None:
            try:
                zt_path = _fetch_and_cache_gamedata_file(
                    "excel/zone_table.json",
                    data_dir=self.data_dir,
                    lock_file=self.lock_file,
                    server=self.server,
                )
                raw = json.loads(zt_path.read_text(encoding="utf-8"))
                zones = raw.get("zones") or {}
                out: dict[str, str] = {}
                for zid, zv in zones.items():
                    if not isinstance(zv, dict):
                        continue
                    f1 = str(zv.get("zoneNameFirst") or "").strip()
                    f2 = str(zv.get("zoneNameSecond") or "").strip()
                    label = f"{f1} · {f2}" if (f1 and f2) else (f2 or f1 or str(zid))
                    out[str(zid)] = label
                self._zone_names = out
            except Exception:
                self._zone_names = {}
            rl = self.get_roguelike_table()
            if rl is not None:
                for topic in rl.topics():
                    self._zone_names[f"roguelike_{topic.topic_id}"] = (
                        f"통합전략 {topic.short_code} · {topic.name}"
                    )
        return self._zone_names

    def _ensure_tables(self) -> None:
        self._ensure_stage_table()
        if self._enemy_db is None:
            edb_path = _fetch_and_cache_gamedata_file(
                "levels/enemydata/enemy_database.json",
                data_dir=self.data_dir,
                lock_file=self.lock_file,
                server=self.server,
            )
            self._enemy_db = json.loads(edb_path.read_text(encoding="utf-8"))
        if self._enemy_handbook is None:
            try:
                hb_path = _fetch_and_cache_gamedata_file(
                    "excel/enemy_handbook_table.json",
                    data_dir=self.data_dir,
                    lock_file=self.lock_file,
                    server=self.server,
                )
                self._enemy_handbook = json.loads(hb_path.read_text(encoding="utf-8"))
            except Exception:
                self._enemy_handbook = {}

    def list_playable_stages(self) -> list[StageListEntry]:
        """Return playable stages (excluding `#f#` challenge & `EASY` story duplicates)."""
        self._ensure_stage_table()
        assert self._stage_table is not None
        entries: list[StageListEntry] = []
        for sid, meta in self._stage_table.items():
            if not meta.get("levelId") or sid.endswith("#f#"):
                continue
            if str(meta.get("diffGroup") or "") == "EASY" or sid.startswith("easy_"):
                continue
            stype = str(meta.get("stageType") or "MAIN")
            if stype == "GUIDE":
                continue
            code = str(meta.get("code") or sid)
            name = str(meta.get("name") or "")
            entries.append(
                StageListEntry(
                    stage_id=sid,
                    code=code,
                    name=name,
                    stage_type=stype,
                    zone_id=str(meta.get("zoneId") or ""),
                    danger_level=str(meta.get("dangerLevel") or ""),
                    level_id=str(meta.get("levelId") or ""),
                )
            )

        def _sort_key(e: StageListEntry) -> tuple[int, int, str]:
            # Put standard `main_` stages ahead of `tough_` (adversity) variants
            sub_rank = 0
            if e.stage_id.startswith("main_"):
                sub_rank = 0
            elif e.stage_id.startswith("sub_"):
                sub_rank = 1
            elif e.stage_id.startswith("hard_"):
                sub_rank = 2
            elif e.stage_id.startswith("tough_"):
                sub_rank = 3
            else:
                sub_rank = 4
            return (STAGE_TYPE_ORDER.get(e.stage_type, 9), sub_rank, e.stage_id)

        entries.sort(key=_sort_key)
        return entries

    def _level_rel_candidates(self, level_id: str) -> list[str]:
        norm = level_id.replace("\\", "/").strip().lower()
        cands = [f"levels/{norm}.json"]
        if "/level_easy_sub_" in norm:
            cands.append(f"levels/{norm.replace('/level_easy_sub_', '/level_sub_')}.json")
        if "/level_easy_" in norm:
            cands.append(f"levels/{norm.replace('/level_easy_', '/level_main_')}.json")
        if "/level_tough_" in norm:
            cands.append(f"levels/{norm.replace('/level_tough_', '/level_main_')}.json")
        return list(dict.fromkeys(cands))

    def is_stage_cached(self, query: str) -> bool:
        """Return True if the stage's level JSON already exists in the local gamedata cache."""
        try:
            meta = self.resolve_stage_meta(query)
        except Exception:
            return False
        level_id = str(meta.get("levelId") or "")
        if not level_id:
            return False
        lock = _load_lock_cached(self.lock_file)
        target_server = (self.server or lock.get("server", "kr")).strip().lower()
        base = self.data_dir / target_server / "gamedata"
        return any((base / rel).exists() for rel in self._level_rel_candidates(level_id))

    def _load_level_json(self, level_id: str) -> dict[str, Any]:
        last_exc: Exception | None = None
        for rel in self._level_rel_candidates(level_id):
            try:
                lvl_path = _fetch_and_cache_gamedata_file(
                    rel, data_dir=self.data_dir, lock_file=self.lock_file, server=self.server
                )
                return json.loads(lvl_path.read_text(encoding="utf-8"))
            except Exception as exc:
                last_exc = exc
                continue
        if last_exc is not None:
            raise last_exc
        raise FileNotFoundError(f"Level JSON not found for levelId='{level_id}'")

    def fetch_map_image(
        self,
        stage_id: str,
        level_id: str = "",
        *,
        force: bool = False,
    ) -> tuple[Path | None, str | None]:
        """Fetch and cache the official stage map PNG from ArknightsGameResource/map."""
        cands = map_image_candidates(stage_id, level_id)
        if not cands:
            return None, None

        self.map_cache_dir.mkdir(parents=True, exist_ok=True)
        cache_key = f"{stage_id}|{level_id}"
        if not force:
            for fname in cands:
                local = self.map_cache_dir / fname
                if local.exists() and local.stat().st_size > 100:
                    return local, f"{MAP_IMAGE_BASE_URL}/{fname}"
            if cache_key in self._missing_map_keys:
                return None, None
        else:
            self._missing_map_keys.discard(cache_key)

        for fname in cands:
            url = f"{MAP_IMAGE_BASE_URL}/{fname}"
            try:
                resp = requests.get(url, timeout=15)
            except requests.RequestException:
                continue
            if resp.status_code == 200 and resp.content.startswith(b"\x89PNG"):
                local = self.map_cache_dir / fname
                local.write_bytes(resp.content)
                return local, url
        self._missing_map_keys.add(cache_key)
        return None, None

    def _ensure_stage_lookup_indexes(self) -> None:
        self._ensure_stage_table()
        if self._stage_code_index is not None and self._stage_name_index is not None:
            return
        assert self._stage_table is not None
        code_buckets: dict[str, list[dict[str, Any]]] = {}
        name_index: dict[str, dict[str, Any]] = {}
        for v in self._stage_table.values():
            if not v.get("levelId"):
                continue
            sid = str(v.get("stageId") or "")
            if not sid.endswith("#f#"):
                code_low = str(v.get("code") or "").lower()
                if code_low:
                    code_buckets.setdefault(code_low, []).append(v)
            name_low = str(v.get("name") or "").lower()
            if name_low and name_low not in name_index:
                name_index[name_low] = v
        code_index: dict[str, dict[str, Any]] = {}
        for code_low, bucket in code_buckets.items():
            bucket.sort(
                key=lambda v: (
                    0 if str(v.get("stageId", "")).startswith(("main_", "hard_", "tr_")) else 1,
                    str(v.get("stageId", "")),
                )
            )
            code_index[code_low] = bucket[0]
        self._stage_code_index = code_index
        self._stage_name_index = name_index

    def resolve_stage_meta(self, query: str) -> dict[str, Any]:
        """Resolve a stage by code (`7-18`, `1-7`, `JT8-3`), stageId (`main_07-16`), or name."""
        self._ensure_stage_lookup_indexes()
        assert self._stage_table is not None
        assert self._stage_code_index is not None
        assert self._stage_name_index is not None
        q = query.strip()
        if not q:
            raise LookupError("스테이지 코드 또는 ID를 입력하세요.")
        if q in self._stage_table:
            return self._stage_table[q]

        q_low = q.lower()
        hit = self._stage_code_index.get(q_low)
        if hit is not None:
            return hit
        hit = self._stage_name_index.get(q_low)
        if hit is not None:
            return hit

        raise LookupError(f"스테이지를 찾을 수 없습니다: '{query}'")

    def load_level_json_for_stage(self, query: str) -> dict[str, Any] | None:
        """Return the raw cached `level_*.json` dict for a stage (for wave/route simulation)."""
        try:
            meta = self.resolve_stage_meta(query)
            level_id = str(meta.get("levelId") or "")
            if not level_id:
                return None
            return self._load_level_json(level_id)
        except Exception:
            return None

    def load_stage(
        self,
        query: str,
        *,
        roguelike_grade: int | None = None,
    ) -> StageProfile:
        """Load (fetching and caching level JSON on demand) and parse a StageProfile.

        For Integrated Strategies (`ROGUELIKE`) stages, applies official Emergency (`FOUR_STAR`)
        runes and optional Ascension (`roguelike_grade=0..18`) cumulative enemy stat scaling.
        """
        meta = self.resolve_stage_meta(query)
        self._ensure_tables()
        sid = str(meta["stageId"])
        is_rl = str(meta.get("stageType") or "") == "ROGUELIKE"
        eff_grade = max(0, int(roguelike_grade or 0)) if is_rl else 0
        cache_key = f"{sid}@N{eff_grade}" if (is_rl and eff_grade > 0) else sid
        if cache_key in self._profile_cache:
            return self._profile_cache[cache_key]

        level_id = str(meta.get("levelId") or "")
        if not level_id:
            raise ValueError(f"Stage '{sid}' has no levelId.")
        level_json = self._load_level_json(level_id)
        assert self._enemy_db is not None
        profile = parse_stage_from_level_json(
            meta, level_json, self._enemy_db, enemy_handbook=self._enemy_handbook
        )
        if is_rl:
            rl = self.get_roguelike_table()
            rl_info = rl.get_stage(sid) if rl is not None else None
            if rl is not None and rl_info is not None:
                mod = rl.compute_difficulty_mod(
                    rl_info.topic_id,
                    eff_grade,
                    floor=rl_info.floor,
                    is_emergency=rl_info.is_elite,
                    level_json=level_json,
                )
                profile = apply_roguelike_scaling_to_profile(profile, mod, stage_info=rl_info)
        self._profile_cache[cache_key] = profile
        self._layout_cache[sid] = profile.to_map_layout()
        return profile

    def load_stage_layout(
        self,
        stage_id: str,
        *,
        level_id: str = "",
        code: str = "",
        name: str = "",
    ) -> StageMapLayout:
        """Fast layout-only loader (fetches only `level_*.json`, skips 16 MB enemy DB)."""
        if stage_id in self._layout_cache:
            return self._layout_cache[stage_id]
        if stage_id in self._profile_cache:
            lay = self._profile_cache[stage_id].to_map_layout()
            self._layout_cache[stage_id] = lay
            return lay

        if not level_id:
            self._ensure_stage_table()
            assert self._stage_table is not None
            meta = self._stage_table.get(stage_id) or {}
            level_id = str(meta.get("levelId") or "")
            code = code or str(meta.get("code") or stage_id)
            name = name or str(meta.get("name") or "")
        if not level_id:
            raise ValueError(f"Stage '{stage_id}' has no levelId.")

        level_json = self._load_level_json(level_id)
        layout = parse_stage_layout_from_level_json(
            {"stageId": stage_id, "code": code or stage_id, "name": name},
            level_json,
        )
        self._layout_cache[stage_id] = layout
        return layout
