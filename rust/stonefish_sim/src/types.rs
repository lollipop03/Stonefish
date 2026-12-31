use std::sync::Arc;
use pyo3::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const BLOCK_ENGAGE_RADIUS: f64 = 0.55;
pub const BLOCK_STOP_OFFSET: f64 = 0.55;
pub const SHIFT_FRICTION_ACCEL: f64 = 4.905;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "UPPERCASE")]
pub enum DamageType {
    #[default]
    Physical,
    Arts,
    True,
    Heal,
}

impl DamageType {
    pub fn from_str_opt(s: Option<&str>) -> Self {
        match s.unwrap_or("PHYSICAL") {
            "ARTS" => Self::Arts,
            "TRUE" => Self::True,
            "HEAL" => Self::Heal,
            _ => Self::Physical,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "UPPERCASE")]
pub enum ElemType {
    #[default]
    None,
    Nervous,
    Corrosion,
    Burn,
    Necrosis,
}

impl ElemType {
    pub fn from_str_opt(s: Option<&str>) -> Self {
        match s.unwrap_or("NONE") {
            "NERVOUS" => Self::Nervous,
            "CORROSION" => Self::Corrosion,
            "BURN" => Self::Burn,
            "NECROSIS" => Self::Necrosis,
            _ => Self::None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "UPPERCASE")]
pub enum MotionMode {
    #[default]
    Walk,
    Fly,
}

impl MotionMode {
    pub fn from_str_opt(s: Option<&str>) -> Self {
        if s == Some("FLY") { Self::Fly } else { Self::Walk }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "UPPERCASE")]
pub enum ApplyWay {
    #[default]
    Melee,
    Ranged,
    All,
    None,
}

impl ApplyWay {
    pub fn from_str_opt(s: Option<&str>) -> Self {
        match s.unwrap_or("MELEE") {
            "RANGED" => Self::Ranged,
            "ALL" => Self::All,
            "NONE" => Self::None,
            _ => Self::Melee,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "UPPERCASE")]
pub enum LevelType {
    #[default]
    Normal,
    Elite,
    Boss,
}

impl LevelType {
    pub fn from_str_opt(s: Option<&str>) -> Self {
        match s.unwrap_or("NORMAL") {
            "ELITE" => Self::Elite,
            "BOSS" => Self::Boss,
            _ => Self::Normal,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "UPPERCASE")]
pub enum BuildableType {
    #[default]
    None,
    Melee,
    Ranged,
    All,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SpType {
    #[default]
    IncreaseWithTime,
    IncreaseWhenAttack,
    IncreaseWhenTakenDamage,
}

impl SpType {
    pub fn from_str_opt(s: Option<&str>) -> Self {
        match s.unwrap_or("INCREASE_WITH_TIME") {
            "INCREASE_WHEN_ATTACK" => Self::IncreaseWhenAttack,
            "INCREASE_WHEN_TAKEN_DAMAGE" => Self::IncreaseWhenTakenDamage,
            _ => Self::IncreaseWithTime,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum RetreatPolicy {
    #[default]
    Auto,
    Keep,
    SwapOut,
    AfterSkill,
    LaneClear,
}

impl RetreatPolicy {
    pub fn from_str_opt(s: Option<&str>) -> Self {
        match s.unwrap_or("auto") {
            "keep" => Self::Keep,
            "swap_out" => Self::SwapOut,
            "after_skill" => Self::AfterSkill,
            "lane_clear" => Self::LaneClear,
            _ => Self::Auto,
        }
    }

    #[inline]
    pub fn from_id(id: u8) -> Self {
        match id {
            1 => Self::Keep,
            2 => Self::SwapOut,
            3 => Self::AfterSkill,
            4 => Self::LaneClear,
            _ => Self::Auto,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SkillTiming {
    #[default]
    Auto,
    Immediate,
    SaveHighThreat,
    SaveEmergency,
    WaitBossP2,
}

impl SkillTiming {
    pub fn from_str_opt(s: Option<&str>) -> Self {
        match s.unwrap_or("auto") {
            "immediate" => Self::Immediate,
            "save_high_threat" => Self::SaveHighThreat,
            "save_emergency" => Self::SaveEmergency,
            "wait_boss_p2" => Self::WaitBossP2,
            _ => Self::Auto,
        }
    }

    #[inline]
    pub fn from_id(id: u8) -> Self {
        match id {
            1 => Self::Immediate,
            2 => Self::SaveHighThreat,
            3 => Self::SaveEmergency,
            4 => Self::WaitBossP2,
            _ => Self::Auto,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ShiftMode {
    #[default]
    None,
    Push,
    PushRadial,
    Pull,
}

impl ShiftMode {
    pub fn from_str_opt(s: Option<&str>) -> Self {
        match s.unwrap_or("NONE") {
            "PUSH" => Self::Push,
            "PUSH_RADIAL" => Self::PushRadial,
            "PULL" => Self::Pull,
            _ => Self::None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SkillType {
    #[default]
    Manual,
    Auto,
    Passive,
}

impl SkillType {
    pub fn from_str_opt(s: Option<&str>) -> Self {
        match s.unwrap_or("MANUAL") {
            "AUTO" => Self::Auto,
            "PASSIVE" => Self::Passive,
            _ => Self::Manual,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum PowerTargetMode {
    #[default]
    Aggro,
    FarthestRanged,
}

impl PowerTargetMode {
    pub fn from_str_opt(s: Option<&str>) -> Self {
        if s == Some("farthest_ranged") {
            Self::FarthestRanged
        } else {
            Self::Aggro
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum DeviceKind {
    #[default]
    Other,
    OriginiumAltar,
    Ballista,
    Mine,
    Bomb,
    Gramophone,
    LondiniumCannon,
    Blizzard,
    Electric,
    Crate,
    Pillar,
    Supply,
    GravityCtrl,
    Shelter,
    Camera,
    NpcTurret,
    Fireworks,
    SaintsHand,
    Garage,
    Turngear,
    BridgeRepair,
    Waterproof,
    AvalancheTrig,
    AvalancheLock,
    AvalancheShield,
    AvalancheStatue,
    AvalanchePlat,
    Valve,
    TerrainDmgCtrl,
    LrCtrl,
    LrCore,
    SteamFountain,
    SteamBottle,
    FateLauncher,
    FateBumper,
    SleepStatue,
    SleepHealer,
    SleepCtrl,
    MinerTunnel,
    PolluteFacility,
    NeonLamp,
    CreepCtrl,
    CandleLamp,
    MagicStart,
    MagicTurn,
    MagicCircle,
    Canoe,
    WaterCannon,
    YinyangInverter,
    PrtsWeak,
    IceCrystal,
    TideCtrl,
    Rubble,
    Sandstorm,
    Reinforce,
    NpcShieldguard,
    FountainBasin,
    AudioCondtr,
    PortalEntry,
    PortalExit,
    Barrel,
    PrismRay,
    PrismLink,
    BabelBallista,
    MujicaShadow,
    ForestTree,
    StageProp,
    PrintType,
    BloodAltar,
    BombOutset,
    WaterPump,
    AllerdaleGuard,
    MonasteryStatue,
    SeaShell,
    VendettaCtrl,
    ArsenalPlatform,
    AntiDrone,
    PowerArmor,
    StageObject,
    Flint,
    ExplosiveCharge,
    SpBattery,
    OriginiumBarrel,
    FlashBomb,
    Peon,
    CarvingKnife,
    CommandTerminal,
    PrisonDevice,
    OriginiumBomb,
    FlameTower,
    CookingPot,
    EnemyFlameTower,
    TianzhuPillar,
    MireCtrl,
    Rockfall,
    AirSupport,
    CorrodedTree,
    GelatoStop,
    GiantMushroom,
    RouteBeacon,
    ZinogreCharge,
    FirstAidBell,
    BlazeCannon,
    AirflowBlower,
    WasteHeatVent,
    EmergencyHeater,
    StealthDetector,
    EmpDevice,
    FriendAltar,
    FriendFrost,
    SlashCard,
    BloodThrone,
    TorrentGun,
    AirBomb,
}

#[inline]
fn jf(v: &Value, k: &str, def: f64) -> f64 {
    v.get(k).and_then(Value::as_f64).unwrap_or(def)
}
#[inline]
fn ji(v: &Value, k: &str, def: i32) -> i32 {
    v.get(k).and_then(Value::as_i64).map_or(def, |x| x as i32)
}
#[inline]
fn ju(v: &Value, k: &str, def: usize) -> usize {
    v.get(k).and_then(Value::as_u64).map_or(def, |x| x as usize)
}
#[inline]
fn jb(v: &Value, k: &str, def: bool) -> bool {
    v.get(k).and_then(Value::as_bool).unwrap_or(def)
}
#[inline]
fn js(v: &Value, k: &str) -> String {
    v.get(k).and_then(Value::as_str).unwrap_or("").to_string()
}

#[inline]
fn default_one_f64() -> f64 {
    1.0
}

#[inline]
fn default_neg_one_i32() -> i32 {
    -1
}

fn default_true_bool() -> bool {
    true
}

#[derive(Clone, Debug, Deserialize)]
pub struct TileCellSpec {
    pub row: i32,
    pub col: i32,
    pub buildable: BuildableType,
    pub is_highland: bool,
    #[serde(default)]
    pub yin_yang: Option<u8>,
    pub is_fly_only: bool,
    #[serde(default)]
    pub is_ground_walkable: Option<bool>,
    pub is_wall: bool,
    pub is_hole: bool,
    #[serde(default)]
    pub is_endpoint: bool,
    #[serde(default)]
    pub is_start: bool,
    #[serde(default)]
    pub is_creep: bool,
    #[serde(default)]
    pub creep_init: bool,
    #[serde(default)]
    pub creep_spread_cd: f64,
    #[serde(default)]
    pub is_yinyang_switch: bool,
    #[serde(default)]
    pub is_character_tile: bool,
    #[serde(default)]
    pub is_deepwater: bool,
    pub is_ice: bool,
    #[serde(default)]
    pub is_passable_wall: bool,
    #[serde(default)]
    pub is_stairs: bool,
    #[serde(default)]
    pub is_polluted_farm: bool,
    #[serde(default)]
    pub is_broken_woodrd: bool,
    #[serde(default)]
    pub tile_slow_pct: f64,
    #[serde(default)]
    pub quicksand_sink_sec: f64,
    #[serde(default)]
    pub is_ristar_road: bool,
    #[serde(default)]
    pub is_cnvfuse: bool,
    #[serde(default = "default_neg_one_i32")]
    pub cnvfuse_idx: i32,
    #[serde(default)]
    pub is_bnspck_road: bool,
    #[serde(default)]
    pub is_sleep_tile: bool,
    #[serde(default)]
    pub is_fountain_tile: bool,
    #[serde(default = "default_neg_one_i32")]
    pub gravity_btn_dir: i32,
    #[serde(default)]
    pub gravity_btn_block: i32,
    pub is_forbidden: bool,
    pub danger_threat: f64,
    #[serde(default = "default_one_f64")]
    pub tile_def_mult: f64,
    #[serde(default)]
    pub tile_regen_hps: f64,
    #[serde(default)]
    pub tile_regen_pct_per_sec: f64,
    #[serde(default)]
    pub tile_hazard_dps: f64,
    #[serde(default)]
    pub tile_volcano_dmg: f64,
    #[serde(default)]
    pub tile_volcano_cd: f64,
    #[serde(default)]
    pub tile_aspd_bonus: f64,
    #[serde(default = "default_one_f64")]
    pub tile_atk_mult: f64,
    #[serde(default = "default_one_f64")]
    pub tile_air_atk_mult: f64,
    #[serde(default)]
    pub tile_camouflage: bool,
    #[serde(default)]
    pub tile_force_bonus: i32,
}

#[derive(Clone, Debug, Deserialize)]
pub struct RouteStepSpec {
    pub col: f64,
    pub row: f64,
    pub wait_sec: f64,
    pub teleport_jump: bool,
    pub wait_until_play_time: f64,
    #[serde(default)]
    pub is_checkpoint: bool,
}

#[derive(Clone, Debug, Deserialize)]
pub struct RouteSpec {
    pub route_index: i32,
    pub motion: MotionMode,
    pub steps: Vec<RouteStepSpec>,
    pub cum_dist_from_end: Vec<f64>,
    #[serde(default = "default_true_bool")]
    pub ends_at_defense_goal: bool,
}

#[derive(Clone, Debug, Deserialize)]
pub struct WaveSpec {
    pub wave_idx: i32,
    pub pre_delay: f64,
    pub post_delay: f64,
    pub max_wait_sec: f64,
}

#[derive(Clone, Debug, Deserialize)]
pub struct SpawnEventSpec {
    pub spawn_time: f64,
    pub enemy_spec_idx: usize,
    pub route_idx: usize,
    pub wave_idx: i32,
    pub rel_spawn_time: f64,
}

#[derive(Clone, Debug, Deserialize)]
pub struct BranchSpawnGroup {
    pub key: String,
    pub spawns: Vec<SpawnEventSpec>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct DeviceSpec {
    pub kind: DeviceKind,
    pub device_id: String,
    pub alias: String,
    pub row: i32,
    pub col: i32,
    pub direction: i32,
    pub level: i32,
    pub active: bool,
    pub unlock_at_sec: f64,
    #[serde(default = "default_neg_one_i32")]
    pub unlock_wave_idx: i32,
    #[serde(default)]
    pub unlock_rel_sec: f64,
    pub init_cd: f64,
    pub value: f64,
    pub duration: f64,
    #[serde(default = "default_one_f64")]
    pub init_hp_ratio: f64,
    pub is_card: bool,
    pub initial_cnt: i32,
}

#[derive(Clone, Debug, Deserialize)]
pub struct BoomAura {
    pub prefab_key: String,
    pub trigger_radius: f64,
    pub pair_radius: f64,
    pub yin_yang: Option<u8>,
    pub normal: [f64; 3],
    pub strong: [f64; 3],
    pub delay_sec: f64,
}

#[derive(Clone, Debug, Default)]
pub struct EnemySpec {
    pub enemy_id: String,
    pub name: String,
    pub level_type: LevelType,
    pub motion: MotionMode,
    pub apply_way: ApplyWay,
    pub is_infected_creature: bool,
    pub races: Vec<String>,
    pub has_physic_dmg_type: bool,
    pub only_heal_dmg_type: bool,
    pub life_point_reduce: i32,
    pub max_hp: f64,
    pub atk: f64,
    pub defense: f64,
    pub magic_resistance: f64,
    pub move_speed: f64,
    pub base_attack_time: f64,
    pub attack_speed: f64,
    pub mass_level: i32,
    pub range_radius: f64,
    pub stun_immune: bool,
    pub silence_immune: bool,
    pub sleep_immune: bool,
    pub frozen_immune: bool,
    pub levitate_immune: bool,
    pub feared_immune: bool,
    pub ep_resistance: f64,
    pub is_stealth: bool,
    pub deals_arts: bool,
    pub deals_true_damage: bool,
    pub has_silenceable_ability: bool,
    pub has_phase_revive: bool,
    pub phase_revive_duration: f64,
    pub phase_revive_atk_bonus: f64,
    pub splash_radius: f64,
    pub splash_def_down_pct: f64,
    pub enrage_hp_ratio: f64,
    pub enrage_atk_bonus: f64,
    pub aoe_skill_radius: f64,
    pub aoe_skill_atk_scale: f64,
    pub aoe_skill_cooldown: f64,
    pub aoe_skill_init_cd: f64,
    pub taunt_level: i32,
    pub hp_recovery_per_sec: f64,
    pub phys_hitrate: f64,
    pub arts_hitrate: f64,
    pub block_cost: i32,
    pub is_untargetable: bool,
    pub unblockable_on_creep: bool,
    pub stealth_on_creep: bool,
    pub stealth_on_polluted: bool,
    pub stealth_unblockable_in_dark: bool,
    pub wake_on_ally_range: bool,
    pub latch_onto_ally: bool,
    pub dmg_red_only_dormant: bool,
    pub camera_zone_disables_dr: bool,
    pub camera_zone_freezes: bool,
    pub dodge_disabled_by_status: bool,
    pub evade_only_unblocked: bool,
    pub evade_duration_sec: f64,
    pub evade_trigger_hp_ratio: f64,
    pub drown_dps: f64,
    pub dormant_duration_sec: f64,
    pub wake_on_vision: bool,
    pub dormant_awake_speed_mult: f64,
    pub is_sentinel: bool,
    pub sentinel_atk_buff: f64,
    pub sentinel_def_buff: f64,
    pub barrier_hp: f64,
    pub blink_dist: f64,
    pub blink_cooldown: f64,
    pub stun_on_hit_sec: f64,
    pub stun_skill_cooldown: f64,
    pub multi_target_count: i32,
    pub death_boom_atk_scale: f64,
    pub death_boom_radius: f64,
    pub boom_aura: Option<Box<BoomAura>>,
    pub takes_one_damage_per_hit: bool,
    pub charge_speed_bonus: f64,
    pub charge_atk_scale: f64,
    pub aura_dps: f64,
    pub aura_radius: f64,
    pub aura_active_during_revive: bool,
    pub refraction_res: f64,
    pub damage_reduction: f64,
    pub dmg_red_only_unblocked: bool,
    pub dmg_red_requires_gems: bool,
    pub dmg_red_only_after_revive: bool,
    pub dmg_red_only_with_barrier: bool,
    pub barrel_disables_dr: bool,
    pub is_crystal_gem: bool,
    pub courage_cd: f64,
    pub courage_init_cd: f64,
    pub courage_dur: f64,
    pub courage_aspd: f64,
    pub courage_ms: f64,
    pub spin_aoe_cd: f64,
    pub spin_aoe_init_cd: f64,
    pub spin_aoe_dur: f64,
    pub spin_aoe_scale: f64,
    pub spin_aoe_radius: f64,
    pub sky_proj_cd: f64,
    pub sky_proj_init_cd: f64,
    pub sky_proj_scale: f64,
    pub grants_blocker_block: bool,
    pub death_spawn_count: i32,
    pub death_spawn_consume_on_attack: bool,
    pub carnival_disables_stealth: bool,
    pub carnival_disables_dr: bool,
    pub p1_immobile: bool,
    pub ember_hits: i32,
    pub ember_duration_sec: f64,
    pub self_destruct_on_attack: bool,
    pub is_soul_vortex: bool,
    pub soul_absorb_max: i32,
    pub soul_absorb_heal_ratio: f64,
    pub storm_aura_dps: f64,
    pub storm_aura_radius: f64,
    pub storm_sp_recover_ratio: f64,
    pub is_storm_beacon: bool,
    pub highland_hit_dmg: f64,
    pub highland_hit_strip_def: bool,
    pub fly_land_wait_sec: f64,
    pub fly_land_max_cnt: i32,
    pub avalanche_shelter_behind: bool,
    pub elk_charge_cd: f64,
    pub elk_charge_dur: f64,
    pub elk_charge_stun: f64,
    pub hole_disguise_sec: f64,
    pub stun_after_shift_sec: f64,
    pub shift_breaks_shield_def_pct: f64,
    pub mcreep_block_cnt: i32,
    pub is_norport_civilian: bool,
    pub civilian_max_cost_gain: f64,
    pub is_norport_spy: bool,
    pub spy_first_hit_scale: f64,
    pub explode_on_block_scale: f64,
    pub explode_on_block_ep_ratio: f64,
    pub death_pink_steam: bool,
    pub first_hit_boom_steam: bool,
    pub spreads_creep_on_death: bool,
    pub enemy_max_ammo: i32,
    pub enemy_reload_interval: f64,
    pub enemy_stop_to_reload: bool,
    pub yin_yang: i32,
    pub block_same_yinyang_only: bool,
    pub has_black_fog: bool,
    pub black_fog_radius: f64,
    pub black_fog_aspd: f64,
    pub black_fog_dmg_res: f64,
    pub barrier_refresh_cd: f64,
    pub barrier_aspd_bonus: f64,
    pub death_spawn_spec_idx: Option<usize>,
    pub not_count_in_total: bool,
    pub elemental_type: ElemType,
    pub ep_damage_ratio: f64,
    pub cold_duration: f64,
    pub freeze_on_death_sec: f64,
    pub skill_aspd_debuff: f64,
    pub skill_aspd_debuff_dur: f64,
    pub frozen_target_atk_mult: f64,
    pub is_enemy_healer: bool,
    pub heal_scale: f64,
    pub heal_radius: f64,
    pub heal_targets: i32,
    pub heal_cooldown: f64,
    pub def_down_flat: f64,
    pub def_ignore_pct: f64,
    pub res_ignore_flat: f64,
    pub hit_count: i32,
    pub phase1_hit_count: i32,
    pub power_skill_atk_scale: f64,
    pub power_skill_cooldown: f64,
    pub power_skill_init_cd: f64,
    pub power_skill_range: f64,
    pub power_skill_is_arts: bool,
    pub power_skill_is_physical: bool,
    pub power_skill_target_mode: PowerTargetMode,
    pub dot_skill_dps: f64,
    pub dot_skill_duration: f64,
    pub dot_skill_cooldown: f64,
    pub dot_skill_init_cd: f64,
    pub dot_skill_burst_dmg: f64,
    pub phase1_atk_bonus: f64,
    pub phase1_def_bonus: f64,
    pub phase1_res_bonus: f64,
    pub halfhp_def_bonus: f64,
    pub halfhp_res_bonus: f64,
    pub phase2_hp_ratio: f64,
    pub phase2_def_bonus: f64,
    pub phase2_def_flat_bonus: f64,
    pub phase2_res_bonus: f64,
    pub phase2_aspd_bonus: f64,
    pub phase2_move_speed_bonus: f64,
    pub phase2_bat_delta: f64,
    pub phase2_range_radius: f64,
    pub altar_buff_atk_pct: f64,
    pub altar_buff_aspd: f64,
    pub altar_buff_move_speed: f64,
    pub altar_buff_extra_targets: i32,
    pub altar_immune_and_arts: bool,
    pub ally_enemy_atk_buff_pct: f64,
    pub ally_enemy_def_buff_flat: f64,
    pub bind_duration: f64,
    pub bind_cooldown: f64,
    pub bind_dps_scale: f64,
    pub bind_range: f64,
    pub enemy_shield_stacks: i32,
    pub enemy_shield_cooldown: f64,
    pub reflect_damage_scale: f64,
    pub summon_spec_idx: Option<usize>,
    pub summon_count: i32,
    pub summon_cooldown: f64,
    pub summon_init_cd: f64,
    pub can_devour_blocker: bool,
    pub devour_def_bonus: f64,
    pub devour_move_speed_delta: f64,
    pub threat_weight: f64,
}

impl EnemySpec {
    pub fn from_value(v: &Value) -> Self {
        let races = v
            .get("races")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).map(String::from).collect())
            .unwrap_or_default();
        Self {
            enemy_id: js(v, "enemy_id"),
            name: js(v, "name"),
            level_type: LevelType::from_str_opt(v.get("level_type").and_then(Value::as_str)),
            motion: MotionMode::from_str_opt(v.get("motion").and_then(Value::as_str)),
            apply_way: ApplyWay::from_str_opt(v.get("apply_way").and_then(Value::as_str)),
            is_infected_creature: jb(v, "is_infected_creature", false),
            races,
            has_physic_dmg_type: jb(v, "has_physic_dmg_type", false),
            only_heal_dmg_type: jb(v, "only_heal_dmg_type", false),
            life_point_reduce: ji(v, "life_point_reduce", 1),
            max_hp: jf(v, "max_hp", 1000.0),
            atk: jf(v, "atk", 100.0),
            defense: jf(v, "defense", 0.0),
            magic_resistance: jf(v, "magic_resistance", 0.0),
            move_speed: jf(v, "move_speed", 1.0),
            base_attack_time: jf(v, "base_attack_time", 2.0),
            attack_speed: jf(v, "attack_speed", 100.0),
            mass_level: ji(v, "mass_level", 0),
            range_radius: jf(v, "range_radius", 0.0),
            stun_immune: jb(v, "stun_immune", false),
            silence_immune: jb(v, "silence_immune", false),
            sleep_immune: jb(v, "sleep_immune", false),
            frozen_immune: jb(v, "frozen_immune", false),
            levitate_immune: jb(v, "levitate_immune", false),
            feared_immune: jb(v, "feared_immune", false),
            ep_resistance: jf(v, "ep_resistance", 0.0),
            is_stealth: jb(v, "is_stealth", false),
            deals_arts: jb(v, "deals_arts", false),
            deals_true_damage: jb(v, "deals_true_damage", false),
            has_silenceable_ability: jb(v, "has_silenceable_ability", false),
            has_phase_revive: jb(v, "has_phase_revive", false),
            phase_revive_duration: jf(v, "phase_revive_duration", 0.0),
            phase_revive_atk_bonus: jf(v, "phase_revive_atk_bonus", 0.25),
            splash_radius: jf(v, "splash_radius", 0.0),
            splash_def_down_pct: jf(v, "splash_def_down_pct", 0.0),
            enrage_hp_ratio: jf(v, "enrage_hp_ratio", 0.0),
            enrage_atk_bonus: jf(v, "enrage_atk_bonus", 0.0),
            aoe_skill_radius: jf(v, "aoe_skill_radius", 0.0),
            aoe_skill_atk_scale: jf(v, "aoe_skill_atk_scale", 0.0),
            aoe_skill_cooldown: jf(v, "aoe_skill_cooldown", 0.0),
            aoe_skill_init_cd: jf(v, "aoe_skill_init_cd", 0.0),
            taunt_level: ji(v, "taunt_level", 0),
            hp_recovery_per_sec: jf(v, "hp_recovery_per_sec", 0.0),
            phys_hitrate: jf(v, "phys_hitrate", 1.0),
            arts_hitrate: jf(v, "arts_hitrate", 1.0),
            block_cost: ji(v, "block_cost", 1),
            is_untargetable: jb(v, "is_untargetable", false),
            unblockable_on_creep: jb(v, "unblockable_on_creep", false),
            stealth_on_creep: jb(v, "stealth_on_creep", false),
            stealth_on_polluted: jb(v, "stealth_on_polluted", false),
            stealth_unblockable_in_dark: jb(v, "stealth_unblockable_in_dark", false),
            wake_on_ally_range: jb(v, "wake_on_ally_range", false),
            latch_onto_ally: jb(v, "latch_onto_ally", false),
            dmg_red_only_dormant: jb(v, "dmg_red_only_dormant", false),
            camera_zone_disables_dr: jb(v, "camera_zone_disables_dr", false),
            camera_zone_freezes: jb(v, "camera_zone_freezes", false),
            dodge_disabled_by_status: jb(v, "dodge_disabled_by_status", false),
            evade_only_unblocked: jb(v, "evade_only_unblocked", false),
            evade_duration_sec: jf(v, "evade_duration_sec", 0.0),
            evade_trigger_hp_ratio: jf(v, "evade_trigger_hp_ratio", 0.0),
            drown_dps: jf(v, "drown_dps", 0.0),
            dormant_duration_sec: jf(v, "dormant_duration_sec", 0.0),
            wake_on_vision: jb(v, "wake_on_vision", false),
            dormant_awake_speed_mult: jf(v, "dormant_awake_speed_mult", 1.0),
            is_sentinel: jb(v, "is_sentinel", false),
            sentinel_atk_buff: jf(v, "sentinel_atk_buff", 0.0),
            sentinel_def_buff: jf(v, "sentinel_def_buff", 0.0),
            barrier_hp: jf(v, "barrier_hp", 0.0),
            blink_dist: jf(v, "blink_dist", 0.0),
            blink_cooldown: jf(v, "blink_cooldown", 0.0),
            stun_on_hit_sec: jf(v, "stun_on_hit_sec", 0.0),
            stun_skill_cooldown: jf(v, "stun_skill_cooldown", 0.0),
            multi_target_count: ji(v, "multi_target_count", 1),
            death_boom_atk_scale: jf(v, "death_boom_atk_scale", 0.0),
            death_boom_radius: jf(v, "death_boom_radius", 1.45),
            boom_aura: v.get("boom_aura").filter(|a| a.is_object())
                .and_then(|a| serde_json::from_value(a.clone()).ok()),
            takes_one_damage_per_hit: jb(v, "takes_one_damage_per_hit", false),
            charge_speed_bonus: jf(v, "charge_speed_bonus", 0.0),
            charge_atk_scale: jf(v, "charge_atk_scale", 1.0),
            aura_dps: jf(v, "aura_dps", 0.0),
            aura_radius: jf(v, "aura_radius", 0.0),
            aura_active_during_revive: jb(v, "aura_active_during_revive", false),
            refraction_res: jf(v, "refraction_res", 0.0),
            damage_reduction: jf(v, "damage_reduction", 0.0),
            dmg_red_only_unblocked: jb(v, "dmg_red_only_unblocked", false),
            dmg_red_requires_gems: jb(v, "dmg_red_requires_gems", false),
            dmg_red_only_after_revive: jb(v, "dmg_red_only_after_revive", false),
            dmg_red_only_with_barrier: jb(v, "dmg_red_only_with_barrier", false),
            barrel_disables_dr: jb(v, "barrel_disables_dr", false),
            is_crystal_gem: jb(v, "is_crystal_gem", false),
            courage_cd: jf(v, "courage_cd", 0.0),
            courage_init_cd: jf(v, "courage_init_cd", 0.0),
            courage_dur: jf(v, "courage_dur", 0.0),
            courage_aspd: jf(v, "courage_aspd", 0.0),
            courage_ms: jf(v, "courage_ms", 0.0),
            spin_aoe_cd: jf(v, "spin_aoe_cd", 0.0),
            spin_aoe_init_cd: jf(v, "spin_aoe_init_cd", 0.0),
            spin_aoe_dur: jf(v, "spin_aoe_dur", 0.0),
            spin_aoe_scale: jf(v, "spin_aoe_scale", 0.0),
            spin_aoe_radius: jf(v, "spin_aoe_radius", 0.0),
            sky_proj_cd: jf(v, "sky_proj_cd", 0.0),
            sky_proj_init_cd: jf(v, "sky_proj_init_cd", 0.0),
            sky_proj_scale: jf(v, "sky_proj_scale", 0.0),
            grants_blocker_block: jb(v, "grants_blocker_block", false),
            death_spawn_count: ji(v, "death_spawn_count", 0),
            death_spawn_consume_on_attack: jb(v, "death_spawn_consume_on_attack", false),
            carnival_disables_stealth: jb(v, "carnival_disables_stealth", false),
            carnival_disables_dr: jb(v, "carnival_disables_dr", false),
            p1_immobile: jb(v, "p1_immobile", false),
            ember_hits: ji(v, "ember_hits", 0),
            ember_duration_sec: jf(v, "ember_duration_sec", 0.0),
            self_destruct_on_attack: jb(v, "self_destruct_on_attack", false),
            is_soul_vortex: jb(v, "is_soul_vortex", false),
            soul_absorb_max: ji(v, "soul_absorb_max", 0),
            soul_absorb_heal_ratio: jf(v, "soul_absorb_heal_ratio", 0.0),
            storm_aura_dps: jf(v, "storm_aura_dps", 0.0),
            storm_aura_radius: jf(v, "storm_aura_radius", 0.0),
            storm_sp_recover_ratio: jf(v, "storm_sp_recover_ratio", 0.0),
            is_storm_beacon: jb(v, "is_storm_beacon", false),
            highland_hit_dmg: jf(v, "highland_hit_dmg", 0.0),
            highland_hit_strip_def: jb(v, "highland_hit_strip_def", false),
            fly_land_wait_sec: jf(v, "fly_land_wait_sec", 0.0),
            fly_land_max_cnt: ji(v, "fly_land_max_cnt", 0),
            avalanche_shelter_behind: jb(v, "avalanche_shelter_behind", false),
            elk_charge_cd: jf(v, "elk_charge_cd", 0.0),
            elk_charge_dur: jf(v, "elk_charge_dur", 0.0),
            elk_charge_stun: jf(v, "elk_charge_stun", 0.0),
            hole_disguise_sec: jf(v, "hole_disguise_sec", 0.0),
            stun_after_shift_sec: jf(v, "stun_after_shift_sec", 0.0),
            shift_breaks_shield_def_pct: jf(v, "shift_breaks_shield_def_pct", 0.0),
            mcreep_block_cnt: ji(v, "mcreep_block_cnt", 0),
            is_norport_civilian: jb(v, "is_norport_civilian", false),
            civilian_max_cost_gain: jf(v, "civilian_max_cost_gain", 0.0),
            is_norport_spy: jb(v, "is_norport_spy", false),
            spy_first_hit_scale: jf(v, "spy_first_hit_scale", 1.0),
            explode_on_block_scale: jf(v, "explode_on_block_scale", 0.0),
            explode_on_block_ep_ratio: jf(v, "explode_on_block_ep_ratio", 0.0),
            death_pink_steam: jb(v, "death_pink_steam", false),
            first_hit_boom_steam: jb(v, "first_hit_boom_steam", false),
            spreads_creep_on_death: jb(v, "spreads_creep_on_death", false),
            enemy_max_ammo: ji(v, "enemy_max_ammo", 0),
            enemy_reload_interval: jf(v, "enemy_reload_interval", 0.0),
            enemy_stop_to_reload: jb(v, "enemy_stop_to_reload", false),
            yin_yang: ji(v, "yin_yang", -1),
            block_same_yinyang_only: jb(v, "block_same_yinyang_only", false),
            has_black_fog: jb(v, "has_black_fog", false),
            black_fog_radius: jf(v, "black_fog_radius", 1.8),
            black_fog_aspd: jf(v, "black_fog_aspd", -50.0),
            black_fog_dmg_res: jf(v, "black_fog_dmg_res", 0.5),
            barrier_refresh_cd: jf(v, "barrier_refresh_cd", 0.0),
            barrier_aspd_bonus: jf(v, "barrier_aspd_bonus", 0.0),
            death_spawn_spec_idx: v.get("death_spawn_spec_idx").and_then(Value::as_u64).map(|x| x as usize),
            not_count_in_total: jb(v, "not_count_in_total", false),
            elemental_type: ElemType::from_str_opt(v.get("elemental_type").and_then(Value::as_str)),
            ep_damage_ratio: jf(v, "ep_damage_ratio", 0.0),
            cold_duration: jf(v, "cold_duration", 0.0),
            freeze_on_death_sec: jf(v, "freeze_on_death_sec", 0.0),
            skill_aspd_debuff: jf(v, "skill_aspd_debuff", 0.0),
            skill_aspd_debuff_dur: jf(v, "skill_aspd_debuff_dur", 0.0),
            frozen_target_atk_mult: jf(v, "frozen_target_atk_mult", 1.0),
            is_enemy_healer: jb(v, "is_enemy_healer", false),
            heal_scale: jf(v, "heal_scale", 1.0),
            heal_radius: jf(v, "heal_radius", 0.0),
            heal_targets: ji(v, "heal_targets", 1),
            heal_cooldown: jf(v, "heal_cooldown", 0.0),
            def_down_flat: jf(v, "def_down_flat", 0.0),
            def_ignore_pct: jf(v, "def_ignore_pct", 0.0),
            res_ignore_flat: jf(v, "res_ignore_flat", 0.0),
            hit_count: ji(v, "hit_count", 1),
            phase1_hit_count: ji(v, "phase1_hit_count", 1),
            power_skill_atk_scale: jf(v, "power_skill_atk_scale", 0.0),
            power_skill_cooldown: jf(v, "power_skill_cooldown", 0.0),
            power_skill_init_cd: jf(v, "power_skill_init_cd", 0.0),
            power_skill_range: jf(v, "power_skill_range", 0.0),
            power_skill_is_arts: jb(v, "power_skill_is_arts", false),
            power_skill_is_physical: jb(v, "power_skill_is_physical", false),
            power_skill_target_mode: PowerTargetMode::from_str_opt(v.get("power_skill_target_mode").and_then(Value::as_str)),
            dot_skill_dps: jf(v, "dot_skill_dps", 0.0),
            dot_skill_duration: jf(v, "dot_skill_duration", 0.0),
            dot_skill_cooldown: jf(v, "dot_skill_cooldown", 0.0),
            dot_skill_init_cd: jf(v, "dot_skill_init_cd", 0.0),
            dot_skill_burst_dmg: jf(v, "dot_skill_burst_dmg", 0.0),
            phase1_atk_bonus: jf(v, "phase1_atk_bonus", 0.0),
            phase1_def_bonus: jf(v, "phase1_def_bonus", 0.0),
            phase1_res_bonus: jf(v, "phase1_res_bonus", 0.0),
            halfhp_def_bonus: jf(v, "halfhp_def_bonus", 0.0),
            halfhp_res_bonus: jf(v, "halfhp_res_bonus", 0.0),
            phase2_hp_ratio: jf(v, "phase2_hp_ratio", 1.0),
            phase2_def_bonus: jf(v, "phase2_def_bonus", 0.0),
            phase2_def_flat_bonus: jf(v, "phase2_def_flat_bonus", 0.0),
            phase2_res_bonus: jf(v, "phase2_res_bonus", 0.0),
            phase2_aspd_bonus: jf(v, "phase2_aspd_bonus", 0.0),
            phase2_move_speed_bonus: jf(v, "phase2_move_speed_bonus", 0.0),
            phase2_bat_delta: jf(v, "phase2_bat_delta", 0.0),
            phase2_range_radius: jf(v, "phase2_range_radius", 0.0),
            altar_buff_atk_pct: jf(v, "altar_buff_atk_pct", 0.0),
            altar_buff_aspd: jf(v, "altar_buff_aspd", 0.0),
            altar_buff_move_speed: jf(v, "altar_buff_move_speed", 0.0),
            altar_buff_extra_targets: ji(v, "altar_buff_extra_targets", 0),
            altar_immune_and_arts: jb(v, "altar_immune_and_arts", false),
            ally_enemy_atk_buff_pct: jf(v, "ally_enemy_atk_buff_pct", 0.0),
            ally_enemy_def_buff_flat: jf(v, "ally_enemy_def_buff_flat", 0.0),
            bind_duration: jf(v, "bind_duration", 0.0),
            bind_cooldown: jf(v, "bind_cooldown", 0.0),
            bind_dps_scale: jf(v, "bind_dps_scale", 0.0),
            bind_range: jf(v, "bind_range", 0.0),
            enemy_shield_stacks: ji(v, "enemy_shield_stacks", 0),
            enemy_shield_cooldown: jf(v, "enemy_shield_cooldown", 0.0),
            reflect_damage_scale: jf(v, "reflect_damage_scale", 0.0),
            summon_spec_idx: v.get("summon_spec_idx").and_then(Value::as_u64).map(|x| x as usize),
            summon_count: ji(v, "summon_count", 0),
            summon_cooldown: jf(v, "summon_cooldown", 0.0),
            summon_init_cd: jf(v, "summon_init_cd", 0.0),
            can_devour_blocker: jb(v, "can_devour_blocker", false),
            devour_def_bonus: jf(v, "devour_def_bonus", 0.0),
            devour_move_speed_delta: jf(v, "devour_move_speed_delta", 0.0),
            threat_weight: jf(v, "threat_weight", 1.0),
        }
    }
}

#[derive(Clone, Debug)]
pub struct StageData {
    pub stage_id: String,
    pub stage_code: String,
    pub rows: i32,
    pub cols: i32,
    pub max_lp: i32,
    pub initial_dp: f64,
    pub max_dp: f64,
    pub dp_rate: f64,
    pub char_limit: i32,
    pub global_periodic_true_dps: f64,
    pub global_kill_dp_gain: f64,
    pub avalanche_env: bool,
    pub avalanche_enemy_dmg: f64,
    pub avalanche_char_dmg_fail: f64,
    pub avalanche_char_dmg_ok: f64,
    pub avalanche_stun_sec: f64,
    pub avalanche_char_sp: f64,
    pub steam_env: bool,
    pub steam_ally_dmg_res: f64,
    pub steam_pink_ally_dps: f64,
    pub steam_pink_ep: f64,
    pub steam_pink_enemy_dmg_scale: f64,
    pub carnival_env: bool,
    pub fountain_env: bool,
    pub audio_phases: Vec<(i32, f64)>,
    pub prism_env: bool,
    pub prism_enemy_aspd_debuff: f64,
    pub babel_env: bool,
    pub babel_stun_sec: f64,
    pub mujica_light_env: bool,
    pub mujica_light_duration: f64,
    pub mujica_ally_aspd_buff: f64,
    pub mujica_enemy_aspd_buff: f64,
    pub mujica_enemy_ms_buff: f64,
    pub print_env: bool,
    pub print_init_cd: f64,
    pub print_cd: f64,
    pub print_enemy_dmg: f64,
    pub print_ally_dmg: f64,
    pub forest_env: bool,
    pub theater_env: bool,
    pub theater_speed_scale: f64,
    pub fate_env: bool,
    pub fate_init_score: f64,
    pub fate_total_score: f64,
    pub fate_duration: f64,
    pub fate_respawn_mult: f64,
    pub fate_sp_bonus: f64,
    pub fate_cost_delta: f64,
    pub sleep_env: bool,
    pub enemy_cancelable_def_buff: f64,
    pub main16_env: bool,
    pub farm_pollute_env: bool,
    pub farm_regen_hps: f64,
    pub farm_blight_dps: f64,
    pub farm_init_polluted: Vec<(i32, i32)>,
    pub dynamic_max_cost_init: f64,
    pub dynamic_max_cost_ceil: f64,
    pub night_map_env: bool,
    pub magic_circuit_env: bool,
    pub magic_circuit_out_sp_ratio: f64,
    pub magic_circuit_in_sp_ratio: f64,
    pub mcreep_route_idx: Option<usize>,
    pub tiles: Vec<TileCellSpec>,
    pub routes: Vec<RouteSpec>,
    pub waves: Vec<WaveSpec>,
    pub spawns: Vec<SpawnEventSpec>,
    pub branch_spawns: Vec<BranchSpawnGroup>,
    pub enemy_specs: Vec<EnemySpec>,
    pub devices: Vec<DeviceSpec>,
    pub median_enemy_hp: f64,
    pub high_hp_thresh: f64,
    pub has_distinct_high_hp: bool,
    pub stage_ref_threat: f64,
}

impl StageData {
    pub fn from_json_str(json_str: &str) -> Result<Self, String> {
        let v: Value = serde_json::from_str(json_str).map_err(|e| format!("StageData JSON error: {e}"))?;
        let tiles: Vec<TileCellSpec> = serde_json::from_value(v.get("tiles").cloned().unwrap_or(Value::Array(vec![])))
            .map_err(|e| format!("tiles error: {e}"))?;
        let routes: Vec<RouteSpec> = serde_json::from_value(v.get("routes").cloned().unwrap_or(Value::Array(vec![])))
            .map_err(|e| format!("routes error: {e}"))?;
        let waves: Vec<WaveSpec> = serde_json::from_value(v.get("waves").cloned().unwrap_or(Value::Array(vec![])))
            .map_err(|e| format!("waves error: {e}"))?;
        let spawns: Vec<SpawnEventSpec> = serde_json::from_value(v.get("spawns").cloned().unwrap_or(Value::Array(vec![])))
            .map_err(|e| format!("spawns error: {e}"))?;
        let branch_spawns: Vec<BranchSpawnGroup> = serde_json::from_value(v.get("branch_spawns").cloned().unwrap_or(Value::Array(vec![])))
            .map_err(|e| format!("branch_spawns error: {e}"))?;
        let devices: Vec<DeviceSpec> = serde_json::from_value(v.get("devices").cloned().unwrap_or(Value::Array(vec![])))
            .map_err(|e| format!("devices error: {e}"))?;
        let enemy_specs: Vec<EnemySpec> = v
            .get("enemy_specs")
            .and_then(Value::as_array)
            .map(|arr| arr.iter().map(EnemySpec::from_value).collect())
            .unwrap_or_default();

        Ok(Self {
            stage_id: js(&v, "stage_id"),
            stage_code: js(&v, "stage_code"),
            rows: ji(&v, "rows", 0),
            cols: ji(&v, "cols", 0),
            max_lp: ji(&v, "max_lp", 3),
            initial_dp: jf(&v, "initial_dp", 10.0),
            max_dp: jf(&v, "max_dp", 99.0),
            dp_rate: jf(&v, "dp_rate", 1.0),
            char_limit: ji(&v, "char_limit", 8),
            global_periodic_true_dps: jf(&v, "global_periodic_true_dps", 0.0),
            global_kill_dp_gain: jf(&v, "global_kill_dp_gain", 0.0),
            avalanche_env: jb(&v, "avalanche_env", false),
            avalanche_enemy_dmg: jf(&v, "avalanche_enemy_dmg", 5000.0),
            avalanche_char_dmg_fail: jf(&v, "avalanche_char_dmg_fail", 5000.0),
            avalanche_char_dmg_ok: jf(&v, "avalanche_char_dmg_ok", 750.0),
            avalanche_stun_sec: jf(&v, "avalanche_stun_sec", 10.0),
            avalanche_char_sp: jf(&v, "avalanche_char_sp", 3.0),
            steam_env: jb(&v, "steam_env", false),
            steam_ally_dmg_res: jf(&v, "steam_ally_dmg_res", 0.75),
            steam_pink_ally_dps: jf(&v, "steam_pink_ally_dps", 0.0),
            steam_pink_ep: jf(&v, "steam_pink_ep", 350.0),
            steam_pink_enemy_dmg_scale: jf(&v, "steam_pink_enemy_dmg_scale", 1.5),
            carnival_env: jb(&v, "carnival_env", false),
            fountain_env: jb(&v, "fountain_env", false),
            prism_env: jb(&v, "prism_env", false),
            prism_enemy_aspd_debuff: jf(&v, "prism_enemy_aspd_debuff", -60.0),
            babel_env: jb(&v, "babel_env", false),
            babel_stun_sec: jf(&v, "babel_stun_sec", 10.0),
            mujica_light_env: jb(&v, "mujica_light_env", false),
            mujica_light_duration: jf(&v, "mujica_light_duration", 75.0),
            mujica_ally_aspd_buff: jf(&v, "mujica_ally_aspd_buff", 0.0),
            mujica_enemy_aspd_buff: jf(&v, "mujica_enemy_aspd_buff", 0.0),
            mujica_enemy_ms_buff: jf(&v, "mujica_enemy_ms_buff", 0.0),
            print_env: jb(&v, "print_env", false),
            print_init_cd: jf(&v, "print_init_cd", 25.0),
            print_cd: jf(&v, "print_cd", 40.0),
            print_enemy_dmg: jf(&v, "print_enemy_dmg", 3000.0),
            print_ally_dmg: jf(&v, "print_ally_dmg", 1000.0),
            forest_env: jb(&v, "forest_env", false),
            theater_env: jb(&v, "theater_env", false),
            theater_speed_scale: jf(&v, "theater_speed_scale", 0.1),
            audio_phases: v
                .get("audio_phases")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|it| {
                            let a = it.as_array()?;
                            Some((a.first()?.as_f64()? as i32, a.get(1)?.as_f64()?))
                        })
                        .collect()
                })
                .unwrap_or_default(),
            fate_env: jb(&v, "fate_env", false),
            fate_init_score: jf(&v, "fate_init_score", 0.0),
            fate_total_score: jf(&v, "fate_total_score", 200.0),
            fate_duration: jf(&v, "fate_duration", 35.0),
            fate_respawn_mult: jf(&v, "fate_respawn_mult", 0.1),
            fate_sp_bonus: jf(&v, "fate_sp_bonus", 100.0),
            fate_cost_delta: jf(&v, "fate_cost_delta", -99.0),
            sleep_env: jb(&v, "sleep_env", false),
            enemy_cancelable_def_buff: jf(&v, "enemy_cancelable_def_buff", 0.0),
            main16_env: jb(&v, "main16_env", false),
            farm_pollute_env: jb(&v, "farm_pollute_env", false),
            farm_regen_hps: jf(&v, "farm_regen_hps", 50.0),
            farm_blight_dps: jf(&v, "farm_blight_dps", 20.0),
            farm_init_polluted: v
                .get("farm_init_polluted")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|it| {
                            let a = it.as_array()?;
                            Some((a.first()?.as_i64()? as i32, a.get(1)?.as_i64()? as i32))
                        })
                        .collect()
                })
                .unwrap_or_default(),
            dynamic_max_cost_init: jf(&v, "dynamic_max_cost_init", 0.0),
            dynamic_max_cost_ceil: jf(&v, "dynamic_max_cost_ceil", 0.0),
            night_map_env: jb(&v, "night_map_env", false),
            magic_circuit_env: jb(&v, "magic_circuit_env", false),
            magic_circuit_out_sp_ratio: jf(&v, "magic_circuit_out_sp_ratio", -0.5),
            magic_circuit_in_sp_ratio: jf(&v, "magic_circuit_in_sp_ratio", 0.5),
            mcreep_route_idx: v.get("mcreep_route_idx").and_then(Value::as_u64).map(|x| x as usize),
            tiles,
            routes,
            waves,
            spawns,
            branch_spawns,
            enemy_specs,
            devices,
            median_enemy_hp: jf(&v, "median_enemy_hp", 2000.0),
            high_hp_thresh: jf(&v, "high_hp_thresh", 2400.0),
            has_distinct_high_hp: jb(&v, "has_distinct_high_hp", false),
            stage_ref_threat: jf(&v, "stage_ref_threat", 3.2),
        })
    }

    #[inline]
    pub fn cell(&self, r: i32, c: i32) -> Option<&TileCellSpec> {
        if r >= 0 && r < self.rows && c >= 0 && c < self.cols {
            self.tiles.get((r * self.cols + c) as usize)
        } else {
            None
        }
    }

    #[inline]
    pub fn is_hole(&self, r: i32, c: i32) -> bool {
        self.cell(r, c).map_or(false, |t| t.is_hole)
    }

    #[inline]
    pub fn is_shift_wall(&self, r: i32, c: i32) -> bool {
        match self.cell(r, c) {
            None => true,
            Some(t) => {
                if t.is_hole {
                    false
                } else {
                    t.is_highland || t.is_fly_only || t.is_wall
                }
            }
        }
    }
}

#[pyclass]
#[derive(Clone)]
pub struct CompiledStage {
    pub data: Arc<StageData>,
}

#[pymethods]
impl CompiledStage {
    #[staticmethod]
    pub fn from_json(json_str: &str) -> PyResult<Self> {
        let data = StageData::from_json_str(json_str)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        Ok(Self { data: Arc::new(data) })
    }

    #[getter]
    pub fn stage_id(&self) -> &str {
        &self.data.stage_id
    }

    #[getter]
    pub fn rows(&self) -> i32 {
        self.data.rows
    }

    #[getter]
    pub fn cols(&self) -> i32 {
        self.data.cols
    }

    #[getter]
    pub fn total_spawns(&self) -> usize {
        self.data.spawns.len()
    }
}

#[derive(Clone, Debug, Deserialize, Default)]
pub struct CardDeviceDeploySpec {
    pub kind: DeviceKind,
    pub device_id: String,
    pub row: i32,
    pub col: i32,
    #[serde(default)]
    pub direction: i32,
    pub cost: f64,
    pub arm_sec: f64,
    #[serde(default)]
    pub scripted: bool,
    #[serde(default)]
    pub min_kills: i32,
    #[serde(default)]
    pub min_time_sec: f64,
}

#[derive(Clone, Debug, Default)]
pub struct RedeploySpec {
    pub trigger_time_sec: f64,
    pub trigger_kills: i32,
    pub new_row: i32,
    pub new_col: i32,
    pub new_direction: i32,
    pub new_base_cells: Vec<(i32, i32)>,
    pub new_skill_cells: Vec<(i32, i32)>,
}

impl RedeploySpec {
    pub fn from_value(v: &Value) -> Option<Self> {
        let nr = ji(v, "new_row", -1);
        let nc = ji(v, "new_col", -1);
        if nr < 0 || nc < 0 {
            return None;
        }
        Some(Self {
            trigger_time_sec: jf(v, "trigger_time_sec", 0.0),
            trigger_kills: ji(v, "trigger_kills", 0),
            new_row: nr,
            new_col: nc,
            new_direction: ji(v, "new_direction", 0),
            new_base_cells: parse_cells(v, "new_base_cells"),
            new_skill_cells: parse_cells(v, "new_skill_cells"),
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SkillUsageMode {
    #[default]
    Heuristic,
    ManualOnly,
    AutoReady,
    AutoTimes,
}

impl SkillUsageMode {
    pub fn from_maa_int(v: i32) -> Self {
        match v {
            0 => Self::ManualOnly,
            1 => Self::AutoReady,
            2 => Self::AutoTimes,
            _ => Self::Heuristic,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ScriptActionKind {
    #[default]
    Deploy,
    Retreat,
    Skill,
    SkillUsage,
    SkillDaemon,
    DeployCardDevice,
}

impl ScriptActionKind {
    pub fn from_str_opt(s: Option<&str>) -> Self {
        match s.unwrap_or("deploy") {
            "retreat" => Self::Retreat,
            "skill" => Self::Skill,
            "skill_usage" => Self::SkillUsage,
            "skill_daemon" => Self::SkillDaemon,
            "deploy_card_device" => Self::DeployCardDevice,
            _ => Self::Deploy,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct ScriptActionSpec {
    pub kind: ScriptActionKind,
    pub uid: i32,
    pub card_idx: i32,
    pub row: i32,
    pub col: i32,
    pub direction: i32,
    pub min_kills: i32,
    pub min_dp: f64,
    pub cost_changes: f64,
    pub pre_delay: f64,
    pub rear_delay: f64,
    pub skill_usage: SkillUsageMode,
    pub skill_times: i32,
    pub base_cells: Vec<(i32, i32)>,
    pub skill_cells: Vec<(i32, i32)>,
}

impl ScriptActionSpec {
    pub fn from_value(v: &Value) -> Self {
        Self {
            kind: ScriptActionKind::from_str_opt(v.get("kind").and_then(Value::as_str)),
            uid: ji(v, "uid", -1),
            card_idx: ji(v, "card_idx", -1),
            row: ji(v, "row", -1),
            col: ji(v, "col", -1),
            direction: ji(v, "direction", 0),
            min_kills: ji(v, "min_kills", 0),
            min_dp: jf(v, "min_dp", 0.0),
            cost_changes: jf(v, "cost_changes", 0.0),
            pre_delay: jf(v, "pre_delay", 0.0),
            rear_delay: jf(v, "rear_delay", 0.0),
            skill_usage: SkillUsageMode::from_maa_int(ji(v, "skill_usage", -1)),
            skill_times: ji(v, "skill_times", 1).max(1),
            base_cells: parse_cells(v, "base_cells"),
            skill_cells: parse_cells(v, "skill_cells"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum AutoSpawnTrigger {
    #[default]
    None,
    OnSkillCast,
    OnSkillAttack,
    OnKillInRange,
    OnDeploy,
}

impl AutoSpawnTrigger {
    pub fn from_str_opt(s: Option<&str>) -> Self {
        match s.unwrap_or("NONE") {
            "ON_SKILL_CAST" => Self::OnSkillCast,
            "ON_SKILL_ATTACK" => Self::OnSkillAttack,
            "ON_KILL_IN_RANGE" => Self::OnKillInRange,
            "ON_DEPLOY" => Self::OnDeploy,
            _ => Self::None,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct AutoSpawnSpec {
    pub trigger: AutoSpawnTrigger,
    pub spawn_count: usize,
    pub max_active: usize,
    pub spawn_on_deploy_count: usize,
    pub position_ranged: bool,
    pub position_all: bool,
    pub adjacent_only: bool,
    pub in_owner_range: bool,
    pub prefer_adjacent: bool,
    pub persist_after_skill: bool,
    pub duration_sec: f64,
    pub is_trap: bool,
    pub use_owner_range: bool,
    pub spawn_aoe_atk_scale: f64,
    pub spawn_aoe_dmg_type: DamageType,
    pub spawn_stun_sec: f64,
    pub trap_atk_scale: f64,
    pub trap_dmg_type: DamageType,
    pub trap_stun_sec: f64,
    pub trap_sluggish_sec: f64,
    pub token_name: String,
    pub token_max_hp: f64,
    pub token_atk: f64,
    pub token_def: f64,
    pub token_res: f64,
    pub token_bat: f64,
    pub token_block: i32,
    pub token_targets: i32,
    pub token_dmg_type: DamageType,
    pub token_taunt: i32,
    pub token_ground_only: bool,
    pub range_offsets: Vec<(i32, i32)>,
}

impl AutoSpawnSpec {
    pub fn from_value(v: &Value) -> Option<Self> {
        let trig = AutoSpawnTrigger::from_str_opt(v.get("trigger").and_then(Value::as_str));
        if trig == AutoSpawnTrigger::None {
            return None;
        }
        Some(Self {
            trigger: trig,
            spawn_count: ju(v, "spawn_count", 1).max(1),
            max_active: ju(v, "max_active", 1).max(1),
            spawn_on_deploy_count: ju(v, "spawn_on_deploy_count", 0),
            position_ranged: jb(v, "position_ranged", false),
            position_all: jb(v, "position_all", false),
            adjacent_only: jb(v, "adjacent_only", false),
            in_owner_range: jb(v, "in_owner_range", true),
            prefer_adjacent: jb(v, "prefer_adjacent", false),
            persist_after_skill: jb(v, "persist_after_skill", false),
            duration_sec: jf(v, "duration_sec", 0.0),
            is_trap: jb(v, "is_trap", false),
            use_owner_range: jb(v, "use_owner_range", false),
            spawn_aoe_atk_scale: jf(v, "spawn_aoe_atk_scale", 0.0),
            spawn_aoe_dmg_type: DamageType::from_str_opt(v.get("spawn_aoe_dmg_type").and_then(Value::as_str)),
            spawn_stun_sec: jf(v, "spawn_stun_sec", 0.0),
            trap_atk_scale: jf(v, "trap_atk_scale", 0.0),
            trap_dmg_type: DamageType::from_str_opt(v.get("trap_dmg_type").and_then(Value::as_str)),
            trap_stun_sec: jf(v, "trap_stun_sec", 0.0),
            trap_sluggish_sec: jf(v, "trap_sluggish_sec", 0.0),
            token_name: js(v, "token_name"),
            token_max_hp: jf(v, "token_max_hp", 500.0),
            token_atk: jf(v, "token_atk", 300.0),
            token_def: jf(v, "token_def", 100.0),
            token_res: jf(v, "token_res", 0.0),
            token_bat: jf(v, "token_bat", 1.5),
            token_block: ji(v, "token_block", 0),
            token_targets: ji(v, "token_targets", 1),
            token_dmg_type: DamageType::from_str_opt(v.get("token_dmg_type").and_then(Value::as_str)),
            token_taunt: ji(v, "token_taunt", 0),
            token_ground_only: jb(v, "token_ground_only", false),
            range_offsets: parse_cells(v, "range_offsets"),
        })
    }
}

#[derive(Clone, Debug, Default)]
pub struct AllySpec {
    pub uid: usize,
    #[allow(dead_code)]
    pub char_id: String,
    pub label: String,
    pub role_tag: String,
    pub icon_id: String,
    pub owner_rc: Option<(i32, i32)>,
    pub return_marker_label: String,
    pub return_marker_icon_id: String,
    pub profession: String,
    pub row: i32,
    pub col: i32,
    pub direction: i32,
    pub skill_slot: i32,
    pub pre_deployed: bool,
    pub bench_only: bool,
    pub is_token: bool,
    pub uses_deploy_limit: bool,
    pub owner_uid: i32,
    pub deploy_cost: f64,
    pub max_hp: f64,
    pub base_atk: f64,
    pub active_atk: f64,
    pub base_def: f64,
    pub active_def: f64,
    pub res: f64,
    pub base_bat: f64,
    pub active_bat: f64,
    pub base_block: i32,
    pub active_block: i32,
    pub base_targets: i32,
    pub active_targets: i32,
    pub hit_count: i32,
    pub damage_type: DamageType,
    pub active_damage_type: DamageType,
    pub is_pure_heal: bool,
    pub is_hybrid_heal: bool,
    pub is_ranged: bool,
    pub can_high_ground_melee: bool,
    pub can_deploy_melee: bool,
    pub can_deploy_ranged: bool,
    pub ground_only: bool,
    pub air_priority: bool,
    pub can_stealth_reveal: bool,
    pub can_silence: bool,
    pub dp_gen_amount: f64,
    pub self_hps: f64,
    pub respawn_time: f64,
    pub taunt: i32,
    pub sp_cost: f64,
    pub init_sp: f64,
    pub duration: f64,
    pub is_infinite: bool,
    pub is_power_strike: bool,
    pub is_trap: bool,
    pub trap_stock: i32,
    pub base_cells: Vec<(i32, i32)>,
    pub skill_cells: Vec<(i32, i32)>,
    pub base_range_offsets: Vec<(i32, i32)>,
    pub skill_range_offsets: Vec<(i32, i32)>,
    pub is_ammo_skill: bool,
    pub ammo_max: i32,
    pub dp_on_hit: f64,
    pub dp_on_kill: f64,
    pub retreat_refund_ratio: f64,
    pub is_fast_redeploy: bool,
    pub squad_respawn_mult: f64,
    pub robot_respawn_mult: f64,
    pub no_redeploy_cost_inflation: bool,
    pub retreat_policy: RetreatPolicy,
    pub skill_timing: SkillTiming,
    pub is_kaltsit: bool,
    pub is_mon3tr: bool,
    pub is_ling_owner: bool,
    pub is_ling_dragon: bool,
    pub is_skadi2_seaborn: bool,
    pub token_duration_sec: f64,
    pub skill_usage_mode: SkillUsageMode,
    pub skill_times_limit: i32,
    pub is_wandering_medic: bool,
    pub sp_type: SpType,
    pub cannot_be_healed_by_allies: bool,
    pub lifesteal_flat_per_hit: f64,
    pub lifesteal_max_targets: i32,
    pub berserk_max_aspd: f64,
    pub berserk_min_hp_ratio: f64,
    pub lord_ranged_penalty: bool,
    pub on_kill_aspd_step: f64,
    pub on_kill_aspd_max_stacks: i32,
    pub shield_init_stacks: i32,
    pub shield_max_stacks: i32,
    pub shield_interval: f64,
    pub shield_break_heal_ratio: f64,
    pub shield_break_sp: f64,
    pub barrier_on_deploy_ratio: f64,
    pub barrier_on_kill_ratio: f64,
    pub barrier_max_ratio: f64,
    pub barrier_thorns_atk_scale: f64,
    pub unblocked_regen_hps: f64,
    pub global_regen_hps: f64,
    pub sp_aura_bonus: f64,
    pub dmg_reduction: f64,
    pub race_dmg_reduction: f64,
    pub race_dmg_reduction_tag: String,
    pub dodge_prob: f64,
    pub talent_res_ignore_flat: f64,
    pub talent_def_ignore_flat: f64,
    pub talent_crit_mult: f64,
    pub talent_undying_duration: f64,
    pub talent_undying_heal_ratio: f64,
    pub skill_stops_attacking: bool,
    pub skill_def_shred_flat: f64,
    pub skill_def_shred_pct: f64,
    pub skill_res_shred_flat: f64,
    pub skill_res_shred_pct: f64,
    pub skill_regen_hps: f64,
    pub skill_cast_heal_ratio: f64,
    pub skill_cast_barrier_ratio: f64,
    pub skill_dmg_reduction: f64,
    pub skill_undying: bool,
    pub skill_hp_bonus: f64,
    pub skill_hp_drain_hps: f64,
    pub skill_hp_drain_ramp_sec: f64,
    pub skill_zone_dps_ratio: f64,
    pub skill_invuln_startup: f64,
    pub skill_invuln_slow_pct: f64,
    pub skill_invuln_wakeup_stun_sec: f64,
    pub skill_attacks_use_base_cells: bool,
    pub skill_end_self_stun_sec: f64,
    pub skill_cast_aoe_atk_scale: f64,
    pub skill_cast_aoe_stun_sec: f64,
    pub skill_cast_aoe_ground_only: bool,
    pub is_liberator: bool,
    pub liberator_skill_trait_mult: f64,
    pub liberator_init_charge: f64,
    pub is_phalanx: bool,
    pub is_dollkeeper: bool,
    pub doll_aura_dps_ratio: f64,
    pub doll_aura_slow_pct: f64,
    pub is_bard: bool,
    pub bard_passive_regen_ratio: f64,
    pub bard_skill_regen_ratio: f64,
    pub bard_insp_atk_ratio: f64,
    pub bard_insp_def_ratio: f64,
    pub is_merchant: bool,
    pub merchant_dp_cost: f64,
    pub is_geek: bool,
    pub is_therapist: bool,
    pub is_fortress: bool,
    pub is_chain_caster: bool,
    pub is_chain_medic: bool,
    pub is_mystic_caster: bool,
    pub mystic_charge_scale: f64,
    pub is_funnel_caster: bool,
    pub is_spreadshooter: bool,
    pub is_deadeye: bool,
    pub is_besieger: bool,
    pub ally_splash_radius: f64,
    pub basic_sluggish_sec: f64,
    pub skill_sluggish_sec: f64,
    pub basic_cold_sec: f64,
    pub skill_cold_sec: f64,
    pub basic_bind_sec: f64,
    pub first_hit_bind_sec: f64,
    pub first_hit_atk_mult: f64,
    pub first_hit_sluggish_sec: f64,
    pub focus_multi_target_on_single: bool,
    pub on_attack_sp: f64,
    pub on_kill_sp: f64,
    pub kill_in_range_sp: f64,
    pub heal_hot_atk_ratio: f64,
    pub heal_hot_dur: f64,
    pub heal_hot_max_stacks: i32,
    pub skill_range_ally_elem_ratio: f64,
    pub range_ally_elem_dr: f64,
    pub skill_stun_sec: f64,
    pub skill_stun_prob: f64,
    pub skill_bind_sec: f64,
    pub skill_levitate_sec: f64,
    pub range_res_shred_pct: f64,
    pub range_def_shred_flat: f64,
    pub range_slow_pct: f64,
    pub skill_range_slow_pct: f64,
    pub talent_fragile_pct: f64,
    pub skill_fragile_mult: f64,
    pub skill_arts_fragile_pct: f64,
    pub talent_def_ignore_pct: f64,
    pub talent_res_ignore_pct: f64,
    pub ally_elem_type: ElemType,
    pub ally_ep_per_hit_ratio: f64,
    pub ally_ep_aura_ratio: f64,
    pub ally_ep_scale: f64,
    pub skill_ep_scale_mult: f64,
    pub skill_enemy_dot_dps: f64,
    pub skill_enemy_dot_dur: f64,
    pub talent_enemy_dot_dps: f64,
    pub talent_enemy_dot_dur: f64,
    pub talent_on_hit_slow_pct: f64,
    pub talent_on_hit_slow_dur: f64,
    pub skill_dp_on_hit: f64,
    pub skill_dodge_prob: f64,
    pub skill_dodge_phys_only: bool,
    pub skill_splash_radius: f64,
    pub skill_evolve_cast_cnt: i32,
    pub skill_death_explode_scale: f64,
    pub skill_death_explode_radius: f64,
    pub skill_end_freeze_shatter_scale: f64,
    pub on_skill_kill_sp: f64,
    pub range_ally_def_flat: f64,
    pub skill_range_ally_def_pct: f64,
    pub skill_range_ally_atk_pct: f64,
    pub range_ally_res_flat: f64,
    pub skill_range_ally_res_pct: f64,
    pub skill_range_ally_arts_dodge: f64,
    pub skill_range_ally_heal_ratio: f64,
    pub squad_prof_atk_pct: f64,
    pub squad_prof_def_pct: f64,
    pub squad_prof_atk_target: String,
    pub squad_prof_sp_aura: f64,
    pub squad_prof_sp_target: String,
    pub squad_init_dp_bonus: f64,
    pub squad_prof_init_sp: f64,
    pub squad_prof_init_sp_target: String,
    pub squad_prof_cost_delta: f64,
    pub squad_prof_cost_target: String,
    pub squad_prof_hp_pct: f64,
    pub squad_prof_hp_target: String,
    pub next_deploy_cost_delta: f64,
    pub deployed_prof_cost_delta: f64,
    pub deployed_prof_cost_target: String,
    pub heal_sp_bonus: f64,
    pub talent_dmg_threshold: f64,
    pub skill_dmg_threshold_mult: f64,
    pub talent_reflect_atk_scale: f64,
    pub talent_reflect_is_physical: bool,
    pub talent_reflect_is_true: bool,
    pub talent_low_hp_arts_scale: f64,
    pub skill_low_hp_arts_mult: f64,
    pub talent_low_hp_enemy_atk_pct: f64,
    pub talent_atk_scale_base: f64,
    pub talent_atk_scale_crowd: f64,
    pub talent_atk_scale_crowd_cnt: i32,
    pub merchant_cc_negate_dp: f64,
    pub merchant_cc_counter_stun: f64,
    pub skill_reflect_atk_scale: f64,
    pub skill_reflect_is_physical: bool,
    pub skill_reflect_uses_def: bool,
    pub second_cast_infinite: bool,
    pub second_cast_atk: f64,
    pub second_cast_def: f64,
    pub second_cast_bat: f64,
    pub infinite_dp_per_sec: f64,
    pub heal_barrier_atk_scale: f64,
    pub heal_counter_atk_scale: f64,
    pub heal_counter_targets: i32,
    pub heal_counter_radius: f64,
    pub ammo_per_attack: i32,
    pub ammo_only_on_status_heal: bool,
    pub spreadshooter_full_range_skill: bool,
    pub skill_fragile_pct: f64,
    pub passive_zone_dps_ratio: f64,
    pub skill_bonus_true_atk_scale: f64,
    pub talent_revive_once: bool,
    pub talent_revive_hp_mult: f64,
    pub talent_revive_aspd: f64,
    pub talent_revive_def_pct: f64,
    pub talent_revive_freeze_sec: f64,
    pub talent_on_damaged_cold_sec: f64,
    pub periodic_sp_gain: f64,
    pub periodic_sp_interval: f64,
    pub time_stack_interval: f64,
    pub time_stack_max: i32,
    pub time_stack_atk_pct: f64,
    pub time_stack_def_pct: f64,
    pub innate_stealth: bool,
    pub skill_stealth: bool,
    pub on_deploy_aoe_atk_scale: f64,
    pub on_deploy_aoe_hits: i32,
    pub on_deploy_global_heal: f64,
    pub on_deploy_fragile_pct: f64,
    pub on_deploy_fragile_dur: f64,
    pub on_deploy_stun_sec: f64,
    pub on_deploy_res_shred_pct: f64,
    pub on_deploy_barrier_ratio: f64,
    pub on_deploy_def_pct: f64,
    pub on_deploy_buff_dur: f64,
    pub free_first_deploy: bool,
    pub tile_def_mult: f64,
    pub tile_regen_hps: f64,
    pub tile_hazard_dps: f64,
    pub tile_air_atk_mult: f64,
    pub tile_camouflage: bool,
    pub skill_type: SkillType,
    pub max_charges: i32,
    pub is_incantation_medic: bool,
    pub is_abjurer: bool,
    pub is_duelist: bool,
    pub is_hunter: bool,
    pub hunter_ammo_max: i32,
    pub is_loopshooter: bool,
    pub skill_sleep_sec: f64,
    pub skill_fear_sec: f64,
    pub tile_volcano_dmg: f64,
    pub tile_volcano_cd: f64,
    pub tile_aspd_bonus: f64,
    pub tile_atk_mult: f64,
    pub tile_regen_pct_per_sec: f64,
    pub frontswing_sec: f64,
    pub unlock_at_sec: f64,
    pub shift_mode: ShiftMode,
    pub shift_force_level: i32,
    pub shift_on_cast_instant: bool,
    pub shift_on_deploy: bool,
    pub shift_wall_stun_sec: f64,
    pub shift_move_true_dmg_per_tile: f64,
    pub shift_move_true_dmg_dur: f64,
    pub shift_global_weightless: bool,
    pub tile_force_bonus: i32,
    pub shift_race_force_bonus: i32,
    pub is_global_skill_range: bool,
    pub skill_splash_scale: f64,
    pub skill_taunt_delta: i32,
    pub skill_ignore_dodge: bool,
    pub shift_push_other_in_range: bool,
    pub on_damaged_heal_flat: f64,
    pub on_damaged_heal_low_hp_flat: f64,
    pub on_damaged_heal_low_hp_ratio: f64,
    pub skill_on_damaged_heal_mult: f64,
    pub on_kill_hp_flat: f64,
    pub on_kill_atk_flat: f64,
    pub on_kill_stat_max_stacks: i32,
    pub on_kill_abyssal_share: f64,
    pub is_abyssal_hunter: bool,
    pub abyssal_aura_regen_pct: f64,
    pub abyssal_aura_dmg_red: f64,
    pub skill_lifesteal_ratio: f64,
    pub is_anchor_dash_skill: bool,
    pub anchor_impact_atk_scale: f64,
    pub anchor_impact_stun_sec: f64,
    pub anchor_impact_radius: f64,
    pub excluded: bool,
    pub auto_spawn: Option<AutoSpawnSpec>,
    pub redeploy: Option<RedeploySpec>,
}

fn parse_cells(v: &Value, k: &str) -> Vec<(i32, i32)> {
    v.get(k)
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|pair| {
                    let a = pair.as_array()?;
                    Some((a.first()?.as_i64()? as i32, a.get(1)?.as_i64()? as i32))
                })
                .collect()
        })
        .unwrap_or_default()
}

impl AllySpec {
    pub fn from_value(v: &Value) -> Self {
        let is_ranged = jb(v, "is_ranged", false);
        let can_high_ground_melee = jb(v, "can_high_ground_melee", false);
        Self {
            uid: ju(v, "uid", 0),
            char_id: js(v, "char_id"),
            label: js(v, "label"),
            role_tag: js(v, "role_tag"),
            icon_id: js(v, "icon_id"),
            owner_rc: v.get("owner_rc").and_then(Value::as_array).and_then(|a| {
                Some((a.first()?.as_i64()? as i32, a.get(1)?.as_i64()? as i32))
            }),
            return_marker_label: js(v, "return_marker_label"),
            return_marker_icon_id: js(v, "return_marker_icon_id"),
            profession: js(v, "profession"),
            row: ji(v, "row", 0),
            col: ji(v, "col", 0),
            direction: ji(v, "direction", 0),
            skill_slot: ji(v, "skill_slot", 1),
            pre_deployed: jb(v, "pre_deployed", false),
            bench_only: jb(v, "bench_only", false),
            is_token: jb(v, "is_token", false),
            uses_deploy_limit: jb(v, "uses_deploy_limit", true),
            owner_uid: ji(v, "owner_uid", -1),
            deploy_cost: jf(v, "deploy_cost", 10.0),
            max_hp: jf(v, "max_hp", 1000.0),
            base_atk: jf(v, "base_atk", 300.0),
            active_atk: jf(v, "active_atk", 300.0),
            base_def: jf(v, "base_def", 100.0),
            active_def: jf(v, "active_def", 100.0),
            res: jf(v, "res", 0.0),
            base_bat: jf(v, "base_bat", 1.0),
            active_bat: jf(v, "active_bat", 1.0),
            base_block: ji(v, "base_block", 1),
            active_block: ji(v, "active_block", 1),
            base_targets: ji(v, "base_targets", 1),
            active_targets: ji(v, "active_targets", 1),
            hit_count: ji(v, "hit_count", 1),
            damage_type: DamageType::from_str_opt(v.get("damage_type").and_then(Value::as_str)),
            active_damage_type: DamageType::from_str_opt(v.get("active_damage_type").and_then(Value::as_str)),
            is_pure_heal: jb(v, "is_pure_heal", false),
            is_hybrid_heal: jb(v, "is_hybrid_heal", false),
            is_ranged,
            can_high_ground_melee,
            can_deploy_melee: jb(v, "can_deploy_melee", !is_ranged || can_high_ground_melee),
            can_deploy_ranged: jb(v, "can_deploy_ranged", is_ranged || can_high_ground_melee),
            ground_only: jb(v, "ground_only", false),
            air_priority: jb(v, "air_priority", false),
            can_stealth_reveal: jb(v, "can_stealth_reveal", false),
            can_silence: jb(v, "can_silence", false),
            dp_gen_amount: jf(v, "dp_gen_amount", 0.0),
            self_hps: jf(v, "self_hps", 0.0),
            respawn_time: jf(v, "respawn_time", 70.0),
            taunt: ji(v, "taunt", 0),
            sp_cost: jf(v, "sp_cost", 0.0),
            init_sp: jf(v, "init_sp", 0.0),
            duration: jf(v, "duration", 0.0),
            is_infinite: jb(v, "is_infinite", false),
            is_power_strike: jb(v, "is_power_strike", false),
            is_trap: jb(v, "is_trap", false),
            trap_stock: ji(v, "trap_stock", 0),
            base_cells: parse_cells(v, "base_cells"),
            skill_cells: parse_cells(v, "skill_cells"),
            base_range_offsets: parse_cells(v, "base_range_offsets"),
            skill_range_offsets: parse_cells(v, "skill_range_offsets"),
            is_ammo_skill: jb(v, "is_ammo_skill", false),
            ammo_max: ji(v, "ammo_max", 0),
            dp_on_hit: jf(v, "dp_on_hit", 0.0),
            dp_on_kill: jf(v, "dp_on_kill", 0.0),
            retreat_refund_ratio: jf(v, "retreat_refund_ratio", 0.5),
            is_fast_redeploy: jb(v, "is_fast_redeploy", false),
            squad_respawn_mult: jf(v, "squad_respawn_mult", 1.0),
            robot_respawn_mult: jf(v, "robot_respawn_mult", 1.0),
            no_redeploy_cost_inflation: jb(v, "no_redeploy_cost_inflation", false),
            retreat_policy: RetreatPolicy::from_str_opt(v.get("retreat_policy").and_then(Value::as_str)),
            skill_timing: SkillTiming::from_str_opt(v.get("skill_timing").and_then(Value::as_str)),
            is_kaltsit: jb(v, "is_kaltsit", false),
            is_mon3tr: jb(v, "is_mon3tr", false),
            is_ling_owner: jb(v, "is_ling_owner", false),
            is_ling_dragon: jb(v, "is_ling_dragon", false),
            is_skadi2_seaborn: jb(v, "is_skadi2_seaborn", false),
            token_duration_sec: jf(v, "token_duration_sec", 0.0),
            skill_usage_mode: SkillUsageMode::from_maa_int(ji(v, "skill_usage_mode", -1)),
            skill_times_limit: ji(v, "skill_times_limit", 1).max(1),
            is_wandering_medic: jb(v, "is_wandering_medic", false),
            sp_type: SpType::from_str_opt(v.get("sp_type").and_then(Value::as_str)),
            cannot_be_healed_by_allies: jb(v, "cannot_be_healed_by_allies", false),
            lifesteal_flat_per_hit: jf(v, "lifesteal_flat_per_hit", 0.0),
            lifesteal_max_targets: ji(v, "lifesteal_max_targets", 1),
            berserk_max_aspd: jf(v, "berserk_max_aspd", 0.0),
            berserk_min_hp_ratio: jf(v, "berserk_min_hp_ratio", 0.3),
            lord_ranged_penalty: jb(v, "lord_ranged_penalty", false),
            on_kill_aspd_step: jf(v, "on_kill_aspd_step", 0.0),
            on_kill_aspd_max_stacks: ji(v, "on_kill_aspd_max_stacks", 0),
            shield_init_stacks: ji(v, "shield_init_stacks", 0),
            shield_max_stacks: ji(v, "shield_max_stacks", 0),
            shield_interval: jf(v, "shield_interval", 0.0),
            shield_break_heal_ratio: jf(v, "shield_break_heal_ratio", 0.0),
            shield_break_sp: jf(v, "shield_break_sp", 0.0),
            barrier_on_deploy_ratio: jf(v, "barrier_on_deploy_ratio", 0.0),
            barrier_on_kill_ratio: jf(v, "barrier_on_kill_ratio", 0.0),
            barrier_max_ratio: jf(v, "barrier_max_ratio", 0.0),
            barrier_thorns_atk_scale: jf(v, "barrier_thorns_atk_scale", 0.0),
            unblocked_regen_hps: jf(v, "unblocked_regen_hps", 0.0),
            global_regen_hps: jf(v, "global_regen_hps", 0.0),
            sp_aura_bonus: jf(v, "sp_aura_bonus", 0.0),
            dmg_reduction: jf(v, "dmg_reduction", 0.0),
            race_dmg_reduction: jf(v, "race_dmg_reduction", 0.0),
            race_dmg_reduction_tag: js(v, "race_dmg_reduction_tag"),
            dodge_prob: jf(v, "dodge_prob", 0.0),
            talent_res_ignore_flat: jf(v, "talent_res_ignore_flat", 0.0),
            talent_def_ignore_flat: jf(v, "talent_def_ignore_flat", 0.0),
            talent_crit_mult: jf(v, "talent_crit_mult", 1.0),
            talent_undying_duration: jf(v, "talent_undying_duration", 0.0),
            talent_undying_heal_ratio: jf(v, "talent_undying_heal_ratio", 0.0),
            skill_stops_attacking: jb(v, "skill_stops_attacking", false),
            skill_def_shred_flat: jf(v, "skill_def_shred_flat", 0.0),
            skill_def_shred_pct: jf(v, "skill_def_shred_pct", 0.0),
            skill_res_shred_flat: jf(v, "skill_res_shred_flat", 0.0),
            skill_res_shred_pct: jf(v, "skill_res_shred_pct", 0.0),
            skill_regen_hps: jf(v, "skill_regen_hps", 0.0),
            skill_cast_heal_ratio: jf(v, "skill_cast_heal_ratio", 0.0),
            skill_cast_barrier_ratio: jf(v, "skill_cast_barrier_ratio", 0.0),
            skill_dmg_reduction: jf(v, "skill_dmg_reduction", 0.0),
            skill_undying: jb(v, "skill_undying", false),
            skill_hp_bonus: jf(v, "skill_hp_bonus", 0.0),
            skill_hp_drain_hps: jf(v, "skill_hp_drain_hps", 0.0),
            skill_hp_drain_ramp_sec: jf(v, "skill_hp_drain_ramp_sec", 0.0),
            skill_zone_dps_ratio: jf(v, "skill_zone_dps_ratio", 0.0),
            skill_invuln_startup: jf(v, "skill_invuln_startup", 0.0),
            skill_invuln_slow_pct: jf(v, "skill_invuln_slow_pct", 0.0),
            skill_invuln_wakeup_stun_sec: jf(v, "skill_invuln_wakeup_stun_sec", 0.0),
            skill_attacks_use_base_cells: jb(v, "skill_attacks_use_base_cells", false),
            skill_end_self_stun_sec: jf(v, "skill_end_self_stun_sec", 0.0),
            skill_cast_aoe_atk_scale: jf(v, "skill_cast_aoe_atk_scale", 0.0),
            skill_cast_aoe_stun_sec: jf(v, "skill_cast_aoe_stun_sec", 0.0),
            skill_cast_aoe_ground_only: jb(v, "skill_cast_aoe_ground_only", false),
            is_liberator: jb(v, "is_liberator", false),
            liberator_skill_trait_mult: jf(v, "liberator_skill_trait_mult", 1.0),
            liberator_init_charge: jf(v, "liberator_init_charge", 0.0),
            is_phalanx: jb(v, "is_phalanx", false),
            is_dollkeeper: jb(v, "is_dollkeeper", false),
            doll_aura_dps_ratio: jf(v, "doll_aura_dps_ratio", 0.0),
            doll_aura_slow_pct: jf(v, "doll_aura_slow_pct", 0.0),
            is_bard: jb(v, "is_bard", false),
            bard_passive_regen_ratio: jf(v, "bard_passive_regen_ratio", 0.10),
            bard_skill_regen_ratio: jf(v, "bard_skill_regen_ratio", 0.0),
            bard_insp_atk_ratio: jf(v, "bard_insp_atk_ratio", 0.0),
            bard_insp_def_ratio: jf(v, "bard_insp_def_ratio", 0.0),
            is_merchant: jb(v, "is_merchant", false),
            merchant_dp_cost: jf(v, "merchant_dp_cost", 3.0),
            is_geek: jb(v, "is_geek", false),
            is_therapist: jb(v, "is_therapist", false),
            is_fortress: jb(v, "is_fortress", false),
            is_chain_caster: jb(v, "is_chain_caster", false),
            is_chain_medic: jb(v, "is_chain_medic", false),
            is_mystic_caster: jb(v, "is_mystic_caster", false),
            mystic_charge_scale: jf(v, "mystic_charge_scale", 1.0),
            is_funnel_caster: jb(v, "is_funnel_caster", false),
            is_spreadshooter: jb(v, "is_spreadshooter", false),
            is_deadeye: jb(v, "is_deadeye", false),
            is_besieger: jb(v, "is_besieger", false),
            ally_splash_radius: jf(v, "ally_splash_radius", 0.0),
            basic_sluggish_sec: jf(v, "basic_sluggish_sec", 0.0),
            skill_sluggish_sec: jf(v, "skill_sluggish_sec", 0.0),
            basic_cold_sec: jf(v, "basic_cold_sec", 0.0),
            skill_cold_sec: jf(v, "skill_cold_sec", 0.0),
            basic_bind_sec: jf(v, "basic_bind_sec", 0.0),
            first_hit_bind_sec: jf(v, "first_hit_bind_sec", 0.0),
            first_hit_atk_mult: jf(v, "first_hit_atk_mult", 1.0),
            first_hit_sluggish_sec: jf(v, "first_hit_sluggish_sec", 0.0),
            focus_multi_target_on_single: jb(v, "focus_multi_target_on_single", false),
            on_attack_sp: jf(v, "on_attack_sp", 0.0),
            on_kill_sp: jf(v, "on_kill_sp", 0.0),
            kill_in_range_sp: jf(v, "kill_in_range_sp", 0.0),
            heal_hot_atk_ratio: jf(v, "heal_hot_atk_ratio", 0.0),
            heal_hot_dur: jf(v, "heal_hot_dur", 0.0),
            heal_hot_max_stacks: ji(v, "heal_hot_max_stacks", 1),
            skill_range_ally_elem_ratio: jf(v, "skill_range_ally_elem_ratio", 0.0),
            range_ally_elem_dr: jf(v, "range_ally_elem_dr", 0.0),
            skill_stun_sec: jf(v, "skill_stun_sec", 0.0),
            skill_stun_prob: jf(v, "skill_stun_prob", 1.0),
            skill_bind_sec: jf(v, "skill_bind_sec", 0.0),
            skill_levitate_sec: jf(v, "skill_levitate_sec", 0.0),
            range_res_shred_pct: jf(v, "range_res_shred_pct", 0.0),
            range_def_shred_flat: jf(v, "range_def_shred_flat", 0.0),
            range_slow_pct: jf(v, "range_slow_pct", 0.0),
            skill_range_slow_pct: jf(v, "skill_range_slow_pct", 0.0),
            talent_fragile_pct: jf(v, "talent_fragile_pct", 0.0),
            skill_fragile_mult: jf(v, "skill_fragile_mult", 1.0),
            skill_arts_fragile_pct: jf(v, "skill_arts_fragile_pct", 0.0),
            talent_def_ignore_pct: jf(v, "talent_def_ignore_pct", 0.0),
            talent_res_ignore_pct: jf(v, "talent_res_ignore_pct", 0.0),
            ally_elem_type: ElemType::from_str_opt(v.get("ally_elem_type").and_then(Value::as_str)),
            ally_ep_per_hit_ratio: jf(v, "ally_ep_per_hit_ratio", 0.0),
            ally_ep_aura_ratio: jf(v, "ally_ep_aura_ratio", 0.0),
            ally_ep_scale: jf(v, "ally_ep_scale", 1.0),
            skill_ep_scale_mult: jf(v, "skill_ep_scale_mult", 1.0),
            skill_enemy_dot_dps: jf(v, "skill_enemy_dot_dps", 0.0),
            skill_enemy_dot_dur: jf(v, "skill_enemy_dot_dur", 0.0),
            talent_enemy_dot_dps: jf(v, "talent_enemy_dot_dps", 0.0),
            talent_enemy_dot_dur: jf(v, "talent_enemy_dot_dur", 0.0),
            talent_on_hit_slow_pct: jf(v, "talent_on_hit_slow_pct", 0.0),
            talent_on_hit_slow_dur: jf(v, "talent_on_hit_slow_dur", 0.0),
            skill_dp_on_hit: jf(v, "skill_dp_on_hit", 0.0),
            skill_dodge_prob: jf(v, "skill_dodge_prob", 0.0),
            skill_dodge_phys_only: jb(v, "skill_dodge_phys_only", false),
            skill_splash_radius: jf(v, "skill_splash_radius", 0.0),
            skill_evolve_cast_cnt: ji(v, "skill_evolve_cast_cnt", 0),
            skill_death_explode_scale: jf(v, "skill_death_explode_scale", 0.0),
            skill_death_explode_radius: jf(v, "skill_death_explode_radius", 1.7),
            skill_end_freeze_shatter_scale: jf(v, "skill_end_freeze_shatter_scale", 0.0),
            on_skill_kill_sp: jf(v, "on_skill_kill_sp", 0.0),
            range_ally_def_flat: jf(v, "range_ally_def_flat", 0.0),
            skill_range_ally_def_pct: jf(v, "skill_range_ally_def_pct", 0.0),
            skill_range_ally_atk_pct: jf(v, "skill_range_ally_atk_pct", 0.0),
            range_ally_res_flat: jf(v, "range_ally_res_flat", 0.0),
            skill_range_ally_res_pct: jf(v, "skill_range_ally_res_pct", 0.0),
            skill_range_ally_arts_dodge: jf(v, "skill_range_ally_arts_dodge", 0.0),
            skill_range_ally_heal_ratio: jf(v, "skill_range_ally_heal_ratio", 0.0),
            squad_prof_atk_pct: jf(v, "squad_prof_atk_pct", 0.0),
            squad_prof_def_pct: jf(v, "squad_prof_def_pct", 0.0),
            squad_prof_atk_target: js(v, "squad_prof_atk_target"),
            squad_prof_sp_aura: jf(v, "squad_prof_sp_aura", 0.0),
            squad_prof_sp_target: js(v, "squad_prof_sp_target"),
            squad_init_dp_bonus: jf(v, "squad_init_dp_bonus", 0.0),
            squad_prof_init_sp: jf(v, "squad_prof_init_sp", 0.0),
            squad_prof_init_sp_target: js(v, "squad_prof_init_sp_target"),
            squad_prof_cost_delta: jf(v, "squad_prof_cost_delta", 0.0),
            squad_prof_cost_target: js(v, "squad_prof_cost_target"),
            squad_prof_hp_pct: jf(v, "squad_prof_hp_pct", 0.0),
            squad_prof_hp_target: js(v, "squad_prof_hp_target"),
            next_deploy_cost_delta: jf(v, "next_deploy_cost_delta", 0.0),
            deployed_prof_cost_delta: jf(v, "deployed_prof_cost_delta", 0.0),
            deployed_prof_cost_target: js(v, "deployed_prof_cost_target"),
            heal_sp_bonus: jf(v, "heal_sp_bonus", 0.0),
            talent_dmg_threshold: jf(v, "talent_dmg_threshold", 0.0),
            skill_dmg_threshold_mult: jf(v, "skill_dmg_threshold_mult", 1.0),
            talent_reflect_atk_scale: jf(v, "talent_reflect_atk_scale", 0.0),
            talent_reflect_is_physical: jb(v, "talent_reflect_is_physical", false),
            talent_reflect_is_true: jb(v, "talent_reflect_is_true", false),
            talent_low_hp_arts_scale: jf(v, "talent_low_hp_arts_scale", 0.0),
            skill_low_hp_arts_mult: jf(v, "skill_low_hp_arts_mult", 1.0),
            talent_low_hp_enemy_atk_pct: jf(v, "talent_low_hp_enemy_atk_pct", 0.0),
            talent_atk_scale_base: jf(v, "talent_atk_scale_base", 1.0),
            talent_atk_scale_crowd: jf(v, "talent_atk_scale_crowd", 1.0),
            talent_atk_scale_crowd_cnt: ji(v, "talent_atk_scale_crowd_cnt", 3),
            merchant_cc_negate_dp: jf(v, "merchant_cc_negate_dp", 0.0),
            merchant_cc_counter_stun: jf(v, "merchant_cc_counter_stun", 0.0),
            skill_reflect_atk_scale: jf(v, "skill_reflect_atk_scale", 0.0),
            skill_reflect_is_physical: jb(v, "skill_reflect_is_physical", false),
            skill_reflect_uses_def: jb(v, "skill_reflect_uses_def", false),
            second_cast_infinite: jb(v, "second_cast_infinite", false),
            second_cast_atk: jf(v, "second_cast_atk", 0.0),
            second_cast_def: jf(v, "second_cast_def", 0.0),
            second_cast_bat: jf(v, "second_cast_bat", 0.0),
            infinite_dp_per_sec: jf(v, "infinite_dp_per_sec", 0.0),
            heal_barrier_atk_scale: jf(v, "heal_barrier_atk_scale", 0.0),
            heal_counter_atk_scale: jf(v, "heal_counter_atk_scale", 0.0),
            heal_counter_targets: ji(v, "heal_counter_targets", 3),
            heal_counter_radius: jf(v, "heal_counter_radius", 1.7),
            ammo_per_attack: ji(v, "ammo_per_attack", 1),
            ammo_only_on_status_heal: jb(v, "ammo_only_on_status_heal", false),
            spreadshooter_full_range_skill: jb(v, "spreadshooter_full_range_skill", false),
            skill_fragile_pct: jf(v, "skill_fragile_pct", 0.0),
            passive_zone_dps_ratio: jf(v, "passive_zone_dps_ratio", 0.0),
            skill_bonus_true_atk_scale: jf(v, "skill_bonus_true_atk_scale", 0.0),
            talent_revive_once: jb(v, "talent_revive_once", false),
            talent_revive_hp_mult: jf(v, "talent_revive_hp_mult", 0.5),
            talent_revive_aspd: jf(v, "talent_revive_aspd", 0.0),
            talent_revive_def_pct: jf(v, "talent_revive_def_pct", 0.0),
            talent_revive_freeze_sec: jf(v, "talent_revive_freeze_sec", 0.0),
            talent_on_damaged_cold_sec: jf(v, "talent_on_damaged_cold_sec", 0.0),
            periodic_sp_gain: jf(v, "periodic_sp_gain", 0.0),
            periodic_sp_interval: jf(v, "periodic_sp_interval", 0.0),
            time_stack_interval: jf(v, "time_stack_interval", 0.0),
            time_stack_max: ji(v, "time_stack_max", 0),
            time_stack_atk_pct: jf(v, "time_stack_atk_pct", 0.0),
            time_stack_def_pct: jf(v, "time_stack_def_pct", 0.0),
            innate_stealth: jb(v, "innate_stealth", false),
            skill_stealth: jb(v, "skill_stealth", false),
            on_deploy_aoe_atk_scale: jf(v, "on_deploy_aoe_atk_scale", 0.0),
            on_deploy_aoe_hits: ji(v, "on_deploy_aoe_hits", 1),
            on_deploy_global_heal: jf(v, "on_deploy_global_heal", 0.0),
            on_deploy_fragile_pct: jf(v, "on_deploy_fragile_pct", 0.0),
            on_deploy_fragile_dur: jf(v, "on_deploy_fragile_dur", 0.0),
            on_deploy_stun_sec: jf(v, "on_deploy_stun_sec", 0.0),
            on_deploy_res_shred_pct: jf(v, "on_deploy_res_shred_pct", 0.0),
            on_deploy_barrier_ratio: jf(v, "on_deploy_barrier_ratio", 0.0),
            on_deploy_def_pct: jf(v, "on_deploy_def_pct", 0.0),
            on_deploy_buff_dur: jf(v, "on_deploy_buff_dur", 0.0),
            free_first_deploy: jb(v, "free_first_deploy", false),
            tile_def_mult: jf(v, "tile_def_mult", 1.0),
            tile_regen_hps: jf(v, "tile_regen_hps", 0.0),
            tile_hazard_dps: jf(v, "tile_hazard_dps", 0.0),
            tile_air_atk_mult: jf(v, "tile_air_atk_mult", 1.0),
            tile_camouflage: jb(v, "tile_camouflage", false),
            skill_type: SkillType::from_str_opt(v.get("skill_type").and_then(Value::as_str)),
            max_charges: ji(v, "max_charges", 1),
            is_incantation_medic: jb(v, "is_incantation_medic", false),
            is_abjurer: jb(v, "is_abjurer", false),
            is_duelist: jb(v, "is_duelist", false),
            is_hunter: jb(v, "is_hunter", false),
            hunter_ammo_max: ji(v, "hunter_ammo_max", 8),
            is_loopshooter: jb(v, "is_loopshooter", false),
            skill_sleep_sec: jf(v, "skill_sleep_sec", 0.0),
            skill_fear_sec: jf(v, "skill_fear_sec", 0.0),
            tile_volcano_dmg: jf(v, "tile_volcano_dmg", 0.0),
            tile_volcano_cd: jf(v, "tile_volcano_cd", 0.0),
            tile_aspd_bonus: jf(v, "tile_aspd_bonus", 0.0),
            tile_atk_mult: jf(v, "tile_atk_mult", 1.0),
            tile_regen_pct_per_sec: jf(v, "tile_regen_pct_per_sec", 0.0),
            frontswing_sec: jf(v, "frontswing_sec", 0.0),
            unlock_at_sec: jf(v, "unlock_at_sec", 0.0),
            shift_mode: ShiftMode::from_str_opt(v.get("shift_mode").and_then(Value::as_str)),
            shift_force_level: ji(v, "shift_force_level", -99),
            shift_on_cast_instant: jb(v, "shift_on_cast_instant", false),
            shift_on_deploy: jb(v, "shift_on_deploy", false),
            shift_wall_stun_sec: jf(v, "shift_wall_stun_sec", 0.0),
            shift_move_true_dmg_per_tile: jf(v, "shift_move_true_dmg_per_tile", 0.0),
            shift_move_true_dmg_dur: jf(v, "shift_move_true_dmg_dur", 0.0),
            shift_global_weightless: jb(v, "shift_global_weightless", false),
            tile_force_bonus: ji(v, "tile_force_bonus", 0),
            shift_race_force_bonus: ji(v, "shift_race_force_bonus", 0),
            is_global_skill_range: jb(v, "is_global_skill_range", false),
            skill_splash_scale: jf(v, "skill_splash_scale", 1.0),
            skill_taunt_delta: ji(v, "skill_taunt_delta", 0),
            skill_ignore_dodge: jb(v, "skill_ignore_dodge", false),
            shift_push_other_in_range: jb(v, "shift_push_other_in_range", false),
            on_damaged_heal_flat: jf(v, "on_damaged_heal_flat", 0.0),
            on_damaged_heal_low_hp_flat: jf(v, "on_damaged_heal_low_hp_flat", 0.0),
            on_damaged_heal_low_hp_ratio: jf(v, "on_damaged_heal_low_hp_ratio", 0.5),
            skill_on_damaged_heal_mult: jf(v, "skill_on_damaged_heal_mult", 1.0),
            on_kill_hp_flat: jf(v, "on_kill_hp_flat", 0.0),
            on_kill_atk_flat: jf(v, "on_kill_atk_flat", 0.0),
            on_kill_stat_max_stacks: ji(v, "on_kill_stat_max_stacks", 0),
            on_kill_abyssal_share: jf(v, "on_kill_abyssal_share", 0.0),
            is_abyssal_hunter: jb(v, "is_abyssal_hunter", false),
            abyssal_aura_regen_pct: jf(v, "abyssal_aura_regen_pct", 0.0),
            abyssal_aura_dmg_red: jf(v, "abyssal_aura_dmg_red", 0.0),
            skill_lifesteal_ratio: jf(v, "skill_lifesteal_ratio", 0.0),
            is_anchor_dash_skill: jb(v, "is_anchor_dash_skill", false),
            anchor_impact_atk_scale: jf(v, "anchor_impact_atk_scale", 0.0),
            anchor_impact_stun_sec: jf(v, "anchor_impact_stun_sec", 0.0),
            anchor_impact_radius: jf(v, "anchor_impact_radius", 1.8),
            excluded: jb(v, "excluded", false),
            auto_spawn: v.get("auto_spawn").and_then(AutoSpawnSpec::from_value),
            redeploy: v.get("redeploy").and_then(RedeploySpec::from_value),
        }
    }
}

#[derive(Clone, Debug)]
pub struct EpisodeInput {
    pub allies: Vec<AllySpec>,
    pub deploy_order_uids: Vec<usize>,
    pub card_devices: Vec<CardDeviceDeploySpec>,
    pub script_actions: Vec<ScriptActionSpec>,
    pub respect_input_order: bool,
    pub dt: f64,
    #[allow(dead_code)]
    pub snapshot_interval: f64,
    #[allow(dead_code)]
    pub record_frames: bool,
    pub manual_control: bool,
}

impl EpisodeInput {
    pub fn from_json_str(json_str: &str) -> Result<Self, String> {
        let v: Value = serde_json::from_str(json_str).map_err(|e| format!("EpisodeInput JSON error: {e}"))?;
        let allies = v
            .get("allies")
            .and_then(Value::as_array)
            .map(|a| a.iter().map(AllySpec::from_value).collect())
            .unwrap_or_default();
        let deploy_order_uids = v
            .get("deploy_order_uids")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_u64).map(|x| x as usize).collect())
            .unwrap_or_default();
        let card_devices: Vec<CardDeviceDeploySpec> = serde_json::from_value(
            v.get("card_devices").cloned().unwrap_or(Value::Array(vec![])),
        )
        .map_err(|e| format!("card_devices error: {e}"))?;
        let script_actions = v
            .get("script_actions")
            .and_then(Value::as_array)
            .map(|a| a.iter().map(ScriptActionSpec::from_value).collect())
            .unwrap_or_default();
        Ok(Self {
            allies,
            deploy_order_uids,
            card_devices,
            script_actions,
            respect_input_order: jb(&v, "respect_input_order", false),
            dt: jf(&v, "dt", 0.20),
            snapshot_interval: jf(&v, "snapshot_interval", 999.0),
            record_frames: jb(&v, "record_frames", false),
            manual_control: jb(&v, "manual_control", false),
        })
    }
}

#[derive(Clone, Debug)]
pub struct SimEventOut {
    pub time_sec: f64,
    pub kind: String,
    pub actor: String,
    pub col: i32,
    pub row: i32,
    pub detail: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct SimFrameEnemyOut {
    pub uid: i32,
    pub col: f64,
    pub row: f64,
    pub hp_ratio: f64,
    pub is_fly: bool,
    pub is_boss: bool,
    pub is_stealth: bool,
    pub name: String,
    pub is_reviving: bool,
    pub enemy_id: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct SimFrameAllyOut {
    pub col: i32,
    pub row: i32,
    pub hp_ratio: f64,
    pub skill_active: bool,
    pub is_token: bool,
    pub label: String,
    pub direction: i32,
    pub role_tag: String,
    pub deploy_order: i32,
    pub owner_rc: Option<(i32, i32)>,
    pub shield_stacks: i32,
    pub barrier_ratio: f64,
    pub has_skill: bool,
    pub sp_ratio: f64,
    pub sp_ready: bool,
    pub skill_ratio: f64,
    pub ammo_left: i32,
    pub ammo_max: i32,
    pub is_infinite_active: bool,
    pub icon_id: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct SimFrameBlastOut {
    pub id: u32,
    pub col: f64,
    pub row: f64,
    pub radius: f64,
    pub is_arts: bool,
    pub actor: String,
    pub shape: &'static str,
    pub progress: f64,
    pub dur: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct SimFrameProjectileOut {
    pub id: u32,
    pub from_col: f64,
    pub from_row: f64,
    pub from_z: f64,
    pub to_col: f64,
    pub to_row: f64,
    pub to_z: f64,
    pub progress: f64,
    pub dur: f64,
    pub kind: String,
    pub skill_boost: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct SimFrameOut {
    pub time_sec: f64,
    pub dp: f64,
    pub life_points: i32,
    pub killed: i32,
    pub total_enemies: i32,
    pub enemies: Vec<SimFrameEnemyOut>,
    pub allies: Vec<SimFrameAllyOut>,
    pub deploy_used: i32,
    pub deploy_limit: i32,
    pub next_deploy_label: String,
    pub next_deploy_cost: i32,
    pub retreat_count: i32,
    pub blasts: Vec<SimFrameBlastOut>,
    pub projectiles: Vec<SimFrameProjectileOut>,
    pub cooldowns: Vec<(String, f64)>,
    pub danger_cells: Vec<(i32, i32, f64, f64)>,
}

#[derive(Clone, Debug)]
pub struct SimResultOut {
    pub cleared: bool,
    pub stars: i32,
    pub life_points_left: i32,
    pub max_life_points: i32,
    pub enemies_killed: i32,
    pub total_enemies: i32,
    pub leaked_count: i32,
    pub ally_deaths: i32,
    pub duration_sec: f64,
    pub peak_dp_wait_sec: f64,
    pub retreats: i32,
    pub unkilled_damage_progress: f64,
    pub boss_damage_progress: f64,
    pub events: Vec<SimEventOut>,
    pub frames_json: String,
}

// ---------------------------------------------------------------------------
// Zero-JSON CompiledLoadoutPool & Gene Materializer (for fast multi-mode GA)
// ---------------------------------------------------------------------------

#[inline]
pub fn rotate_offset_to_topdown(row_off: i32, col_off: i32, direction: i32) -> (i32, i32) {
    match direction.rem_euclid(4) {
        0 => (-row_off, col_off),
        1 => (col_off, row_off),
        2 => (row_off, -col_off),
        _ => (-col_off, -row_off),
    }
}

pub fn project_range_to_grid(
    anchor_row: i32,
    anchor_col: i32,
    direction: i32,
    offsets: &[(i32, i32)],
    rows: i32,
    cols: i32,
) -> Vec<(i32, i32)> {
    let mut out: Vec<(i32, i32)> = Vec::with_capacity(offsets.len());
    for &(r_off, c_off) in offsets {
        let (dr, dc) = rotate_offset_to_topdown(r_off, c_off, direction);
        let nr = anchor_row + dr;
        let nc = anchor_col + dc;
        if nr >= 0 && nr < rows && nc >= 0 && nc < cols && !out.contains(&(nr, nc)) {
            out.push((nr, nc));
        }
    }
    out
}

#[derive(Clone, Debug)]
pub struct PhaseStatCurve {
    pub phase: i32,
    pub max_level: i32,
    pub min_hp: f64,
    pub max_hp: f64,
    pub min_atk: f64,
    pub max_atk: f64,
    pub min_def: f64,
    pub max_def: f64,
    pub min_res: f64,
    pub max_res: f64,
    pub favor_hp: f64,
    pub favor_atk: f64,
    pub favor_def: f64,
    pub favor_res: f64,
    pub bonus_hp: f64,
    pub bonus_atk: f64,
    pub bonus_def: f64,
    pub bonus_res: f64,
    pub tal_hp_mul: f64,
    pub tal_atk_mul: f64,
    pub tal_def_mul: f64,
    pub ref_hp: f64,
    pub ref_base_atk: f64,
    pub ref_base_def: f64,
    pub rune_hp_mul: f64,
    pub rune_atk_mul: f64,
    pub rune_def_mul: f64,
}

impl PhaseStatCurve {
    pub fn from_value(v: &Value) -> Self {
        Self {
            phase: ji(v, "phase", 2),
            max_level: ji(v, "max_level", 90).max(1),
            min_hp: jf(v, "min_hp", 1000.0),
            max_hp: jf(v, "max_hp", 2000.0),
            min_atk: jf(v, "min_atk", 400.0),
            max_atk: jf(v, "max_atk", 700.0),
            min_def: jf(v, "min_def", 100.0),
            max_def: jf(v, "max_def", 300.0),
            min_res: jf(v, "min_res", 0.0),
            max_res: jf(v, "max_res", 0.0),
            favor_hp: jf(v, "favor_hp", 0.0),
            favor_atk: jf(v, "favor_atk", 0.0),
            favor_def: jf(v, "favor_def", 0.0),
            favor_res: jf(v, "favor_res", 0.0),
            bonus_hp: jf(v, "bonus_hp", 0.0),
            bonus_atk: jf(v, "bonus_atk", 0.0),
            bonus_def: jf(v, "bonus_def", 0.0),
            bonus_res: jf(v, "bonus_res", 0.0),
            tal_hp_mul: jf(v, "tal_hp_mul", 1.0),
            tal_atk_mul: jf(v, "tal_atk_mul", 1.0),
            tal_def_mul: jf(v, "tal_def_mul", 1.0),
            ref_hp: jf(v, "ref_hp", 2000.0).max(1.0),
            ref_base_atk: jf(v, "ref_base_atk", 500.0).max(1.0),
            ref_base_def: jf(v, "ref_base_def", 200.0).max(1.0),
            rune_hp_mul: jf(v, "rune_hp_mul", 1.0),
            rune_atk_mul: jf(v, "rune_atk_mul", 1.0),
            rune_def_mul: jf(v, "rune_def_mul", 1.0),
        }
    }

    pub fn apply_to_ally(&self, ally: &mut AllySpec, level: i32, favor_percent: i32) {
        let lvl = level.clamp(1, self.max_level);
        let t = if self.max_level <= 1 {
            0.0
        } else {
            ((lvl - 1) as f64) / ((self.max_level - 1) as f64)
        };
        let u = (favor_percent.clamp(0, 100) as f64) / 100.0;

        let mut hp = ((self.min_hp + t * (self.max_hp - self.min_hp) + u * self.favor_hp).round()
            + self.bonus_hp)
            .max(300.0);
        let mut b_atk = ((self.min_atk + t * (self.max_atk - self.min_atk) + u * self.favor_atk).round()
            + self.bonus_atk)
            .max(50.0);
        let mut b_def = ((self.min_def + t * (self.max_def - self.min_def) + u * self.favor_def).round()
            + self.bonus_def)
            .max(0.0);
        let res = ((self.min_res + t * (self.max_res - self.min_res) + u * self.favor_res).round()
            + self.bonus_res)
            .max(0.0);

        if (self.tal_hp_mul - 1.0).abs() > 1e-6 {
            hp = (hp * self.tal_hp_mul).round();
        }
        if (self.tal_atk_mul - 1.0).abs() > 1e-6 {
            b_atk = (b_atk * self.tal_atk_mul).round();
        }
        if (self.tal_def_mul - 1.0).abs() > 1e-6 {
            b_def = (b_def * self.tal_def_mul).round();
        }

        if (self.rune_hp_mul - 1.0).abs() > 1e-6 {
            hp = (hp * self.rune_hp_mul).max(100.0);
        }
        if (self.rune_atk_mul - 1.0).abs() > 1e-6 {
            b_atk *= self.rune_atk_mul;
        }
        if (self.rune_def_mul - 1.0).abs() > 1e-6 {
            b_def *= self.rune_def_mul;
        }

        let hp_scale = hp / self.ref_hp.max(1.0);
        let atk_scale = b_atk / self.ref_base_atk.max(1.0);
        let def_scale = if self.ref_base_def > 1.0 {
            b_def / self.ref_base_def
        } else {
            1.0
        };

        ally.max_hp = hp;
        ally.base_atk = b_atk;
        ally.active_atk = (ally.active_atk * atk_scale).max(b_atk * 0.5);
        if ally.second_cast_atk > 0.0 {
            ally.second_cast_atk *= atk_scale;
        }
        ally.base_def = b_def;
        ally.active_def *= def_scale;
        if ally.second_cast_def > 0.0 {
            ally.second_cast_def *= def_scale;
        }
        ally.res = res;
        if ally.self_hps > 0.0 {
            ally.self_hps *= hp_scale;
        }
        if ally.unblocked_regen_hps > 0.0 {
            ally.unblocked_regen_hps *= hp_scale;
        }
        if ally.global_regen_hps > 0.0 {
            ally.global_regen_hps *= hp_scale;
        }
        if ally.skill_regen_hps > 0.0 {
            ally.skill_regen_hps *= hp_scale;
        }
        if ally.skill_hp_drain_hps > 0.0 {
            ally.skill_hp_drain_hps *= hp_scale;
        }
        if ally.skill_enemy_dot_dps > 0.0 {
            ally.skill_enemy_dot_dps *= atk_scale;
        }
        if ally.talent_enemy_dot_dps > 0.0 {
            ally.talent_enemy_dot_dps *= atk_scale;
        }
    }
}

#[derive(Clone, Debug)]
pub struct LoadoutTemplateData {
    pub ally: AllySpec,
    pub base_offsets: Vec<(i32, i32)>,
    pub skill_offsets: Vec<(i32, i32)>,
    pub stat_curve: Option<PhaseStatCurve>,
    pub is_card_device: bool,
    pub card_kind: DeviceKind,
    pub card_device_id: String,
    pub card_cost: f64,
    pub card_arm_sec: f64,
    pub base_ling_dragon_cost: f64,
    pub token_respawn_delta: f64,
}

impl LoadoutTemplateData {
    pub fn from_value(v: &Value) -> Self {
        let is_card = jb(v, "is_card_device", false);
        let ally = if is_card {
            AllySpec::default()
        } else {
            v.get("ally").map(AllySpec::from_value).unwrap_or_default()
        };
        let stat_curve = v
            .get("stat_curve")
            .filter(|sv| sv.is_object())
            .map(PhaseStatCurve::from_value);
        let card_kind: DeviceKind = v
            .get("card_kind")
            .and_then(|kv| serde_json::from_value(kv.clone()).ok())
            .unwrap_or(DeviceKind::Other);
        let base_ling_dragon_cost = jf(v, "base_ling_dragon_cost", ally.deploy_cost);
        let token_respawn_delta = jf(v, "token_respawn_delta", 0.0);
        Self {
            ally,
            base_offsets: parse_cells(v, "base_offsets"),
            skill_offsets: parse_cells(v, "skill_offsets"),
            stat_curve,
            is_card_device: is_card,
            card_kind,
            card_device_id: js(v, "card_device_id"),
            card_cost: jf(v, "card_cost", 5.0),
            card_arm_sec: jf(v, "card_arm_sec", 0.0),
            base_ling_dragon_cost,
            token_respawn_delta,
        }
    }
}

#[derive(Clone, Debug)]
pub struct LoadoutPoolData {
    pub templates: Vec<LoadoutTemplateData>,
    pub stage_card_stocks: Vec<(String, i32)>,
}

impl LoadoutPoolData {
    pub fn from_json_str(json_str: &str) -> Result<Self, String> {
        let v: Value =
            serde_json::from_str(json_str).map_err(|e| format!("LoadoutPool JSON error: {e}"))?;
        let templates = v
            .get("templates")
            .and_then(Value::as_array)
            .map(|arr| arr.iter().map(LoadoutTemplateData::from_value).collect())
            .unwrap_or_default();
        let mut stage_card_stocks: Vec<(String, i32)> = Vec::new();
        if let Some(obj) = v.get("stage_card_stocks").and_then(Value::as_object) {
            for (k, cnt) in obj {
                if let Some(n) = cnt.as_i64() {
                    if n > 0 {
                        stage_card_stocks.push((k.clone(), n as i32));
                    }
                }
            }
        }
        Ok(Self {
            templates,
            stage_card_stocks,
        })
    }
}

#[pyclass]
#[derive(Clone)]
pub struct CompiledLoadoutPool {
    pub data: Arc<LoadoutPoolData>,
}

#[pymethods]
impl CompiledLoadoutPool {
    #[staticmethod]
    pub fn from_json(json_str: &str) -> PyResult<Self> {
        let data = LoadoutPoolData::from_json_str(json_str)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        Ok(Self {
            data: Arc::new(data),
        })
    }

    #[getter]
    pub fn size(&self) -> usize {
        self.data.templates.len()
    }
}

#[derive(Clone, Debug)]
pub struct GeneUnitInput {
    pub pool_idx: usize,
    pub row: i32,
    pub col: i32,
    pub direction: i32,
    pub level: i32,          // < 0 means keep template's precompiled stats
    pub favor: i32,          // < 0 means keep template's precompiled stats
    pub skill_timing_id: u8, // 0..4
    pub retreat_policy_id: u8, // 0..4
    pub owner_slot: i32,     // -1 or slot index in episode's units
    pub pre_deployed: bool,
    pub redeploy: Option<(f64, i32, i32, i32, i32)>, // (trigger_time_sec, trigger_kills, new_row, new_col, new_dir)
    pub mine_delay: f64,
    pub mine_kills: i32,
}

#[derive(Clone, Debug)]
pub struct GeneEpisodeInput {
    pub dt: f64,
    pub respect_input_order: bool,
    pub units: Vec<GeneUnitInput>,
}

pub fn materialize_gene_episode(
    stage: &StageData,
    pool: &LoadoutPoolData,
    ep: &GeneEpisodeInput,
) -> EpisodeInput {
    let mut allies: Vec<AllySpec> = Vec::with_capacity(ep.units.len());
    let mut card_devices: Vec<CardDeviceDeploySpec> = Vec::new();
    let mut slot_to_uid: Vec<i32> = vec![-1; ep.units.len()];
    let mut slot_level: Vec<i32> = vec![-1; ep.units.len()];
    let mut slot_phase: Vec<i32> = vec![-1; ep.units.len()];
    let mut stock_left: Vec<(String, i32)> = pool.stage_card_stocks.clone();

    for (slot_i, gu) in ep.units.iter().enumerate() {
        let Some(tmpl) = pool.templates.get(gu.pool_idx) else {
            continue;
        };
        if tmpl.is_card_device {
            if gu.row >= 0 && gu.row < stage.rows && gu.col >= 0 && gu.col < stage.cols {
                if let Some((_, rem)) = stock_left
                    .iter_mut()
                    .find(|(id, _)| *id == tmpl.card_device_id)
                {
                    if *rem > 0 {
                        *rem -= 1;
                        card_devices.push(CardDeviceDeploySpec {
                            kind: tmpl.card_kind,
                            device_id: tmpl.card_device_id.clone(),
                            row: gu.row,
                            col: gu.col,
                            direction: gu.direction.rem_euclid(4),
                            cost: tmpl.card_cost,
                            arm_sec: tmpl.card_arm_sec,
                            scripted: false,
                            min_kills: gu.mine_kills.max(0),
                            min_time_sec: gu.mine_delay.max(0.0),
                        });
                    }
                }
            }
            continue;
        }

        let uid = allies.len();
        slot_to_uid[slot_i] = uid as i32;
        slot_level[slot_i] = gu.level;
        slot_phase[slot_i] = tmpl.stat_curve.as_ref().map_or(2, |c| c.phase);

        let mut a = tmpl.ally.clone();
        a.uid = uid;
        a.row = gu.row;
        a.col = gu.col;
        a.direction = gu.direction.rem_euclid(4);
        if gu.pre_deployed {
            a.pre_deployed = true;
        }
        a.skill_timing = SkillTiming::from_id(gu.skill_timing_id);
        a.retreat_policy = RetreatPolicy::from_id(gu.retreat_policy_id);

        // Dynamic (level, favor_percent) scaling if requested
        if (gu.level >= 1 || gu.favor >= 0) && !a.is_token {
            if let Some(curve) = &tmpl.stat_curve {
                let eff_lvl = if gu.level >= 1 { gu.level } else { curve.max_level };
                let eff_fav = if gu.favor >= 0 { gu.favor } else { 100 };
                curve.apply_to_ally(&mut a, eff_lvl, eff_fav);
            }
        }

        a.base_range_offsets = tmpl.base_offsets.clone();
        a.skill_range_offsets = if tmpl.skill_offsets.is_empty() {
            tmpl.base_offsets.clone()
        } else {
            tmpl.skill_offsets.clone()
        };
        // Project exact rotated attack & skill ranges from template offsets
        a.base_cells = project_range_to_grid(
            a.row,
            a.col,
            a.direction,
            &tmpl.base_offsets,
            stage.rows,
            stage.cols,
        );
        a.skill_cells = if tmpl.skill_offsets.is_empty() {
            a.base_cells.clone()
        } else {
            project_range_to_grid(
                a.row,
                a.col,
                a.direction,
                &tmpl.skill_offsets,
                stage.rows,
                stage.cols,
            )
        };

        // Apply exact tile environment modifiers from CompiledStage tile grid
        if let Some(cell) = stage.cell(a.row, a.col) {
            a.tile_def_mult = cell.tile_def_mult;
            a.tile_regen_hps = cell.tile_regen_hps;
            a.tile_regen_pct_per_sec = cell.tile_regen_pct_per_sec;
            a.tile_hazard_dps = if a.is_trap || a.is_skadi2_seaborn {
                0.0
            } else {
                cell.tile_hazard_dps
            };
            a.tile_volcano_dmg = cell.tile_volcano_dmg;
            a.tile_volcano_cd = cell.tile_volcano_cd;
            a.tile_aspd_bonus = cell.tile_aspd_bonus;
            a.tile_atk_mult = cell.tile_atk_mult;
            a.tile_air_atk_mult = cell.tile_air_atk_mult;
            a.tile_camouflage = cell.tile_camouflage;
            a.tile_force_bonus = cell.tile_force_bonus;
        }

        // Optional timed mid-battle redeploy relocation
        if let Some((trig_t, trig_k, nr, nc, nd)) = gu.redeploy {
            if nr >= 0 && nr < stage.rows && nc >= 0 && nc < stage.cols {
                let nd4 = nd.rem_euclid(4);
                let new_base = project_range_to_grid(
                    nr,
                    nc,
                    nd4,
                    &tmpl.base_offsets,
                    stage.rows,
                    stage.cols,
                );
                let new_skill = if tmpl.skill_offsets.is_empty() {
                    new_base.clone()
                } else {
                    project_range_to_grid(
                        nr,
                        nc,
                        nd4,
                        &tmpl.skill_offsets,
                        stage.rows,
                        stage.cols,
                    )
                };
                a.redeploy = Some(RedeploySpec {
                    trigger_time_sec: trig_t.max(0.0),
                    trigger_kills: trig_k.max(0),
                    new_row: nr,
                    new_col: nc,
                    new_direction: nd4,
                    new_base_cells: new_base,
                    new_skill_cells: new_skill,
                });
            }
        }

        allies.push(a);
    }

    // Resolve token -> owner links + token_respawn_delta + Ling E2 Lv60 dragon cost discount
    for (slot_i, gu) in ep.units.iter().enumerate() {
        let uid_i32 = slot_to_uid[slot_i];
        if uid_i32 < 0 {
            continue;
        }
        let uid = uid_i32 as usize;
        if !allies[uid].is_token {
            continue;
        }
        let mut resolved_owner: i32 = -1;
        if gu.owner_slot >= 0 && (gu.owner_slot as usize) < slot_to_uid.len() {
            resolved_owner = slot_to_uid[gu.owner_slot as usize];
        }
        if resolved_owner < 0 {
            let cid = allies[uid].char_id.clone();
            for other in &allies {
                if !other.is_token && other.char_id == cid {
                    resolved_owner = other.uid as i32;
                    break;
                }
            }
        }
        allies[uid].owner_uid = resolved_owner;
        if resolved_owner >= 0 {
            let ouid = resolved_owner as usize;
            let orow = allies[ouid].row;
            let ocol = allies[ouid].col;
            allies[uid].owner_rc = Some((orow, ocol));
            let o_slot_opt = (0..slot_to_uid.len()).find(|&si| slot_to_uid[si] == resolved_owner);
            if let Some(o_slot) = o_slot_opt {
                if let Some(otmpl) = pool.templates.get(ep.units[o_slot].pool_idx) {
                    let rdelta = otmpl.token_respawn_delta;
                    if rdelta.abs() > 1e-6 {
                        allies[uid].respawn_time = (allies[uid].respawn_time + rdelta).max(1.0);
                    }
                }
            }
            if allies[uid].is_ling_dragon {
                if let Some(tmpl) = pool.templates.get(gu.pool_idx) {
                    if let Some(o_slot) = o_slot_opt {
                        if slot_level[o_slot] >= 1 {
                            let op_ph = slot_phase[o_slot];
                            let op_lv = slot_level[o_slot];
                            allies[uid].deploy_cost = if op_ph >= 2 && op_lv >= 60 {
                                (tmpl.base_ling_dragon_cost - 5.0).max(4.0)
                            } else {
                                tmpl.base_ling_dragon_cost
                            };
                        }
                    }
                }
            }
        }
    }

    // Build deploy_order_uids: each operator immediately followed by its owned tokens
    // (matches `compile_episode_json` deploy_queue ordering).
    let mut deploy_order_uids: Vec<usize> = Vec::with_capacity(allies.len());
    let mut used_tok: Vec<bool> = vec![false; allies.len()];
    for a in &allies {
        if !a.is_token {
            deploy_order_uids.push(a.uid);
            for t in &allies {
                if t.is_token && !used_tok[t.uid] && t.owner_uid == a.uid as i32 {
                    deploy_order_uids.push(t.uid);
                    used_tok[t.uid] = true;
                }
            }
        }
    }
    for t in &allies {
        if t.is_token && !used_tok[t.uid] {
            deploy_order_uids.push(t.uid);
        }
    }

    EpisodeInput {
        allies,
        deploy_order_uids,
        card_devices,
        script_actions: Vec::new(),
        respect_input_order: ep.respect_input_order,
        dt: ep.dt,
        snapshot_interval: 9999.0,
        record_frames: false,
        manual_control: false,
    }
}
