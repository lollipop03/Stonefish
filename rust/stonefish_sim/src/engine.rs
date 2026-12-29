use std::sync::Arc;

use crate::physics::{
    calc_damage, enemy_tile_rc, find_ground_path_rs, segment_circle_entry, shift_pull_params,
    shift_push_params, SHIFT_DIR_VECTORS,
};
use crate::types::*;

/// Compact grid bitset for O(1) range & stealth-reveal checks (supports up to 256 tiles in 4 u64s).
#[derive(Clone, Debug, Default)]
pub struct GridMask {
    cols: i32,
    rows: i32,
    words: [u64; 4],
}

impl GridMask {
    pub fn new(rows: i32, cols: i32) -> Self {
        Self {
            rows,
            cols,
            words: [0; 4],
        }
    }

    pub fn from_cells(rows: i32, cols: i32, cells: &[(i32, i32)]) -> Self {
        let mut m = Self::new(rows, cols);
        for &(r, c) in cells {
            m.set(r, c);
        }
        m
    }

    #[inline]
    pub fn clear(&mut self) {
        self.words = [0; 4];
    }

    #[inline]
    pub fn set(&mut self, r: i32, c: i32) {
        if r >= 0 && r < self.rows && c >= 0 && c < self.cols {
            let idx = (r * self.cols + c) as usize;
            if idx < 256 {
                self.words[idx >> 6] |= 1u64 << (idx & 63);
            }
        }
    }

    #[inline]
    pub fn contains(&self, r: i32, c: i32) -> bool {
        if r >= 0 && r < self.rows && c >= 0 && c < self.cols {
            let idx = (r * self.cols + c) as usize;
            if idx < 256 {
                return (self.words[idx >> 6] & (1u64 << (idx & 63))) != 0;
            }
        }
        false
    }

    #[inline]
    pub fn intersects(&self, other: &GridMask) -> bool {
        ((self.words[0] & other.words[0])
            | (self.words[1] & other.words[1])
            | (self.words[2] & other.words[2])
            | (self.words[3] & other.words[3]))
            != 0
    }

    #[inline]
    pub fn union_with(&mut self, other: &GridMask) {
        for i in 0..4 {
            self.words[i] |= other.words[i];
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        (self.words[0] | self.words[1] | self.words[2] | self.words[3]) == 0
    }
}

#[derive(Clone, Debug)]
pub struct AllyState {
    pub spec: AllySpec,
    pub row: i32,
    pub col: i32,
    pub direction: i32,
    pub base_mask: GridMask,
    pub skill_mask: GridMask,
    pub orig_row: i32,
    pub orig_col: i32,
    pub orig_base_mask: GridMask,
    pub orig_skill_mask: GridMask,
    pub max_hp: f64,
    pub hp: f64,
    pub deployed: bool,
    pub deploy_order: i32,
    pub deploy_count: i32,
    pub last_paid_cost: f64,
    pub deployed_at_sec: f64,
    pub has_cast_skill: bool,
    pub skill_cast_count: i32,
    pub retreat_count: i32,
    pub permanently_retired: bool,
    pub cooldown_left: f64,
    pub atk_cd: f64,
    pub sp: f64,
    pub skill_left: f64,
    pub skill_elapsed_sec: f64,
    pub ammo_left: i32,
    pub infinite_on: bool,
    pub trap_stock: i32,
    pub def_debuff_pct: f64,
    pub def_debuff_left: f64,
    pub def_debuff_flat: f64,
    pub def_debuff_flat_left: f64,
    pub elem_gauge: f64,
    pub elem_type_active: ElemType,
    pub corrosion_def_loss: f64,
    pub burn_res_debuff_left: f64,
    pub necrosis_left: f64,
    pub cold_left: f64,
    pub frozen_left: f64,
    pub aspd_debuff: f64,
    pub aspd_debuff_left: f64,
    pub dot_burn_dps: f64,
    pub dot_burn_left: f64,
    pub dot_burn_burst: f64,
    pub bound_by_eid: i32,
    pub bind_left: f64,
    pub bind_dps: f64,
    pub shield_stacks: i32,
    pub shield_timer: f64,
    pub barrier_hp: f64,
    pub kill_aspd_stacks: i32,
    pub undying_left: f64,
    pub undying_triggered: bool,
    pub skill_invuln_left: f64,
    pub skill_hp_applied: f64,
    pub stun_left: f64,
    pub status_res_left: f64,
    pub liberator_charge: f64,
    pub doll_left: f64,
    pub devoured_by_eid: i32,
    pub revived_second_life: bool,
    pub mystic_charges: i32,
    pub funnel_target_eid: i32,
    pub funnel_ramp_hits: i32,
    pub merchant_dp_timer: f64,
    pub periodic_sp_timer: f64,
    pub time_stacks: i32,
    pub time_stack_timer: f64,
    pub deploy_def_buff_left: f64,
    pub deploy_def_buff_total: f64,
    pub hunter_ammo: i32,
    pub tile_volcano_timer: f64,
    pub was_engaging: bool,
    pub on_damaged_dot_cd: f64,
    pub kill_stat_stacks: i32,
    pub abyssal_bonus_hp_applied: f64,
    pub abyssal_bonus_atk_flat: f64,
    pub anchor_dashed: bool,
    pub first_hit_eids: Vec<usize>,
    pub hot_hps: f64,
    pub hot_elem_hps: f64,
    pub hot_left: f64,
    pub hot_stacks: i32,
    pub blocked_enemy_ids: Vec<usize>,
    pub is_auto_spawned: bool,
    pub despawn_on_owner_skill_end: bool,
    pub despawn_at_sec: f64,
    pub auto_trap_stun_sec: f64,
    pub auto_trap_sluggish_sec: f64,
    pub skill_usage_mode: SkillUsageMode,
    pub skill_times_left: i32,
    pub is_higher_form: bool,
    pub deploy_limit_cost: i32,
    pub token_life_left: f64,
    pub block_override: i32,
    pub targets_override: i32,
    pub atk_mult_override: f64,
    pub def_mult_override: f64,
    pub relocated_once: bool,
}

impl AllyState {
    pub fn from_spec(spec: AllySpec, rows: i32, cols: i32) -> Self {
        let base_mask = GridMask::from_cells(rows, cols, &spec.base_cells);
        let skill_mask = GridMask::from_cells(rows, cols, &spec.skill_cells);
        let max_hp = spec.max_hp;
        let row = spec.row;
        let col = spec.col;
        let direction = spec.direction;
        let trap_stock = spec.trap_stock;
        let hunter_ammo = spec.hunter_ammo_max;
        let tile_volcano_timer = spec.tile_volcano_cd;
        let skill_usage_mode = spec.skill_usage_mode;
        let skill_times_left = spec.skill_times_limit.max(1);
        let deploy_limit_cost = if spec.uses_deploy_limit { 1 } else { 0 };
        let token_life_left = spec.token_duration_sec;
        Self {
            spec,
            row,
            col,
            direction,
            orig_row: row,
            orig_col: col,
            orig_base_mask: base_mask.clone(),
            orig_skill_mask: skill_mask.clone(),
            base_mask,
            skill_mask,
            max_hp,
            hp: max_hp,
            deployed: false,
            deploy_order: 0,
            deploy_count: 0,
            last_paid_cost: 0.0,
            deployed_at_sec: 0.0,
            has_cast_skill: false,
            skill_cast_count: 0,
            retreat_count: 0,
            permanently_retired: false,
            cooldown_left: 0.0,
            atk_cd: 0.0,
            sp: 0.0,
            skill_left: 0.0,
            skill_elapsed_sec: 0.0,
            ammo_left: 0,
            infinite_on: false,
            trap_stock,
            def_debuff_pct: 0.0,
            def_debuff_left: 0.0,
            def_debuff_flat: 0.0,
            def_debuff_flat_left: 0.0,
            elem_gauge: 0.0,
            elem_type_active: ElemType::None,
            corrosion_def_loss: 0.0,
            burn_res_debuff_left: 0.0,
            necrosis_left: 0.0,
            cold_left: 0.0,
            frozen_left: 0.0,
            aspd_debuff: 0.0,
            aspd_debuff_left: 0.0,
            dot_burn_dps: 0.0,
            dot_burn_left: 0.0,
            dot_burn_burst: 0.0,
            bound_by_eid: -1,
            bind_left: 0.0,
            bind_dps: 0.0,
            shield_stacks: 0,
            shield_timer: 0.0,
            barrier_hp: 0.0,
            kill_aspd_stacks: 0,
            undying_left: 0.0,
            undying_triggered: false,
            skill_invuln_left: 0.0,
            skill_hp_applied: 0.0,
            stun_left: 0.0,
            status_res_left: 0.0,
            liberator_charge: 0.0,
            doll_left: 0.0,
            devoured_by_eid: -1,
            revived_second_life: false,
            mystic_charges: 0,
            funnel_target_eid: -1,
            funnel_ramp_hits: 0,
            merchant_dp_timer: 3.0,
            periodic_sp_timer: 0.0,
            time_stacks: 0,
            time_stack_timer: 0.0,
            deploy_def_buff_left: 0.0,
            deploy_def_buff_total: 0.0,
            hunter_ammo,
            tile_volcano_timer,
            was_engaging: false,
            on_damaged_dot_cd: 0.0,
            kill_stat_stacks: 0,
            abyssal_bonus_hp_applied: 0.0,
            abyssal_bonus_atk_flat: 0.0,
            anchor_dashed: false,
            first_hit_eids: Vec::new(),
            hot_hps: 0.0,
            hot_elem_hps: 0.0,
            hot_left: 0.0,
            hot_stacks: 0,
            blocked_enemy_ids: Vec::new(),
            is_auto_spawned: false,
            despawn_on_owner_skill_end: false,
            despawn_at_sec: 0.0,
            auto_trap_stun_sec: 0.0,
            auto_trap_sluggish_sec: 0.0,
            skill_usage_mode,
            skill_times_left,
            is_higher_form: false,
            deploy_limit_cost,
            token_life_left,
            block_override: 0,
            targets_override: 0,
            atk_mult_override: 1.0,
            def_mult_override: 1.0,
            relocated_once: false,
        }
    }

    #[inline]
    pub fn is_skill_active(&self) -> bool {
        self.skill_left > 0.0 || self.infinite_on || self.ammo_left > 0
    }

    #[inline]
    pub fn current_deploy_cost(&self) -> f64 {
        if self.spec.free_first_deploy && self.deploy_count == 0 {
            return 0.0;
        }
        if self.spec.is_token || self.deploy_count <= 0 || self.spec.no_redeploy_cost_inflation {
            return self.spec.deploy_cost;
        }
        if self.deploy_count == 1 {
            return (self.spec.deploy_cost * 1.5).floor();
        }
        (self.spec.deploy_cost * 2.0).floor()
    }

    #[inline]
    pub fn retreat_refund_dp(&self) -> f64 {
        if self.spec.is_trap || self.last_paid_cost <= 0.0 {
            return 0.0;
        }
        (self.last_paid_cost * self.spec.retreat_refund_ratio).floor()
    }

    #[inline]
    pub fn is_untargetable_ranged(&self) -> bool {
        if self.devoured_by_eid >= 0 {
            return true;
        }
        if self.spec.tile_camouflage || self.spec.innate_stealth {
            return true;
        }
        if self.spec.skill_stealth && self.is_skill_active() {
            return true;
        }
        false
    }
}

#[derive(Clone, Debug)]
pub struct EnemyState {
    pub eid: usize,
    pub spec_idx: usize,
    pub route_idx: usize,
    pub col: f64,
    pub row: f64,
    pub hp: f64,
    pub max_hp: f64,
    pub wave_idx: i32,
    pub step_idx: usize,
    pub wait_left: f64,
    pub wait_until_play_time: f64,
    pub invisible: bool,
    pub alive: bool,
    pub leaked: bool,
    pub blocked_by_uid: i32, // -1 if unblocked
    pub atk_cd: f64,
    pub revived_once: bool,
    pub revive_invuln: f64,
    pub revive_invuln_total: f64,
    pub silenced_left: f64,
    pub slow_left: f64,
    pub slow_pct: f64,
    pub stun_left: f64,
    pub bind_left: f64,
    pub sluggish_left: f64,
    pub cold_left: f64,
    pub frozen_left: f64,
    pub levitate_left: f64,
    pub sleep_left: f64,
    pub fear_left: f64,
    pub unbalance_left: f64,
    pub shift_vx: f64,
    pub shift_vy: f64,
    pub shift_is_pull: bool,
    pub shift_rem_dist: f64,
    pub shift_wall_stun_sec: f64,
    pub shift_source_uid: i32,
    pub pit_killed: bool,
    pub move_true_dmg_per_tile: f64,
    pub move_true_dmg_left: f64,
    pub def_shred_flat: f64,
    pub def_shred_pct: f64,
    pub res_shred_flat: f64,
    pub res_shred_pct: f64,
    pub shred_left: f64,
    pub fragile_pct: f64,
    pub arts_fragile_pct: f64,
    pub fragile_left: f64,
    pub dot_dps: f64,
    pub dot_left: f64,
    pub dot_sources: Vec<(usize, f64, f64)>,
    pub elem_gauge: f64,
    pub elem_type_active: ElemType,
    pub necrosis_left: f64,
    pub burn_res_debuff_left: f64,
    pub aoe_skill_cd: f64,
    pub power_skill_cd: f64,
    pub dot_skill_cd: f64,
    pub heal_skill_cd: f64,
    pub bind_cd: f64,
    pub summon_cd: f64,
    pub summon_casts: i32,
    pub shield_stacks: i32,
    pub shield_refresh_cd: f64,
    pub firing_halt_left: f64,
    pub barrier_hp: f64,
    pub blink_cd: f64,
    pub stun_cd: f64,
    pub charge_time: f64,
    pub is_spawned_child: bool,
    pub altar_enhanced: bool,
    pub devoured_once: bool,
    pub devoured_ally_uid: i32,
    pub evade_left: f64,
    pub evade_hp_triggered: bool,
    pub dormant_left: f64,
    pub dormant_awake: bool,
    pub death_spawn_cnt_left: i32,
    pub quicksand_sec: f64,
    // Fallback override when child split uses scaled parent spec
    pub atk_override: Option<f64>,
    pub speed_override: Option<f64>,
    pub block_cost_override: Option<i32>,
    pub no_death_spawn: bool,
    pub no_revive: bool,
    pub no_summon: bool,
}

impl EnemyState {
    #[inline]
    pub fn remaining_steps(&self, routes: &[RouteSpec]) -> f64 {
        let rt = &routes[self.route_idx];
        let n = rt.steps.len();
        if self.step_idx + 1 >= n {
            return 0.0;
        }
        let nxt = &rt.steps[self.step_idx + 1];
        let cur_seg = if nxt.teleport_jump {
            0.0
        } else {
            (nxt.col - self.col).hypot(nxt.row - self.row)
        };
        let tail = rt.cum_dist_from_end.get(self.step_idx + 1).copied().unwrap_or(0.0);
        (cur_seg + tail).max(0.0)
    }
}

#[derive(Clone, Debug)]
pub struct DeviceState {
    pub kind: DeviceKind,
    pub row: i32,
    pub col: i32,
    pub direction: i32,
    pub level: i32,
    pub active: bool,
    pub unlock_at_sec: f64,
    pub cd_left: f64,
    pub triggered: bool,
    pub charge: f64,
    pub arm_left: f64,
    pub arm_total: f64,
    pub value: f64,
    pub duration: f64,
    pub is_player_card: bool,
    pub hp: f64,
    #[allow(dead_code)]
    pub max_hp: f64,
    pub defense: f64,
}

/// Per-tick ally buff accumulators stored in flat Vecs indexed by `uid` (zero HashMap overhead!).
#[derive(Clone, Debug, Default)]
struct TickBuffs {
    global_aura_hps: f64,
    abyssal_regen_pct: f64,
    abyssal_dmg_red: f64,
    max_sp_aura: f64,
    def_flat: Vec<f64>,
    def_pct: Vec<f64>,
    res_flat: Vec<f64>,
    res_pct: Vec<f64>,
    arts_dodge: Vec<f64>,
    insp_atk: Vec<f64>,
    insp_def: Vec<f64>,
    range_regen_hps: Vec<f64>,
    range_heal_hps: Vec<f64>,
    range_elem_hps: Vec<f64>,
    range_elem_dr: Vec<f64>,
}

impl TickBuffs {
    fn ensure_len(&mut self, n: usize) {
        if self.def_flat.len() < n {
            self.def_flat.resize(n, 0.0);
            self.def_pct.resize(n, 0.0);
            self.res_flat.resize(n, 0.0);
            self.res_pct.resize(n, 0.0);
            self.arts_dodge.resize(n, 0.0);
            self.insp_atk.resize(n, 0.0);
            self.insp_def.resize(n, 0.0);
            self.range_regen_hps.resize(n, 0.0);
            self.range_heal_hps.resize(n, 0.0);
            self.range_elem_hps.resize(n, 0.0);
            self.range_elem_dr.resize(n, 0.0);
        }
    }

    fn reset(&mut self, n: usize) {
        self.ensure_len(n);
        self.global_aura_hps = 0.0;
        self.abyssal_regen_pct = 0.0;
        self.abyssal_dmg_red = 0.0;
        self.max_sp_aura = 0.0;
        self.def_flat[..n].fill(0.0);
        self.def_pct[..n].fill(0.0);
        self.res_flat[..n].fill(0.0);
        self.res_pct[..n].fill(0.0);
        self.arts_dodge[..n].fill(0.0);
        self.insp_atk[..n].fill(0.0);
        self.insp_def[..n].fill(0.0);
        self.range_regen_hps[..n].fill(0.0);
        self.range_heal_hps[..n].fill(0.0);
        self.range_elem_hps[..n].fill(0.0);
        self.range_elem_dr[..n].fill(0.0);
    }
}

pub struct SimWorld {
    pub stage: Arc<StageData>,
    pub live_routes: Option<Vec<RouteSpec>>,
    pub allies: Vec<AllyState>,
    pub deploy_queue: Vec<usize>,
    pub enemies: Vec<EnemyState>,
    pub devices: Vec<DeviceState>,
    pub pending_card_devices: Vec<CardDeviceDeploySpec>,
    pub scripted_card_devices: Vec<CardDeviceDeploySpec>,
    pub script_actions: Vec<ScriptActionSpec>,
    pub script_idx: usize,
    pub script_prev_done_t: f64,
    pub script_wait_start_t: f64,
    pub script_dp_gained: f64,
    pub script_last_dp: f64,
    pub script_rear_delay_until: f64,
    pub script_daemon_active: bool,
    pub pending_branch_spawns: Vec<(f64, SpawnEventSpec)>,
    pending_booms: Vec<(f64, usize, [f64; 3], f64)>,
    pub triggered_branches: Vec<bool>,
    pub route_masks: Vec<GridMask>,
    pub squad_respawn_mult: f64,
    pub respect_input_order: bool,
    pub manual_control: bool,
    pub record_events: bool,
    pub record_frames: bool,
    pub snapshot_interval: f64,
    pub next_snap_t: f64,
    pub stage_ref_threat: f64,
    pub sentinel_alerted: bool,
    pub sentinel_alert_atk_pct: f64,
    pub sentinel_alert_def_pct: f64,
    pub has_tide_controller: bool,
    pub gravity_dir: i32,
    pub debris_positions: Vec<(i32, i32)>,
    pub broken_woodrd: Vec<(i32, i32)>,
    pub has_carnival_env: bool,
    pub has_camera_dev: bool,
    pub cleaned_creep: GridMask,
    pub camera_zone: GridMask,
    pub waterproof_tiles: GridMask,

    // Live simulation clocks & counters
    pub t: f64,
    pub max_t: f64,
    pub stalemate_next_check_t: f64,
    pub stalemate_sec: f64,
    pub stalemate_last_killed: i32,
    pub stalemate_last_spawn_idx: usize,
    pub stalemate_last_lp: i32,
    pub stalemate_min_hp_sum: f64,
    pub stalemate_last_dist_sum: f64,
    pub stalemate_triggered: bool,
    pub dp: f64,
    pub max_dp: f64,
    pub next_deploy_cost_discount: f64,
    pub life_points: i32,
    pub killed: i32,
    pub total_enemies: i32,
    pub leaked: i32,
    pub ally_deaths: i32,
    pub retreats: i32,
    pub deploy_counter: i32,
    pub peak_dp_wait: f64,
    pub next_spawn_idx: usize,
    pub use_dynamic_waves: bool,
    pub active_wave_idx: i32,
    pub wave_start_t: f64,
    pub wave_spawns_done: bool,
    pub wave_done_at_t: f64,
    pub global_enemy_atk_aura_pct: f64,
    pub global_enemy_def_aura_flat: f64,
    pub global_enemy_aura_sources: Vec<usize>,

    // Reusable per-tick buffers (zero per-tick heap allocs!)
    live_eids: Vec<usize>,
    deployed_uids: Vec<usize>,
    stealth_reveal: GridMask,
    buffs: TickBuffs,
    pub events: Vec<SimEventOut>,
    active_blasts: Vec<ActiveBlast>,
    next_blast_id: u32,
    active_projectiles: Vec<ActiveProjectile>,
    next_proj_id: u32,
    pub frames: Vec<SimFrameOut>,
}

#[derive(Clone, Debug)]
struct ActiveBlast {
    id: u32,
    start_t: f64,
    dur: f64,
    col: f64,
    row: f64,
    radius: f64,
    is_arts: bool,
    actor: String,
    shape: &'static str,
}

#[derive(Clone, Debug)]
struct ActiveProjectile {
    id: u32,
    start_t: f64,
    dur: f64,
    from_col: f64,
    from_row: f64,
    from_z: f64,
    to_col: f64,
    to_row: f64,
    to_z: f64,
    kind: &'static str,
    skill_boost: bool,
}

impl SimWorld {
    pub fn new(stage: Arc<StageData>, input: &EpisodeInput, record_events: bool) -> Self {
        let rows = stage.rows;
        let cols = stage.cols;

        let mut allies: Vec<AllyState> = input
            .allies
            .iter()
            .map(|s| AllyState::from_spec(s.clone(), rows, cols))
            .collect();

        let mut squad_respawn_mult = 1.0_f64;
        let mut squad_init_dp_add = 0.0_f64;
        let mut sq_prof_sp_adds: Vec<(String, f64)> = Vec::new();
        let mut sq_prof_cost_adds: Vec<(String, f64)> = Vec::new();
        let mut sq_prof_hp_adds: Vec<(String, f64)> = Vec::new();
        for a in &allies {
            if a.spec.is_token || a.spec.is_trap || a.spec.excluded {
                continue;
            }
            if a.spec.squad_respawn_mult < squad_respawn_mult {
                squad_respawn_mult = a.spec.squad_respawn_mult;
            }
            if a.spec.squad_init_dp_bonus > 0.0 {
                squad_init_dp_add += a.spec.squad_init_dp_bonus;
            }
            if a.spec.squad_prof_init_sp > 0.0 && !a.spec.squad_prof_init_sp_target.is_empty() {
                sq_prof_sp_adds.push((a.spec.squad_prof_init_sp_target.clone(), a.spec.squad_prof_init_sp));
            }
            if a.spec.squad_prof_cost_delta < 0.0 && !a.spec.squad_prof_cost_target.is_empty() {
                sq_prof_cost_adds.push((a.spec.squad_prof_cost_target.clone(), a.spec.squad_prof_cost_delta));
            }
            if a.spec.squad_prof_hp_pct > 0.0 && !a.spec.squad_prof_hp_target.is_empty() {
                sq_prof_hp_adds.push((a.spec.squad_prof_hp_target.clone(), a.spec.squad_prof_hp_pct));
            }
        }
        if !sq_prof_sp_adds.is_empty() || !sq_prof_cost_adds.is_empty() || !sq_prof_hp_adds.is_empty() {
            for a in &mut allies {
                if a.spec.is_token || a.spec.is_trap || a.spec.profession.is_empty() {
                    continue;
                }
                let mut sp_bon = 0.0_f64;
                for (tgt, val) in &sq_prof_sp_adds {
                    if tgt == &a.spec.profession {
                        sp_bon += *val;
                    }
                }
                if sp_bon > 0.0 && a.spec.sp_cost > 0.0 {
                    a.spec.init_sp = (a.spec.init_sp + sp_bon).min(a.spec.sp_cost);
                }
                let mut c_del = 0.0_f64;
                for (tgt, val) in &sq_prof_cost_adds {
                    if tgt == &a.spec.profession {
                        c_del += *val;
                    }
                }
                if c_del < 0.0 {
                    a.spec.deploy_cost = (a.spec.deploy_cost + c_del).max(0.0);
                }
                let mut hp_pct = 0.0_f64;
                for (tgt, val) in &sq_prof_hp_adds {
                    if tgt == &a.spec.profession {
                        hp_pct += *val;
                    }
                }
                if hp_pct > 0.0 {
                    a.spec.max_hp *= 1.0 + hp_pct;
                    a.max_hp = a.spec.max_hp;
                    a.hp = a.max_hp;
                }
            }
        }

        // Pre-deployed allies start on field immediately; bench_only passive bearers stay permanently retired
        let mut deploy_counter = 0;
        for a in &mut allies {
            if a.spec.bench_only {
                a.permanently_retired = true;
                continue;
            }
            if a.spec.pre_deployed {
                a.deployed = true;
                a.deploy_count = 1;
                a.deployed_at_sec = 0.0;
                a.hp = a.max_hp;
                a.sp = a.spec.init_sp;
                a.infinite_on = a.spec.skill_type == SkillType::Passive && a.spec.is_infinite && a.spec.sp_cost <= 0.0;
                a.shield_stacks = a.spec.shield_init_stacks;
                a.shield_timer = a.spec.shield_interval;
                if a.spec.barrier_on_deploy_ratio > 0.0 {
                    a.barrier_hp = a.max_hp * a.spec.barrier_on_deploy_ratio;
                }
                deploy_counter += 1;
                a.deploy_order = deploy_counter;
            }
        }

        let devices: Vec<DeviceState> = stage
            .devices
            .iter()
            .filter(|d| !d.is_card && d.row >= 0 && d.col >= 0)
            .map(|d| DeviceState {
                kind: d.kind,
                row: d.row,
                col: d.col,
                direction: d.direction,
                level: d.level,
                active: d.active,
                unlock_at_sec: d.unlock_at_sec,
                cd_left: d.init_cd,
                triggered: false,
                charge: if d.kind == DeviceKind::LondiniumCannon {
                    if d.level >= 3 {
                        60.0
                    } else if d.level == 2 {
                        40.0
                    } else {
                        0.0
                    }
                } else {
                    0.0
                },
                arm_left: 0.0,
                arm_total: 0.0,
                value: d.value,
                duration: d.duration,
                is_player_card: false,
                hp: match d.kind {
                    DeviceKind::Pillar => 5000.0,
                    DeviceKind::Supply => 8000.0,
                    _ => 0.0,
                },
                max_hp: match d.kind {
                    DeviceKind::Pillar => 5000.0,
                    DeviceKind::Supply => 8000.0,
                    _ => 0.0,
                },
                defense: match d.kind {
                    DeviceKind::Supply => 100.0,
                    _ => 0.0,
                },
            })
            .collect();

        let route_masks: Vec<GridMask> = stage
            .routes
            .iter()
            .map(|rt| {
                let mut m = GridMask::new(rows, cols);
                for stp in &rt.steps {
                    m.set(stp.row.round() as i32, stp.col.round() as i32);
                }
                m
            })
            .collect();

        let total_enemies = stage
            .spawns
            .iter()
            .filter(|sp| !stage.enemy_specs[sp.enemy_spec_idx].not_count_in_total)
            .count() as i32;

        let max_t = 7200.0;

        let use_dynamic_waves = stage.waves.len() > 1;
        let first_wave_idx = stage.waves.first().map_or(0, |w| w.wave_idx);
        let first_wave_pre = stage.waves.first().map_or(0.0, |w| w.pre_delay);

        let n_allies = allies.len();
        let spawns_cap = stage.spawns.len() + 16;
        let branch_len = stage.branch_spawns.len();
        let max_dp = stage.max_dp;
        let initial_dp = (stage.initial_dp + squad_init_dp_add).min(max_dp);
        let max_lp = stage.max_lp;
        let mut buffs = TickBuffs::default();
        buffs.ensure_len(n_allies);

        let max_th = stage
            .enemy_specs
            .iter()
            .map(|s| s.threat_weight)
            .fold(2.0_f64, f64::max);
        let stage_ref_threat = (max_th * 1.35).max(3.2);
        let rec_frames = input.record_frames && input.snapshot_interval > 0.0 && input.snapshot_interval < 900.0;
        let snap_iv = input.snapshot_interval.max(0.1);

        let (scripted_card_devices, pending_card_devices): (Vec<_>, Vec<_>) =
            input.card_devices.iter().cloned().partition(|c| c.scripted);
        let has_tide_controller = stage.devices.iter().any(|d| d.device_id == "trap_042_tidectrl");
        let gravity_dir = devices
            .iter()
            .find(|d| d.kind == DeviceKind::GravityCtrl && d.active)
            .map(|d| d.direction.rem_euclid(4))
            .unwrap_or(-1);
        let mut debris_positions: Vec<(i32, i32)> = Vec::new();
        if gravity_dir >= 0 {
            for sp_ev in &stage.spawns {
                if sp_ev.spawn_time <= 1.0 && stage.enemy_specs[sp_ev.enemy_spec_idx].enemy_id == "enemy_1334_ristar" {
                    if let Some(rt) = stage.routes.get(sp_ev.route_idx) {
                        if let Some(st0) = rt.steps.first() {
                            let dr0 = (st0.row.round() as i32).clamp(0, rows - 1);
                            let dc0 = (st0.col.round() as i32).clamp(0, cols - 1);
                            debris_positions.push((dr0, dc0));
                        }
                    }
                }
            }
        }
        let has_carnival_env = stage.tiles.iter().any(|c| c.is_cnvfuse)
            || stage.devices.iter().any(|d| d.device_id == "trap_186_cnvfwks");
        let has_camera_dev = devices.iter().any(|d| d.kind == DeviceKind::Camera);
        let broken_woodrd: Vec<(i32, i32)> = stage
            .tiles
            .iter()
            .filter(|c| c.is_broken_woodrd)
            .map(|c| (c.row, c.col))
            .collect();

        let mut world = Self {
            stage,
            live_routes: None,
            allies,
            deploy_queue: input.deploy_order_uids.clone(),
            enemies: Vec::with_capacity(spawns_cap),
            devices,
            pending_card_devices,
            scripted_card_devices,
            script_actions: input.script_actions.clone(),
            script_idx: 0,
            script_prev_done_t: 0.0,
            script_wait_start_t: 0.0,
            script_dp_gained: 0.0,
            script_last_dp: initial_dp,
            script_rear_delay_until: 0.0,
            script_daemon_active: false,
            pending_branch_spawns: Vec::new(),
            pending_booms: Vec::new(),
            triggered_branches: vec![false; branch_len],
            route_masks,
            squad_respawn_mult,
            respect_input_order: input.respect_input_order,
            manual_control: input.manual_control,
            record_events,
            record_frames: rec_frames,
            snapshot_interval: snap_iv,
            next_snap_t: snap_iv,
            stage_ref_threat,
            sentinel_alerted: false,
            sentinel_alert_atk_pct: 0.0,
            sentinel_alert_def_pct: 0.0,
            has_tide_controller,
            gravity_dir,
            debris_positions,
            broken_woodrd,
            has_carnival_env,
            has_camera_dev,
            cleaned_creep: GridMask::new(rows, cols),
            camera_zone: GridMask::new(rows, cols),
            waterproof_tiles: GridMask::new(rows, cols),
            t: 0.0,
            max_t,
            stalemate_next_check_t: 5.0,
            stalemate_sec: 0.0,
            stalemate_last_killed: 0,
            stalemate_last_spawn_idx: 0,
            stalemate_last_lp: max_lp,
            stalemate_min_hp_sum: f64::INFINITY,
            stalemate_last_dist_sum: f64::INFINITY,
            stalemate_triggered: false,
            dp: initial_dp,
            max_dp,
            next_deploy_cost_discount: 0.0,
            life_points: max_lp,
            killed: 0,
            total_enemies,
            leaked: 0,
            ally_deaths: 0,
            retreats: 0,
            deploy_counter,
            peak_dp_wait: 0.0,
            next_spawn_idx: 0,
            use_dynamic_waves,
            active_wave_idx: first_wave_idx,
            wave_start_t: first_wave_pre,
            wave_spawns_done: false,
            wave_done_at_t: 0.0,
            global_enemy_atk_aura_pct: 0.0,
            global_enemy_def_aura_flat: 0.0,
            global_enemy_aura_sources: Vec::with_capacity(4),
            live_eids: Vec::with_capacity(64),
            deployed_uids: Vec::with_capacity(n_allies),
            stealth_reveal: GridMask::new(rows, cols),
            buffs,
            events: Vec::new(),
            active_blasts: Vec::new(),
            next_blast_id: 1,
            active_projectiles: Vec::new(),
            next_proj_id: 1,
            frames: Vec::new(),
        };
        if world.gravity_dir >= 0 && !world.debris_positions.is_empty() {
            world.slide_debris(world.gravity_dir);
        }
        if world.devices.iter().any(|d| {
            d.active && !d.triggered && matches!(d.kind, DeviceKind::Crate | DeviceKind::Pillar | DeviceKind::Shelter)
        }) || !world.debris_positions.is_empty()
            || !world.broken_woodrd.is_empty()
        {
            world.reroute_for_crates();
        }
        world
    }

    fn slide_debris(&mut self, gdir: i32) {
        if gdir < 0 || self.debris_positions.is_empty() {
            return;
        }
        const GRAV_VECS: [(i32, i32); 4] = [(0, 1), (1, 0), (0, -1), (-1, 0)];
        let (gdr, gdc) = GRAV_VECS[(gdir.rem_euclid(4)) as usize];
        let rows = self.stage.rows;
        let cols = self.stage.cols;
        let mut order: Vec<usize> = (0..self.debris_positions.len()).collect();
        order.sort_by(|&a, &b| {
            let ka = self.debris_positions[a].0 * gdr + self.debris_positions[a].1 * gdc;
            let kb = self.debris_positions[b].0 * gdr + self.debris_positions[b].1 * gdc;
            kb.cmp(&ka)
        });
        let mut occupied: Vec<(i32, i32)> = Vec::with_capacity(self.debris_positions.len());
        let mut new_pos = self.debris_positions.clone();
        for idx in order {
            let (mut r_d, mut c_d) = new_pos[idx];
            loop {
                let nr = r_d + gdr;
                let nc = c_d + gdc;
                if nr >= 0
                    && nr < rows
                    && nc >= 0
                    && nc < cols
                    && self.stage.cell(nr, nc).map_or(false, |cl| cl.is_ristar_road)
                    && !occupied.contains(&(nr, nc))
                {
                    r_d = nr;
                    c_d = nc;
                } else {
                    break;
                }
            }
            new_pos[idx] = (r_d, c_d);
            occupied.push((r_d, c_d));
        }
        self.debris_positions = new_pos;
    }

    #[inline]
    fn routes(&self) -> &[RouteSpec] {
        self.live_routes.as_deref().unwrap_or(&self.stage.routes)
    }

    fn reroute_steps_around_crates(
        tiles: &[TileCellSpec],
        rows: i32,
        cols: i32,
        crate_mask: &GridMask,
        orig_steps: &[RouteStepSpec],
        start_idx: usize,
        start_xy_override: Option<(i32, i32)>,
    ) -> Option<Vec<RouteStepSpec>> {
        if start_idx >= orig_steps.len() {
            return None;
        }
        let rem = &orig_steps[start_idx..];
        if rem.len() < 2 {
            return None;
        }
        let mut anchors: Vec<usize> = vec![0];
        for i in 1..(rem.len() - 1) {
            let st = &rem[i];
            if st.teleport_jump && (i - 1) > *anchors.last().unwrap() {
                anchors.push(i - 1);
            }
            if st.wait_sec > 0.0 || st.wait_until_play_time > 0.0 || st.teleport_jump {
                if !crate_mask.contains(st.row.round() as i32, st.col.round() as i32) && i > *anchors.last().unwrap() {
                    anchors.push(i);
                }
            }
        }
        if rem[rem.len() - 1].teleport_jump && (rem.len() - 2) > *anchors.last().unwrap() {
            anchors.push(rem.len() - 2);
        }
        if (rem.len() - 1) > *anchors.last().unwrap() {
            anchors.push(rem.len() - 1);
        }

        let mut out_steps: Vec<RouteStepSpec> = Vec::new();
        for ai in 0..(anchors.len() - 1) {
            let i0 = anchors[ai];
            let i1 = anchors[ai + 1];
            let seg = &rem[i0..=i1];
            let a0 = &seg[0];
            let a1 = &seg[seg.len() - 1];
            let is_live_start = ai == 0 && start_xy_override.is_some();
            let p0 = start_xy_override
                .filter(|_| is_live_start)
                .unwrap_or((a0.col.round() as i32, a0.row.round() as i32));
            let p1 = (a1.col.round() as i32, a1.row.round() as i32);
            let w0 = if is_live_start { 0.0 } else { a0.wait_sec };
            let wu0 = if is_live_start { 0.0 } else { a0.wait_until_play_time };

            let sub: Vec<RouteStepSpec> = if a1.teleport_jump && seg.len() == 2 {
                vec![
                    RouteStepSpec {
                        col: p0.0 as f64,
                        row: p0.1 as f64,
                        wait_sec: w0,
                        teleport_jump: false,
                        wait_until_play_time: wu0,
                    },
                    a1.clone(),
                ]
            } else {
                let seg_hits = seg
                    .iter()
                    .any(|s| crate_mask.contains(s.row.round() as i32, s.col.round() as i32));
                let orig_p0 = (a0.col.round() as i32, a0.row.round() as i32);
                if !seg_hits && (!is_live_start || p0 == orig_p0) {
                    let mut v = seg.to_vec();
                    if is_live_start {
                        v[0].col = p0.0 as f64;
                        v[0].row = p0.1 as f64;
                        v[0].wait_sec = 0.0;
                        v[0].wait_until_play_time = 0.0;
                    }
                    v
                } else {
                    let new_pts = find_ground_path_rs(tiles, rows, cols, crate_mask, p0, p1)?;
                    if new_pts.len() < 2 || *new_pts.last().unwrap() != p1 {
                        return None;
                    }
                    let plen = new_pts.len();
                    new_pts
                        .into_iter()
                        .enumerate()
                        .map(|(k, (pc, pr))| {
                            if k == 0 {
                                RouteStepSpec {
                                    col: pc as f64,
                                    row: pr as f64,
                                    wait_sec: w0,
                                    teleport_jump: false,
                                    wait_until_play_time: wu0,
                                }
                            } else if k + 1 == plen {
                                RouteStepSpec {
                                    col: pc as f64,
                                    row: pr as f64,
                                    wait_sec: a1.wait_sec,
                                    teleport_jump: a1.teleport_jump,
                                    wait_until_play_time: a1.wait_until_play_time,
                                }
                            } else {
                                RouteStepSpec {
                                    col: pc as f64,
                                    row: pr as f64,
                                    wait_sec: 0.0,
                                    teleport_jump: false,
                                    wait_until_play_time: 0.0,
                                }
                            }
                        })
                        .collect()
                }
            };

            if out_steps.is_empty() {
                out_steps.extend(sub);
            } else {
                out_steps.extend(sub.into_iter().skip(1));
            }
        }
        if out_steps.len() >= 2 {
            Some(out_steps)
        } else {
            None
        }
    }

    fn reroute_for_crates(&mut self) {
        let rows = self.stage.rows;
        let cols = self.stage.cols;
        let mut crate_mask = GridMask::new(rows, cols);
        let mut any_crate = false;
        for d in &self.devices {
            if d.active && !d.triggered && matches!(d.kind, DeviceKind::Crate | DeviceKind::Pillar | DeviceKind::Shelter) {
                crate_mask.set(d.row, d.col);
                any_crate = true;
            }
        }
        for &(dr, dc) in &self.debris_positions {
            crate_mask.set(dr, dc);
            any_crate = true;
        }
        for &(wr, wc) in &self.broken_woodrd {
            crate_mask.set(wr, wc);
            any_crate = true;
        }
        let n_base_routes = self.stage.routes.len();
        if !any_crate {
            if let Some(ref mut lroutes) = self.live_routes {
                for r_idx in 0..n_base_routes {
                    lroutes[r_idx] = self.stage.routes[r_idx].clone();
                }
            }
            return;
        }
        if self.live_routes.is_none() {
            self.live_routes = Some(self.stage.routes.clone());
        }
        let tiles = &self.stage.tiles;
        if let Some(ref mut lroutes) = self.live_routes {
            // 1) Reroute LIVE enemies FIRST against their current unmutated routes, preserving checkpoints & waits!
            let mut new_enemy_routes: Vec<(usize, RouteSpec)> = Vec::new();
            for (ei, e) in self.enemies.iter().enumerate() {
                if !e.alive || e.invisible {
                    continue;
                }
                let rt = &lroutes[e.route_idx];
                if rt.motion != MotionMode::Walk || rt.steps.len() < 2 || e.step_idx + 1 >= rt.steps.len() {
                    continue;
                }
                let hits_crate = rt.steps[(e.step_idx + 1)..]
                    .iter()
                    .any(|st| crate_mask.contains(st.row.round() as i32, st.col.round() as i32));
                if !hits_crate {
                    continue;
                }
                let cur_xy = (e.col.round() as i32, e.row.round() as i32);
                if let Some(steps) =
                    Self::reroute_steps_around_crates(tiles, rows, cols, &crate_mask, &rt.steps, e.step_idx, Some(cur_xy))
                {
                    let plen = steps.len();
                    let mut cum = vec![0.0; plen];
                    for i in (0..plen - 1).rev() {
                        let dx = steps[i + 1].col - steps[i].col;
                        let dy = steps[i + 1].row - steps[i].row;
                        cum[i] = cum[i + 1] + if steps[i + 1].teleport_jump { 0.0 } else { dx.hypot(dy) };
                    }
                    new_enemy_routes.push((
                        ei,
                        RouteSpec {
                            route_index: -1,
                            motion: MotionMode::Walk,
                            steps,
                            cum_dist_from_end: cum,
                            ends_at_defense_goal: rt.ends_at_defense_goal,
                        },
                    ));
                }
            }
            for (ei, nrt) in new_enemy_routes {
                let new_idx = lroutes.len();
                lroutes.push(nrt);
                self.enemies[ei].route_idx = new_idx;
                self.enemies[ei].step_idx = 0;
            }

            // 2) Reroute template routes [0..n_base_routes] from ORIGINAL base routes so opened pillars/moved debris unblock cleanly!
            for r_idx in 0..n_base_routes {
                let rt_base = &self.stage.routes[r_idx];
                if rt_base.motion != MotionMode::Walk || rt_base.steps.len() < 2 {
                    lroutes[r_idx] = rt_base.clone();
                    continue;
                }
                let hits_crate = rt_base
                    .steps
                    .iter()
                    .any(|st| crate_mask.contains(st.row.round() as i32, st.col.round() as i32));
                if !hits_crate {
                    lroutes[r_idx] = rt_base.clone();
                    continue;
                }
                if let Some(steps) = Self::reroute_steps_around_crates(
                    tiles,
                    rows,
                    cols,
                    &crate_mask,
                    &rt_base.steps,
                    0,
                    None,
                ) {
                    let plen = steps.len();
                    let mut cum = vec![0.0; plen];
                    for i in (0..plen - 1).rev() {
                        let dx = steps[i + 1].col - steps[i].col;
                        let dy = steps[i + 1].row - steps[i].row;
                        cum[i] = cum[i + 1] + if steps[i + 1].teleport_jump { 0.0 } else { dx.hypot(dy) };
                    }
                    lroutes[r_idx] = RouteSpec {
                        route_index: rt_base.route_index,
                        motion: MotionMode::Walk,
                        steps,
                        cum_dist_from_end: cum,
                        ends_at_defense_goal: rt_base.ends_at_defense_goal,
                    };
                } else {
                    lroutes[r_idx] = rt_base.clone();
                }
            }
        }
    }

    #[inline]
    fn tile_z(&self, row: i32, col: i32) -> f64 {
        if self.stage.cell(row, col).map_or(false, |cl| cl.is_highland) {
            0.46
        } else {
            0.18
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn emit_projectile(
        &mut self,
        from_col: f64,
        from_row: f64,
        from_z: f64,
        to_col: f64,
        to_row: f64,
        to_z: f64,
        kind: &'static str,
        dur: f64,
        skill_boost: bool,
    ) {
        if !self.record_frames || self.active_projectiles.len() >= 80 {
            return;
        }
        let pid = self.next_proj_id;
        self.next_proj_id = self.next_proj_id.wrapping_add(1).max(1);
        self.active_projectiles.push(ActiveProjectile {
            id: pid,
            start_t: self.t,
            dur: dur.max(0.22),
            from_col,
            from_row,
            from_z,
            to_col,
            to_row,
            to_z,
            kind,
            skill_boost,
        });
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn emit_blast(
        &mut self,
        col: f64,
        row: f64,
        radius: f64,
        is_arts: bool,
        actor: String,
        shape: &'static str,
        dur: f64,
    ) {
        if !self.record_frames || self.active_blasts.len() >= 64 {
            return;
        }
        let bid = self.next_blast_id;
        self.next_blast_id = self.next_blast_id.wrapping_add(1).max(1);
        self.active_blasts.push(ActiveBlast {
            id: bid,
            start_t: self.t,
            dur: dur.max(0.15),
            col,
            row,
            radius,
            is_arts,
            actor,
            shape,
        });
    }

    #[inline]
    pub fn is_done(&self) -> bool {
        if self.life_points <= 0 || self.t > self.max_t || self.stalemate_triggered {
            return true;
        }
        self.next_spawn_idx >= self.stage.spawns.len()
            && self.pending_branch_spawns.is_empty()
            && self.pending_booms.is_empty()
            && self.enemies.iter().all(|e| {
                let sp = &self.stage.enemy_specs[e.spec_idx];
                !e.alive || (sp.is_untargetable && sp.not_count_in_total)
            })
    }

    fn check_stalemate(&mut self) {
        if self.t < self.stalemate_next_check_t {
            return;
        }
        self.stalemate_next_check_t += 5.0;
        let routes: &[RouteSpec] = self.live_routes.as_deref().unwrap_or(&self.stage.routes);
        let mut live_cnt = 0usize;
        let mut any_waiting = false;
        let mut cur_hp_sum = 0.0_f64;
        let mut cur_dist_sum = 0.0_f64;
        for e in &self.enemies {
            let sp = &self.stage.enemy_specs[e.spec_idx];
            if !e.alive || (sp.is_untargetable && sp.not_count_in_total) {
                continue;
            }
            live_cnt += 1;
            if e.wait_left > 0.0 || e.wait_until_play_time > self.t || e.revive_invuln > 0.0 {
                any_waiting = true;
            }
            cur_hp_sum += e.hp.max(0.0) + e.barrier_hp.max(0.0);
            cur_dist_sum += e.remaining_steps(routes);
        }

        let mut progressed = false;
        if self.killed != self.stalemate_last_killed
            || self.next_spawn_idx != self.stalemate_last_spawn_idx
            || self.life_points != self.stalemate_last_lp
            || !self.pending_branch_spawns.is_empty()
        {
            progressed = true;
            self.stalemate_min_hp_sum = cur_hp_sum;
        } else if live_cnt == 0 {
            progressed = true;
            self.stalemate_min_hp_sum = f64::INFINITY;
        } else if any_waiting {
            progressed = true;
        } else {
            if (cur_dist_sum - self.stalemate_last_dist_sum).abs() > 0.25 {
                progressed = true;
            }
            let hp_thresh = 50.0_f64.max(self.stalemate_min_hp_sum * 0.005);
            if cur_hp_sum < self.stalemate_min_hp_sum - hp_thresh {
                progressed = true;
                self.stalemate_min_hp_sum = cur_hp_sum;
            }
        }

        if progressed {
            self.stalemate_sec = 0.0;
            self.stalemate_last_killed = self.killed;
            self.stalemate_last_spawn_idx = self.next_spawn_idx;
            self.stalemate_last_lp = self.life_points;
            self.stalemate_last_dist_sum = cur_dist_sum;
            if !self.stalemate_min_hp_sum.is_finite() && live_cnt > 0 {
                self.stalemate_min_hp_sum = cur_hp_sum;
            }
        } else {
            self.stalemate_sec += 5.0;
            self.stalemate_last_dist_sum = cur_dist_sum;
            if self.stalemate_sec >= 150.0 {
                self.stalemate_triggered = true;
            }
        }
    }

    #[inline]
    pub(crate) fn active_deploy_used(&self) -> i32 {
        self.allies
            .iter()
            .filter(|a| a.deployed)
            .map(|a| a.deploy_limit_cost)
            .sum()
    }

    /// Check whether `(r, c)` is a legal buildable tile for unit `uid` (matches `can_place_loadout_on_cell`).
    #[inline]
    pub fn is_tile_buildable_for_unit(&self, uid: usize, r: i32, c: i32) -> bool {
        let Some(cell) = self.stage.cell(r, c) else {
            return false;
        };
        let Some(a) = self.allies.get(uid) else {
            return false;
        };
        if !a.spec.is_token && cell.is_forbidden {
            return false;
        }
        match cell.buildable {
            BuildableType::Melee => a.spec.can_deploy_melee,
            BuildableType::Ranged => a.spec.can_deploy_ranged,
            BuildableType::All => a.spec.can_deploy_melee || a.spec.can_deploy_ranged,
            BuildableType::None => false,
        }
    }

    #[inline]
    pub fn effective_deploy_cost(&self, uid: usize) -> f64 {
        let a = &self.allies[uid];
        let base = a.current_deploy_cost();
        if base <= 0.0 || a.spec.is_token || a.spec.is_trap {
            return base;
        }
        let mut delta = self.next_deploy_cost_discount;
        if !a.spec.profession.is_empty() {
            for al in &self.allies {
                if al.deployed
                    && !al.spec.is_trap
                    && al.spec.deployed_prof_cost_delta < 0.0
                    && al.spec.deployed_prof_cost_target == a.spec.profession
                {
                    delta += al.spec.deployed_prof_cost_delta;
                }
            }
        }
        (base + delta).max(0.0)
    }

    /// Tile-independent readiness for a deploy action. A tile-aware policy combines this with
    /// its per-operator tile mask; the legacy action mask still calls `can_deploy_unit` below.
    pub fn can_deploy_unit_ready(&self, uid: usize) -> bool {
        let Some(a) = self.allies.get(uid) else {
            return false;
        };
        if a.deployed || a.permanently_retired || a.cooldown_left > 0.0 || a.spec.excluded {
            return false;
        }
        if a.spec.unlock_at_sec > 0.0 && self.t < a.spec.unlock_at_sec - 1e-6 {
            return false;
        }
        if a.spec.is_trap && a.trap_stock <= 0 {
            return false;
        }
        if a.spec.is_token && (a.spec.owner_uid < 0 || !self.allies[a.spec.owner_uid as usize].deployed) {
            return false;
        }
        if a.spec.uses_deploy_limit && self.active_deploy_used() >= self.stage.char_limit {
            return false;
        }
        self.dp >= self.effective_deploy_cost(uid)
    }

    /// Exact tile-aware deploy legality (same source used by `deploy_unit_at`).
    pub fn can_deploy_unit_at(&self, uid: usize, row: i32, col: i32) -> bool {
        if !self.can_deploy_unit_ready(uid) || !self.is_tile_buildable_for_unit(uid, row, col) {
            return false;
        }
        let Some(a) = self.allies.get(uid) else {
            return false;
        };
        if !a.spec.is_trap {
            let occupied = self.allies.iter().any(|o| {
                o.deployed
                    && !o.spec.is_trap
                    && o.devoured_by_eid < 0
                    && ((o.row == row && o.col == col)
                        || (o.spec.is_anchor_dash_skill && o.anchor_dashed && o.orig_row == row && o.orig_col == col))
            });
            if occupied {
                return false;
            }
        }
        true
    }

    /// Single source of truth for the legacy compiled-tile action mask.
    pub fn can_deploy_unit(&self, uid: usize) -> bool {
        let Some(a) = self.allies.get(uid) else {
            return false;
        };
        self.can_deploy_unit_at(uid, a.row, a.col)
    }

    #[inline]
    fn enemy_in_ally_mask(&self, e: &EnemyState, a: &AllyState, mask: &GridMask) -> bool {
        if e.blocked_by_uid == a.spec.uid as i32 {
            return true;
        }
        let (er, ec) = enemy_tile_rc(e.row, e.col);
        mask.contains(er, ec)
    }

    #[inline]
    fn enemy_eff_stats(&self, eid: usize) -> (f64, f64, f64, f64, f64) {
        let en = &self.enemies[eid];
        let sp = &self.stage.enemy_specs[en.spec_idx];
        let hp_ratio = en.hp / en.max_hp.max(1.0);
        let mut atk_m = 1.0;
        let mut def_m = 1.0;
        let mut def_flat_add = 0.0;
        let mut res_m = 1.0;
        let mut aspd_v = sp.attack_speed;
        let mut spd_v = en.speed_override.unwrap_or(sp.move_speed);
        let mut bat_base = sp.base_attack_time;

        if sp.has_phase_revive && !en.no_revive && !en.revived_once {
            atk_m += sp.phase1_atk_bonus;
            def_m += sp.phase1_def_bonus;
            res_m += sp.phase1_res_bonus;
        } else if en.revived_once {
            atk_m += sp.phase_revive_atk_bonus;
            def_m = (def_m + sp.phase2_def_bonus).max(0.1);
            def_flat_add += sp.phase2_def_flat_bonus;
            res_m = (res_m + sp.phase2_res_bonus).max(0.0);
            aspd_v = (aspd_v + sp.phase2_aspd_bonus).max(20.0);
            spd_v = (spd_v + sp.phase2_move_speed_bonus).max(0.05);
            bat_base = (bat_base + sp.phase2_bat_delta).max(0.5);
        }

        if en.altar_enhanced {
            atk_m += sp.altar_buff_atk_pct;
            aspd_v = (aspd_v + sp.altar_buff_aspd).max(20.0);
            spd_v = (spd_v + sp.altar_buff_move_speed).max(0.05);
        }

        if !self.global_enemy_aura_sources.contains(&eid) {
            atk_m += self.global_enemy_atk_aura_pct;
            def_flat_add += self.global_enemy_def_aura_flat;
        }
        if self.sentinel_alerted {
            atk_m += self.sentinel_alert_atk_pct;
            def_m += self.sentinel_alert_def_pct;
        }
        if en.dormant_awake && sp.dormant_awake_speed_mult > 1.0 {
            spd_v = (spd_v * sp.dormant_awake_speed_mult).max(0.05);
        }

        if en.devoured_ally_uid >= 0 {
            def_flat_add += sp.devour_def_bonus;
            spd_v = (spd_v * (1.0 + sp.devour_move_speed_delta).max(0.10)).max(0.05);
        }

        if sp.enrage_hp_ratio > 0.0 && hp_ratio <= sp.enrage_hp_ratio {
            atk_m += sp.enrage_atk_bonus;
        }
        if hp_ratio <= 0.5 {
            def_m += sp.halfhp_def_bonus;
            res_m += sp.halfhp_res_bonus;
        }

        let base_atk = en.atk_override.unwrap_or(sp.atk);
        let mut eff_atk = (base_atk * atk_m).max(0.0);
        if en.necrosis_left > 0.0 {
            eff_atk *= 0.50;
        }
        let mut eff_def = (sp.defense * def_m + def_flat_add).max(0.0);
        if en.shred_left > 0.0 {
            eff_def = ((eff_def - en.def_shred_flat) * (1.0 - en.def_shred_pct).max(0.0)).max(0.0);
        }
        let refrac = if en.silenced_left <= 0.0
            && en.stun_left <= 0.0
            && en.frozen_left <= 0.0
            && en.sleep_left <= 0.0
            && en.levitate_left <= 0.0
        {
            sp.refraction_res
        } else {
            0.0
        };
        let mut eff_res = sp.magic_resistance * res_m + refrac;
        if en.shred_left > 0.0 {
            eff_res = ((eff_res - en.res_shred_flat) * (1.0 - en.res_shred_pct).max(0.0)).max(0.0);
        }
        if en.frozen_left > 0.0 {
            eff_res = (eff_res - 15.0).max(0.0);
        }
        if en.burn_res_debuff_left > 0.0 {
            eff_res = (eff_res - 20.0).max(0.0);
        }
        eff_res = eff_res.clamp(0.0, 95.0);
        if en.cold_left > 0.0 {
            aspd_v = (aspd_v - 30.0).max(20.0);
        }
        let eff_bat = (bat_base / (aspd_v / 100.0).max(0.2)).max(0.35);
        (eff_atk, eff_def, eff_res, eff_bat, spd_v)
    }

    #[inline]
    fn ally_eff_def(&self, uid: usize) -> f64 {
        let al = &self.allies[uid];
        let sk_on = al.is_skill_active();
        let eff_act_def = if al.infinite_on && al.spec.second_cast_def > 0.0 {
            al.spec.second_cast_def
        } else {
            al.spec.active_def
        };
        let mut d_val = (if sk_on { eff_act_def } else { al.spec.base_def })
            * al.spec.tile_def_mult
            * al.def_mult_override;
        if al.spec.is_phalanx && !sk_on {
            d_val *= 3.0;
        }
        if al.spec.is_mon3tr && al.spec.owner_uid >= 0 {
            let kal = &self.allies[al.spec.owner_uid as usize];
            if kal.deployed && kal.is_skill_active() && kal.spec.skill_slot == 3 {
                d_val *= 3.0;
            }
        }
        if al.spec.is_ling_dragon && al.spec.owner_uid >= 0 {
            let ling = &self.allies[al.spec.owner_uid as usize];
            if ling.deployed && ling.is_skill_active() && ling.spec.skill_slot == 3 {
                d_val *= 2.0;
            }
        }
        if al.time_stacks > 0 && al.spec.time_stack_def_pct > 0.0 {
            d_val *= 1.0 + (al.time_stacks as f64) * al.spec.time_stack_def_pct;
        }
        if al.revived_second_life && al.spec.talent_revive_def_pct > 0.0 {
            d_val *= 1.0 + al.spec.talent_revive_def_pct;
        }
        if al.deploy_def_buff_left > 0.0 && al.deploy_def_buff_total > 0.0 && al.spec.on_deploy_def_pct > 0.0 {
            d_val *= 1.0 + al.spec.on_deploy_def_pct * (al.deploy_def_buff_left / al.deploy_def_buff_total);
        }
        let prof_def_bon = self.compute_prof_def_bonus(&al.spec.profession);
        d_val *= 1.0 + self.buffs.def_pct[uid] + prof_def_bon;
        d_val += self.buffs.def_flat[uid] + self.buffs.insp_def[uid];
        if al.def_debuff_left > 0.0 && al.def_debuff_pct > 0.0 {
            d_val *= (1.0 - al.def_debuff_pct).max(0.10);
        }
        if al.def_debuff_flat_left > 0.0 && al.def_debuff_flat > 0.0 {
            d_val -= al.def_debuff_flat;
        }
        if al.corrosion_def_loss > 0.0 {
            d_val -= al.corrosion_def_loss;
        }
        d_val = d_val.max(0.0);
        if al.spec.is_mon3tr && al.spec.owner_uid >= 0 {
            let kal = &self.allies[al.spec.owner_uid as usize];
            if !kal.deployed || !kal.base_mask.contains(al.row, al.col) {
                d_val = 0.0;
            }
        }
        d_val
    }

    #[inline]
    fn ally_eff_res(&self, uid: usize) -> f64 {
        let al = &self.allies[uid];
        let sk_on = al.is_skill_active();
        let mut r_val = al.spec.res;
        if al.spec.is_phalanx && !sk_on {
            r_val += 20.0;
        }
        r_val = (r_val + self.buffs.res_flat[uid]) * (1.0 + self.buffs.res_pct[uid]);
        if al.frozen_left > 0.0 {
            r_val -= 15.0;
        }
        if al.burn_res_debuff_left > 0.0 {
            r_val -= 20.0;
        }
        r_val.clamp(0.0, 95.0)
    }

    fn apply_cold_to_ally(&mut self, uid: usize, dur: f64) {
        let al = &mut self.allies[uid];
        if al.spec.is_trap || !al.deployed || dur <= 0.0 {
            return;
        }
        // Authentic Arknights: Cold does NOT refresh or extend an active Freeze!
        if al.frozen_left > 0.0 {
            return;
        }
        let eff_dur = dur.min(5.0) * if al.status_res_left > 0.0 { 0.5 } else { 1.0 };
        if al.cold_left > 0.0 {
            al.frozen_left = al.frozen_left.max(eff_dur);
            al.cold_left = 0.0;
        } else {
            al.cold_left = al.cold_left.max(eff_dur);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_damage_to_ally(
        &mut self,
        uid: usize,
        raw_atk: f64,
        dmg_type: DamageType,
        attacker_eid: Option<usize>,
        def_ignore_pct: f64,
        res_ignore_flat: f64,
        ep_buildup: f64,
        ep_type: ElemType,
        is_dot_tick: bool,
    ) {
        if self.allies[uid].spec.is_trap
            || !self.allies[uid].deployed
            || self.allies[uid].devoured_by_eid >= 0
        {
            return;
        }
        if self.allies[uid].skill_invuln_left > 0.0 {
            return;
        }
        let sk_on = self.allies[uid].is_skill_active();
        if self.allies[uid].shield_stacks > 0 {
            let al = &mut self.allies[uid];
            al.shield_stacks -= 1;
            if al.spec.shield_break_heal_ratio > 0.0 {
                al.hp = (al.hp + al.max_hp * al.spec.shield_break_heal_ratio).min(al.max_hp);
            }
            if al.spec.shield_break_sp > 0.0 && !sk_on && al.spec.sp_cost > 0.0 {
                al.sp = (al.sp + al.spec.shield_break_sp).min(al.spec.sp_cost);
            }
            return;
        }

        let eff_def = if dmg_type == DamageType::Arts {
            0.0
        } else {
            self.ally_eff_def(uid) * (1.0 - def_ignore_pct).max(0.0)
        };
        let eff_res = (self.ally_eff_res(uid) - res_ignore_flat).max(0.0);
        let mut eff_raw = raw_atk;
        if let Some(aeid) = attacker_eid {
            let asp = &self.stage.enemy_specs[self.enemies[aeid].spec_idx];
            if self.allies[uid].frozen_left > 0.0 && asp.frozen_target_atk_mult > 1.0 {
                eff_raw *= asp.frozen_target_atk_mult;
            }
        }
        let mut dmg = calc_damage(eff_raw, dmg_type, eff_def, eff_res);

        // Glass shield flat threshold (Lin T1 / S3)
        let dmg_thresh = self.allies[uid].spec.talent_dmg_threshold;
        if dmg_thresh > 0.0 && dmg_type != DamageType::True {
            let mult = if sk_on {
                self.allies[uid].spec.skill_dmg_threshold_mult
            } else {
                1.0
            };
            if dmg <= dmg_thresh * mult {
                return;
            }
        }

        // Passive & Active/Infinite skill reflect (Mlynar T2, Hoshiguma S2, Hoshiguma Alt S1, Nian S2, Bubble S2)
        // + On-damaged Cold retaliation (Pramanix Alter T2)
        let on_dmg_cold = self.allies[uid].spec.talent_on_damaged_cold_sec;
        let reflect_scale = self.allies[uid].spec.talent_reflect_atk_scale;
        let reflect_phys = self.allies[uid].spec.talent_reflect_is_physical;
        let sk_ref_scale = self.allies[uid].spec.skill_reflect_atk_scale;
        let sk_ref_phys = self.allies[uid].spec.skill_reflect_is_physical;
        let sk_ref_def = self.allies[uid].spec.skill_reflect_uses_def;
        if let Some(aeid) = attacker_eid {
            if self.enemies[aeid].alive {
                if on_dmg_cold > 0.0 && !self.stage.enemy_specs[self.enemies[aeid].spec_idx].frozen_immune {
                    let tgt = &mut self.enemies[aeid];
                    if tgt.frozen_left <= 0.0 {
                        let eff_dc = on_dmg_cold.min(5.0);
                        if tgt.cold_left > 0.0 {
                            tgt.frozen_left = tgt.frozen_left.max(eff_dc);
                            tgt.cold_left = 0.0;
                        } else {
                            tgt.cold_left = tgt.cold_left.max(eff_dc);
                        }
                    }
                }
                if reflect_scale > 0.0 {
                    let (_, r_def, r_res, _, _) = self.enemy_eff_stats(aeid);
                    let al = &self.allies[uid];
                    let r_atk_base = if al.spec.is_liberator {
                        al.spec.base_atk * (1.0 + 2.0 * al.liberator_charge)
                    } else {
                        al.spec.base_atk
                    };
                    let r_dt = if reflect_phys { DamageType::Physical } else { DamageType::Arts };
                    let r_dmg = calc_damage(r_atk_base * reflect_scale, r_dt, r_def, r_res);
                    self.apply_enemy_hp_loss(aeid, r_dmg, 1.0, false);
                }
                if sk_on && sk_ref_scale > 0.0 {
                    let (_, r_def, r_res, _, _) = self.enemy_eff_stats(aeid);
                    let r_base_s = if sk_ref_def {
                        self.ally_eff_def(uid)
                    } else {
                        let al = &self.allies[uid];
                        let eff_a = if al.infinite_on && al.spec.second_cast_atk > 0.0 {
                            al.spec.second_cast_atk
                        } else {
                            al.spec.active_atk
                        };
                        eff_a + self.buffs.insp_atk[uid]
                    };
                    let r_dt_s = if sk_ref_phys { DamageType::Physical } else { DamageType::Arts };
                    let r_dmg_s = calc_damage(r_base_s * sk_ref_scale, r_dt_s, r_def, r_res);
                    self.apply_enemy_hp_loss(aeid, r_dmg_s, 1.0, false);
                }
            }
        }

        // Damage reduction & deterministic dodge
        if dmg_type != DamageType::True {
            let al = &self.allies[uid];
            if al.spec.dmg_reduction > 0.0 {
                dmg *= (1.0 - al.spec.dmg_reduction).max(0.20);
            }
            if al.spec.race_dmg_reduction > 0.0 {
                if let Some(aeid) = attacker_eid {
                    let asp = &self.stage.enemy_specs[self.enemies[aeid].spec_idx];
                    if asp.races.iter().any(|r| r.contains(&al.spec.race_dmg_reduction_tag)) {
                        dmg *= (1.0 - al.spec.race_dmg_reduction).max(0.20);
                    }
                }
            }
            if sk_on && al.spec.skill_dmg_reduction > 0.0 {
                dmg *= (1.0 - al.spec.skill_dmg_reduction).max(0.20);
            }
            if al.spec.is_abyssal_hunter && self.buffs.abyssal_dmg_red > 0.0 {
                dmg *= (1.0 - self.buffs.abyssal_dmg_red).max(0.15);
            }
            // Abjurer Sanctuary
            if al.hp < al.max_hp * 0.40 {
                let ar = al.row;
                let ac = al.col;
                let has_abj = self.deployed_uids.iter().any(|&du| {
                    let ab = &self.allies[du];
                    if !ab.spec.is_abjurer {
                        return false;
                    }
                    let m = if ab.is_skill_active() { &ab.skill_mask } else { &ab.base_mask };
                    m.contains(ar, ac)
                });
                if has_abj {
                    dmg *= 0.85;
                }
            }
            let mut eff_dodge = self.allies[uid].spec.dodge_prob;
            if sk_on
                && self.allies[uid].spec.skill_dodge_prob > 0.0
                && (!self.allies[uid].spec.skill_dodge_phys_only || dmg_type == DamageType::Physical)
            {
                eff_dodge = eff_dodge.max(self.allies[uid].spec.skill_dodge_prob);
            }
            if dmg_type == DamageType::Arts {
                eff_dodge = eff_dodge.max(self.buffs.arts_dodge[uid]);
            }
            if eff_dodge > 0.0 {
                dmg *= (1.0 - eff_dodge).max(0.25);
            }
        }

        // Absorb Barrier (Penance T1 + T2 thorns)
        if self.allies[uid].barrier_hp > 0.0 {
            let thorns_scale = self.allies[uid].spec.barrier_thorns_atk_scale;
            if thorns_scale > 0.0 {
                if let Some(aeid) = attacker_eid {
                    if self.enemies[aeid].alive {
                        let (_, _, a_res, _, _) = self.enemy_eff_stats(aeid);
                        let b_atk = self.allies[uid].spec.base_atk;
                        let th_dmg = calc_damage(b_atk * thorns_scale, DamageType::Arts, 0.0, a_res);
                        self.apply_enemy_hp_loss(aeid, th_dmg, 1.0, false);
                    }
                }
            }
            let al = &mut self.allies[uid];
            if al.barrier_hp >= dmg {
                al.barrier_hp -= dmg;
                dmg = 0.0;
            } else {
                dmg -= al.barrier_hp;
                al.barrier_hp = 0.0;
            }
        }

        self.allies[uid].hp -= dmg;

        // On-damaged flat heal (Ulpianus T1 / S2)
        if dmg > 0.0
            && self.allies[uid].hp > 0.0
            && self.allies[uid].spec.on_damaged_heal_flat > 0.0
            && self.allies[uid].doll_left <= 0.0
        {
            let al = &mut self.allies[uid];
            let mut can_heal = true;
            if is_dot_tick {
                if al.on_damaged_dot_cd > 1e-6 {
                    can_heal = false;
                } else {
                    al.on_damaged_dot_cd = 0.8;
                }
            }
            if can_heal {
                let hp_r = al.hp / al.max_hp.max(1.0);
                let h_base = if hp_r < al.spec.on_damaged_heal_low_hp_ratio {
                    al.spec.on_damaged_heal_low_hp_flat
                } else {
                    al.spec.on_damaged_heal_flat
                };
                let h_mult = if sk_on { al.spec.skill_on_damaged_heal_mult } else { 1.0 };
                al.hp = (al.hp + h_base * h_mult).min(al.max_hp);
            }
        }

        // Elemental buildup & 1000-gauge burst
        if ep_buildup > 0.0 && ep_type != ElemType::None {
            let ep_dr = if uid < self.buffs.range_elem_dr.len() {
                self.buffs.range_elem_dr[uid]
            } else {
                0.0
            };
            self.allies[uid].elem_type_active = ep_type;
            self.allies[uid].elem_gauge += ep_buildup * (1.0 - ep_dr).max(0.0);
            if self.allies[uid].elem_gauge >= 1000.0 {
                self.allies[uid].elem_gauge = 0.0;
                match ep_type {
                    ElemType::Nervous => {
                        self.allies[uid].hp -= 1000.0;
                        self.allies[uid].stun_left = self.allies[uid].stun_left.max(10.0);
                    }
                    ElemType::Corrosion => {
                        let d = self.ally_eff_def(uid);
                        let r = self.ally_eff_res(uid);
                        self.allies[uid].hp -= calc_damage(800.0, DamageType::Physical, d, r);
                        self.allies[uid].corrosion_def_loss =
                            (self.allies[uid].corrosion_def_loss + 100.0).min(500.0);
                    }
                    ElemType::Burn => {
                        let r = self.ally_eff_res(uid);
                        self.allies[uid].hp -= calc_damage(1200.0, DamageType::Arts, 0.0, r);
                        self.allies[uid].burn_res_debuff_left =
                            self.allies[uid].burn_res_debuff_left.max(10.0);
                    }
                    ElemType::Necrosis => {
                        self.allies[uid].necrosis_left = self.allies[uid].necrosis_left.max(15.0);
                    }
                    ElemType::None => {}
                }
            }
        }

        // Defensive SP recovery (Mudrock S2, Liskarm, Penance S3)
        {
            let al = &mut self.allies[uid];
            if al.spec.sp_type == SpType::IncreaseWhenTakenDamage && !sk_on && al.spec.sp_cost > 0.0 {
                al.sp = (al.sp + 1.0).min(al.spec.sp_cost);
            }
        }

        // Emergency Defibrillation (Blaze T1) / Undying / Dollkeeper Substitute / Horn Second-Life Revive
        if self.allies[uid].spec.talent_undying_heal_ratio > 0.0
            && self.allies[uid].spec.talent_undying_duration > 0.0
            && !self.allies[uid].undying_triggered
            && self.allies[uid].hp <= self.allies[uid].max_hp * 0.25
        {
            let dur = self.allies[uid].spec.talent_undying_duration;
            let heal_r = self.allies[uid].spec.talent_undying_heal_ratio;
            let mhp = self.allies[uid].max_hp;
            self.allies[uid].undying_triggered = true;
            self.allies[uid].undying_left = dur;
            self.allies[uid].hp = (self.allies[uid].hp.max(0.0) + mhp * heal_r).min(mhp);
        }
        if self.allies[uid].undying_left > 0.0 && self.allies[uid].spec.talent_undying_heal_ratio > 0.0 {
            let floor_hp = (self.allies[uid].max_hp * 0.5).max(1.0);
            if self.allies[uid].hp < floor_hp {
                self.allies[uid].hp = floor_hp;
            }
        }
        if self.allies[uid].hp <= 0.0 {
            if (sk_on && self.allies[uid].spec.skill_undying) || self.allies[uid].undying_left > 0.0 {
                self.allies[uid].hp = 1.0;
            } else if self.allies[uid].spec.talent_undying_duration > 0.0 && !self.allies[uid].undying_triggered {
                let dur = self.allies[uid].spec.talent_undying_duration;
                self.allies[uid].undying_triggered = true;
                self.allies[uid].undying_left = dur;
                self.allies[uid].hp = 1.0;
            } else if self.allies[uid].spec.is_dollkeeper && self.allies[uid].doll_left <= 0.0 {
                self.allies[uid].doll_left = 20.0;
                self.allies[uid].hp = self.allies[uid].max_hp;
                self.allies[uid].skill_left = 0.0;
                let blk_ids: Vec<usize> = self.allies[uid].blocked_enemy_ids.drain(..).collect();
                for eid in blk_ids {
                    if self.enemies[eid].blocked_by_uid == uid as i32 {
                        self.enemies[eid].blocked_by_uid = -1;
                    }
                }
                if self.record_events && self.events.len() < 80 {
                    let a = &self.allies[uid];
                    self.events.push(SimEventOut {
                        time_sec: (self.t * 10.0).round() / 10.0,
                        kind: "SKILL".to_string(),
                        actor: a.spec.label.clone(),
                        col: a.col,
                        row: a.row,
                        detail: "대체 인형 전환 (20s)".to_string(),
                    });
                }
            } else if self.allies[uid].spec.talent_revive_once && !self.allies[uid].revived_second_life {
                self.allies[uid].revived_second_life = true;
                self.allies[uid].max_hp =
                    (self.allies[uid].max_hp * self.allies[uid].spec.talent_revive_hp_mult).max(300.0);
                self.allies[uid].hp = self.allies[uid].max_hp;
                let rev_frz = self.allies[uid].spec.talent_revive_freeze_sec;
                if rev_frz > 0.0 {
                    let rf_mask = if !self.allies[uid].skill_mask.is_empty() {
                        self.allies[uid].skill_mask.clone()
                    } else {
                        self.allies[uid].base_mask.clone()
                    };
                    let live_copy = self.live_eids.clone();
                    for eid in live_copy {
                        let ok = {
                            let e = &self.enemies[eid];
                            e.alive
                                && !e.invisible
                                && !self.stage.enemy_specs[e.spec_idx].frozen_immune
                                && self.enemy_in_ally_mask(e, &self.allies[uid], &rf_mask)
                        };
                        if ok {
                            self.enemies[eid].frozen_left = self.enemies[eid].frozen_left.max(rev_frz);
                            self.enemies[eid].cold_left = 0.0;
                        }
                    }
                }
            }
        }
    }

    fn damage_enemy(
        &mut self,
        eid: usize,
        raw_dmg: f64,
        dmg_type: DamageType,
        attacker_uid: Option<usize>,
    ) {
        let sp = &self.stage.enemy_specs[self.enemies[eid].spec_idx];
        let reflect_scale = sp.reflect_damage_scale;
        let phys_hr = sp.phys_hitrate;
        let arts_hr = sp.arts_hitrate;
        let dmg_red = sp.damage_reduction;
        let dmg_red_unblk_only = sp.dmg_red_only_unblocked;
        let carnival_dr_off = self.has_carnival_env && self.t >= 20.0 && sp.carnival_disables_dr;
        let (er_dm, ec_dm) = enemy_tile_rc(self.enemies[eid].row, self.enemies[eid].col);
        let in_cam_dm = self.has_camera_dev && self.camera_zone.contains(er_dm, ec_dm);
        let cam_dr_off = sp.camera_zone_disables_dr && in_cam_dm;
        let cam_fragile = sp.camera_zone_freezes && in_cam_dm;

        if self.enemies[eid].shield_stacks > 0 && self.enemies[eid].silenced_left <= 0.0 {
            self.enemies[eid].shield_stacks -= 1;
            if reflect_scale > 0.0 {
                if let Some(auid) = attacker_uid {
                    if self.allies[auid].deployed && !self.allies[auid].spec.is_trap {
                        self.apply_damage_to_ally(
                            auid,
                            (raw_dmg * reflect_scale).max(50.0),
                            DamageType::Arts,
                            Some(eid),
                            0.0,
                            0.0,
                            0.0,
                            ElemType::None,
                            false,
                        );
                    }
                }
            }
            return;
        }

        let mut dmg_eff = raw_dmg;
        let evade_active = {
            let e_chk = &self.enemies[eid];
            let status_disables = sp.dodge_disabled_by_status
                && (e_chk.stun_left > 0.0
                    || e_chk.frozen_left > 0.0
                    || e_chk.bind_left > 0.0
                    || e_chk.sleep_left > 0.0
                    || e_chk.silenced_left > 0.0);
            let unblk_off = sp.evade_only_unblocked && e_chk.blocked_by_uid >= 0;
            let timed_off = sp.evade_duration_sec > 0.0 && e_chk.evade_left <= 0.0;
            !status_disables && !unblk_off && !timed_off
        };
        if dmg_type == DamageType::Physical {
            if evade_active {
                dmg_eff *= phys_hr;
            }
        } else if dmg_type == DamageType::Arts {
            if evade_active {
                dmg_eff *= arts_hr;
            }
        }
        if dmg_type != DamageType::True
            && dmg_red > 0.0
            && self.enemies[eid].silenced_left <= 0.0
            && !(dmg_red_unblk_only && self.enemies[eid].blocked_by_uid >= 0)
            && !carnival_dr_off
            && !cam_dr_off
        {
            dmg_eff *= (1.0 - dmg_red).max(0.10);
        }
        if cam_fragile {
            dmg_eff *= 1.50;
        }
        if reflect_scale > 0.0 && self.enemies[eid].silenced_left <= 0.0 {
            if let Some(auid) = attacker_uid {
                if self.allies[auid].deployed && !self.allies[auid].spec.is_trap {
                    self.apply_damage_to_ally(
                        auid,
                        dmg_eff * reflect_scale,
                        DamageType::Arts,
                        Some(eid),
                        0.0,
                        0.0,
                        0.0,
                        ElemType::None,
                        false,
                    );
                }
            }
        }
        let mut trigger_sentinel_alert: Option<(f64, f64)> = None;
        let (ev_dur, ev_hp_trig) = {
            let sp_e = &self.stage.enemy_specs[self.enemies[eid].spec_idx];
            (sp_e.evade_duration_sec, sp_e.evade_trigger_hp_ratio)
        };
        {
            let sp_is_sent = self.stage.enemy_specs[self.enemies[eid].spec_idx].is_sentinel;
            let sp_s_atk = self.stage.enemy_specs[self.enemies[eid].spec_idx].sentinel_atk_buff;
            let sp_s_def = self.stage.enemy_specs[self.enemies[eid].spec_idx].sentinel_def_buff;
            let en = &mut self.enemies[eid];
            if en.barrier_hp > 0.0 {
                if en.barrier_hp >= dmg_eff {
                    en.barrier_hp -= dmg_eff;
                    return;
                }
                dmg_eff -= en.barrier_hp;
                en.barrier_hp = 0.0;
            }
            if en.sleep_left > 0.0 && dmg_eff > 0.0 {
                en.sleep_left = 0.0;
            }
            if en.dormant_left > 0.0 && dmg_eff > 0.0 {
                en.dormant_left = 0.0;
                en.dormant_awake = true;
            }
            if sp_is_sent && dmg_eff > 0.0 && !self.sentinel_alerted {
                trigger_sentinel_alert = Some((sp_s_atk, sp_s_def));
            }
        }
        if let Some((sa_atk, sa_def)) = trigger_sentinel_alert {
            self.sentinel_alerted = true;
            self.sentinel_alert_atk_pct = self.sentinel_alert_atk_pct.max(sa_atk);
            self.sentinel_alert_def_pct = self.sentinel_alert_def_pct.max(sa_def);
            for en_w in &mut self.enemies {
                if en_w.alive && en_w.dormant_left > 0.0 {
                    en_w.dormant_left = 0.0;
                    en_w.dormant_awake = true;
                }
            }
        }
        self.apply_enemy_hp_loss(eid, dmg_eff, 1.0, false);
        if ev_dur > 0.0 && ev_hp_trig > 0.0 {
            let en = &mut self.enemies[eid];
            if !en.evade_hp_triggered && en.hp > 0.0 && (en.hp / en.max_hp.max(1.0)) <= ev_hp_trig {
                en.evade_hp_triggered = true;
                en.evade_left = ev_dur;
            }
        }
    }

    #[inline]
    fn apply_enemy_hp_loss(&mut self, eid: usize, dmg: f64, hits: f64, is_dot: bool) {
        if dmg <= 0.0 {
            return;
        }
        let one_per_hit = self.stage.enemy_specs[self.enemies[eid].spec_idx].takes_one_damage_per_hit;
        self.enemies[eid].hp -= if one_per_hit {
            if is_dot { dmg.min(hits) } else { hits }
        } else {
            dmg
        };
    }

    fn award_ally_kill_stacks(&mut self, killer_uid: usize) {
        let max_s = self.allies[killer_uid].spec.on_kill_stat_max_stacks;
        if max_s <= 0 || self.allies[killer_uid].kill_stat_stacks >= max_s {
            return;
        }
        self.allies[killer_uid].kill_stat_stacks += 1;
        let hp_add = self.allies[killer_uid].spec.on_kill_hp_flat;
        let atk_add = self.allies[killer_uid].spec.on_kill_atk_flat;
        let share = self.allies[killer_uid].spec.on_kill_abyssal_share;
        if hp_add > 0.0 {
            self.allies[killer_uid].max_hp += hp_add;
            self.allies[killer_uid].hp += hp_add;
        }
        if share > 0.0 {
            let sh_hp = hp_add * share;
            let sh_atk = atk_add * share;
            for idx in 0..self.allies.len() {
                if idx != killer_uid && self.allies[idx].spec.is_abyssal_hunter {
                    if sh_hp > 0.0 {
                        self.allies[idx].max_hp += sh_hp;
                        if self.allies[idx].deployed {
                            self.allies[idx].hp += sh_hp;
                        }
                        self.allies[idx].abyssal_bonus_hp_applied += sh_hp;
                    }
                    if sh_atk > 0.0 {
                        self.allies[idx].abyssal_bonus_atk_flat += sh_atk;
                    }
                }
            }
        }
    }

    fn apply_shift_impulse(&mut self, caster_uid: usize, eid: usize, weight_reduction: i32) {
        let en = &self.enemies[eid];
        let esp = &self.stage.enemy_specs[en.spec_idx];
        if !en.alive || esp.motion == MotionMode::Fly || en.revive_invuln > 0.0 {
            return;
        }
        let caster = &self.allies[caster_uid];
        if caster.spec.shift_mode == ShiftMode::None || caster.spec.shift_force_level <= -90 {
            return;
        }

        let mut force_lv = caster.spec.shift_force_level + caster.spec.tile_force_bonus;
        if caster.spec.shift_race_force_bonus > 0 && esp.is_infected_creature {
            force_lv += caster.spec.shift_race_force_bonus;
        }
        let eff_weight = (esp.mass_level - weight_reduction.max(0)).max(0);
        let final_force = force_lv - eff_weight;

        let move_td = caster.spec.shift_move_true_dmg_per_tile;
        let move_td_dur = caster.spec.shift_move_true_dmg_dur;
        let wall_stun = caster.spec.shift_wall_stun_sec;
        let mode = caster.spec.shift_mode;
        let caster_col = caster.col as f64;
        let caster_row = caster.row as f64;
        let caster_dir = (caster.direction.rem_euclid(4)) as usize;

        if move_td > 0.0 && move_td_dur > 0.0 {
            let e = &mut self.enemies[eid];
            e.move_true_dmg_per_tile = e.move_true_dmg_per_tile.max(move_td);
            e.move_true_dmg_left = e.move_true_dmg_left.max(move_td_dur);
        }

        if final_force <= -3 {
            return;
        }
        let ff = final_force.min(3);

        // Release blocker on unbalance
        let old_blk = self.enemies[eid].blocked_by_uid;
        if old_blk >= 0 {
            self.allies[old_blk as usize]
                .blocked_enemy_ids
                .retain(|&x| x != eid);
            self.enemies[eid].blocked_by_uid = -1;
        }
        let e = &mut self.enemies[eid];
        e.charge_time = 0.0;
        e.atk_cd = e.atk_cd.max(0.35);
        e.shift_wall_stun_sec = e.shift_wall_stun_sec.max(wall_stun);

        match mode {
            ShiftMode::Pull => {
                let dx_p = caster_col - e.col;
                let dy_p = caster_row - e.row;
                let dist_p = dx_p.hypot(dy_p);
                if dist_p <= 0.06 {
                    return;
                }
                let ux = dx_p / dist_p;
                let uy = dy_p / dist_p;
                let (max_pull_d, pull_spd, min_dur) = shift_pull_params(ff);
                let rem_d = max_pull_d.min((dist_p - 0.05).max(0.0));
                if rem_d <= 1e-4 {
                    return;
                }
                e.shift_is_pull = true;
                e.shift_source_uid = caster_uid as i32;
                e.shift_vx = ux * pull_spd;
                e.shift_vy = uy * pull_spd;
                e.shift_rem_dist = rem_d;
                e.unbalance_left = e.unbalance_left.max(min_dur.max(rem_d / pull_spd.max(0.2)));
            }
            ShiftMode::Push | ShiftMode::PushRadial => {
                let (ux, uy) = if mode == ShiftMode::PushRadial {
                    let dx_r = e.col - caster_col;
                    let dy_r = e.row - caster_row;
                    let d_r = dx_r.hypot(dy_r);
                    if d_r > 1e-4 {
                        (dx_r / d_r, dy_r / d_r)
                    } else {
                        SHIFT_DIR_VECTORS[caster_dir]
                    }
                } else {
                    SHIFT_DIR_VECTORS[caster_dir]
                };
                let (_p_dist, p_v0, p_dur) = shift_push_params(ff);
                if e.unbalance_left > 0.0 && !e.shift_is_pull {
                    let mut nvx = e.shift_vx + ux * p_v0;
                    let mut nvy = e.shift_vy + uy * p_v0;
                    let mut nspd = nvx.hypot(nvy);
                    if nspd > 7.5 {
                        nvx = (nvx / nspd) * 7.5;
                        nvy = (nvy / nspd) * 7.5;
                        nspd = 7.5;
                    }
                    e.shift_vx = nvx;
                    e.shift_vy = nvy;
                    e.shift_source_uid = caster_uid as i32;
                    e.unbalance_left = e.unbalance_left.max(nspd / SHIFT_FRICTION_ACCEL);
                } else {
                    e.shift_is_pull = false;
                    e.shift_source_uid = caster_uid as i32;
                    e.shift_vx = ux * p_v0;
                    e.shift_vy = uy * p_v0;
                    e.shift_rem_dist = 0.0;
                    e.unbalance_left = e.unbalance_left.max(p_dur);
                }
            }
            ShiftMode::None => {}
        }
    }

    fn reanchor_enemy_route_step(&mut self, eid: usize) {
        let routes: &[RouteSpec] = self.live_routes.as_deref().unwrap_or(&self.stage.routes);
        let e = &mut self.enemies[eid];
        let stps = &routes[e.route_idx].steps;
        if stps.len() < 2 {
            return;
        }
        let mut best_i = e.step_idx;
        let mut best_d = 1e9_f64;
        for (idx_s, stp) in stps[..stps.len() - 1].iter().enumerate() {
            if stp.teleport_jump {
                continue;
            }
            let d_s = (stp.col - e.col).hypot(stp.row - e.row);
            if d_s < best_d {
                best_d = d_s;
                best_i = idx_s;
            }
        }
        e.step_idx = best_i;
    }

    fn spawn_enemy_unit(
        &mut self,
        spec_idx: usize,
        route_idx: usize,
        col: f64,
        row: f64,
        step_idx: usize,
        wave_idx: i32,
        wait_left: f64,
        wait_until_play_time: f64,
        is_child: bool,
    ) -> usize {
        let sp = &self.stage.enemy_specs[spec_idx];
        let aoe_init = if sp.aoe_skill_init_cd > 0.0 {
            sp.aoe_skill_init_cd
        } else if sp.aoe_skill_cooldown > 0.0 {
            (sp.aoe_skill_cooldown * 0.5).max(3.0)
        } else {
            0.0
        };
        let pwr_init = if sp.power_skill_init_cd > 0.0 {
            sp.power_skill_init_cd
        } else if sp.power_skill_cooldown > 0.0 {
            (sp.power_skill_cooldown * 0.5).max(3.0)
        } else {
            0.0
        };
        let dot_init = if sp.dot_skill_init_cd > 0.0 {
            sp.dot_skill_init_cd
        } else if sp.dot_skill_cooldown > 0.0 {
            (sp.dot_skill_cooldown * 0.5).max(4.0)
        } else {
            0.0
        };
        let sum_init = if sp.summon_init_cd > 0.0 {
            sp.summon_init_cd
        } else if sp.summon_cooldown > 0.0 {
            (sp.summon_cooldown * 0.5).max(5.0)
        } else {
            0.0
        };
        let (sr, sc) = enemy_tile_rc(row, col);
        let on_spawn_box = self.stage.cell(sr, sc).map_or(false, |cl| cl.is_start);
        let eid = self.enemies.len();
        self.enemies.push(EnemyState {
            eid,
            spec_idx,
            route_idx,
            col,
            row,
            hp: sp.max_hp.max(1.0),
            max_hp: sp.max_hp.max(1.0),
            wave_idx,
            step_idx,
            wait_left,
            wait_until_play_time,
            invisible: sp.is_untargetable || (on_spawn_box && (wait_left > 0.0 || wait_until_play_time > self.t)),
            alive: true,
            leaked: false,
            blocked_by_uid: -1,
            atk_cd: 0.0,
            revived_once: false,
            revive_invuln: 0.0,
            revive_invuln_total: 0.0,
            silenced_left: 0.0,
            slow_left: 0.0,
            slow_pct: 0.0,
            stun_left: 0.0,
            bind_left: 0.0,
            sluggish_left: 0.0,
            cold_left: 0.0,
            frozen_left: 0.0,
            levitate_left: 0.0,
            sleep_left: 0.0,
            fear_left: 0.0,
            unbalance_left: 0.0,
            shift_vx: 0.0,
            shift_vy: 0.0,
            shift_is_pull: false,
            shift_rem_dist: 0.0,
            shift_wall_stun_sec: 0.0,
            shift_source_uid: -1,
            pit_killed: false,
            move_true_dmg_per_tile: 0.0,
            move_true_dmg_left: 0.0,
            def_shred_flat: 0.0,
            def_shred_pct: 0.0,
            res_shred_flat: 0.0,
            res_shred_pct: 0.0,
            shred_left: 0.0,
            fragile_pct: 0.0,
            arts_fragile_pct: 0.0,
            fragile_left: 0.0,
            dot_dps: 0.0,
            dot_left: 0.0,
            dot_sources: Vec::new(),
            elem_gauge: 0.0,
            elem_type_active: ElemType::None,
            necrosis_left: 0.0,
            burn_res_debuff_left: 0.0,
            aoe_skill_cd: aoe_init,
            power_skill_cd: pwr_init,
            dot_skill_cd: dot_init,
            heal_skill_cd: 0.0,
            bind_cd: if sp.bind_duration > 0.0 {
                (sp.bind_cooldown * 0.5).max(3.0)
            } else {
                0.0
            },
            summon_cd: sum_init,
            summon_casts: 0,
            shield_stacks: sp.enemy_shield_stacks,
            shield_refresh_cd: sp.enemy_shield_cooldown,
            firing_halt_left: 0.0,
            barrier_hp: sp.barrier_hp,
            blink_cd: 0.0,
            stun_cd: 0.0,
            charge_time: 0.0,
            is_spawned_child: is_child,
            altar_enhanced: false,
            devoured_once: false,
            devoured_ally_uid: -1,
            evade_left: if sp.evade_duration_sec > 0.0 && sp.evade_trigger_hp_ratio <= 0.0 {
                sp.evade_duration_sec
            } else {
                0.0
            },
            evade_hp_triggered: false,
            dormant_left: if is_child { 0.0 } else { sp.dormant_duration_sec },
            dormant_awake: false,
            death_spawn_cnt_left: sp.death_spawn_count,
            quicksand_sec: 0.0,
            atk_override: None,
            speed_override: None,
            block_cost_override: None,
            no_death_spawn: false,
            no_revive: false,
            no_summon: false,
        });
        if !is_child && self.record_events && self.events.len() < 80 {
            let sp_ref = &self.stage.enemy_specs[spec_idx];
            if sp_ref.level_type == LevelType::Boss {
                self.events.push(SimEventOut {
                    time_sec: (self.t * 10.0).round() / 10.0,
                    kind: "BOSS_SPAWN".to_string(),
                    actor: sp_ref.name.clone(),
                    col: col as i32,
                    row: row as i32,
                    detail: "보스 출현".to_string(),
                });
            }
        }
        eid
    }

    pub fn dismiss_unit(&mut self, uid: usize, voluntary: bool, reason: &str) -> f64 {
        if !self.allies[uid].deployed {
            return 0.0;
        }
        let is_token = self.allies[uid].spec.is_token;
        let is_trap = self.allies[uid].spec.is_trap;
        let respawn_base = self.allies[uid].spec.respawn_time;

        let mut eff_cd = respawn_base;
        if !is_token && !is_trap {
            if self.squad_respawn_mult < 1.0 {
                eff_cd *= self.squad_respawn_mult;
            }
            if respawn_base >= 180.0 {
                let mut rob_min = 1.0_f64;
                for al in &self.allies {
                    if al.deployed && al.spec.robot_respawn_mult < rob_min {
                        rob_min = al.spec.robot_respawn_mult;
                    }
                }
                if rob_min < 1.0 {
                    eff_cd *= rob_min;
                }
            }
        }
        let cd_rounded = ((eff_cd * 10.0).round() / 10.0).max(1.0);

        let blk_ids: Vec<usize> = self.allies[uid].blocked_enemy_ids.drain(..).collect();
        for eid in blk_ids {
            if self.enemies[eid].blocked_by_uid == uid as i32 {
                self.enemies[eid].blocked_by_uid = -1;
            }
        }
        let dev_eid = self.allies[uid].devoured_by_eid;
        if dev_eid >= 0 {
            if let Some(en_d) = self.enemies.get_mut(dev_eid as usize) {
                if en_d.devoured_ally_uid == uid as i32 {
                    en_d.devoured_ally_uid = -1;
                }
            }
            self.allies[uid].devoured_by_eid = -1;
        }

        let refund;
        {
            let a = &mut self.allies[uid];
            a.deployed = false;
            a.skill_left = 0.0;
            a.infinite_on = false;
            a.has_cast_skill = false;
            a.cooldown_left = cd_rounded;
            if a.is_higher_form {
                a.is_higher_form = false;
                a.deploy_limit_cost = if a.spec.uses_deploy_limit { 1 } else { 0 };
                a.max_hp = a.spec.max_hp;
                a.block_override = 0;
                a.targets_override = 0;
                a.atk_mult_override = 1.0;
                a.def_mult_override = 1.0;
            }
            if a.spec.is_anchor_dash_skill && a.anchor_dashed {
                a.row = a.orig_row;
                a.col = a.orig_col;
                a.base_mask = a.orig_base_mask.clone();
                a.skill_mask = a.orig_skill_mask.clone();
                a.anchor_dashed = false;
            }
            refund = if voluntary { a.retreat_refund_dp() } else { 0.0 };
        }

        if voluntary {
            self.dp = (self.dp + refund).min(self.max_dp);
            self.allies[uid].retreat_count += 1;
            if !is_token {
                self.retreats += 1;
                if self.record_events && self.events.len() < 80 {
                    let a = &self.allies[uid];
                    self.events.push(SimEventOut {
                        time_sec: (self.t * 10.0).round() / 10.0,
                        kind: "RETREAT".to_string(),
                        actor: a.spec.label.clone(),
                        col: a.col,
                        row: a.row,
                        detail: format!("전술 퇴각 (DP +{refund:.0} · 쿨 {cd_rounded:.0}s · {reason})"),
                    });
                }
            }
        } else if !is_token {
            self.ally_deaths += 1;
            if self.record_events && self.events.len() < 80 {
                let a = &self.allies[uid];
                self.events.push(SimEventOut {
                    time_sec: (self.t * 10.0).round() / 10.0,
                    kind: "ALLY_DOWN".to_string(),
                    actor: a.spec.label.clone(),
                    col: a.col,
                    row: a.row,
                    detail: format!("HP 0 퇴각 (재배치 쿨 {cd_rounded:.0}s)"),
                });
            }
        }

        // Dismiss owned tokens (and auto-spawned summons/traps) when owner leaves field
        if !is_token {
            for idx in 0..self.allies.len() {
                if self.allies[idx].is_auto_spawned && self.allies[idx].deployed && self.allies[idx].spec.owner_uid == uid as i32 {
                    self.despawn_auto_unit(idx);
                }
            }
            let owned_tokens: Vec<usize> = self
                .allies
                .iter()
                .enumerate()
                .filter(|(_, tok)| {
                    tok.spec.is_token && !tok.is_auto_spawned && tok.spec.owner_uid == uid as i32 && tok.deployed && !tok.spec.is_trap
                })
                .map(|(i, _)| i)
                .collect();
            for tuid in owned_tokens {
                self.dismiss_unit(tuid, true, "소환자 퇴각");
            }
        }

        refund
    }

    fn despawn_auto_unit(&mut self, uid: usize) {
        if !self.allies[uid].deployed {
            return;
        }
        self.allies[uid].deployed = false;
        self.allies[uid].permanently_retired = true;
        let blk_ids: Vec<usize> = self.allies[uid].blocked_enemy_ids.drain(..).collect();
        for eid in blk_ids {
            if self.enemies[eid].blocked_by_uid == uid as i32 {
                self.enemies[eid].blocked_by_uid = -1;
            }
        }
        let dev_eid = self.allies[uid].devoured_by_eid;
        if dev_eid >= 0 {
            if let Some(en_d) = self.enemies.get_mut(dev_eid as usize) {
                if en_d.devoured_ally_uid == uid as i32 {
                    en_d.devoured_ally_uid = -1;
                }
            }
            self.allies[uid].devoured_by_eid = -1;
        }
    }

    fn spawn_auto_token_for_owner(&mut self, owner_uid: usize, target_rc: Option<(i32, i32)>) {
        self.spawn_auto_token_for_owner_count(owner_uid, target_rc, None);
    }

    fn spawn_auto_token_for_owner_count(
        &mut self,
        owner_uid: usize,
        target_rc: Option<(i32, i32)>,
        count_override: Option<usize>,
    ) {
        let spec = match &self.allies[owner_uid].spec.auto_spawn {
            Some(s) => s.clone(),
            None => return,
        };
        let rows = self.stage.rows;
        let cols = self.stage.cols;
        let orow = self.allies[owner_uid].row;
        let ocol = self.allies[owner_uid].col;
        let odir = self.allies[owner_uid].direction;
        let owner_base_atk = self.allies[owner_uid].spec.base_atk;

        let mut occ_mask = GridMask::new(rows, cols);
        for al in &self.allies {
            if al.deployed && (!al.spec.is_trap || spec.is_trap) {
                occ_mask.set(al.row, al.col);
            }
            if al.deployed && al.spec.is_anchor_dash_skill && al.anchor_dashed {
                occ_mask.set(al.orig_row, al.orig_col);
            }
        }
        for dev in &self.devices {
            if dev.active && !dev.triggered && dev.kind == DeviceKind::Crate {
                occ_mask.set(dev.row, dev.col);
            }
        }

        let mut cands: Vec<(i32, i32)> = Vec::new();
        if let Some((tr, tc)) = target_rc {
            for (dr, dc) in [(0, 0), (0, 1), (1, 0), (0, -1), (-1, 0)] {
                let nr = tr + dr;
                let nc = tc + dc;
                if nr >= 0 && nr < rows && nc >= 0 && nc < cols {
                    cands.push((nr, nc));
                }
            }
        } else if spec.adjacent_only {
            for (dr, dc) in [(0, 1), (1, 0), (0, -1), (-1, 0)] {
                let nr = orow + dr;
                let nc = ocol + dc;
                if nr >= 0 && nr < rows && nc >= 0 && nc < cols {
                    cands.push((nr, nc));
                }
            }
        } else if spec.in_owner_range {
            let mut m = self.allies[owner_uid].skill_mask.clone();
            m.union_with(&self.allies[owner_uid].base_mask);
            for r in 0..rows {
                for c in 0..cols {
                    if m.contains(r, c) {
                        cands.push((r, c));
                    }
                }
            }
        } else {
            for r in 0..rows {
                for c in 0..cols {
                    cands.push((r, c));
                }
            }
        }

        let mut legal: Vec<(i32, i32)> = cands
            .into_iter()
            .filter(|&(r, c)| {
                if occ_mask.contains(r, c) {
                    return false;
                }
                match self.stage.cell(r, c) {
                    None => false,
                    Some(cl) => {
                        if cl.is_forbidden {
                            return false;
                        }
                        if spec.position_all {
                            matches!(cl.buildable, BuildableType::Melee | BuildableType::Ranged | BuildableType::All)
                        } else if spec.position_ranged {
                            matches!(cl.buildable, BuildableType::Ranged | BuildableType::All)
                        } else {
                            matches!(cl.buildable, BuildableType::Melee | BuildableType::All)
                        }
                    }
                }
            })
            .collect();
        if legal.is_empty() {
            return;
        }

        legal.sort_by(|&(r1, c1), &(r2, c2)| {
            let rank = |r: i32, c: i32| -> (f64, f64) {
                let d_own = ((r - orow).abs() + (c - ocol).abs()) as f64;
                let min_en = self
                    .live_eids
                    .iter()
                    .filter(|&&eid| self.enemies[eid].alive && !self.enemies[eid].invisible)
                    .map(|&eid| (self.enemies[eid].row - r as f64).hypot(self.enemies[eid].col - c as f64))
                    .fold(99.0_f64, f64::min);
                if spec.prefer_adjacent {
                    (if d_own == 1.0 { 0.0 } else { 1.0 }, min_en)
                } else if let Some((tr, tc)) = target_rc {
                    (((r - tr) as f64).hypot((c - tc) as f64), d_own)
                } else if spec.is_trap || spec.token_block > 0 {
                    (min_en, d_own)
                } else {
                    (d_own, min_en)
                }
            };
            let k1 = rank(r1, c1);
            let k2 = rank(r2, c2);
            k1.0.total_cmp(&k2.0).then_with(|| k1.1.total_cmp(&k2.1))
        });

        let mut existing: Vec<usize> = self
            .allies
            .iter()
            .enumerate()
            .filter(|(_, al)| al.is_auto_spawned && al.deployed && al.spec.owner_uid == owner_uid as i32)
            .map(|(i, _)| i)
            .collect();

        let n_to_spawn = count_override.unwrap_or(spec.spawn_count);
        for idx_s in 0..n_to_spawn {
            if idx_s >= legal.len() {
                break;
            }
            while existing.len() >= spec.max_active.max(1) {
                let oldest = existing.remove(0);
                self.despawn_auto_unit(oldest);
            }
            let (sr, sc) = legal[idx_s];
            occ_mask.set(sr, sc);

            let mut t_mask = GridMask::new(rows, cols);
            if spec.use_owner_range {
                t_mask = self.allies[owner_uid].skill_mask.clone();
                t_mask.union_with(&self.allies[owner_uid].base_mask);
            } else if spec.range_offsets.is_empty() {
                t_mask.set(sr, sc);
            } else {
                for &(dx, dy) in &spec.range_offsets {
                    // Rotate (dx, dy) by odir (0=Right, 1=Down, 2=Left, 3=Up)
                    let (dr, dc) = match odir.rem_euclid(4) {
                        0 => (-dy, dx),
                        1 => (dx, dy),
                        2 => (dy, -dx),
                        _ => (-dx, -dy),
                    };
                    t_mask.set(sr + dr, sc + dc);
                }
                if t_mask.is_empty() {
                    t_mask.set(sr, sc);
                }
            }

            let new_uid = self.allies.len();
            let atk_val = if spec.is_trap {
                owner_base_atk * spec.trap_atk_scale.max(1.0)
            } else {
                spec.token_atk
            };
            let dmg_t = if spec.is_trap {
                spec.trap_dmg_type
            } else {
                spec.token_dmg_type
            };
            let mut t_spec = AllySpec {
                uid: new_uid,
                label: spec.token_name.clone(),
                row: sr,
                col: sc,
                direction: odir,
                is_token: true,
                uses_deploy_limit: false,
                owner_uid: owner_uid as i32,
                max_hp: if spec.is_trap { 99999.0 } else { spec.token_max_hp.max(200.0) },
                base_atk: atk_val,
                active_atk: atk_val,
                base_def: spec.token_def,
                active_def: spec.token_def,
                res: spec.token_res,
                base_bat: spec.token_bat.max(0.4),
                active_bat: spec.token_bat.max(0.4),
                base_block: spec.token_block,
                active_block: spec.token_block,
                base_targets: spec.token_targets.max(1),
                active_targets: spec.token_targets.max(1),
                hit_count: 1,
                damage_type: dmg_t,
                active_damage_type: dmg_t,
                is_ranged: spec.position_ranged,
                ground_only: spec.token_ground_only,
                taunt: spec.token_taunt,
                is_trap: spec.is_trap,
                tile_def_mult: 1.0,
                tile_air_atk_mult: 1.0,
                tile_atk_mult: 1.0,
                talent_crit_mult: 1.0,
                ..AllySpec::default()
            };
            if spec.use_owner_range {
                t_spec.base_cells = Vec::new();
            }
            let mut su = AllyState::from_spec(t_spec, rows, cols);
            su.base_mask = t_mask.clone();
            su.skill_mask = t_mask;
            su.deployed = true;
            su.deployed_at_sec = self.t;
            su.is_auto_spawned = true;
            su.despawn_on_owner_skill_end = !spec.persist_after_skill;
            su.despawn_at_sec = if spec.duration_sec > 0.0 {
                self.t + spec.duration_sec
            } else {
                0.0
            };
            su.auto_trap_stun_sec = spec.trap_stun_sec;
            su.auto_trap_sluggish_sec = spec.trap_sluggish_sec;
            self.allies.push(su);
            self.buffs.ensure_len(self.allies.len());
            self.deployed_uids.push(new_uid);
            existing.push(new_uid);

            // One-time AoE on spawn (Nearl Alter S3, Beeswax S2, Rosmontis S3)
            if spec.spawn_aoe_atk_scale > 0.0 || spec.spawn_stun_sec > 0.0 {
                let live_copy = self.live_eids.clone();
                for eid in live_copy {
                    let e = &self.enemies[eid];
                    if !e.alive || e.invisible || e.revive_invuln > 0.0 {
                        continue;
                    }
                    if (e.col - sc as f64).hypot(e.row - sr as f64) <= 1.35 {
                        if spec.spawn_aoe_atk_scale > 0.0 {
                            let (_, ed_sp, er_sp, _, _) = self.enemy_eff_stats(eid);
                            let dm = calc_damage(owner_base_atk * spec.spawn_aoe_atk_scale, spec.spawn_aoe_dmg_type, ed_sp, er_sp);
                            let frag = 1.0 + self.enemies[eid].fragile_pct;
                            self.apply_enemy_hp_loss(eid, dm * frag, 1.0, false);
                        }
                        if spec.spawn_stun_sec > 0.0 && !self.stage.enemy_specs[self.enemies[eid].spec_idx].stun_immune {
                            self.enemies[eid].stun_left = self.enemies[eid].stun_left.max(spec.spawn_stun_sec);
                        }
                    }
                }
            }
        }
    }

    /// Deploy an ally at its configured tile (used by both heuristic loop and RL actions!).
    /// Deploy `uid` onto an explicit `(row, col, direction)` with caller-supplied range cells.
    ///
    /// Range geometry stays in Python (see `compile_episode_json`: `base_cells`/`skill_cells` are
    /// absolute `(row, col)` tiles already rotated for this facing), so the engine never has to
    /// re-derive range shapes. This is the same contract the planned `redeploy` relocation uses.
    ///
    /// Returns `false` and restores the previous tile/masks when the deploy is illegal.
    pub fn deploy_unit_at(
        &mut self,
        uid: usize,
        row: i32,
        col: i32,
        direction: i32,
        base_cells: &[(i32, i32)],
        skill_cells: &[(i32, i32)],
    ) -> bool {
        if uid >= self.allies.len() {
            return false;
        }
        let (prev_row, prev_col, prev_dir, prev_base, prev_skill, prev_obase, prev_oskill) = {
            let a = &self.allies[uid];
            (
                a.row,
                a.col,
                a.direction,
                a.base_mask.clone(),
                a.skill_mask.clone(),
                a.orig_base_mask.clone(),
                a.orig_skill_mask.clone(),
            )
        };
        let rows = self.stage.rows;
        let cols = self.stage.cols;
        {
            let u = &mut self.allies[uid];
            u.row = row;
            u.col = col;
            u.direction = direction;
            // Empty cell lists mean "keep the range compiled for the original tile".
            if !base_cells.is_empty() {
                let bm = GridMask::from_cells(rows, cols, &base_cells.to_vec());
                u.orig_base_mask = bm.clone();
                u.base_mask = bm;
            }
            if !skill_cells.is_empty() {
                let sm = GridMask::from_cells(rows, cols, &skill_cells.to_vec());
                u.orig_skill_mask = sm.clone();
                u.skill_mask = sm;
            }
        }
        if self.deploy_unit(uid) {
            // The new tile becomes the operator's home tile for later skills/redeploys.
            let u = &mut self.allies[uid];
            u.orig_row = row;
            u.orig_col = col;
            return true;
        }
        let u = &mut self.allies[uid];
        u.row = prev_row;
        u.col = prev_col;
        u.direction = prev_dir;
        u.base_mask = prev_base;
        u.skill_mask = prev_skill;
        u.orig_base_mask = prev_obase;
        u.orig_skill_mask = prev_oskill;
        false
    }

    pub fn deploy_unit(&mut self, uid: usize) -> bool {
        if !self.can_deploy_unit(uid) {
            return false;
        }
        let req_cost = self.effective_deploy_cost(uid);

        self.dp -= req_cost;
        self.deploy_counter += 1;
        let dep_ord = self.deploy_counter;
        let is_token = self.allies[uid].spec.is_token;
        let is_trap = self.allies[uid].spec.is_trap;
        if !is_token && !is_trap {
            self.next_deploy_cost_discount = 0.0;
            let nd_del = self.allies[uid].spec.next_deploy_cost_delta;
            if nd_del < 0.0 {
                self.next_deploy_cost_discount = nd_del;
            }
        }

        {
            let u = &mut self.allies[uid];
            u.deployed = true;
            u.last_paid_cost = req_cost;
            u.deploy_count += 1;
            u.deployed_at_sec = self.t;
            u.has_cast_skill = false;
            u.skill_cast_count = 0;
            if u.skill_hp_applied > 0.0 {
                u.max_hp = (u.max_hp - u.skill_hp_applied).max(300.0);
                u.skill_hp_applied = 0.0;
            }
            u.hp = u.max_hp;
            u.sp = u.spec.init_sp;
            u.skill_left = 0.0;
            u.skill_elapsed_sec = 0.0;
            u.ammo_left = 0;
            u.infinite_on = u.spec.skill_type == SkillType::Passive && u.spec.is_infinite && u.spec.sp_cost <= 0.0;
            u.shield_stacks = u.spec.shield_init_stacks;
            u.shield_timer = u.spec.shield_interval;
            u.barrier_hp = if u.spec.barrier_on_deploy_ratio > 0.0 {
                u.max_hp * u.spec.barrier_on_deploy_ratio
            } else {
                0.0
            };
            u.kill_aspd_stacks = 0;
            u.undying_left = 0.0;
            u.undying_triggered = false;
            u.skill_invuln_left = 0.0;
            u.stun_left = 0.0;
            u.def_debuff_pct = 0.0;
            u.def_debuff_left = 0.0;
            u.def_debuff_flat = 0.0;
            u.def_debuff_flat_left = 0.0;
            u.elem_gauge = 0.0;
            u.elem_type_active = ElemType::None;
            u.corrosion_def_loss = 0.0;
            u.burn_res_debuff_left = 0.0;
            u.necrosis_left = 0.0;
            u.cold_left = 0.0;
            u.frozen_left = 0.0;
            u.aspd_debuff = 0.0;
            u.aspd_debuff_left = 0.0;
            u.dot_burn_dps = 0.0;
            u.dot_burn_left = 0.0;
            u.dot_burn_burst = 0.0;
            u.bound_by_eid = -1;
            u.bind_left = 0.0;
            u.bind_dps = 0.0;
            u.status_res_left = 0.0;
            u.liberator_charge = u.spec.liberator_init_charge.clamp(0.0, 1.0);
            u.doll_left = 0.0;
            u.devoured_by_eid = -1;
            u.revived_second_life = false;
            u.mystic_charges = 0;
            u.funnel_target_eid = -1;
            u.funnel_ramp_hits = 0;
            u.merchant_dp_timer = 3.0;
            u.periodic_sp_timer = u.spec.periodic_sp_interval;
            u.time_stacks = 0;
            u.time_stack_timer = u.spec.time_stack_interval;
            u.deploy_def_buff_left = 0.0;
            u.deploy_def_buff_total = 0.0;
            u.first_hit_eids.clear();
            u.hot_hps = 0.0;
            u.hot_elem_hps = 0.0;
            u.hot_left = 0.0;
            u.hot_stacks = 0;
            u.atk_cd = 0.0;
            u.blocked_enemy_ids.clear();
            u.deploy_order = dep_ord;
            u.token_life_left = u.spec.token_duration_sec;
            if u.is_higher_form {
                u.is_higher_form = false;
                u.deploy_limit_cost = if u.spec.uses_deploy_limit { 1 } else { 0 };
                u.max_hp = u.spec.max_hp;
                u.hp = u.max_hp;
                u.block_override = 0;
                u.targets_override = 0;
                u.atk_mult_override = 1.0;
                u.def_mult_override = 1.0;
            }
            if is_trap {
                u.trap_stock -= 1;
            }
        }

        if self.t > self.peak_dp_wait && !is_token && self.allies[uid].deploy_count == 1 {
            self.peak_dp_wait = self.t;
        }

        // On-deploy passive skills (Texas Alt S2/S3, Gravel S1/S2, Ines S3, Phantom S3)
        let on_dep_trigger = {
            let u = &self.allies[uid];
            !u.spec.is_token
                && !u.spec.is_trap
                && u.spec.sp_cost <= 0.0
                && (u.spec.duration > 0.0
                    || u.spec.is_fast_redeploy
                    || u.spec.on_deploy_barrier_ratio > 0.0
                    || u.spec.on_deploy_def_pct > 0.0
                    || u.spec.on_deploy_aoe_atk_scale > 0.0)
        };
        if on_dep_trigger {
            let aoe_scale;
            let aoe_hits;
            let aoe_stun;
            let aoe_res_shred;
            let shift_on_dep;
            let base_atk;
            let act_dmg_t;
            let u_row;
            let u_col;
            {
                let u = &mut self.allies[uid];
                u.skill_left = if u.spec.duration > 0.0 {
                    u.spec.duration
                } else if u.spec.on_deploy_buff_dur > 0.0 {
                    u.spec.on_deploy_buff_dur
                } else {
                    6.0
                };
                u.has_cast_skill = true;
                if u.spec.on_deploy_barrier_ratio > 0.0 {
                    let cap_b = u.max_hp
                        * u.spec
                            .barrier_max_ratio
                            .max(u.spec.on_deploy_barrier_ratio)
                            .max(3.0);
                    u.barrier_hp = (u.barrier_hp + u.max_hp * u.spec.on_deploy_barrier_ratio).min(cap_b);
                }
                if u.spec.on_deploy_def_pct > 0.0 && u.spec.on_deploy_buff_dur > 0.0 {
                    u.deploy_def_buff_left = u.spec.on_deploy_buff_dur;
                    u.deploy_def_buff_total = u.spec.on_deploy_buff_dur;
                }
                aoe_scale = u.spec.on_deploy_aoe_atk_scale;
                aoe_hits = u.spec.on_deploy_aoe_hits.max(1);
                aoe_stun = u.spec.on_deploy_stun_sec;
                aoe_res_shred = u.spec.on_deploy_res_shred_pct;
                shift_on_dep = u.spec.shift_on_deploy;
                base_atk = u.spec.base_atk;
                act_dmg_t = if u.spec.active_damage_type != DamageType::Heal {
                    u.spec.active_damage_type
                } else {
                    DamageType::Arts
                };
                u_row = u.row as f64;
                u_col = u.col as f64;
            }
            if aoe_scale > 0.0 {
                let w_red = if self
                    .allies
                    .iter()
                    .any(|al| al.deployed && al.spec.shift_global_weightless && al.is_skill_active())
                {
                    1
                } else {
                    0
                };
                let live_copy = self.live_eids.clone();
                for eid in live_copy {
                    let e = &self.enemies[eid];
                    if !e.alive || e.invisible || e.revive_invuln > 0.0 {
                        continue;
                    }
                    let (er, ec) = enemy_tile_rc(e.row, e.col);
                    let in_cells = if !self.allies[uid].skill_mask.is_empty() {
                        self.allies[uid].skill_mask.contains(er, ec)
                    } else {
                        self.allies[uid].base_mask.contains(er, ec)
                    };
                    if in_cells || (e.col - u_col).hypot(e.row - u_row) <= 1.65 {
                        if aoe_res_shred > 0.0 {
                            let em = &mut self.enemies[eid];
                            em.res_shred_pct = em.res_shred_pct.max(aoe_res_shred);
                            em.shred_left = em.shred_left.max(10.0);
                        }
                        let (_, e_def, e_res, _, _) = self.enemy_eff_stats(eid);
                        let hit_d = calc_damage(base_atk * aoe_scale, act_dmg_t, e_def, e_res);
                        self.apply_enemy_hp_loss(eid, hit_d * (aoe_hits as f64), aoe_hits as f64, false);
                        if aoe_stun > 0.0 && !self.stage.enemy_specs[self.enemies[eid].spec_idx].stun_immune {
                            self.enemies[eid].stun_left = self.enemies[eid].stun_left.max(aoe_stun);
                        }
                        if shift_on_dep && self.enemies[eid].hp > 0.0 {
                            self.apply_shift_impulse(uid, eid, w_red);
                        }
                    }
                }
            }
        }

        if self.record_events && !is_trap && self.events.len() < 80 {
            let u = &self.allies[uid];
            let kind = if u.deploy_count > 1 && !is_token {
                "REDEPLOY"
            } else {
                "DEPLOY"
            };
            let tag = if is_token {
                "소환 배치".to_string()
            } else {
                format!("#{dep_ord} 배치")
            };
            let cost_txt = if req_cost <= 0.0 {
                "DP 0".to_string()
            } else {
                format!("DP -{req_cost:.0}")
            };
            self.events.push(SimEventOut {
                time_sec: (self.t * 10.0).round() / 10.0,
                kind: kind.to_string(),
                actor: u.spec.label.clone(),
                col: u.col,
                row: u.row,
                detail: format!("{tag} ({cost_txt})"),
            });
        }
        let dep_spawn_cnt = self.allies[uid]
            .spec
            .auto_spawn
            .as_ref()
            .map_or(0, |s| s.spawn_on_deploy_count);
        if dep_spawn_cnt > 0 {
            self.spawn_auto_token_for_owner_count(uid, None, Some(dep_spawn_cnt));
        }
        true
    }

    /// Manually activate an ally's skill (used by both heuristic skill timing and RL actions!).
    pub fn cast_skill(&mut self, uid: usize) -> bool {
        let a = &self.allies[uid];
        if !a.deployed
            || a.spec.is_trap
            || a.is_skill_active()
            || a.spec.sp_cost <= 0.0
            || a.sp < a.spec.sp_cost
            || a.doll_left > 0.0
        {
            return false;
        }
        {
            let a = &mut self.allies[uid];
            a.sp = if a.spec.max_charges > 1 {
                (a.sp - a.spec.sp_cost).max(0.0)
            } else {
                0.0
            };
            a.has_cast_skill = true;
            a.skill_cast_count += 1;
            a.skill_elapsed_sec = 0.0;
            if a.spec.skill_hp_bonus > 0.0 && a.skill_hp_applied <= 0.0 {
                a.max_hp += a.spec.skill_hp_bonus;
                a.hp += a.spec.skill_hp_bonus;
                a.skill_hp_applied = a.spec.skill_hp_bonus;
            }
            if a.spec.skill_cast_heal_ratio > 0.0 {
                a.hp = (a.hp + a.max_hp * a.spec.skill_cast_heal_ratio).min(a.max_hp);
            }
            if a.spec.skill_cast_barrier_ratio > 0.0 {
                let cap_b = a.max_hp
                    * a.spec
                        .barrier_max_ratio
                        .max(a.spec.skill_cast_barrier_ratio)
                        .max(3.0);
                a.barrier_hp = (a.barrier_hp + a.max_hp * a.spec.skill_cast_barrier_ratio).min(cap_b);
            }
            if a.spec.skill_invuln_startup > 0.0 {
                a.skill_invuln_left = a.spec.skill_invuln_startup;
            }
            if a.spec.is_ammo_skill && a.spec.ammo_max > 0 {
                a.ammo_left = a.spec.ammo_max;
            } else if a.spec.is_infinite || (a.spec.second_cast_infinite && a.skill_cast_count >= 2) {
                a.infinite_on = true;
                a.skill_left = 0.0;
            } else if a.spec.duration > 0.0 {
                a.skill_left = a.spec.duration;
            } else if a.spec.dp_gen_amount > 0.0 {
                self.dp = (self.dp + a.spec.dp_gen_amount).min(self.max_dp);
            }
        }
        if self.allies[uid].skill_invuln_left > 0.0 && !self.allies[uid].blocked_enemy_ids.is_empty() {
            let blk_ids: Vec<usize> = self.allies[uid].blocked_enemy_ids.drain(..).collect();
            for eid in blk_ids {
                if self.enemies[eid].blocked_by_uid == uid as i32 {
                    self.enemies[eid].blocked_by_uid = -1;
                }
            }
        }

        // One-time AoE damage / stun burst on skill cast or summon (Beeswax S2, Saileach S3, Rosmontis S3, Nearl2 S3, Yu S2)
        let cast_aoe_sc = self.allies[uid].spec.skill_cast_aoe_atk_scale;
        let cast_aoe_stun = self.allies[uid].spec.skill_cast_aoe_stun_sec;
        if cast_aoe_sc > 0.0 || cast_aoe_stun > 0.0 {
            let cast_ground_only = self.allies[uid].spec.skill_cast_aoe_ground_only;
            let cast_dt = if self.allies[uid].spec.active_damage_type != DamageType::Heal {
                self.allies[uid].spec.active_damage_type
            } else {
                self.allies[uid].spec.damage_type
            };
            let base_atk = self.allies[uid].spec.base_atk;
            let live_copy = self.live_eids.clone();
            for eid in live_copy {
                let (valid, stun_imm) = {
                    let e = &self.enemies[eid];
                    let esp = &self.stage.enemy_specs[e.spec_idx];
                    let ok = e.alive
                        && !e.invisible
                        && e.revive_invuln <= 0.0
                        && (!cast_ground_only || esp.motion != MotionMode::Fly)
                        && self.enemy_in_ally_mask(e, &self.allies[uid], &self.allies[uid].skill_mask);
                    (ok, esp.stun_immune)
                };
                if !valid {
                    continue;
                }
                if cast_aoe_sc > 0.0 {
                    let (_, c_def, c_res, _, _) = self.enemy_eff_stats(eid);
                    let c_raw = calc_damage(base_atk * cast_aoe_sc, cast_dt, c_def, c_res);
                    let c_frag = 1.0
                        + self.enemies[eid].fragile_pct
                        + if cast_dt == DamageType::Arts {
                            self.enemies[eid].arts_fragile_pct
                        } else {
                            0.0
                        };
                    self.damage_enemy(eid, c_raw * c_frag, cast_dt, Some(uid));
                }
                if cast_aoe_stun > 0.0 && self.enemies[eid].alive && !stun_imm {
                    self.enemies[eid].stun_left = self.enemies[eid].stun_left.max(cast_aoe_stun);
                }
            }
        }

        // Ulpianus S3 Anchor Throw + Dash
        if self.allies[uid].spec.is_anchor_dash_skill {
            self.execute_anchor_dash(uid);
        }

        // Dynamic runtime auto-spawned summons/traps on skill cast (Wis'adel S3, Nearl2 S3, Rosmontis S3, etc.)
        if let Some(ref asp) = self.allies[uid].spec.auto_spawn {
            if asp.trigger == AutoSpawnTrigger::OnSkillCast {
                self.spawn_auto_token_for_owner(uid, None);
            }
        }

        // Instant-cast Shift skills (Shaw S2, Rope S2, Weedy S3, Enforcer S2, etc.)
        if self.allies[uid].spec.shift_on_cast_instant && self.allies[uid].spec.shift_mode != ShiftMode::None {
            let w_red = if self
                .deployed_uids
                .iter()
                .any(|&du| self.allies[du].spec.shift_global_weightless && self.allies[du].is_skill_active())
            {
                1
            } else {
                0
            };
            let shift_mode = self.allies[uid].spec.shift_mode;
            let a_col = self.allies[uid].col as f64;
            let a_row = self.allies[uid].row as f64;
            let mut cands: Vec<usize> = self
                .live_eids
                .iter()
                .copied()
                .filter(|&eid| {
                    let e = &self.enemies[eid];
                    e.alive
                        && !e.invisible
                        && e.revive_invuln <= 0.0
                        && self.enemy_in_ally_mask(e, &self.allies[uid], &self.allies[uid].skill_mask)
                })
                .collect();
            if shift_mode == ShiftMode::Pull {
                cands.sort_by(|&i, &j| {
                    let di = (self.enemies[i].col - a_col).hypot(self.enemies[i].row - a_row);
                    let dj = (self.enemies[j].col - a_col).hypot(self.enemies[j].row - a_row);
                    dj.total_cmp(&di)
                });
            } else {
                cands.sort_by(|&i, &j| {
                    let routes = self.routes();
                    let ri = self.enemies[i].remaining_steps(routes);
                    let rj = self.enemies[j].remaining_steps(routes);
                    ri.total_cmp(&rj)
                });
            }
            let cap = self.allies[uid].spec.active_targets.max(1) as usize;
            let act_atk = self.allies[uid].spec.active_atk;
            let dmg_t = if self.allies[uid].spec.active_damage_type != DamageType::Heal {
                self.allies[uid].spec.active_damage_type
            } else {
                self.allies[uid].spec.damage_type
            };
            let sk_stun = self.allies[uid].spec.skill_stun_sec;
            let wall_stun = self.allies[uid].spec.shift_wall_stun_sec;
            let sk_slug = self.allies[uid].spec.skill_sluggish_sec;
            for eid in cands.into_iter().take(cap) {
                let (_, e_def, e_res, _, _) = self.enemy_eff_stats(eid);
                let dmg_s = calc_damage(act_atk, dmg_t, e_def, e_res);
                self.apply_enemy_hp_loss(eid, dmg_s, 1.0, false);
                if sk_stun > 0.0 && wall_stun <= 0.0 && !self.stage.enemy_specs[self.enemies[eid].spec_idx].stun_immune {
                    self.enemies[eid].stun_left = self.enemies[eid].stun_left.max(sk_stun);
                }
                if sk_slug > 0.0 {
                    self.enemies[eid].sluggish_left = self.enemies[eid].sluggish_left.max(sk_slug);
                }
                if self.enemies[eid].hp > 0.0 {
                    self.apply_shift_impulse(uid, eid, w_red);
                }
            }
        }
        true
    }

    fn execute_anchor_dash(&mut self, uid: usize) {
        let orig_r = self.allies[uid].row;
        let orig_c = self.allies[uid].col;
        let dir_idx = self.allies[uid].direction.rem_euclid(4) as usize;
        let dir_vecs = [(0_i32, 1_i32), (1, 0), (0, -1), (-1, 0)];
        let (dr, dc) = dir_vecs[dir_idx];
        let ground_only = self.allies[uid].spec.ground_only;

        let mut land_r = orig_r;
        let mut land_c = orig_c;
        for step_k in 1..=6 {
            let nr = orig_r + dr * step_k;
            let nc = orig_c + dc * step_k;
            if nr < 0 || nr >= self.stage.rows || nc < 0 || nc >= self.stage.cols {
                break;
            }
            land_r = nr;
            land_c = nc;
            let hit = self.live_eids.iter().any(|&eid| {
                let e = &self.enemies[eid];
                let esp = &self.stage.enemy_specs[e.spec_idx];
                e.alive
                    && !e.invisible
                    && e.revive_invuln <= 0.0
                    && (!ground_only || esp.motion != MotionMode::Fly)
                    && (e.col - nc as f64).hypot(e.row - nr as f64) <= 0.78
            });
            if hit {
                break;
            }
        }

        // Compute buffed S3 ATK for 160% AoE impact
        let prof_bonus = self.compute_prof_atk_bonus(&self.allies[uid].spec.profession);
        let imp_atk = {
            let a = &self.allies[uid];
            let flat_add = (a.kill_stat_stacks as f64) * a.spec.on_kill_atk_flat + a.abyssal_bonus_atk_flat;
            let atk_ratio = a.spec.active_atk / a.spec.base_atk.max(1.0);
            let mut b = (a.spec.base_atk + flat_add) * atk_ratio * a.spec.talent_crit_mult * a.spec.tile_atk_mult;
            if prof_bonus > 0.0 {
                b *= 1.0 + prof_bonus;
            }
            b += self.buffs.insp_atk[uid];
            b * a.spec.anchor_impact_atk_scale
        };
        let imp_rad = self.allies[uid].spec.anchor_impact_radius + 0.10;
        let imp_stun = self.allies[uid].spec.anchor_impact_stun_sec;
        let mut imp_hits = 0;

        let live_copy = self.live_eids.clone();
        for eid in live_copy {
            let e = &self.enemies[eid];
            let esp = &self.stage.enemy_specs[e.spec_idx];
            if !e.alive || e.invisible || e.revive_invuln > 0.0 || (ground_only && esp.motion == MotionMode::Fly) {
                continue;
            }
            if (e.col - land_c as f64).hypot(e.row - land_r as f64) <= imp_rad {
                imp_hits += 1;
                if self.enemies[eid].shield_stacks > 0 && self.enemies[eid].silenced_left <= 0.0 {
                    self.enemies[eid].shield_stacks -= 1;
                } else {
                    let (_, e_def, e_res, _, _) = self.enemy_eff_stats(eid);
                    let was_alive = self.enemies[eid].hp > 0.0;
                    let frag = 1.0 + self.enemies[eid].fragile_pct;
                    let dmg_a = calc_damage(imp_atk, DamageType::Physical, e_def, e_res) * frag;
                    self.apply_enemy_hp_loss(eid, dmg_a, 1.0, false);
                    if was_alive && self.enemies[eid].hp <= 0.0 {
                        self.award_ally_kill_stacks(uid);
                    }
                }
                if imp_stun > 0.0 && !self.stage.enemy_specs[self.enemies[eid].spec_idx].stun_immune {
                    self.enemies[eid].stun_left = self.enemies[eid].stun_left.max(imp_stun);
                }
            }
        }

        // Dash to landing tile if deployable melee & unoccupied
        let can_dash = (land_r != orig_r || land_c != orig_c)
            && self.stage.cell(land_r, land_c).map_or(false, |cl| {
                matches!(cl.buildable, BuildableType::Melee | BuildableType::All) && !cl.is_forbidden
            })
            && !self
                .deployed_uids
                .iter()
                .any(|&du| du != uid && !self.allies[du].spec.is_trap && self.allies[du].row == land_r && self.allies[du].col == land_c)
            && !self
                .devices
                .iter()
                .any(|d| d.active && !d.triggered && d.kind == DeviceKind::Crate && d.row == land_r && d.col == land_c);

        if can_dash {
            let blk_ids: Vec<usize> = self.allies[uid].blocked_enemy_ids.drain(..).collect();
            for eid in blk_ids {
                if self.enemies[eid].blocked_by_uid == uid as i32 {
                    self.enemies[eid].blocked_by_uid = -1;
                }
            }
            let mut m_mask = GridMask::new(self.stage.rows, self.stage.cols);
            m_mask.set(land_r, land_c);
            m_mask.set(land_r + dr, land_c + dc);
            let a = &mut self.allies[uid];
            a.row = land_r;
            a.col = land_c;
            a.base_mask = m_mask.clone();
            a.skill_mask = m_mask;
            a.anchor_dashed = true;
        } else {
            let a = &mut self.allies[uid];
            a.skill_mask = a.base_mask.clone();
        }

        if self.record_frames {
            let label_b = self.allies[uid].spec.label.clone();
            let rad_b = self.allies[uid].spec.anchor_impact_radius;
            self.emit_blast(
                land_c as f64,
                land_r as f64,
                (rad_b * 100.0).round() / 100.0,
                false,
                label_b,
                "circle",
                1.0,
            );
        }

        if self.record_events && self.events.len() < 80 {
            let a = &self.allies[uid];
            let move_txt = if a.anchor_dashed {
                format!("({orig_c},{orig_r})→({land_c},{land_r}) 이동")
            } else {
                format!("({land_c},{land_r}) 착탄(제자리)")
            };
            self.events.push(SimEventOut {
                time_sec: (self.t * 10.0).round() / 10.0,
                kind: "SKILL".to_string(),
                actor: a.spec.label.clone(),
                col: land_c,
                row: land_r,
                detail: format!(
                    "닻 투척 {move_txt} · {imp_hits}기 {}% 광역·{imp_stun:.0}s 기절",
                    (a.spec.anchor_impact_atk_scale * 100.0).round() as i32
                ),
            });
        }
    }

    #[inline]
    fn compute_prof_atk_bonus(&self, prof: &str) -> f64 {
        if prof.is_empty() {
            return 0.0;
        }
        let mut sum = 0.0;
        for &du in &self.deployed_uids {
            let al = &self.allies[du];
            if !al.spec.is_trap && al.spec.squad_prof_atk_pct > 0.0 && al.spec.squad_prof_atk_target == prof {
                sum += al.spec.squad_prof_atk_pct;
            }
        }
        sum
    }

    #[inline]
    fn compute_prof_def_bonus(&self, prof: &str) -> f64 {
        if prof.is_empty() {
            return 0.0;
        }
        let mut sum = 0.0;
        for &du in &self.deployed_uids {
            let al = &self.allies[du];
            if !al.spec.is_trap && al.spec.squad_prof_def_pct > 0.0 && al.spec.squad_prof_atk_target == prof {
                sum += al.spec.squad_prof_def_pct;
            }
        }
        sum
    }

    #[inline]
    fn compute_prof_sp_aura(&self, prof: &str) -> f64 {
        if prof.is_empty() {
            return 0.0;
        }
        let mut best = 0.0_f64;
        for &du in &self.deployed_uids {
            let al = &self.allies[du];
            if !al.spec.is_trap && al.spec.squad_prof_sp_aura > best && al.spec.squad_prof_sp_target == prof {
                best = al.spec.squad_prof_sp_aura;
            }
        }
        best
    }

    fn next_waiting_unit(&self) -> Option<usize> {
        let mut redeploy_cand: Option<usize> = None;
        for &uid in &self.deploy_queue {
            let u = &self.allies[uid];
            if u.deployed || u.permanently_retired || u.cooldown_left > 0.0 || u.spec.excluded {
                continue;
            }
            if u.spec.unlock_at_sec > 0.0 && self.t < u.spec.unlock_at_sec - 1e-6 {
                continue;
            }
            if u.spec.is_trap && u.trap_stock <= 0 {
                continue;
            }
            if u.spec.is_token && (u.spec.owner_uid < 0 || !self.allies[u.spec.owner_uid as usize].deployed) {
                continue;
            }
            if u.deploy_count == 0 {
                return Some(uid);
            }
            if redeploy_cand.is_none() {
                redeploy_cand = Some(uid);
            }
        }
        redeploy_cand
    }

    fn is_high_threat_spec(&self, sp: &EnemySpec, a: &AllyState) -> bool {
        if matches!(sp.level_type, LevelType::Boss | LevelType::Elite) {
            return true;
        }
        if self.stage.has_distinct_high_hp && sp.max_hp >= self.stage.high_hp_thresh {
            return true;
        }
        if sp.atk >= a.max_hp * 0.42 {
            return true;
        }
        if a.spec.active_damage_type == DamageType::Arts && sp.defense >= 220.0 {
            return true;
        }
        false
    }

    fn unit_lane_cov(&self, uid: usize) -> GridMask {
        let a = &self.allies[uid];
        if !a.spec.is_pure_heal {
            let mut m = a.base_mask.clone();
            m.union_with(&a.skill_mask);
            m.set(a.row, a.col);
            return m;
        }
        let mut h_cov = a.base_mask.clone();
        h_cov.union_with(&a.skill_mask);
        let mut combined = GridMask::new(self.stage.rows, self.stage.cols);
        for (i, al) in self.allies.iter().enumerate() {
            if i == uid || al.spec.is_trap || al.permanently_retired {
                continue;
            }
            if h_cov.contains(al.row, al.col) && (al.deployed || al.deploy_count == 0) {
                combined.union_with(&al.base_mask);
                combined.union_with(&al.skill_mask);
                combined.set(al.row, al.col);
            }
        }
        combined
    }

    fn is_unit_lane_finished(&self, uid: usize) -> bool {
        let a = &self.allies[uid];
        if !a.blocked_enemy_ids.is_empty() {
            return false;
        }
        let cov = self.unit_lane_cov(uid);
        if cov.is_empty() {
            return a.spec.is_pure_heal && (self.t - a.deployed_at_sec >= 5.0);
        }
        for sp in &self.stage.spawns[self.next_spawn_idx..] {
            if self.route_masks[sp.route_idx].intersects(&cov) {
                return false;
            }
        }
        for &eid in &self.live_eids {
            let e = &self.enemies[eid];
            if !e.alive {
                continue;
            }
            if cov.contains(e.row.round() as i32, e.col.round() as i32) {
                return false;
            }
            let stps = &self.routes()[e.route_idx].steps;
            for stp in &stps[e.step_idx..] {
                if cov.contains(stp.row.round() as i32, stp.col.round() as i32) {
                    return false;
                }
            }
        }
        true
    }

    fn high_threat_approaching(&self, uid: usize, horizon_sec: f64) -> bool {
        let a = &self.allies[uid];
        let cov = if a.spec.is_pure_heal {
            self.unit_lane_cov(uid)
        } else {
            a.skill_mask.clone()
        };
        if cov.is_empty() {
            return false;
        }
        for &eid in &self.live_eids {
            let e = &self.enemies[eid];
            if !e.alive || e.invisible {
                continue;
            }
            let esp = &self.stage.enemy_specs[e.spec_idx];
            if !self.is_high_threat_spec(esp, a) {
                continue;
            }
            if self.enemy_in_ally_mask(e, a, &cov) {
                continue;
            }
            let spd = (esp.move_speed * 0.5).max(0.08);
            let stps = &self.routes()[e.route_idx].steps;
            let mut dist = 0.0_f64;
            let mut prev_c = e.col;
            let mut prev_r = e.row;
            for stp in &stps[e.step_idx..] {
                if !stp.teleport_jump {
                    dist += (stp.col - prev_c).hypot(stp.row - prev_r);
                }
                prev_c = stp.col;
                prev_r = stp.row;
                if dist / spd > horizon_sec {
                    break;
                }
                if cov.contains(stp.row.round() as i32, stp.col.round() as i32) {
                    return true;
                }
            }
        }
        false
    }

    /// Advance the entire battlefield by one physics tick `dt`.
    pub fn step_tick(&mut self, dt: f64) {
        if self.is_done() {
            return;
        }
        let rows = self.stage.rows;
        let cols = self.stage.cols;

        // 1) DP regen & redeploy cooldown ticks
        self.dp = (self.dp + self.stage.dp_rate * dt).min(self.max_dp);
        for u in &mut self.allies {
            if !u.deployed && u.cooldown_left > 0.0 {
                u.cooldown_left = (u.cooldown_left - dt).max(0.0);
                if u.cooldown_left <= 1e-6 {
                    u.cooldown_left = 0.0;
                }
            }
        }

        // 2) Spawn scheduled enemies (dynamic waves or flat timeline)
        let total_spawns = self.stage.spawns.len();
        if self.use_dynamic_waves {
            if !self.wave_spawns_done {
                if self.next_spawn_idx >= total_spawns
                    || self.stage.spawns[self.next_spawn_idx].wave_idx > self.active_wave_idx
                {
                    self.wave_spawns_done = true;
                    self.wave_done_at_t = self.t;
                }
            }
            if self.wave_spawns_done && self.next_spawn_idx < total_spawns {
                let cur_ws = self
                    .stage
                    .waves
                    .iter()
                    .find(|w| w.wave_idx == self.active_wave_idx);
                let cur_max_wait = cur_ws.map_or(-1.0, |w| w.max_wait_sec);
                let cur_post = cur_ws.map_or(0.0, |w| w.post_delay);
                let wave_alive = self
                    .enemies
                    .iter()
                    .any(|e| e.alive && !e.is_spawned_child && e.wave_idx <= self.active_wave_idx);
                let wait_expired = cur_max_wait >= 0.0 && (self.t - self.wave_done_at_t) >= cur_max_wait - 1e-6;
                if !wave_alive || wait_expired {
                    let next_w_idx = self.stage.spawns[self.next_spawn_idx].wave_idx;
                    let nxt_pre = self
                        .stage
                        .waves
                        .iter()
                        .find(|w| w.wave_idx == next_w_idx)
                        .map_or(0.0, |w| w.pre_delay);
                    self.active_wave_idx = next_w_idx;
                    self.wave_start_t = self.t + cur_post + nxt_pre;
                    self.wave_spawns_done = false;
                    let rem_rel = self.stage.spawns[self.next_spawn_idx..]
                        .iter()
                        .filter(|sp| sp.wave_idx == self.active_wave_idx)
                        .map(|sp| sp.rel_spawn_time)
                        .fold(0.0_f64, f64::max);
                    self.max_t = self.max_t.max((self.wave_start_t + rem_rel + 180.0).min(2200.0));
                }
            }
            while self.next_spawn_idx < total_spawns {
                let sp_ev = &self.stage.spawns[self.next_spawn_idx];
                if sp_ev.wave_idx > self.active_wave_idx {
                    break;
                }
                if self.wave_start_t + sp_ev.rel_spawn_time > self.t + 1e-6 {
                    break;
                }
                self.next_spawn_idx += 1;
                if let Some(s0) = self.routes().get(sp_ev.route_idx).and_then(|rt| rt.steps.first()).cloned() {
                    self.spawn_enemy_unit(
                        sp_ev.enemy_spec_idx,
                        sp_ev.route_idx,
                        s0.col,
                        s0.row,
                        0,
                        sp_ev.wave_idx,
                        s0.wait_sec,
                        s0.wait_until_play_time,
                        false,
                    );
                }
            }
        } else {
            while self.next_spawn_idx < total_spawns
                && self.stage.spawns[self.next_spawn_idx].spawn_time <= self.t + 1e-6
            {
                let sp_ev = self.stage.spawns[self.next_spawn_idx].clone();
                self.next_spawn_idx += 1;
                if let Some(s0) = self.routes().get(sp_ev.route_idx).and_then(|rt| rt.steps.first()).cloned() {
                    self.spawn_enemy_unit(
                        sp_ev.enemy_spec_idx,
                        sp_ev.route_idx,
                        s0.col,
                        s0.row,
                        0,
                        sp_ev.wave_idx,
                        s0.wait_sec,
                        s0.wait_until_play_time,
                        false,
                    );
                }
            }
        }

        // Refresh live_eids & global enemy aura (Patriot +20% ATK / +200 DEF)
        self.live_eids.clear();
        self.global_enemy_atk_aura_pct = 0.0;
        self.global_enemy_def_aura_flat = 0.0;
        self.global_enemy_aura_sources.clear();
        for e in &self.enemies {
            if e.alive {
                self.live_eids.push(e.eid);
                let sp = &self.stage.enemy_specs[e.spec_idx];
                if sp.ally_enemy_atk_buff_pct > 0.0 || sp.ally_enemy_def_buff_flat > 0.0 {
                    self.global_enemy_atk_aura_pct =
                        self.global_enemy_atk_aura_pct.max(sp.ally_enemy_atk_buff_pct);
                    self.global_enemy_def_aura_flat =
                        self.global_enemy_def_aura_flat.max(sp.ally_enemy_def_buff_flat);
                    self.global_enemy_aura_sources.push(e.eid);
                }
            }
        }

        // Deploy player card devices (e.g., 7-18 trap_012_mine)
        if !self.pending_card_devices.is_empty() {
            let op_dp_reserve = self
                .next_waiting_unit()
                .map_or(0.0, |u| self.effective_deploy_cost(u));
            let mut still = Vec::new();
            let mut crate_added = false;
            let pending = std::mem::take(&mut self.pending_card_devices);
            for card in pending {
                let occ = self
                    .devices
                    .iter()
                    .any(|d| d.active && !d.triggered && d.row == card.row && d.col == card.col && d.kind == card.kind);
                let time_ok = card.min_time_sec <= 0.0 || self.t >= card.min_time_sec - 1e-6;
                let kill_ok = card.min_kills <= 0 || self.killed >= card.min_kills;
                let eff_res = if matches!(card.kind, DeviceKind::Crate | DeviceKind::BridgeRepair | DeviceKind::Waterproof) {
                    0.0
                } else {
                    op_dp_reserve
                };
                if time_ok && kill_ok && self.dp >= card.cost + eff_res && !occ {
                    self.dp -= card.cost;
                    let c_dir = card.direction.rem_euclid(4);
                    self.devices.push(DeviceState {
                        kind: card.kind,
                        row: card.row,
                        col: card.col,
                        direction: c_dir,
                        level: 1,
                        active: true,
                        unlock_at_sec: 0.0,
                        cd_left: 0.0,
                        triggered: false,
                        charge: 0.0,
                        arm_left: card.arm_sec,
                        arm_total: card.arm_sec,
                        value: 2000.0,
                        duration: 0.0,
                        is_player_card: true,
                        hp: 0.0,
                        max_hp: 0.0,
                        defense: 0.0,
                    });
                    let di_new = self.devices.len() - 1;
                    if self.apply_instant_card_device(di_new) {
                        crate_added = true;
                    }
                    if self.record_events && self.events.len() < 80 {
                        self.events.push(SimEventOut {
                            time_sec: (self.t * 10.0).round() / 10.0,
                            kind: "DEPLOY".to_string(),
                            actor: if card.kind == DeviceKind::Mine {
                                "방해지뢰".to_string()
                            } else {
                                card.device_id
                            },
                            col: card.col,
                            row: card.row,
                            detail: format!("방해지뢰 설치 (DP -{:.0})", card.cost),
                        });
                    }
                } else {
                    still.push(card);
                }
            }
            self.pending_card_devices = still;
            if crate_added {
                self.reroute_for_crates();
            }
        }

        // 2.5 & 3) Scripted MAA action execution OR Heuristic retreats & automatic deployment
        if !self.script_actions.is_empty() {
            self.run_script_actions();
        } else if !self.manual_control {
            self.run_heuristic_retreats();
            self.run_heuristic_deployments();
        }

        // 4) Ally tile effects, team/range buff auras, shields & skills
        self.deployed_uids.clear();
        for (i, a) in self.allies.iter().enumerate() {
            if a.deployed {
                self.deployed_uids.push(i);
            }
        }
        if self.has_camera_dev {
            self.camera_zone.clear();
            const GRAV_VECS_C: [(i32, i32); 4] = [(0, 1), (1, 0), (0, -1), (-1, 0)];
            let rows_c = self.stage.rows;
            let cols_c = self.stage.cols;
            for dev in &self.devices {
                if !dev.active || dev.triggered || dev.kind != DeviceKind::Camera {
                    continue;
                }
                for &auid in &self.deployed_uids {
                    let al = &self.allies[auid];
                    if al.spec.is_trap {
                        continue;
                    }
                    if (al.row - dev.row).abs() + (al.col - dev.col).abs() != 1 {
                        continue;
                    }
                    let (fdr, fdc) = GRAV_VECS_C[(al.direction.rem_euclid(4)) as usize];
                    if al.row + fdr == dev.row && al.col + fdc == dev.col {
                        let (pdr, pdc) = (-fdc, fdr);
                        let mut sr = dev.row;
                        let mut sc = dev.col;
                        while sr >= 0 && sr < rows_c && sc >= 0 && sc < cols_c {
                            for po in -1..=1 {
                                let zr = sr + pdr * po;
                                let zc = sc + pdc * po;
                                if zr >= 0 && zr < rows_c && zc >= 0 && zc < cols_c {
                                    self.camera_zone.set(zr, zc);
                                }
                            }
                            sr += fdr;
                            sc += fdc;
                        }
                    }
                }
            }
        }
        if self.gravity_dir >= 0 {
            let mut held_mask: u8 = 0;
            let mut first_held: i32 = -1;
            for &uid in &self.deployed_uids {
                let a = &self.allies[uid];
                if a.spec.is_trap {
                    continue;
                }
                if let Some(cl) = self.stage.cell(a.row, a.col) {
                    if cl.gravity_btn_dir >= 0 {
                        let cur_b = if a.skill_left > 0.0 || a.infinite_on {
                            a.spec.active_block
                        } else {
                            a.spec.base_block
                        };
                        if cur_b >= cl.gravity_btn_block.max(1) {
                            let d_u = cl.gravity_btn_dir.rem_euclid(4);
                            held_mask |= 1u8 << (d_u as u8);
                            if first_held < 0 {
                                first_held = d_u;
                            }
                        }
                    }
                }
            }
            if held_mask != 0 && (held_mask & (1u8 << (self.gravity_dir.rem_euclid(4) as u8))) == 0 {
                self.gravity_dir = first_held;
                self.slide_debris(first_held);
                self.reroute_for_crates();
            }
        }
        self.stealth_reveal.clear();
        let n_allies = self.allies.len();
        self.buffs.reset(n_allies);

        // Pass 4a: Collect auras & enemy range debuffs
        let dep_copy = self.deployed_uids.clone();
        for &auid in &dep_copy {
            if self.allies[auid].spec.is_trap {
                continue;
            }
            let sk_on = self.allies[auid].is_skill_active();
            if self.allies[auid].spec.global_regen_hps > 0.0 {
                self.buffs.global_aura_hps += self.allies[auid].spec.global_regen_hps;
            }
            if self.allies[auid].devoured_by_eid < 0 {
                let ab_reg = self.allies[auid].spec.abyssal_aura_regen_pct;
                if ab_reg > self.buffs.abyssal_regen_pct {
                    self.buffs.abyssal_regen_pct = ab_reg;
                }
                let ab_dr = self.allies[auid].spec.abyssal_aura_dmg_red;
                if ab_dr > self.buffs.abyssal_dmg_red {
                    self.buffs.abyssal_dmg_red = ab_dr;
                }
            }
            if self.allies[auid].spec.sp_aura_bonus > self.buffs.max_sp_aura {
                self.buffs.max_sp_aura = self.allies[auid].spec.sp_aura_bonus;
            }
            if self.allies[auid].spec.can_stealth_reveal {
                let ar = self.allies[auid].row;
                let ac = self.allies[auid].col;
                for dr in -1..=1 {
                    for dc in -1..=1 {
                        self.stealth_reveal.set(ar + dr, ac + dc);
                    }
                }
                self.stealth_reveal.union_with(&self.allies[auid].base_mask);
            }

            let has_ally_buff = {
                let s = &self.allies[auid].spec;
                s.range_ally_def_flat > 0.0
                    || s.range_ally_res_flat > 0.0
                    || s.is_bard
                    || s.range_ally_elem_dr > 0.0
                    || (sk_on
                        && (s.skill_range_ally_def_pct > 0.0
                            || s.skill_range_ally_res_pct > 0.0
                            || s.skill_range_ally_arts_dodge > 0.0
                            || s.skill_range_ally_heal_ratio > 0.0
                            || s.skill_range_ally_elem_ratio > 0.0))
            };
            if has_ally_buff {
                let s = self.allies[auid].spec.clone();
                let mut a_mask = if sk_on {
                    self.allies[auid].skill_mask.clone()
                } else {
                    self.allies[auid].base_mask.clone()
                };
                // Authentic Skadi Alter Talent 1: deployed Seaborn extends Skadi2's Inspire & HoT aura around its 8 tiles!
                if s.is_bard {
                    for &du in &dep_copy {
                        if self.allies[du].spec.is_skadi2_seaborn && self.allies[du].spec.owner_uid == auid as i32 {
                            let sr = self.allies[du].row;
                            let sc = self.allies[du].col;
                            for dr in -1..=1 {
                                for dc in -1..=1 {
                                    a_mask.set(sr + dr, sc + dc);
                                }
                            }
                        }
                    }
                }
                for &du in &dep_copy {
                    if self.allies[du].spec.is_trap || !a_mask.contains(self.allies[du].row, self.allies[du].col) {
                        continue;
                    }
                    if s.range_ally_def_flat > 0.0 {
                        self.buffs.def_flat[du] += s.range_ally_def_flat;
                    }
                    if s.range_ally_res_flat > 0.0 {
                        self.buffs.res_flat[du] += s.range_ally_res_flat;
                    }
                    if sk_on && s.skill_range_ally_def_pct > 0.0 {
                        self.buffs.def_pct[du] += s.skill_range_ally_def_pct;
                    }
                    if sk_on && s.skill_range_ally_res_pct > 0.0 {
                        self.buffs.res_pct[du] += s.skill_range_ally_res_pct;
                    }
                    if sk_on && s.skill_range_ally_arts_dodge > 0.0 {
                        self.buffs.arts_dodge[du] = self.buffs.arts_dodge[du].max(s.skill_range_ally_arts_dodge);
                    }
                    if s.is_bard {
                        let b_reg_r = if sk_on && s.bard_skill_regen_ratio > 0.0 {
                            s.bard_skill_regen_ratio
                        } else {
                            s.bard_passive_regen_ratio
                        };
                        let b_atk = if sk_on { s.active_atk } else { s.base_atk };
                        self.buffs.range_regen_hps[du] += b_atk * b_reg_r;
                        if sk_on && s.bard_insp_atk_ratio > 0.0 {
                            self.buffs.insp_atk[du] = self.buffs.insp_atk[du].max(s.base_atk * s.bard_insp_atk_ratio);
                        }
                        if sk_on && s.bard_insp_def_ratio > 0.0 {
                            self.buffs.insp_def[du] = self.buffs.insp_def[du].max(s.base_def * s.bard_insp_def_ratio);
                        }
                    }
                    if sk_on && s.skill_range_ally_heal_ratio > 0.0 {
                        self.buffs.range_heal_hps[du] += s.base_atk * s.skill_range_ally_heal_ratio;
                    }
                    if sk_on && s.skill_range_ally_elem_ratio > 0.0 {
                        self.buffs.range_elem_hps[du] += s.active_atk * s.skill_range_ally_elem_ratio;
                    }
                    if s.range_ally_elem_dr > 0.0 {
                        self.buffs.range_elem_dr[du] = self.buffs.range_elem_dr[du].max(s.range_ally_elem_dr);
                    }
                }
            }

            let has_enemy_aura = {
                let al = &self.allies[auid];
                let s = &al.spec;
                s.range_res_shred_pct > 0.0
                    || s.range_def_shred_flat > 0.0
                    || s.range_slow_pct > 0.0
                    || s.ally_ep_aura_ratio > 0.0
                    || (s.is_dollkeeper && al.doll_left > 0.0 && (s.doll_aura_dps_ratio > 0.0 || s.doll_aura_slow_pct > 0.0))
                    || (al.skill_invuln_left > 0.0 && s.skill_invuln_slow_pct > 0.0)
                    || (sk_on
                        && (s.skill_range_slow_pct > 0.0
                            || s.skill_arts_fragile_pct > 0.0
                            || (s.talent_fragile_pct > 0.0 && s.skill_fragile_mult > 1.0)))
            };
            if has_enemy_aura {
                let doll_on = self.allies[auid].spec.is_dollkeeper && self.allies[auid].doll_left > 0.0;
                let a_row = self.allies[auid].row as f64;
                let a_col = self.allies[auid].col as f64;
                let live_copy = self.live_eids.clone();
                for eid in live_copy {
                    let e = &self.enemies[eid];
                    if !e.alive || e.invisible || e.revive_invuln > 0.0 {
                        continue;
                    }
                    let in_a = if doll_on {
                        (e.col - a_col).hypot(e.row - a_row) <= 1.55
                    } else {
                        let m = if sk_on {
                            &self.allies[auid].skill_mask
                        } else {
                            &self.allies[auid].base_mask
                        };
                        self.enemy_in_ally_mask(e, &self.allies[auid], m)
                    };
                    if !in_a {
                        continue;
                    }
                    let s_rrs = self.allies[auid].spec.range_res_shred_pct;
                    let s_rdf = self.allies[auid].spec.range_def_shred_flat;
                    let s_rsl = self.allies[auid].spec.range_slow_pct;
                    let s_srsl = self.allies[auid].spec.skill_range_slow_pct;
                    let s_tf = self.allies[auid].spec.talent_fragile_pct;
                    let s_sfm = self.allies[auid].spec.skill_fragile_mult;
                    let s_saf = self.allies[auid].spec.skill_arts_fragile_pct;
                    let s_dk_sl = self.allies[auid].spec.doll_aura_slow_pct;
                    let s_dk_dps = self.allies[auid].spec.doll_aura_dps_ratio;
                    let s_base_atk = self.allies[auid].spec.base_atk;
                    let s_act_atk = self.allies[auid].spec.active_atk;
                    let s_ep_aura = self.allies[auid].spec.ally_ep_aura_ratio;
                    let s_elem_t = self.allies[auid].spec.ally_elem_type;
                    let s_ep_sc = self.allies[auid].spec.ally_ep_scale;
                    let s_sk_ep_m = self.allies[auid].spec.skill_ep_scale_mult;

                    if s_rrs > 0.0 {
                        let em = &mut self.enemies[eid];
                        em.res_shred_pct = em.res_shred_pct.max(s_rrs);
                        em.shred_left = em.shred_left.max(dt * 2.5);
                    }
                    if s_rdf > 0.0 {
                        let em = &mut self.enemies[eid];
                        em.def_shred_flat = em.def_shred_flat.max(s_rdf);
                        em.shred_left = em.shred_left.max(dt * 2.5);
                    }
                    if s_rsl > 0.0 || (sk_on && s_srsl > 0.0) {
                        self.enemies[eid].slow_left = self.enemies[eid].slow_left.max(dt * 2.5);
                    }
                    let inv_sl = if self.allies[auid].skill_invuln_left > 0.0 {
                        self.allies[auid].spec.skill_invuln_slow_pct
                    } else {
                        0.0
                    };
                    if inv_sl > 0.0 {
                        let em = &mut self.enemies[eid];
                        em.slow_left = em.slow_left.max(dt * 2.5);
                        em.slow_pct = em.slow_pct.max(inv_sl);
                    }
                    if sk_on && s_sfm > 1.0 && s_tf > 0.0 {
                        let em = &mut self.enemies[eid];
                        em.sluggish_left = em.sluggish_left.max(dt * 2.5);
                        em.fragile_pct = em.fragile_pct.max(s_tf * s_sfm);
                        em.fragile_left = em.fragile_left.max(dt * 2.5);
                    }
                    if sk_on && s_saf > 0.0 {
                        let em = &mut self.enemies[eid];
                        em.arts_fragile_pct = em.arts_fragile_pct.max(s_saf);
                        em.fragile_left = em.fragile_left.max(dt * 2.5);
                    }
                    if doll_on {
                        if s_dk_sl > 0.0 {
                            self.enemies[eid].slow_left = self.enemies[eid].slow_left.max(dt * 2.5);
                        }
                        if s_dk_dps > 0.0 {
                            let (_, _, e_res_dk, _, _) = self.enemy_eff_stats(eid);
                            let dk_d = calc_damage(s_base_atk * s_dk_dps * dt, DamageType::Arts, 0.0, e_res_dk);
                            self.apply_enemy_hp_loss(eid, dk_d, dt, true);
                        }
                    }
                    if s_ep_aura > 0.0 && s_elem_t != ElemType::None {
                        let ep_atk_v = if sk_on { s_act_atk } else { s_base_atk };
                        let ep_m = s_ep_sc * (if sk_on { s_sk_ep_m } else { 1.0 });
                        let ep_res_m = (1.0 - self.stage.enemy_specs[self.enemies[eid].spec_idx].ep_resistance / 100.0).max(0.05);
                        let ep_thresh = if self.stage.enemy_specs[self.enemies[eid].spec_idx].level_type == LevelType::Boss {
                            2000.0
                        } else {
                            1000.0
                        };
                        let em = &mut self.enemies[eid];
                        em.elem_type_active = s_elem_t;
                        em.elem_gauge += ep_atk_v * s_ep_aura * ep_m * ep_res_m * dt;
                        if em.elem_gauge >= ep_thresh {
                            em.elem_gauge = 0.0;
                            if s_elem_t == ElemType::Necrosis {
                                em.necrosis_left = em.necrosis_left.max(15.0);
                            } else if s_elem_t == ElemType::Burn {
                                em.burn_res_debuff_left = em.burn_res_debuff_left.max(10.0);
                                self.apply_enemy_hp_loss(eid, 7000.0, 1.0, false);
                            }
                        }
                    }
                }
            }
        }

        // Pass 4b: Tick ally timers, DoTs, regen, SP, and skills
        for &uid in &dep_copy {
            if !self.allies[uid].deployed {
                continue;
            }
            if self.allies[uid].is_auto_spawned && self.allies[uid].despawn_at_sec > 0.0 && self.t >= self.allies[uid].despawn_at_sec {
                self.despawn_auto_unit(uid);
                continue;
            }
            if self.allies[uid].spec.is_trap {
                continue;
            }
            // Tick status timers & DoTs
            let mut dot_necrosis = false;
            let mut dot_burn = 0.0;
            let mut burn_burst = 0.0;
            let mut bind_dot = 0.0;
            let wakeup_stun_sec = {
                let a = &mut self.allies[uid];
                if a.def_debuff_left > 0.0 {
                    a.def_debuff_left = (a.def_debuff_left - dt).max(0.0);
                    if a.def_debuff_left <= 0.0 {
                        a.def_debuff_pct = 0.0;
                    }
                }
                if a.def_debuff_flat_left > 0.0 {
                    a.def_debuff_flat_left = (a.def_debuff_flat_left - dt).max(0.0);
                    if a.def_debuff_flat_left <= 0.0 {
                        a.def_debuff_flat = 0.0;
                    }
                }
                if a.cold_left > 0.0 {
                    a.cold_left = (a.cold_left - dt).max(0.0);
                }
                if a.frozen_left > 0.0 {
                    a.frozen_left = (a.frozen_left - dt).max(0.0);
                }
                if a.aspd_debuff_left > 0.0 {
                    a.aspd_debuff_left = (a.aspd_debuff_left - dt).max(0.0);
                    if a.aspd_debuff_left <= 0.0 {
                        a.aspd_debuff = 0.0;
                    }
                }
                if a.on_damaged_dot_cd > 0.0 {
                    a.on_damaged_dot_cd = (a.on_damaged_dot_cd - dt).max(0.0);
                }
                if a.burn_res_debuff_left > 0.0 {
                    a.burn_res_debuff_left = (a.burn_res_debuff_left - dt).max(0.0);
                }
                if a.necrosis_left > 0.0 {
                    a.necrosis_left = (a.necrosis_left - dt).max(0.0);
                    dot_necrosis = true;
                }
                if a.dot_burn_left > 0.0 {
                    a.dot_burn_left = (a.dot_burn_left - dt).max(0.0);
                    if a.dot_burn_dps > 0.0 {
                        dot_burn = a.dot_burn_dps * dt;
                    }
                    if a.dot_burn_left <= 0.0 && a.dot_burn_burst > 0.0 {
                        burn_burst = a.dot_burn_burst;
                        a.dot_burn_burst = 0.0;
                        a.dot_burn_dps = 0.0;
                    }
                }
                if a.bind_left > 0.0 {
                    let caster_alive = a.bound_by_eid >= 0
                        && (a.bound_by_eid as usize) < self.enemies.len()
                        && self.enemies[a.bound_by_eid as usize].alive;
                    if !caster_alive {
                        a.bind_left = 0.0;
                        a.bound_by_eid = -1;
                        a.bind_dps = 0.0;
                    } else {
                        a.bind_left = (a.bind_left - dt).max(0.0);
                        if a.bind_dps > 0.0 {
                            bind_dot = a.bind_dps * dt;
                        }
                        if a.bind_left <= 0.0 {
                            a.bound_by_eid = -1;
                            a.bind_dps = 0.0;
                        }
                    }
                }
                let mut invuln_wakeup_stun = 0.0;
                if a.skill_invuln_left > 0.0 {
                    a.skill_invuln_left = (a.skill_invuln_left - dt).max(0.0);
                    if a.skill_invuln_left <= 1e-6 {
                        a.skill_invuln_left = 0.0;
                        invuln_wakeup_stun = a.spec.skill_invuln_wakeup_stun_sec;
                    }
                }
                if a.stun_left > 0.0 {
                    a.stun_left = (a.stun_left - dt).max(0.0);
                }
                if a.status_res_left > 0.0 {
                    a.status_res_left = (a.status_res_left - dt).max(0.0);
                }
                if a.deploy_def_buff_left > 0.0 {
                    a.deploy_def_buff_left = (a.deploy_def_buff_left - dt).max(0.0);
                }
                if a.doll_left > 0.0 {
                    a.doll_left = (a.doll_left - dt).max(0.0);
                    if a.doll_left <= 0.0 {
                        a.hp = a.max_hp;
                    }
                }
                invuln_wakeup_stun
            };
            if wakeup_stun_sec > 0.0 {
                let mut stunned_n = 0usize;
                let live_copy = self.live_eids.clone();
                for eid in live_copy {
                    let e = &self.enemies[eid];
                    let esp = &self.stage.enemy_specs[e.spec_idx];
                    if !e.alive
                        || e.invisible
                        || e.revive_invuln > 0.0
                        || esp.motion == MotionMode::Fly
                        || esp.stun_immune
                    {
                        continue;
                    }
                    let in_sk = self.enemy_in_ally_mask(e, &self.allies[uid], &self.allies[uid].skill_mask);
                    if in_sk {
                        self.enemies[eid].stun_left = self.enemies[eid].stun_left.max(wakeup_stun_sec);
                        stunned_n += 1;
                    }
                }
                if stunned_n > 0 && self.record_events && self.events.len() < 80 {
                    let lbl = self.allies[uid].spec.label.clone();
                    let ac = self.allies[uid].col;
                    let ar = self.allies[uid].row;
                    self.events.push(SimEventOut {
                        time_sec: (self.t * 10.0).round() / 10.0,
                        kind: "SKILL".to_string(),
                        actor: lbl,
                        col: ac,
                        row: ar,
                        detail: format!("각성 기절 {}체 ({:.0}s)", stunned_n, wakeup_stun_sec),
                    });
                }
            }
            if dot_necrosis {
                self.apply_damage_to_ally(uid, 100.0 * dt, DamageType::Arts, None, 0.0, 0.0, 0.0, ElemType::None, true);
            }
            if dot_burn > 0.0 {
                self.apply_damage_to_ally(uid, dot_burn, DamageType::Arts, None, 0.0, 0.0, 0.0, ElemType::None, true);
            }
            if burn_burst > 0.0 {
                let ar = self.allies[uid].row as f64;
                let ac = self.allies[uid].col as f64;
                for &bu in &dep_copy {
                    if !self.allies[bu].spec.is_trap
                        && (self.allies[bu].col as f64 - ac).hypot(self.allies[bu].row as f64 - ar) <= 1.15
                    {
                        self.apply_damage_to_ally(bu, burn_burst, DamageType::Arts, None, 0.0, 0.0, 0.0, ElemType::None, false);
                    }
                }
            }
            if bind_dot > 0.0 {
                self.apply_damage_to_ally(uid, bind_dot, DamageType::Arts, None, 0.0, 0.0, 0.0, ElemType::None, true);
            }

            // Release blocked enemies if stunned, frozen, or in unactionable invuln startup (Mudrock S3 sleep)
            if (self.allies[uid].stun_left > 0.0
                || self.allies[uid].frozen_left > 0.0
                || self.allies[uid].skill_invuln_left > 0.0)
                && !self.allies[uid].blocked_enemy_ids.is_empty()
            {
                let blk_ids: Vec<usize> = self.allies[uid].blocked_enemy_ids.drain(..).collect();
                for eid in blk_ids {
                    if self.enemies[eid].blocked_by_uid == uid as i32 {
                        self.enemies[eid].blocked_by_uid = -1;
                    }
                }
            }

            // Temporary manual token lifespan countdown (Skadi2 Seaborn 25s, Nightingale Birdcage 33s)
            if self.allies[uid].spec.is_token && !self.allies[uid].is_auto_spawned && self.allies[uid].spec.token_duration_sec > 0.0 {
                self.allies[uid].token_life_left -= dt;
                if self.allies[uid].token_life_left <= 1e-6 {
                    self.dismiss_unit(uid, true, "소환수 지속 종료");
                    continue;
                }
            }

            // Merchant DP drain
            if self.allies[uid].spec.is_merchant {
                self.allies[uid].merchant_dp_timer -= dt;
                if self.allies[uid].merchant_dp_timer <= 1e-6 {
                    self.allies[uid].merchant_dp_timer = 3.0;
                    let m_cost = self.allies[uid].spec.merchant_dp_cost.max(0.0);
                    if self.dp >= m_cost {
                        self.dp -= m_cost;
                    } else {
                        self.dismiss_unit(uid, true, "상인 DP 부족 퇴각");
                        continue;
                    }
                }
            }

            // Shield regen, periodic SP, time stacks, Liberator ramp, regen, tile hazard/volcano
            let mut volcano_dmg = 0.0;
            {
                let a = &mut self.allies[uid];
                if a.spec.shield_interval > 0.0 && a.shield_stacks < a.spec.shield_max_stacks {
                    a.shield_timer -= dt;
                    if a.shield_timer <= 1e-6 {
                        a.shield_stacks = (a.shield_stacks + 1).min(a.spec.shield_max_stacks);
                        a.shield_timer = a.spec.shield_interval;
                    }
                }
                if a.spec.periodic_sp_interval > 0.0
                    && a.spec.periodic_sp_gain > 0.0
                    && a.spec.sp_cost > 0.0
                    && !a.is_skill_active()
                {
                    a.periodic_sp_timer -= dt;
                    if a.periodic_sp_timer <= 1e-6 {
                        a.sp = (a.sp + a.spec.periodic_sp_gain).min(a.spec.sp_cost);
                        a.periodic_sp_timer = a.spec.periodic_sp_interval;
                    }
                }
                if a.spec.time_stack_interval > 0.0 && a.time_stacks < a.spec.time_stack_max {
                    a.time_stack_timer -= dt;
                    if a.time_stack_timer <= 1e-6 {
                        a.time_stacks += 1;
                        a.time_stack_timer = a.spec.time_stack_interval;
                    }
                }
                let sk_on_now = a.is_skill_active();
                if a.spec.is_liberator && !sk_on_now {
                    a.liberator_charge = (a.liberator_charge + dt / 40.0).min(1.0);
                }
                let unblk_hps = if a.blocked_enemy_ids.is_empty() {
                    a.spec.unblocked_regen_hps
                } else {
                    0.0
                };
                let sk_hps = if sk_on_now { a.spec.skill_regen_hps } else { 0.0 };
                let range_reg = self.buffs.range_regen_hps[uid];
                let range_heal = if a.spec.cannot_be_healed_by_allies {
                    0.0
                } else {
                    self.buffs.range_heal_hps[uid]
                };
                let mut hot_h = 0.0;
                let mut hot_el = 0.0;
                if a.hot_left > 0.0 {
                    hot_h = if a.spec.cannot_be_healed_by_allies { 0.0 } else { a.hot_hps };
                    hot_el = a.hot_elem_hps;
                    a.hot_left = (a.hot_left - dt).max(0.0);
                    if a.hot_left <= 1e-6 {
                        a.hot_hps = 0.0;
                        a.hot_elem_hps = 0.0;
                        a.hot_stacks = 0;
                    }
                }
                let elem_rec = self.buffs.range_elem_hps[uid] + hot_el;
                if elem_rec > 0.0 && a.elem_gauge > 0.0 {
                    a.elem_gauge = (a.elem_gauge - elem_rec * dt).max(0.0);
                }
                let tile_pct_hps = a.max_hp * a.spec.tile_regen_pct_per_sec;
                let abyssal_hps = if a.spec.is_abyssal_hunter && self.buffs.abyssal_regen_pct > 0.0 {
                    a.max_hp * self.buffs.abyssal_regen_pct
                } else {
                    0.0
                };
                let total_hps = a.spec.tile_regen_hps
                    + tile_pct_hps
                    + a.spec.self_hps
                    + abyssal_hps
                    + unblk_hps
                    + self.buffs.global_aura_hps
                    + range_reg
                    + range_heal
                    + hot_h
                    + sk_hps;
                if total_hps > 0.0 && a.doll_left <= 0.0 && a.devoured_by_eid < 0 {
                    a.hp = (a.hp + total_hps * dt).min(a.max_hp);
                }
                if a.spec.is_geek && a.skill_invuln_left <= 0.0 && a.devoured_by_eid < 0 {
                    a.hp -= a.max_hp * 0.03 * dt;
                }
                if a.spec.tile_hazard_dps > 0.0 && a.skill_invuln_left <= 0.0 && a.devoured_by_eid < 0 {
                    a.hp -= a.spec.tile_hazard_dps * dt;
                }
                if self.stage.global_periodic_true_dps > 0.0
                    && a.skill_invuln_left <= 0.0
                    && a.doll_left <= 0.0
                    && a.devoured_by_eid < 0
                {
                    a.hp -= self.stage.global_periodic_true_dps * dt;
                }
                if a.spec.tile_volcano_dmg > 0.0 && a.spec.tile_volcano_cd > 0.0 && a.skill_invuln_left <= 0.0 {
                    a.tile_volcano_timer -= dt;
                    if a.tile_volcano_timer <= 1e-6 {
                        a.tile_volcano_timer = a.spec.tile_volcano_cd;
                        volcano_dmg = a.spec.tile_volcano_dmg;
                    }
                }
                if sk_on_now {
                    a.skill_elapsed_sec += dt;
                }
                if sk_on_now && a.spec.skill_hp_drain_hps > 0.0 {
                    let ramp_mult = if a.spec.skill_hp_drain_ramp_sec > 0.0 {
                        (a.skill_elapsed_sec / a.spec.skill_hp_drain_ramp_sec).clamp(0.0, 1.0)
                    } else {
                        1.0
                    };
                    a.hp -= a.spec.skill_hp_drain_hps * ramp_mult * dt;
                    if a.hp <= 0.0 {
                        if a.spec.skill_undying || a.undying_left > 0.0 {
                            a.hp = 1.0;
                        } else if a.spec.talent_undying_duration > 0.0 && !a.undying_triggered {
                            a.undying_triggered = true;
                            a.undying_left = a.spec.talent_undying_duration;
                            a.hp = 1.0;
                        }
                    }
                }
                if a.undying_left > 0.0 {
                    a.undying_left = (a.undying_left - dt).max(0.0);
                    if a.undying_left <= 0.0 && a.spec.talent_undying_heal_ratio <= 0.0 {
                        a.hp = 0.0;
                    }
                }
            }
            if volcano_dmg > 0.0 {
                self.apply_damage_to_ally(uid, volcano_dmg, DamageType::True, None, 0.0, 0.0, 0.0, ElemType::None, false);
            }

            // Active skill zone DPS & Passive ground Arts zone DPS (e.g., Pramanix Alter T1 Snowfall!)
            if self.allies[uid].is_skill_active() && self.allies[uid].spec.skill_zone_dps_ratio > 0.0 {
                let z_dmg = self.allies[uid].spec.active_atk * self.allies[uid].spec.skill_zone_dps_ratio * dt;
                let z_dt = self.allies[uid].spec.active_damage_type;
                let live_copy = self.live_eids.clone();
                for eid in live_copy {
                    let e = &self.enemies[eid];
                    if !e.alive || e.invisible || e.revive_invuln > 0.0 {
                        continue;
                    }
                    if self.enemy_in_ally_mask(e, &self.allies[uid], &self.allies[uid].skill_mask) {
                        let (_, z_def, z_res, _, _) = self.enemy_eff_stats(eid);
                        let z_hit = calc_damage(z_dmg, z_dt, z_def, z_res);
                        let z_frag = 1.0 + self.enemies[eid].fragile_pct + if z_dt == DamageType::Arts { self.enemies[eid].arts_fragile_pct } else { 0.0 };
                        self.apply_enemy_hp_loss(eid, z_hit * z_frag, dt, true);
                    }
                }
            } else if !self.allies[uid].is_skill_active() && self.allies[uid].spec.passive_zone_dps_ratio > 0.0 {
                let pz_dmg = self.allies[uid].spec.base_atk * self.allies[uid].spec.passive_zone_dps_ratio * dt;
                let live_copy = self.live_eids.clone();
                for eid in live_copy {
                    let e = &self.enemies[eid];
                    if !e.alive
                        || e.invisible
                        || e.revive_invuln > 0.0
                        || self.stage.enemy_specs[e.spec_idx].motion == MotionMode::Fly
                    {
                        continue;
                    }
                    if self.enemy_in_ally_mask(e, &self.allies[uid], &self.allies[uid].base_mask) {
                        let (_, z_def, z_res, _, _) = self.enemy_eff_stats(eid);
                        let z_hit = calc_damage(pz_dmg, DamageType::Arts, z_def, z_res);
                        let z_frag = 1.0 + self.enemies[eid].fragile_pct + self.enemies[eid].arts_fragile_pct;
                        self.apply_enemy_hp_loss(eid, z_hit * z_frag, dt, true);
                    }
                }
            }

            // Authentic Ling S3 (`宁作吾`): deployed `“弦惊”` dragons radiate Arts AoE (~220% Ling ATK/sec) to 4 adjacent tiles!
            if self.allies[uid].spec.is_ling_dragon && self.allies[uid].spec.owner_uid >= 0 {
                let ouid = self.allies[uid].spec.owner_uid as usize;
                if self.allies[ouid].deployed
                    && self.allies[ouid].is_skill_active()
                    && self.allies[ouid].spec.skill_slot == 3
                {
                    let l_dps = self.allies[ouid].spec.base_atk * 2.20 * dt;
                    let dr = self.allies[uid].row as f64;
                    let dc = self.allies[uid].col as f64;
                    let live_copy = self.live_eids.clone();
                    for eid in live_copy {
                        let e = &self.enemies[eid];
                        if !e.alive || e.invisible || e.revive_invuln > 0.0 {
                            continue;
                        }
                        if (e.row - dr).abs() + (e.col - dc).abs() <= 1.55 {
                            let (_, z_def, z_res, _, _) = self.enemy_eff_stats(eid);
                            let z_hit = calc_damage(l_dps, DamageType::Arts, z_def, z_res);
                            let z_frag = 1.0 + self.enemies[eid].fragile_pct + self.enemies[eid].arts_fragile_pct;
                            self.apply_enemy_hp_loss(eid, z_hit * z_frag, dt, true);
                        }
                    }
                }
            }

            // Skill duration tick, SP regen, and skill cast decision
            if self.allies[uid].infinite_on && self.allies[uid].spec.infinite_dp_per_sec > 0.0 {
                let idp = self.allies[uid].spec.infinite_dp_per_sec;
                self.dp = (self.dp + idp * dt).min(self.max_dp);
            }
            if self.allies[uid].skill_left > 0.0 {
                let dp_gen = self.allies[uid].spec.dp_gen_amount;
                let dur = self.allies[uid].spec.duration;
                self.allies[uid].skill_left = (self.allies[uid].skill_left - dt).max(0.0);
                if dp_gen > 0.0 && dur > 0.0 {
                    self.dp = (self.dp + (dp_gen / dur) * dt).min(self.max_dp);
                }
                if self.allies[uid].skill_left <= 0.0 {
                    if self.allies[uid].spec.is_liberator {
                        self.allies[uid].liberator_charge = 0.0;
                        let blk_ids: Vec<usize> = self.allies[uid].blocked_enemy_ids.drain(..).collect();
                        for eid in blk_ids {
                            if self.enemies[eid].blocked_by_uid == uid as i32 {
                                self.enemies[eid].blocked_by_uid = -1;
                            }
                        }
                    }
                    if self.allies[uid].skill_hp_applied > 0.0 {
                        let a = &mut self.allies[uid];
                        a.max_hp = (a.max_hp - a.skill_hp_applied).max(300.0);
                        a.hp = a.hp.min(a.max_hp);
                        a.skill_hp_applied = 0.0;
                    }
                    let end_self_stun = self.allies[uid].spec.skill_end_self_stun_sec;
                    if end_self_stun > 0.0 {
                        self.allies[uid].stun_left = self.allies[uid].stun_left.max(end_self_stun);
                        let blk_ids: Vec<usize> = self.allies[uid].blocked_enemy_ids.drain(..).collect();
                        for eid in blk_ids {
                            if self.enemies[eid].blocked_by_uid == uid as i32 {
                                self.enemies[eid].blocked_by_uid = -1;
                            }
                        }
                    }
                    for c_uid in 0..self.allies.len() {
                        if self.allies[c_uid].is_auto_spawned
                            && self.allies[c_uid].deployed
                            && self.allies[c_uid].spec.owner_uid == uid as i32
                            && self.allies[c_uid].despawn_on_owner_skill_end
                        {
                            self.despawn_auto_unit(c_uid);
                        }
                    }
                    if self.allies[uid].spec.is_anchor_dash_skill {
                        let was_dashed = self.allies[uid].anchor_dashed;
                        if was_dashed {
                            let blk_ids: Vec<usize> = self.allies[uid].blocked_enemy_ids.drain(..).collect();
                            for eid in blk_ids {
                                if self.enemies[eid].blocked_by_uid == uid as i32 {
                                    self.enemies[eid].blocked_by_uid = -1;
                                }
                            }
                        }
                        let (ret_label, ret_col, ret_row) = {
                            let a = &mut self.allies[uid];
                            a.row = a.orig_row;
                            a.col = a.orig_col;
                            a.base_mask = a.orig_base_mask.clone();
                            a.skill_mask = a.orig_skill_mask.clone();
                            a.anchor_dashed = false;
                            (a.spec.label.clone(), a.orig_col, a.orig_row)
                        };
                        if was_dashed && self.record_events && self.events.len() < 80 {
                            self.events.push(SimEventOut {
                                time_sec: (self.t * 10.0).round() / 10.0,
                                kind: "SKILL".to_string(),
                                actor: ret_label,
                                col: ret_col,
                                row: ret_row,
                                detail: format!("스킬 종료 · 원래 위치로 복귀 ({ret_col},{ret_row})"),
                            });
                        }
                    }
                }
            } else if self.allies[uid].ammo_left > 0 {
                // Ammo active
            } else if !self.allies[uid].infinite_on
                && self.allies[uid].spec.sp_cost > 0.0
                && self.allies[uid].doll_left <= 0.0
                && self.allies[uid].devoured_by_eid < 0
            {
                let sp_cap = self.allies[uid].spec.sp_cost * self.allies[uid].spec.max_charges.max(1) as f64;
                if self.allies[uid].spec.sp_type == SpType::IncreaseWithTime {
                    let ok_duel = !self.allies[uid].spec.is_duelist || !self.allies[uid].blocked_enemy_ids.is_empty();
                    if ok_duel {
                        let prof_sp = self.compute_prof_sp_aura(&self.allies[uid].spec.profession);
                        let eff_sp_bonus = self.buffs.max_sp_aura.max(prof_sp);
                        self.allies[uid].sp = (self.allies[uid].sp + dt * (1.0 + eff_sp_bonus)).min(sp_cap);
                    }
                }
                if self.allies[uid].sp >= self.allies[uid].spec.sp_cost {
                    // Guardian / Healing Defender instant charge-heal skills (Saria S1/S2, Shu S1, Nearl S1, Gummy S1)
                    if self.allies[uid].spec.is_hybrid_heal
                        && self.allies[uid].spec.is_power_strike
                        && self.allies[uid].spec.active_damage_type == DamageType::Heal
                    {
                        let act_t = self.allies[uid].spec.active_targets.max(1) as usize;
                        let hp_thr = if act_t >= 2 { 0.82 } else { 0.58 };
                        let mut heal_cands: Vec<usize> = dep_copy
                            .iter()
                            .copied()
                            .filter(|&du| {
                                let al = &self.allies[du];
                                !al.spec.is_trap
                                    && !al.spec.cannot_be_healed_by_allies
                                    && al.doll_left <= 0.0
                                    && al.hp < al.max_hp * hp_thr
                                    && self.allies[uid].skill_mask.contains(al.row, al.col)
                            })
                            .collect();
                        if !heal_cands.is_empty() {
                            heal_cands.sort_by(|&i, &j| {
                                (self.allies[i].hp / self.allies[i].max_hp.max(1.0))
                                    .total_cmp(&(self.allies[j].hp / self.allies[j].max_hp.max(1.0)))
                            });
                            let heal_amt = self.allies[uid].spec.active_atk;
                            let h_sp = self.allies[uid].spec.heal_sp_bonus;
                            for tgt_u in heal_cands.into_iter().take(act_t) {
                                let tgt = &mut self.allies[tgt_u];
                                let was_hurt = tgt.hp < tgt.max_hp;
                                tgt.hp = (tgt.hp + heal_amt).min(tgt.max_hp);
                                if h_sp > 0.0 && was_hurt && tgt.spec.sp_cost > 0.0 && !tgt.is_skill_active() {
                                    let cap = tgt.spec.sp_cost * tgt.spec.max_charges.max(1) as f64;
                                    tgt.sp = (tgt.sp + h_sp).min(cap);
                                }
                            }
                            let a = &mut self.allies[uid];
                            a.sp = if a.spec.max_charges > 1 {
                                (a.sp - a.spec.sp_cost).max(0.0)
                            } else {
                                0.0
                            };
                            a.has_cast_skill = true;
                        }
                        continue;
                    }
                    // Auto-trigger AUTO skills even in manual_control / ManualOnly (Vanguard S1 DP-gen, Skadi2 S2, Blaze S2, etc.)
                    let is_auto_sk = self.allies[uid].spec.skill_type == SkillType::Auto
                        && (self.allies[uid].spec.dp_gen_amount > 0.0
                            || self.allies[uid].spec.is_infinite
                            || self.allies[uid].spec.is_bard
                            || (!self.allies[uid].spec.is_power_strike
                                && !self.allies[uid].spec.shift_on_cast_instant
                                && !self.allies[uid].spec.is_pure_heal
                                && !self.allies[uid].spec.is_hybrid_heal));
                    if is_auto_sk {
                        self.cast_skill(uid);
                    } else if !self.manual_control {
                        let su_mode = self.allies[uid].skill_usage_mode;
                        let should_cast = match su_mode {
                            SkillUsageMode::Heuristic => self.should_auto_cast_skill(uid),
                            SkillUsageMode::ManualOnly => false,
                            SkillUsageMode::AutoReady | SkillUsageMode::AutoTimes => {
                                let a = &self.allies[uid];
                                if a.spec.is_pure_heal || (a.spec.is_hybrid_heal && a.spec.active_damage_type == DamageType::Heal) {
                                    self.should_auto_cast_skill(uid)
                                } else {
                                    a.spec.dp_gen_amount > 0.0
                                        || a.spec.is_infinite
                                        || a.spec.second_cast_infinite
                                        || a.spec.is_bard
                                        || a.spec.is_kaltsit
                                        || a.spec.is_ling_owner
                                        || self.should_auto_cast_skill(uid)
                                        || self.live_eids.iter().any(|&eid| {
                                            let e = &self.enemies[eid];
                                            !e.invisible
                                                && e.revive_invuln <= 0.0
                                                && self.enemy_in_ally_mask(e, a, &a.skill_mask)
                                        })
                                }
                            }
                        };
                        if should_cast {
                            self.cast_skill(uid);
                            if su_mode == SkillUsageMode::AutoTimes {
                                let rem = self.allies[uid].skill_times_left - 1;
                                self.allies[uid].skill_times_left = rem.max(0);
                                if rem <= 0 {
                                    self.allies[uid].skill_usage_mode = SkillUsageMode::ManualOnly;
                                }
                            }
                        }
                    }
                }
            }
        }

        // 4.5) Pending branch spawns & battlefield gimmick devices
        if !self.pending_branch_spawns.is_empty() {
            let mut still_b = Vec::new();
            let pend = std::mem::take(&mut self.pending_branch_spawns);
            for (fire_t, b_ev) in pend {
                if self.t >= fire_t - 1e-6 {
                    if let Some(s0) = self.routes().get(b_ev.route_idx).and_then(|rt| rt.steps.first()).cloned() {
                        self.spawn_enemy_unit(
                            b_ev.enemy_spec_idx,
                            b_ev.route_idx,
                            s0.col,
                            s0.row,
                            0,
                            self.active_wave_idx,
                            s0.wait_sec,
                            s0.wait_until_play_time,
                            true,
                        );
                        if !self.stage.enemy_specs[b_ev.enemy_spec_idx].not_count_in_total {
                            self.total_enemies += 1;
                        }
                    }
                } else {
                    still_b.push((fire_t, b_ev));
                }
            }
            self.pending_branch_spawns = still_b;
        }
        self.tick_devices(dt);

        // 5) Enemy movement, CC/debuffs, regen, aura DPS, shift sliding, blocking & traps
        self.tick_enemies_move_and_block(dt, rows, cols);

        // 6) Ally attacks & healing
        self.tick_ally_attacks_and_heals(dt);

        // 7) Enemy deaths, Phase 2 revives, death explosions & child splits
        self.tick_enemy_deaths();
        self.tick_pending_booms();

        // 8) Enemy actions: summons, healers, bind/burn/AoE/power skills & standard attacks
        self.tick_enemy_actions(dt);

        // 9) Ally deaths / forced retreats
        let dead_allies: Vec<usize> = self
            .deployed_uids
            .iter()
            .copied()
            .filter(|&u| {
                self.allies[u].deployed
                    && !self.allies[u].spec.is_trap
                    && self.allies[u].devoured_by_eid < 0
                    && self.allies[u].hp <= 0.0
            })
            .collect();
        for uid in dead_allies {
            self.dismiss_unit(uid, false, "전투 불능");
        }

        self.t += dt;
        self.check_stalemate();
    }

    fn run_script_actions(&mut self) {
        if self.dp > self.script_last_dp {
            self.script_dp_gained += self.dp - self.script_last_dp;
        }
        self.script_last_dp = self.dp;

        let rows = self.stage.rows;
        let cols = self.stage.cols;

        while self.script_idx < self.script_actions.len() {
            if self.t < self.script_rear_delay_until - 1e-6 {
                break;
            }
            let act = self.script_actions[self.script_idx].clone();
            if act.pre_delay > 0.0 && (self.t - self.script_prev_done_t) < act.pre_delay - 1e-6 {
                break;
            }
            if act.min_kills > 0 && self.killed < act.min_kills {
                break;
            }
            if act.min_dp > 0.0 && self.dp < act.min_dp - 1e-6 {
                break;
            }
            if act.cost_changes > 0.0 && self.script_dp_gained < act.cost_changes - 1e-6 {
                break;
            }

            let mut advance = false;
            match act.kind {
                ScriptActionKind::Deploy => {
                    if act.uid < 0 || (act.uid as usize) >= self.allies.len() {
                        advance = true;
                    } else {
                        let uid = act.uid as usize;
                        // Ling S3 Dragon Fusion (`“弦惊”` deployed onto existing `“弦惊”` -> Higher Form!)
                        let merge_target = if self.allies[uid].spec.is_ling_dragon && !self.allies[uid].deployed {
                            let ouid = self.allies[uid].spec.owner_uid;
                            self.allies.iter().enumerate().find_map(|(oi, al)| {
                                if oi != uid
                                    && al.deployed
                                    && al.spec.is_ling_dragon
                                    && al.spec.owner_uid == ouid
                                    && !al.is_higher_form
                                    && al.row == act.row
                                    && al.col == act.col
                                {
                                    Some(oi)
                                } else {
                                    None
                                }
                            })
                        } else {
                            None
                        };

                        if let Some(target_uid) = merge_target {
                            let req_cost = self.allies[uid].current_deploy_cost();
                            let owner_ok = self.allies[uid].spec.owner_uid >= 0
                                && self.allies[self.allies[uid].spec.owner_uid as usize].deployed;
                            if owner_ok && self.dp >= req_cost && self.active_deploy_used() < self.stage.char_limit {
                                self.dp -= req_cost;
                                let d = &mut self.allies[target_uid];
                                d.is_higher_form = true;
                                d.deploy_limit_cost = 2;
                                d.max_hp = d.spec.max_hp * 2.0;
                                d.hp = d.max_hp;
                                d.block_override = 4;
                                d.targets_override = 4;
                                d.atk_mult_override = 2.0;
                                d.def_mult_override = 2.0;
                                self.allies[uid].permanently_retired = true;
                                if self.record_events && self.events.len() < 80 {
                                    let lbl = self.allies[target_uid].spec.label.clone();
                                    self.events.push(SimEventOut {
                                        time_sec: (self.t * 10.0).round() / 10.0,
                                        kind: "DEPLOY".to_string(),
                                        actor: lbl,
                                        col: act.col,
                                        row: act.row,
                                        detail: format!("상위 형태 합체 (DP -{req_cost:.0} · 저지 4)"),
                                    });
                                }
                                advance = true;
                            }
                        } else if self.allies[uid].deployed
                            && self.allies[uid].row == act.row
                            && self.allies[uid].col == act.col
                        {
                            advance = true;
                        } else if !self.is_tile_buildable_for_unit(uid, act.row, act.col) {
                            // Illegal/unbuildable tile in scripted timeline: skip instead of deadlocking
                            advance = true;
                        } else {
                            // If same operator was still deployed elsewhere (missed retreat), clear it first
                            if self.allies[uid].deployed {
                                self.dismiss_unit(uid, true, "재배치 교체");
                            }
                            // Wait for redeploy cooldown, owner, deploy limit, DP & tile freedom
                            let owner_ok = !self.allies[uid].spec.is_token
                                || (self.allies[uid].spec.owner_uid >= 0
                                    && self.allies[self.allies[uid].spec.owner_uid as usize].deployed);
                            let req_cost = self.effective_deploy_cost(uid);
                            let lim_ok = !self.allies[uid].spec.uses_deploy_limit
                                || self.active_deploy_used() < self.stage.char_limit;
                            let tile_occ = !self.allies[uid].spec.is_trap
                                && self.allies.iter().enumerate().any(|(oi, o)| {
                                    oi != uid
                                        && o.deployed
                                        && !o.spec.is_trap
                                        && ((o.row == act.row && o.col == act.col)
                                            || (o.spec.is_anchor_dash_skill
                                                && o.anchor_dashed
                                                && o.orig_row == act.row
                                                && o.orig_col == act.col))
                                });
                            if owner_ok
                                && self.allies[uid].cooldown_left <= 0.0
                                && lim_ok
                                && self.dp >= req_cost
                                && !tile_occ
                            {
                                {
                                    let u = &mut self.allies[uid];
                                    u.row = act.row;
                                    u.col = act.col;
                                    u.direction = act.direction;
                                    u.orig_row = act.row;
                                    u.orig_col = act.col;
                                    if !act.base_cells.is_empty() {
                                        let bm = GridMask::from_cells(rows, cols, &act.base_cells);
                                        u.orig_base_mask = bm.clone();
                                        u.base_mask = bm;
                                    }
                                    if !act.skill_cells.is_empty() {
                                        let sm = GridMask::from_cells(rows, cols, &act.skill_cells);
                                        u.orig_skill_mask = sm.clone();
                                        u.skill_mask = sm;
                                    }
                                }
                                if self.deploy_unit(uid) {
                                    advance = true;
                                }
                            } else if (self.t - self.script_wait_start_t) >= 30.0 && (tile_occ || !owner_ok) {
                                // Prevent infinite script deadlock if an upstream unit died/blocked
                                advance = true;
                            }
                        }
                    }
                }
                ScriptActionKind::DeployCardDevice => {
                    if act.card_idx < 0 || (act.card_idx as usize) >= self.scripted_card_devices.len() {
                        advance = true;
                    } else {
                        let card = self.scripted_card_devices[act.card_idx as usize].clone();
                        let occ = self
                            .devices
                            .iter()
                            .any(|d| d.active && !d.triggered && d.row == card.row && d.col == card.col && d.kind == card.kind);
                        if occ {
                            advance = true;
                        } else if self.dp >= card.cost {
                            self.dp -= card.cost;
                            let c_dir = card.direction.rem_euclid(4);
                            self.devices.push(DeviceState {
                                kind: card.kind,
                                row: card.row,
                                col: card.col,
                                direction: c_dir,
                                level: 1,
                                active: true,
                                unlock_at_sec: 0.0,
                                cd_left: 0.0,
                                triggered: false,
                                charge: 0.0,
                                arm_left: card.arm_sec,
                                arm_total: card.arm_sec,
                                value: 2000.0,
                                duration: 0.0,
                                is_player_card: true,
                                hp: 0.0,
                                max_hp: 0.0,
                                defense: 0.0,
                            });
                            let di_new = self.devices.len() - 1;
                            if self.apply_instant_card_device(di_new) {
                                self.reroute_for_crates();
                            }
                            if self.record_events && self.events.len() < 80 {
                                let actor = match card.kind {
                                    DeviceKind::Mine => "방해지뢰",
                                    DeviceKind::Crate => "도로 장애물",
                                    DeviceKind::Bomb => "폭탄",
                                    _ => "장치",
                                };
                                self.events.push(SimEventOut {
                                    time_sec: (self.t * 10.0).round() / 10.0,
                                    kind: "DEPLOY".to_string(),
                                    actor: actor.to_string(),
                                    col: card.col,
                                    row: card.row,
                                    detail: format!("장치 설치 (DP -{:.0})", card.cost),
                                });
                            }
                            advance = true;
                        }
                    }
                }
                ScriptActionKind::Retreat => {
                    let tgt = if act.uid >= 0
                        && (act.uid as usize) < self.allies.len()
                        && self.allies[act.uid as usize].deployed
                    {
                        Some(act.uid as usize)
                    } else if act.row >= 0 && act.col >= 0 {
                        self.allies
                            .iter()
                            .enumerate()
                            .find(|(_, a)| a.deployed && !a.spec.is_trap && a.row == act.row && a.col == act.col)
                            .map(|(i, _)| i)
                    } else {
                        None
                    };
                    if let Some(tuid) = tgt {
                        self.dismiss_unit(tuid, true, "작전 퇴각");
                    }
                    advance = true;
                }
                ScriptActionKind::Skill => {
                    let tgt = if act.uid >= 0
                        && (act.uid as usize) < self.allies.len()
                        && self.allies[act.uid as usize].deployed
                    {
                        Some(act.uid as usize)
                    } else if act.row >= 0 && act.col >= 0 {
                        self.allies
                            .iter()
                            .enumerate()
                            .find(|(_, a)| a.deployed && !a.spec.is_trap && !a.spec.is_token && a.row == act.row && a.col == act.col)
                            .or_else(|| {
                                self.allies
                                    .iter()
                                    .enumerate()
                                    .find(|(_, a)| a.deployed && !a.spec.is_trap && a.row == act.row && a.col == act.col)
                            })
                            .map(|(i, _)| i)
                    } else {
                        None
                    };
                    if let Some(tuid) = tgt {
                        let a = &self.allies[tuid];
                        if a.spec.sp_cost <= 0.0
                            || a.infinite_on
                            || a.is_skill_active()
                            || a.spec.skill_type == SkillType::Passive
                        {
                            advance = true;
                        } else if a.sp >= a.spec.sp_cost - 1e-6 {
                            self.cast_skill(tuid);
                            advance = true;
                        } else if (self.t - self.script_wait_start_t) >= 45.0 {
                            advance = true;
                        }
                    } else if act.uid < 0 && self.devices.iter().any(|d| d.kind == DeviceKind::Garage && d.active) {
                        if let Some(gi) = self.find_garage_device(act.row, act.col) {
                            if self.devices[gi].cd_left <= 0.0 && self.dp >= 10.0 {
                                self.trigger_garage_cart(gi);
                                advance = true;
                            } else if (self.t - self.script_wait_start_t) >= 20.0 {
                                advance = true;
                            }
                        } else {
                            advance = true;
                        }
                    } else if (self.t - self.script_wait_start_t) >= 6.0 {
                        advance = true;
                    }
                }
                ScriptActionKind::SkillUsage => {
                    if act.uid >= 0 && (act.uid as usize) < self.allies.len() {
                        self.allies[act.uid as usize].skill_usage_mode = act.skill_usage;
                        self.allies[act.uid as usize].skill_times_left = act.skill_times.max(1);
                    }
                    advance = true;
                }
                ScriptActionKind::SkillDaemon => {
                    self.script_daemon_active = true;
                    advance = true;
                }
            }

            if advance {
                self.script_idx += 1;
                self.script_prev_done_t = self.t;
                self.script_wait_start_t = self.t;
                self.script_dp_gained = 0.0;
                self.script_last_dp = self.dp;
                self.script_rear_delay_until = self.t + act.rear_delay;
            } else {
                break;
            }
        }
    }

    fn run_heuristic_retreats(&mut self) {
        let rows = self.stage.rows;
        let cols = self.stage.cols;
        let n = self.allies.len();
        for uid in 0..n {
            // Planned tactical relocation (e.g., retreat after early wave & redeploy to Boss Phase 2 tile!)
            let reloc_spec = if self.allies[uid].deployed && !self.allies[uid].relocated_once {
                self.allies[uid].spec.redeploy.clone()
            } else {
                None
            };
            if let Some(rd) = reloc_spec {
                let trig_t = rd.trigger_time_sec > 0.0 && self.t >= rd.trigger_time_sec - 1e-6;
                let trig_k = rd.trigger_kills > 0 && self.killed >= rd.trigger_kills;
                if trig_t || trig_k {
                    self.dismiss_unit(uid, true, "전술 재배치 이동");
                    let u = &mut self.allies[uid];
                    u.relocated_once = true;
                    u.row = rd.new_row;
                    u.col = rd.new_col;
                    u.direction = rd.new_direction;
                    u.orig_row = rd.new_row;
                    u.orig_col = rd.new_col;
                    if !rd.new_base_cells.is_empty() {
                        let bm = GridMask::from_cells(rows, cols, &rd.new_base_cells);
                        u.orig_base_mask = bm.clone();
                        u.base_mask = bm;
                    }
                    if !rd.new_skill_cells.is_empty() {
                        let sm = GridMask::from_cells(rows, cols, &rd.new_skill_cells);
                        u.orig_skill_mask = sm.clone();
                        u.skill_mask = sm;
                    }
                    continue;
                }
            }
            let (deployed, is_trap, is_token, policy, on_field, has_cast, sk_act, blk_empty, is_fr, dp_hit, dur, is_vg, low_hp) = {
                let a = &self.allies[uid];
                (
                    a.deployed,
                    a.spec.is_trap,
                    a.spec.is_token,
                    a.spec.retreat_policy,
                    self.t - a.deployed_at_sec,
                    a.has_cast_skill,
                    a.is_skill_active(),
                    a.blocked_enemy_ids.is_empty(),
                    a.spec.is_fast_redeploy,
                    a.spec.dp_on_hit,
                    a.spec.duration,
                    a.spec.role_tag == "뱅가드",
                    a.hp < a.max_hp * 0.28,
                )
            };
            if !deployed || is_trap || is_token || policy == RetreatPolicy::Keep {
                continue;
            }
            let auto_helldrop = policy == RetreatPolicy::Auto && is_fr && dp_hit <= 0.0;
            if (policy == RetreatPolicy::AfterSkill || auto_helldrop) && has_cast && !sk_act && on_field >= 3.0 {
                if blk_empty || on_field >= (dur + 2.0).max(8.0) {
                    self.dismiss_unit(uid, true, "스킬 종료 재배치");
                    continue;
                }
            }
            if on_field >= 4.0 && blk_empty && policy == RetreatPolicy::LaneClear && self.is_unit_lane_finished(uid) {
                self.dismiss_unit(uid, true, "담당 라인 종료 · DP 환급");
                self.allies[uid].permanently_retired = true;
                continue;
            }
            if matches!(policy, RetreatPolicy::Auto | RetreatPolicy::SwapOut) && is_vg && low_hp && !blk_empty && on_field >= 6.0 {
                let ar = self.allies[uid].row;
                let ac = self.allies[uid].col;
                let healed = self
                    .allies
                    .iter()
                    .any(|al| al.deployed && al.spec.is_pure_heal && al.base_mask.contains(ar, ac));
                if !healed {
                    // Check safe handoff
                    let blk_copy = self.allies[uid].blocked_enemy_ids.clone();
                    let safe = blk_copy.iter().all(|&eid| {
                        let e = &self.enemies[eid];
                        if !e.alive {
                            return true;
                        }
                        let stps = &self.routes()[e.route_idx].steps;
                        self.allies.iter().enumerate().any(|(oi, al)| {
                            oi != uid
                                && al.deployed
                                && !al.spec.is_ranged
                                && !al.spec.is_trap
                                && (al.blocked_enemy_ids.len() as i32) < al.spec.base_block
                                && stps[e.step_idx + 1..].iter().any(|s| {
                                    s.row.round() as i32 == al.row && s.col.round() as i32 == al.col
                                })
                        })
                    });
                    if safe {
                        self.dismiss_unit(uid, true, "위기 회피 교대");
                        self.allies[uid].permanently_retired = true;
                    }
                }
            }
        }

        // (D) Smart Deploy-Cap & DP-Funding Tactical Retreat
        for _ in 0..n {
            let waiting_uid = match self.next_waiting_unit() {
                Some(wu) if !self.allies[wu].spec.is_token => wu,
                _ => break,
            };
            let w_uses_lim = self.allies[waiting_uid].spec.uses_deploy_limit;
            let need_slot = w_uses_lim && (self.active_deploy_used() >= self.stage.char_limit);
            let w_cost = self.effective_deploy_cost(waiting_uid);
            let need_dp = self.dp < w_cost;
            if !need_slot && !need_dp {
                break;
            }
            let inc_urg = if need_slot {
                self.incoming_urgency_score(waiting_uid)
            } else {
                0.0
            };
            let w_label = self.allies[waiting_uid].spec.label.clone();
            let w_base_block = self.allies[waiting_uid].spec.base_block;
            let mut best_cand: Option<(i32, f64, usize, String, bool)> = None;
            for uid in 0..n {
                let (deployed, is_trap, is_token, policy, pre_dep, on_field, blk_empty, refund, refund_ratio, a_r, a_c, a_blk, dep_at) = {
                    let a = &self.allies[uid];
                    (
                        a.deployed,
                        a.spec.is_trap,
                        a.spec.is_token,
                        a.spec.retreat_policy,
                        a.spec.pre_deployed,
                        self.t - a.deployed_at_sec,
                        a.blocked_enemy_ids.is_empty(),
                        a.retreat_refund_dp(),
                        a.spec.retreat_refund_ratio,
                        a.row,
                        a.col,
                        a.spec.base_block,
                        a.deployed_at_sec,
                    )
                };
                if !deployed || is_trap || is_token || policy == RetreatPolicy::Keep || pre_dep {
                    continue;
                }
                let lane_done = on_field >= 4.0 && blk_empty && self.is_unit_lane_finished(uid);
                let cand: Option<(i32, f64, usize, String, bool)> = if lane_done {
                    Some((0, -refund, uid, "담당 라인 종료 · DP 환급".to_string(), true))
                } else if policy == RetreatPolicy::SwapOut && on_field >= 10.0 {
                    if need_slot || (blk_empty && (self.dp + refund >= w_cost || refund >= 5.0)) {
                        let why = if need_slot {
                            format!("배치상한 교대 ({w_label} 투입)")
                        } else {
                            "코스트 확보 교대".to_string()
                        };
                        Some((1, dep_at, uid, why, false))
                    } else {
                        None
                    }
                } else if need_slot && on_field >= 8.0 && (self.dp + refund >= w_cost) {
                    let nec_sc = self.deployed_necessity_score(uid, waiting_uid);
                    if inc_urg > nec_sc + 18.0 {
                        Some((2, nec_sc, uid, format!("배치상한 교대 · 최소 필요도 ({w_label} 투입)"), false))
                    } else {
                        None
                    }
                } else if need_dp
                    && policy == RetreatPolicy::Auto
                    && refund_ratio >= 0.95
                    && on_field >= 10.0
                    && blk_empty
                    && (self.dp + refund >= w_cost)
                    && w_base_block >= a_blk
                {
                    let near_threat = self.live_eids.iter().any(|&eid| {
                        let e = &self.enemies[eid];
                        e.alive && !e.invisible && (e.col - a_c as f64).hypot(e.row - a_r as f64) <= 2.2
                    });
                    if !near_threat {
                        Some((3, dep_at, uid, "킬뱅 DP 전액 환급".to_string(), false))
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some(c) = cand {
                    let better = match &best_cand {
                        None => true,
                        Some(b) => (c.0 < b.0) || (c.0 == b.0 && c.1 < b.1),
                    };
                    if better {
                        best_cand = Some(c);
                    }
                }
            }
            if let Some((_, _, chosen_uid, r_why, retire_flag)) = best_cand {
                self.dismiss_unit(chosen_uid, true, &r_why);
                if retire_flag {
                    self.allies[chosen_uid].permanently_retired = true;
                }
            } else {
                break;
            }
        }
    }

    #[inline]
    fn unit_power_proxy(a: &AllyState) -> f64 {
        if a.spec.is_pure_heal {
            a.spec.base_atk * 2.1 + a.max_hp * 0.2
        } else {
            a.spec.base_atk * (1.0 + 0.35 * (a.spec.base_block.max(0) as f64)) + a.max_hp * 0.25
        }
    }

    fn deployed_necessity_score(&self, a_uid: usize, w_uid: usize) -> f64 {
        let a = &self.allies[a_uid];
        let w = &self.allies[w_uid];
        let on_f = self.t - a.deployed_at_sec;
        let mut nec = 0.0;
        if !a.blocked_enemy_ids.is_empty() {
            nec += 65.0 + 25.0 * (a.blocked_enemy_ids.len() as f64);
            for &b_id in &a.blocked_enemy_ids {
                if b_id < self.enemies.len()
                    && matches!(self.stage.enemy_specs[self.enemies[b_id].spec_idx].level_type, LevelType::Boss | LevelType::Elite)
                {
                    nec += 50.0;
                }
            }
        }
        if a.skill_left > 0.0 || a.ammo_left > 0 {
            nec += 35.0;
        }
        if !a.spec.is_pure_heal {
            let mut in_rng_cnt = 0usize;
            let mut has_high = false;
            for &eid in &self.live_eids {
                let e = &self.enemies[eid];
                if e.alive && !e.invisible && self.enemy_in_ally_mask(e, a, &a.base_mask) {
                    in_rng_cnt += 1;
                    if matches!(self.stage.enemy_specs[e.spec_idx].level_type, LevelType::Boss | LevelType::Elite) {
                        has_high = true;
                    }
                }
            }
            nec += 20.0 * (in_rng_cnt.min(3) as f64);
            if has_high {
                nec += 28.0;
            }
            if in_rng_cnt == 0 {
                let routes = self.routes();
                let mut approaching = false;
                for &eid in &self.live_eids {
                    let e = &self.enemies[eid];
                    if !e.alive {
                        continue;
                    }
                    let stps = &routes[e.route_idx].steps;
                    let end = (e.step_idx + 6).min(stps.len());
                    for stp in &stps[e.step_idx..end] {
                        if a.base_mask.contains(stp.row.round() as i32, stp.col.round() as i32) {
                            approaching = true;
                            break;
                        }
                    }
                    if approaching {
                        break;
                    }
                }
                if approaching {
                    nec += 14.0;
                }
            }
        } else {
            let mut cov_cnt = 0usize;
            let mut inj_cnt = 0usize;
            let mut cov_melee = false;
            let mut other_healers = 0usize;
            for (oi, al) in self.allies.iter().enumerate() {
                if !al.deployed || al.spec.is_trap {
                    continue;
                }
                if oi != a_uid && al.spec.is_pure_heal {
                    other_healers += 1;
                }
                if !al.spec.cannot_be_healed_by_allies && a.base_mask.contains(al.row, al.col) {
                    cov_cnt += 1;
                    if al.hp < al.max_hp * 0.80 {
                        inj_cnt += 1;
                    }
                    if !al.spec.is_ranged {
                        cov_melee = true;
                    }
                }
            }
            nec += 10.0 * (cov_cnt.min(4) as f64) + 32.0 * (inj_cnt as f64);
            if other_healers == 0 && cov_melee {
                nec += 35.0;
            }
        }
        if a.spec.role_tag == "뱅가드" && a.blocked_enemy_ids.is_empty() && on_f >= 16.0 && (self.t >= 25.0 || self.dp >= 24.0) {
            nec -= 35.0;
        }
        let same_role_others = self
            .allies
            .iter()
            .enumerate()
            .filter(|(oi, al)| *oi != a_uid && al.deployed && !al.spec.is_trap && !al.spec.is_token && al.spec.role_tag == a.spec.role_tag)
            .count();
        if same_role_others >= 1 {
            nec -= 10.0 * (same_role_others.min(2) as f64);
        }
        let a_pw = Self::unit_power_proxy(a);
        let w_pw = Self::unit_power_proxy(w);
        if w_pw > a_pw {
            nec -= (18.0 * (w_pw - a_pw) / w_pw.max(1.0)).min(22.0);
        }
        nec -= (on_f * 0.06).min(8.0);
        nec
    }

    fn incoming_urgency_score(&self, w_uid: usize) -> f64 {
        let w = &self.allies[w_uid];
        let mut urg = if w.deploy_count == 0 { 45.0 } else { 15.0 };
        let routes = self.routes();
        let unblocked_urgent = self.live_eids.iter().any(|&eid| {
            let e = &self.enemies[eid];
            e.alive && !e.invisible && e.blocked_by_uid < 0 && e.remaining_steps(routes) <= 6.5
        });
        let boss_or_elite_live = self.live_eids.iter().any(|&eid| {
            let e = &self.enemies[eid];
            e.alive
                && !e.invisible
                && matches!(self.stage.enemy_specs[e.spec_idx].level_type, LevelType::Boss | LevelType::Elite)
        });
        if unblocked_urgent && !w.spec.is_pure_heal {
            urg += if w.deploy_count >= 1 { 42.0 } else { 28.0 };
        }
        if boss_or_elite_live && (w.spec.is_fast_redeploy || w.spec.on_deploy_aoe_atk_scale > 0.0 || w.spec.base_atk >= 650.0) {
            urg += 32.0;
        }
        if w.spec.is_pure_heal {
            let unhealed_inj = self.allies.iter().any(|al| {
                al.deployed
                    && !al.spec.is_trap
                    && !al.spec.cannot_be_healed_by_allies
                    && al.hp < al.max_hp * 0.72
                    && !self.allies.iter().any(|h| h.deployed && h.spec.is_pure_heal && h.base_mask.contains(al.row, al.col))
            });
            if unhealed_inj {
                urg += 45.0;
            }
        }
        urg
    }

    fn is_tile_occupied_now(&self, r: i32, c: i32) -> bool {
        self.allies.iter().any(|a| {
            a.deployed
                && !a.spec.is_trap
                && a.devoured_by_eid < 0
                && ((a.row == r && a.col == c)
                    || (a.spec.is_anchor_dash_skill && a.anchor_dashed && a.orig_row == r && a.orig_col == c))
        })
    }

    fn select_and_apply_dynamic_redeploy(&mut self, uid: usize) -> bool {
        let (is_token, is_trap, pre_dep, is_ranged, is_fr, on_dep_aoe, dep_cnt, is_pure_heal, ground_only, air_prio, orig_r, orig_c, orig_dir) = {
            let u = &self.allies[uid];
            (
                u.spec.is_token,
                u.spec.is_trap,
                u.spec.pre_deployed,
                u.spec.is_ranged,
                u.spec.is_fast_redeploy,
                u.spec.on_deploy_aoe_atk_scale,
                u.deploy_count,
                u.spec.is_pure_heal,
                u.spec.ground_only,
                u.spec.air_priority,
                u.row,
                u.col,
                u.direction.rem_euclid(4),
            )
        };
        if is_token || is_trap || pre_dep {
            return true;
        }
        let b_offs = if !self.allies[uid].spec.base_range_offsets.is_empty() {
            self.allies[uid].spec.base_range_offsets.clone()
        } else {
            vec![(0, 0)]
        };
        let s_offs = if !self.allies[uid].spec.skill_range_offsets.is_empty() {
            self.allies[uid].spec.skill_range_offsets.clone()
        } else {
            b_offs.clone()
        };
        let has_dist_sk = s_offs != b_offs;

        let is_helidrop = is_fr || on_dep_aoe > 0.0;
        if is_helidrop && dep_cnt >= 1 && self.live_eids.is_empty() {
            let end_i = (self.next_spawn_idx + 4).min(self.stage.spawns.len());
            let imminent = self.stage.spawns[self.next_spawn_idx..end_i]
                .iter()
                .any(|sp| sp.spawn_time <= self.t + 3.0);
            if !imminent {
                return false;
            }
        }

        let rows = self.stage.rows;
        let cols = self.stage.cols;
        let n_cells = (rows * cols).max(1) as usize;
        let mut g_heat = vec![0.0_f64; n_cells];
        let mut a_heat = vec![0.0_f64; n_cells];
        let mut f_heat = vec![0.0_f64; n_cells];
        let mut active_heat_cnt = 0usize;
        let routes = self.routes();
        for &eid in &self.live_eids {
            let e = &self.enemies[eid];
            if !e.alive || e.invisible {
                continue;
            }
            let sp = &self.stage.enemy_specs[e.spec_idx];
            let mut bw = match sp.level_type {
                LevelType::Boss => 11.0,
                LevelType::Elite => 6.0,
                LevelType::Normal => 2.5,
            };
            if e.blocked_by_uid < 0 {
                bw *= 2.8;
            }
            bw *= 1.0 + 3.0 / e.remaining_steps(routes).max(1.0);
            let hmap = if sp.motion == MotionMode::Fly { &mut a_heat } else { &mut g_heat };
            let (er_raw, ec_raw) = enemy_tile_rc(e.row, e.col);
            let er_i = er_raw.clamp(0, rows - 1);
            let ec_i = ec_raw.clamp(0, cols - 1);
            let idx0 = (er_i * cols + ec_i) as usize;
            if hmap[idx0] == 0.0 {
                active_heat_cnt += 1;
            }
            hmap[idx0] += bw;
            let stps = &routes[e.route_idx].steps;
            for (off_i, decay) in [(0usize, 0.85), (1, 0.65), (2, 0.45)] {
                let si = e.step_idx + off_i;
                if si < stps.len() {
                    let rr = (stps[si].row.round() as i32).clamp(0, rows - 1);
                    let cc = (stps[si].col.round() as i32).clamp(0, cols - 1);
                    let idxh = (rr * cols + cc) as usize;
                    if hmap[idxh] == 0.0 {
                        active_heat_cnt += 1;
                    }
                    hmap[idxh] = hmap[idxh].max(bw * decay);
                }
            }
        }
        if active_heat_cnt < 3 {
            let end_f = (self.next_spawn_idx + 12).min(self.stage.spawns.len());
            for sp in &self.stage.spawns[self.next_spawn_idx..end_f] {
                if sp.spawn_time > self.t + 20.0 {
                    break;
                }
                let esp = &self.stage.enemy_specs[sp.enemy_spec_idx];
                let wf = if matches!(esp.level_type, LevelType::Boss | LevelType::Elite) { 1.6 } else { 0.7 };
                let rmask = &self.route_masks[sp.route_idx];
                for rr in 0..rows {
                    for cc in 0..cols {
                        if rmask.contains(rr, cc) {
                            f_heat[(rr * cols + cc) as usize] += wf;
                        }
                    }
                }
            }
        }

        let mut best: Option<(f64, i32, i32, i32, Vec<(i32, i32)>, Vec<(i32, i32)>)> = None;
        for rr in 0..rows {
            for cc in 0..cols {
                let cell = match self.stage.cell(rr, cc) {
                    Some(cl) => cl,
                    None => continue,
                };
                if cell.is_hole || cell.is_wall || !self.is_tile_buildable_for_unit(uid, rr, cc) || self.is_tile_occupied_now(rr, cc) {
                    continue;
                }
                let mut base_sc = 0.0;
                if cell.tile_hazard_dps > 0.0 || cell.tile_volcano_dmg > 0.0 {
                    base_sc -= 3.2;
                }
                if cell.tile_def_mult > 1.05 && !is_ranged {
                    base_sc += 1.4;
                }
                if cell.tile_regen_hps > 0.0 || cell.tile_regen_pct_per_sec > 0.0 {
                    base_sc += 1.1;
                }
                if cell.tile_air_atk_mult > 1.05 && air_prio {
                    base_sc += 1.8;
                }
                let here_idx = (rr * cols + cc) as usize;
                for d_c in 0..4 {
                    let b_cells = project_range_to_grid(rr, cc, d_c, &b_offs, rows, cols);
                    let s_cells = if has_dist_sk {
                        project_range_to_grid(rr, cc, d_c, &s_offs, rows, cols)
                    } else {
                        b_cells.clone()
                    };
                    let mut sc = base_sc;
                    if is_pure_heal {
                        for &(pr, pc) in &b_cells {
                            if let Some(al) = self.allies.iter().find(|a| a.deployed && !a.spec.is_trap && a.row == pr && a.col == pc && !a.spec.cannot_be_healed_by_allies) {
                                let hp_r = al.hp / al.max_hp.max(1.0);
                                sc += if hp_r < 0.75 { 7.5 } else if hp_r < 0.95 { 4.0 } else { 2.0 };
                                if !al.spec.is_ranged {
                                    sc += 1.8;
                                }
                            }
                        }
                    } else if !is_ranged {
                        sc += g_heat[here_idx] * 4.5 + f_heat[here_idx] * 1.4;
                        for &(pr, pc) in &b_cells {
                            let pi = (pr * cols + pc) as usize;
                            sc += g_heat[pi] * 0.9 + if ground_only { 0.0 } else { a_heat[pi] * 0.6 } + f_heat[pi] * 0.25;
                        }
                        if is_helidrop && has_dist_sk {
                            for &(pr, pc) in &s_cells {
                                let pi = (pr * cols + pc) as usize;
                                sc += g_heat[pi] * 0.55 + a_heat[pi] * 0.45;
                            }
                        }
                    } else {
                        let air_w = if air_prio { 2.6 } else { 1.25 };
                        for &(pr, pc) in &b_cells {
                            let pi = (pr * cols + pc) as usize;
                            sc += g_heat[pi] * 1.4 + a_heat[pi] * air_w + f_heat[pi] * 0.30;
                        }
                        if has_dist_sk {
                            for &(pr, pc) in &s_cells {
                                let pi = (pr * cols + pc) as usize;
                                sc += g_heat[pi] * 0.45 + a_heat[pi] * (air_w * 0.4);
                            }
                        }
                    }
                    if rr == orig_r && cc == orig_c && sc > 0.8 {
                        sc += 1.5 + if d_c == orig_dir { 0.3 } else { 0.0 };
                    }
                    let better = match &best {
                        None => true,
                        Some(b) => sc > b.0,
                    };
                    if better {
                        best = Some((sc, rr, cc, d_c, b_cells, s_cells));
                    }
                }
            }
        }
        let (best_sc, br, bc, bd, bb_cells, bs_cells) = match best {
            Some(b) => b,
            None => return false,
        };
        if is_helidrop && dep_cnt >= 1 && best_sc < 1.5 {
            return false;
        }
        if br != orig_r || bc != orig_c || bd != orig_dir {
            let bm = GridMask::from_cells(rows, cols, &bb_cells);
            let sm = GridMask::from_cells(rows, cols, &bs_cells);
            let u = &mut self.allies[uid];
            u.row = br;
            u.col = bc;
            u.direction = bd;
            u.base_mask = bm;
            u.skill_mask = sm;
            if br != orig_r || bc != orig_c {
                u.relocated_once = true;
            }
            if let Some(cell) = self.stage.cell(br, bc) {
                u.spec.tile_def_mult = cell.tile_def_mult;
                u.spec.tile_regen_hps = cell.tile_regen_hps;
                u.spec.tile_regen_pct_per_sec = cell.tile_regen_pct_per_sec;
                u.spec.tile_hazard_dps = cell.tile_hazard_dps;
                u.spec.tile_volcano_dmg = cell.tile_volcano_dmg;
                u.spec.tile_volcano_cd = cell.tile_volcano_cd;
                u.spec.tile_aspd_bonus = if self.waterproof_tiles.contains(br, bc) && cell.tile_aspd_bonus < 0.0 {
                    0.0
                } else {
                    cell.tile_aspd_bonus
                };
                u.spec.tile_atk_mult = cell.tile_atk_mult;
                u.spec.tile_air_atk_mult = cell.tile_air_atk_mult;
                u.spec.tile_camouflage = cell.tile_camouflage;
                u.spec.tile_force_bonus = cell.tile_force_bonus;
            }
        }
        true
    }

    fn run_heuristic_deployments(&mut self) {
        let any_injured = self
            .allies
            .iter()
            .any(|a| a.deployed && !a.spec.is_trap && a.hp < a.max_hp * 0.72);
        let order: Vec<usize> = if self.respect_input_order || !any_injured {
            self.deploy_queue.clone()
        } else {
            let mut o = self.deploy_queue.clone();
            o.sort_by_key(|&u| if self.allies[u].spec.is_pure_heal { 0 } else { 1 });
            o
        };
        for uid in order {
            let u = &self.allies[uid];
            if u.deployed || u.permanently_retired || u.cooldown_left > 0.0 || u.spec.excluded {
                continue;
            }
            if u.spec.unlock_at_sec > 0.0 && self.t < u.spec.unlock_at_sec - 1e-6 {
                continue;
            }
            if u.spec.is_trap && u.trap_stock <= 0 {
                continue;
            }
            if u.spec.is_token && (u.spec.owner_uid < 0 || !self.allies[u.spec.owner_uid as usize].deployed) {
                continue;
            }
            let req_cost = self.effective_deploy_cost(uid);
            let u = &self.allies[uid];
            let u_is_token = u.spec.is_token;
            let u_is_trap = u.spec.is_trap;
            let u_uses_lim = u.spec.uses_deploy_limit;
            let u_dep_cnt = u.deploy_count;
            let u_r = u.row;
            let u_c = u.col;

            // Explicit same-tile operator swap (e.g., early Vanguard/bait replaced by Carry on identical `(row, col)`!)
            if !u_is_token && !u_is_trap && u_dep_cnt == 0 {
                let occ_uid_opt = self.allies.iter().enumerate().find_map(|(oi, al)| {
                    if oi != uid
                        && al.deployed
                        && !al.spec.is_trap
                        && !al.spec.is_token
                        && al.row == u_r
                        && al.col == u_c
                    {
                        Some(oi)
                    } else {
                        None
                    }
                });
                if let Some(occ_uid) = occ_uid_opt {
                    let occ = &self.allies[occ_uid];
                    let min_stay = if occ.spec.profession == "PIONEER" || occ.has_cast_skill {
                        6.0
                    } else {
                        10.0
                    };
                    let slot_after = self.active_deploy_used()
                        - if occ.spec.uses_deploy_limit { 1 } else { 0 }
                        + if u_uses_lim { 1 } else { 0 };
                    if (self.t - occ.deployed_at_sec) >= min_stay
                        && (self.dp + occ.retreat_refund_dp()) >= req_cost
                        && slot_after <= self.stage.char_limit
                    {
                        self.dismiss_unit(occ_uid, true, "동일 타일 교대");
                        self.allies[occ_uid].permanently_retired = true;
                    } else {
                        if self.respect_input_order {
                            break;
                        }
                        continue;
                    }
                }
            }

            if u_uses_lim && self.active_deploy_used() >= self.stage.char_limit {
                if !u_is_token {
                    break;
                }
                continue;
            }
            if self.dp < req_cost {
                if !u_is_token {
                    break;
                }
                continue;
            }
            let (u_pre_dep, has_redep_spec, reloc_once, cur_r, cur_c) = {
                let u = &self.allies[uid];
                (u.spec.pre_deployed, u.spec.redeploy.is_some(), u.relocated_once, u.row, u.col)
            };
            let cur_tile_ok = self.is_tile_buildable_for_unit(uid, cur_r, cur_c);
            let cur_occupied = !u_is_trap && self.is_tile_occupied_now(cur_r, cur_c);
            let explicit_planned_ok = has_redep_spec
                && reloc_once
                && u_dep_cnt == 1
                && !cur_occupied
                && cur_tile_ok;
            if u_dep_cnt == 0 && !cur_tile_ok {
                continue;
            }
            let need_dyn_tile = !u_is_token
                && !u_is_trap
                && !u_pre_dep
                && !explicit_planned_ok
                && (u_dep_cnt >= 1 || cur_occupied);
            if need_dyn_tile {
                if !self.select_and_apply_dynamic_redeploy(uid) {
                    continue;
                }
            } else if !cur_tile_ok || cur_occupied {
                continue;
            }
            self.deploy_unit(uid);
        }
    }

    fn should_auto_cast_skill(&self, uid: usize) -> bool {
        let a = &self.allies[uid];
        let timing = a.spec.skill_timing;
        if a.spec.dp_gen_amount > 0.0 || a.spec.is_infinite || a.spec.second_cast_infinite {
            return true;
        }
        if a.spec.skill_dp_on_hit > 0.0 {
            return self.live_eids.iter().any(|&eid| {
                let e = &self.enemies[eid];
                let esp = &self.stage.enemy_specs[e.spec_idx];
                !e.invisible
                    && e.revive_invuln <= 0.0
                    && (!a.spec.ground_only || esp.motion != MotionMode::Fly)
                    && self.enemy_in_ally_mask(e, a, &a.skill_mask)
            });
        }
        if a.spec.is_pure_heal || (a.spec.is_hybrid_heal && a.spec.active_damage_type == DamageType::Heal) {
            let healables: Vec<usize> = self
                .deployed_uids
                .iter()
                .copied()
                .filter(|&du| {
                    let al = &self.allies[du];
                    !al.spec.is_trap
                        && !al.spec.cannot_be_healed_by_allies
                        && a.skill_mask.contains(al.row, al.col)
                })
                .collect();
            if !healables.is_empty() {
                if timing == SkillTiming::Immediate {
                    if healables.iter().any(|&du| self.allies[du].hp < self.allies[du].max_hp * 0.85) {
                        return true;
                    }
                } else {
                    let thr = if matches!(timing, SkillTiming::SaveEmergency | SkillTiming::SaveHighThreat) {
                        0.55
                    } else {
                        0.62
                    };
                    let crit = healables.iter().any(|&du| self.allies[du].hp < self.allies[du].max_hp * thr);
                    let multi = healables
                        .iter()
                        .filter(|&&du| self.allies[du].hp < self.allies[du].max_hp * 0.78)
                        .count()
                        >= 2;
                    if crit || multi {
                        return true;
                    }
                    if timing == SkillTiming::Auto
                        && healables.iter().any(|&du| self.allies[du].hp < self.allies[du].max_hp * 0.72)
                        && !self.high_threat_approaching(uid, 14.0)
                    {
                        return true;
                    }
                }
            }
            // Offensive support / sanctuary heal skills (Suzuran S3, Saria S3, Shining S3, Nightingale S3)
            if a.spec.skill_fragile_mult > 1.0
                || a.spec.skill_arts_fragile_pct > 0.0
                || a.spec.skill_range_slow_pct > 0.0
            {
                let amp_targets: Vec<usize> = self
                    .live_eids
                    .iter()
                    .copied()
                    .filter(|&eid| {
                        let e = &self.enemies[eid];
                        !e.invisible && e.revive_invuln <= 0.0 && self.enemy_in_ally_mask(e, a, &a.skill_mask)
                    })
                    .collect();
                if !amp_targets.is_empty()
                    && (timing == SkillTiming::Immediate
                        || amp_targets.len() >= 2
                        || amp_targets
                            .iter()
                            .any(|&eid| self.is_high_threat_spec(&self.stage.enemy_specs[self.enemies[eid].spec_idx], a))
                        || amp_targets
                            .iter()
                            .any(|&eid| self.enemies[eid].remaining_steps(self.routes()) <= 3.0))
                {
                    return true;
                }
            }
            if (a.spec.skill_range_ally_def_pct > 0.0 || a.spec.skill_range_ally_res_pct > 0.0) && !healables.is_empty() {
                let boss_near = self.live_eids.iter().any(|&eid| {
                    let e = &self.enemies[eid];
                    let esp = &self.stage.enemy_specs[e.spec_idx];
                    !e.invisible
                        && e.revive_invuln <= 0.0
                        && (matches!(esp.level_type, LevelType::Boss | LevelType::Elite) || esp.aoe_skill_radius > 0.0)
                        && healables.iter().any(|&du| {
                            let al = &self.allies[du];
                            (e.col - al.col as f64).hypot(e.row - al.row as f64) <= esp.range_radius.max(2.2)
                        })
                });
                if boss_near {
                    return true;
                }
            }
            return false;
        }

        if a.spec.is_power_strike {
            return false;
        }

        let in_sk: Vec<usize> = self
            .live_eids
            .iter()
            .copied()
            .filter(|&eid| {
                let e = &self.enemies[eid];
                let esp = &self.stage.enemy_specs[e.spec_idx];
                !e.invisible
                    && e.revive_invuln <= 0.0
                    && (!a.spec.ground_only || esp.motion != MotionMode::Fly)
                    && self.enemy_in_ally_mask(e, a, &a.skill_mask)
            })
            .collect();
        if in_sk.is_empty() {
            return false;
        }
        if timing == SkillTiming::Immediate {
            return true;
        }
        if timing == SkillTiming::WaitBossP2 {
            // Hold burst skill specifically until a phase-revive boss enters Phase 2 in range
            // (or fire normally once no phase-revive boss remains alive/pending).
            let any_p1_boss_left = self.live_eids.iter().any(|&eid| {
                let e = &self.enemies[eid];
                let esp = &self.stage.enemy_specs[e.spec_idx];
                esp.level_type == LevelType::Boss && esp.has_phase_revive && !e.revived_once
            }) || self.stage.spawns[self.next_spawn_idx..].iter().any(|sp| {
                let esp = &self.stage.enemy_specs[sp.enemy_spec_idx];
                esp.level_type == LevelType::Boss && esp.has_phase_revive
            });
            let p2_boss_in_range = in_sk.iter().any(|&eid| {
                let e = &self.enemies[eid];
                let esp = &self.stage.enemy_specs[e.spec_idx];
                esp.level_type == LevelType::Boss && (!esp.has_phase_revive || (e.revived_once && e.revive_invuln <= 0.0))
            });
            if p2_boss_in_range {
                return true;
            }
            if any_p1_boss_left {
                return false;
            }
        }
        let is_def_skill = !a.spec.is_ranged
            && (a.spec.active_def > a.spec.base_def * 1.15
                || a.spec.skill_dmg_reduction > 0.0
                || a.spec.skill_undying)
            && a.spec.active_atk <= a.spec.base_atk * 1.15;

        let high_in = in_sk
            .iter()
            .any(|&eid| self.is_high_threat_spec(&self.stage.enemy_specs[self.enemies[eid].spec_idx], a));

        if is_def_skill {
            return match timing {
                SkillTiming::SaveEmergency => a.hp < a.max_hp * 0.60 || a.blocked_enemy_ids.len() >= 2,
                SkillTiming::SaveHighThreat => high_in || a.hp < a.max_hp * 0.55 || a.blocked_enemy_ids.len() >= 2,
                _ => {
                    a.hp < a.max_hp * 0.65
                        || high_in
                        || a.blocked_enemy_ids.len() >= 2
                        || !self.high_threat_approaching(uid, 14.0)
                }
            };
        }

        let urgent_in = in_sk
            .iter()
            .any(|&eid| self.enemies[eid].remaining_steps(self.routes()) <= 3.0);
        let multi_in = in_sk.len() >= 2;
        let danger_in = in_sk.iter().any(|&eid| {
            let e = &self.enemies[eid];
            self.stage
                .cell(e.row.round() as i32, e.col.round() as i32)
                .map_or(false, |cl| cl.danger_threat >= 0.65)
        });
        match timing {
            SkillTiming::SaveHighThreat => {
                high_in
                    || urgent_in
                    || multi_in
                    || danger_in
                    || (self.next_spawn_idx >= self.stage.spawns.len() && self.live_eids.len() <= in_sk.len())
            }
            SkillTiming::SaveEmergency => {
                let ally_low = self.deployed_uids.iter().any(|&du| {
                    let al = &self.allies[du];
                    !al.spec.is_trap && a.skill_mask.contains(al.row, al.col) && al.hp < al.max_hp * 0.55
                });
                high_in || urgent_in || ally_low
            }
            _ => {
                if a.spec.sp_cost >= 60.0 {
                    high_in
                        || danger_in
                        || urgent_in
                        || in_sk.len() >= 3
                        || (self.next_spawn_idx >= self.stage.spawns.len() && self.live_eids.len() <= in_sk.len())
                        || !self.high_threat_approaching(uid, 22.0)
                } else {
                    high_in
                        || danger_in
                        || urgent_in
                        || multi_in
                        || !self.high_threat_approaching(uid, 12.0)
                }
            }
        }
    }

    fn tick_devices(&mut self, dt: f64) {
        let n_dev = self.devices.len();
        let dep_copy = self.deployed_uids.clone();
        let live_copy = self.live_eids.clone();

        for di in 0..n_dev {
            if !self.devices[di].active {
                if self.devices[di].unlock_at_sec > 0.0 && self.t >= self.devices[di].unlock_at_sec - 1e-6 {
                    self.devices[di].active = true;
                } else {
                    continue;
                }
            }
            if self.devices[di].triggered {
                continue;
            }
            let kind = self.devices[di].kind;
            let d_row = self.devices[di].row;
            let d_col = self.devices[di].col;
            let d_dir = self.devices[di].direction;
            let d_lvl = self.devices[di].level;
            let d_val = self.devices[di].value;
            let d_dur = self.devices[di].duration;

            match kind {
                DeviceKind::OriginiumAltar => {
                    self.devices[di].cd_left -= dt;
                    if self.devices[di].cd_left <= 1e-6 {
                        self.devices[di].cd_left = 7.0;
                        let ore_dmg = if d_val > 0.0 { d_val } else { 500.0 };
                        for &auid in &dep_copy {
                            if !self.allies[auid].spec.is_trap
                                && (self.allies[auid].row - d_row).abs() + (self.allies[auid].col - d_col).abs() <= 2
                            {
                                self.apply_damage_to_ally(auid, ore_dmg, DamageType::True, None, 0.0, 0.0, 0.0, ElemType::None, false);
                            }
                        }
                        for &eid in &live_copy {
                            let e = &self.enemies[eid];
                            if e.alive && (e.row - d_row as f64).abs() + (e.col - d_col as f64).abs() <= 2.35 {
                                self.enemies[eid].altar_enhanced = true;
                                if !self.stage.enemy_specs[self.enemies[eid].spec_idx].altar_immune_and_arts {
                                    self.damage_enemy(eid, ore_dmg, DamageType::True, None);
                                }
                            }
                        }
                        if self.record_frames {
                            self.emit_blast(
                                d_col as f64,
                                d_row as f64,
                                2.0,
                                true,
                                "오리지늄 제단".to_string(),
                                "diamond",
                                0.9,
                            );
                        }
                    }
                }
                DeviceKind::Ballista => {
                    self.devices[di].cd_left -= dt;
                    if self.devices[di].cd_left <= 1e-6 {
                        self.devices[di].cd_left = 5.0;
                        let b_dmg = 400.0 + 80.0 * (d_lvl - 1).max(0) as f64;
                        for &auid in &dep_copy {
                            let al = &self.allies[auid];
                            if al.spec.is_trap {
                                continue;
                            }
                            let on_ray = (d_dir == 0 && al.row == d_row && al.col > d_col)
                                || (d_dir == 2 && al.row == d_row && al.col < d_col)
                                || (d_dir == 1 && al.col == d_col && al.row > d_row)
                                || (d_dir == 3 && al.col == d_col && al.row < d_row);
                            if on_ray {
                                self.apply_damage_to_ally(auid, b_dmg, DamageType::Physical, None, 0.0, 0.0, 0.0, ElemType::None, false);
                            }
                        }
                    }
                }
                DeviceKind::Mine | DeviceKind::Bomb => {
                    if self.devices[di].arm_left > 0.0 {
                        self.devices[di].arm_left = (self.devices[di].arm_left - dt).max(0.0);
                        continue;
                    }
                    let is_mine = kind == DeviceKind::Mine;
                    let trig_rad = if is_mine { 0.55 } else { 0.65 };
                    let tripped = live_copy.iter().any(|&eid| {
                        let e = &self.enemies[eid];
                        e.alive
                            && !e.invisible
                            && e.revive_invuln <= 0.0
                            && self.stage.enemy_specs[e.spec_idx].motion != MotionMode::Fly
                            && (e.col - d_col as f64).hypot(e.row - d_row as f64) <= trig_rad
                    });
                    if tripped {
                        self.devices[di].triggered = true;
                        let mut hit_cnt = 0;
                        for &eid in &live_copy {
                            if !self.enemies[eid].alive || self.enemies[eid].revive_invuln > 0.0 {
                                continue;
                            }
                            let dx = self.enemies[eid].col - d_col as f64;
                            let dy = self.enemies[eid].row - d_row as f64;
                            let in_blast = if is_mine {
                                dx.hypot(dy) <= 0.55
                            } else {
                                dx.abs() + dy.abs() <= 1.35
                            };
                            if in_blast {
                                hit_cnt += 1;
                                // Authentic Arknights: Fragile (+50%) applies to subsequent mine True damage (2000 -> 3000)!
                                let frag_mult = 1.0 + self.enemies[eid].fragile_pct;
                                self.damage_enemy(eid, 2000.0 * frag_mult, DamageType::True, None);
                                if is_mine {
                                    let em = &mut self.enemies[eid];
                                    em.fragile_pct = em.fragile_pct.max(0.50);
                                    em.fragile_left = em.fragile_left.max(15.0);
                                } else {
                                    let em = &mut self.enemies[eid];
                                    em.def_shred_pct = em.def_shred_pct.max(0.50);
                                    em.shred_left = em.shred_left.max(10.0);
                                }
                            }
                        }
                        if self.record_frames {
                            self.emit_blast(
                                d_col as f64,
                                d_row as f64,
                                if is_mine { 0.55 } else { 1.0 },
                                false,
                                if is_mine {
                                    "방해지뢰".to_string()
                                } else {
                                    "폭탄".to_string()
                                },
                                if is_mine { "circle" } else { "diamond" },
                                0.75,
                            );
                        }
                        if self.record_events && self.events.len() < 80 {
                            self.events.push(SimEventOut {
                                time_sec: (self.t * 10.0).round() / 10.0,
                                kind: "MINE".to_string(),
                                actor: if is_mine {
                                    "방해지뢰".to_string()
                                } else {
                                    "폭탄".to_string()
                                },
                                col: d_col,
                                row: d_row,
                                detail: format!("폭발 ({hit_cnt}기 · 2000 트루딜 · 15초 취약+50%)"),
                            });
                        }
                    }
                }
                DeviceKind::Gramophone => {
                    let adj = dep_copy
                        .iter()
                        .filter(|&&auid| {
                            !self.allies[auid].spec.is_trap
                                && (self.allies[auid].row - d_row).abs() + (self.allies[auid].col - d_col).abs() <= 1
                        })
                        .count();
                    if adj > 0 {
                        self.devices[di].charge = (self.devices[di].charge + 18.0 * (adj as f64) * dt).min(100.0);
                    }
                    if self.devices[di].charge >= 100.0 {
                        self.devices[di].cd_left -= dt;
                        if self.devices[di].cd_left <= 1e-6 {
                            self.devices[di].cd_left = 2.5;
                            let best_e = live_copy
                                .iter()
                                .copied()
                                .filter(|&eid| {
                                    let e = &self.enemies[eid];
                                    e.alive
                                        && !e.invisible
                                        && (e.col - d_col as f64).hypot(e.row - d_row as f64) <= 2.35
                                })
                                .min_by(|&i, &j| {
                                    self.enemies[i]
                                        .remaining_steps(self.routes())
                                        .total_cmp(&self.enemies[j].remaining_steps(self.routes()))
                                });
                            if let Some(teid) = best_e {
                                let (_, _, er_g, _, _) = self.enemy_eff_stats(teid);
                                let d = calc_damage(1200.0, DamageType::Arts, 0.0, er_g);
                                self.damage_enemy(teid, d, DamageType::Arts, None);
                            } else {
                                for &auid in &dep_copy {
                                    let al = &mut self.allies[auid];
                                    if !al.spec.is_trap
                                        && !al.spec.cannot_be_healed_by_allies
                                        && (al.col as f64 - d_col as f64).hypot(al.row as f64 - d_row as f64) <= 2.35
                                    {
                                        al.hp = (al.hp + 500.0).min(al.max_hp);
                                    }
                                }
                            }
                        }
                    }
                }
                DeviceKind::LondiniumCannon => {
                    let max_gun_sp = if d_lvl >= 2 { 100.0 } else { 120.0 };
                    let dmech_cnt = self
                        .live_eids
                        .iter()
                        .filter(|&&eid| {
                            let e = &self.enemies[eid];
                            e.alive
                                && e.silenced_left <= 0.0
                                && self.stage.enemy_specs[e.spec_idx].enemy_id.contains("dmech")
                        })
                        .count();
                    let sp_rate = (1.0 + 0.5 * (dmech_cnt as f64)).min(2.0);
                    self.devices[di].charge += sp_rate * dt;
                    if self.devices[di].charge >= max_gun_sp {
                        self.devices[di].charge = 0.0;
                        let gun_targets: Vec<usize> = dep_copy
                            .iter()
                            .copied()
                            .filter(|&auid| {
                                !self.allies[auid].spec.is_trap
                                    && self.allies[auid].doll_left <= 0.0
                                    && self.allies[auid].devoured_by_eid < 0
                            })
                            .collect();
                        if let Some(&tgt_u) = gun_targets.iter().max_by_key(|&&auid| {
                            let al = &self.allies[auid];
                            let base_b = if al.block_override > 0 {
                                al.block_override
                            } else if al.is_skill_active() {
                                al.spec.active_block
                            } else {
                                al.spec.base_block
                            };
                            let extra_b = al
                                .blocked_enemy_ids
                                .iter()
                                .filter(|&&beid| {
                                    let be = &self.enemies[beid];
                                    be.alive && self.stage.enemy_specs[be.spec_idx].grants_blocker_block
                                })
                                .count()
                                .min(6) as i32;
                            (base_b + extra_b, al.deploy_order)
                        }) {
                            let gr_i = self.allies[tgt_u].row;
                            let gc_i = self.allies[tgt_u].col;
                            let gr = gr_i as f64;
                            let gc = gc_i as f64;
                            // Authentic Londinium Secondary Defense Artillery AoE (`x-2`, 21 tiles: 5x5 minus 4 corners)
                            let live_copy = self.live_eids.clone();
                            for eid in live_copy {
                                let e = &self.enemies[eid];
                                if e.alive && !e.invisible && e.revive_invuln <= 0.0 {
                                    let (er_g, ec_g) = enemy_tile_rc(e.row, e.col);
                                    let dr_g = (er_g - gr_i).abs();
                                    let dc_g = (ec_g - gc_i).abs();
                                    if dr_g <= 2 && dc_g <= 2 && (dr_g + dc_g) <= 3 {
                                        self.damage_enemy(eid, 3000.0, DamageType::True, None);
                                    }
                                }
                            }
                            for &auid in &gun_targets {
                                let al = &self.allies[auid];
                                let dr_a = (al.row - gr_i).abs();
                                let dc_a = (al.col - gc_i).abs();
                                if dr_a <= 2 && dc_a <= 2 && (dr_a + dc_a) <= 3 {
                                    self.apply_damage_to_ally(
                                        auid,
                                        3000.0,
                                        DamageType::True,
                                        None,
                                        0.0,
                                        0.0,
                                        0.0,
                                        ElemType::None,
                                        false,
                                    );
                                }
                            }
        if self.record_frames {
            self.emit_blast(
                (gc * 100.0).round() / 100.0,
                (gr * 100.0).round() / 100.0,
                2.35,
                false,
                "런디니움 부성포".to_string(),
                "circle",
                1.0,
            );
        }
                        }
                    }
                }
                DeviceKind::NpcTurret => {
                    self.devices[di].cd_left -= dt;
                    if self.devices[di].cd_left <= 1e-6 {
                        let routes_ref = self.live_routes.as_deref().unwrap_or(&self.stage.routes);
                        let mut best_nt: Option<(i32, f64, usize)> = None;
                        for &eid in &live_copy {
                            let e = &self.enemies[eid];
                            if !e.alive || e.invisible || e.revive_invuln > 0.0 {
                                continue;
                            }
                            if (e.row - d_row as f64).hypot(e.col - d_col as f64) > 3.2 {
                                continue;
                            }
                            let fly_k = if self.stage.enemy_specs[e.spec_idx].motion == MotionMode::Fly { 0 } else { 1 };
                            let rem_d = e.remaining_steps(routes_ref);
                            let cand = (fly_k, rem_d, eid);
                            if best_nt.map_or(true, |b| (cand.0, cand.1) < (b.0, b.1)) {
                                best_nt = Some(cand);
                            }
                        }
                        if let Some((_, _, teid)) = best_nt {
                            let (_, tdef, tres, _, _) = self.enemy_eff_stats(teid);
                            let ndmg = calc_damage(400.0, DamageType::Physical, tdef, tres);
                            self.damage_enemy(teid, ndmg, DamageType::Physical, None);
                            self.devices[di].cd_left = 1.0;
                        }
                    }
                }
                DeviceKind::Blizzard | DeviceKind::Electric => {
                    self.devices[di].cd_left -= dt;
                    if self.devices[di].cd_left <= 1e-6 {
                        self.devices[di].cd_left = if d_dur > 0.0 { d_dur.max(4.0) } else { 10.0 };
                        for &auid in &dep_copy {
                            if !self.allies[auid].spec.is_trap {
                                if kind == DeviceKind::Blizzard {
                                    self.apply_cold_to_ally(auid, 4.0);
                                } else {
                                    self.allies[auid].stun_left = self.allies[auid].stun_left.max(2.0);
                                }
                            }
                        }
                    }
                }
                DeviceKind::Garage => {
                    if self.devices[di].cd_left > 0.0 {
                        self.devices[di].cd_left = (self.devices[di].cd_left - dt).max(0.0);
                    }
                }
                DeviceKind::Crate
                | DeviceKind::Pillar
                | DeviceKind::Supply
                | DeviceKind::GravityCtrl
                | DeviceKind::Shelter
                | DeviceKind::Camera
                | DeviceKind::Fireworks
                | DeviceKind::SaintsHand
                | DeviceKind::Turngear
                | DeviceKind::BridgeRepair
                | DeviceKind::Waterproof
                | DeviceKind::AvalancheTrig
                | DeviceKind::Other => {}
            }
        }
    }

    fn apply_instant_card_device(&mut self, di: usize) -> bool {
        const DIR_VECS: [(i32, i32); 4] = [(0, 1), (1, 0), (0, -1), (-1, 0)];
        let (kind, r0, c0, dir) = {
            let d = &self.devices[di];
            (d.kind, d.row, d.col, d.direction.rem_euclid(4))
        };
        let rows = self.stage.rows;
        let cols = self.stage.cols;
        match kind {
            DeviceKind::Crate => true,
            DeviceKind::SaintsHand => {
                self.devices[di].triggered = true;
                self.devices[di].active = false;
                let (dr, dc) = DIR_VECS[dir as usize];
                let mut sr = r0;
                let mut sc = c0;
                let mut hit: Vec<usize> = Vec::new();
                while sr >= 0 && sr < rows && sc >= 0 && sc < cols {
                    self.cleaned_creep.set(sr, sc);
                    let live_copy = self.live_eids.clone();
                    for eid in live_copy {
                        if hit.contains(&eid) {
                            continue;
                        }
                        let e = &self.enemies[eid];
                        if e.alive
                            && !e.invisible
                            && e.revive_invuln <= 0.0
                            && (e.row - sr as f64).hypot(e.col - sc as f64) <= 0.85
                        {
                            hit.push(eid);
                            self.damage_enemy(eid, 2000.0, DamageType::True, None);
                            if !self.stage.enemy_specs[self.enemies[eid].spec_idx].stun_immune {
                                self.enemies[eid].stun_left = self.enemies[eid].stun_left.max(3.0);
                            }
                        }
                    }
                    sr += dr;
                    sc += dc;
                }
                false
            }
            DeviceKind::BridgeRepair => {
                self.devices[di].triggered = true;
                self.devices[di].active = false;
                self.broken_woodrd.retain(|&(wr, wc)| wr != r0 || wc != c0);
                true
            }
            DeviceKind::Waterproof => {
                self.waterproof_tiles.set(r0, c0);
                for a in &mut self.allies {
                    if a.deployed && a.row == r0 && a.col == c0 && a.spec.tile_aspd_bonus < 0.0 {
                        a.spec.tile_aspd_bonus = 0.0;
                    }
                }
                false
            }
            DeviceKind::AvalancheTrig => {
                self.devices[di].triggered = true;
                self.devices[di].active = false;
                let (dr, dc) = DIR_VECS[dir as usize];
                let (pdr, pdc) = (-dc, dr);
                let mut sr = r0;
                let mut sc = c0;
                let mut hit: Vec<usize> = Vec::new();
                while sr >= 0 && sr < rows && sc >= 0 && sc < cols {
                    for po in -1..=1 {
                        let zr = sr + pdr * po;
                        let zc = sc + pdc * po;
                        if zr < 0 || zr >= rows || zc < 0 || zc >= cols {
                            continue;
                        }
                        let live_copy = self.live_eids.clone();
                        for eid in live_copy {
                            if hit.contains(&eid) {
                                continue;
                            }
                            let e = &self.enemies[eid];
                            if e.alive
                                && !e.invisible
                                && e.revive_invuln <= 0.0
                                && (e.row - zr as f64).hypot(e.col - zc as f64) <= 0.85
                            {
                                hit.push(eid);
                                let (_, tdef, tres, _, _) = self.enemy_eff_stats(eid);
                                let dmg = calc_damage(5000.0, DamageType::Physical, tdef, tres);
                                self.damage_enemy(eid, dmg, DamageType::Physical, None);
                                if !self.stage.enemy_specs[self.enemies[eid].spec_idx].stun_immune {
                                    self.enemies[eid].stun_left = self.enemies[eid].stun_left.max(10.0);
                                }
                            }
                        }
                    }
                    sr += dr;
                    sc += dc;
                }
                false
            }
            _ => false,
        }
    }

    fn find_garage_device(&self, row: i32, col: i32) -> Option<usize> {
        if row < 0 || col < 0 {
            return self.devices.iter().position(|d| d.active && d.kind == DeviceKind::Garage);
        }
        self.devices
            .iter()
            .enumerate()
            .filter(|(_, d)| d.active && d.kind == DeviceKind::Garage)
            .map(|(i, d)| (((d.row - row) as f64).hypot((d.col - col) as f64), i))
            .filter(|&(dist, _)| dist <= 2.5)
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, i)| i)
    }

    fn trigger_garage_cart(&mut self, gi: usize) {
        const DIR_VECS: [(i32, i32); 4] = [(0, 1), (1, 0), (0, -1), (-1, 0)];
        self.dp = (self.dp - 10.0).max(0.0);
        self.devices[gi].cd_left = 15.0;
        let mut cr = self.devices[gi].row;
        let mut cc = self.devices[gi].col;
        let mut cur_dir = self.devices[gi].direction.rem_euclid(4);
        let rows = self.stage.rows;
        let cols = self.stage.cols;
        let mut hit: Vec<usize> = Vec::new();
        for _ in 0..40 {
            if let Some(tg) = self
                .devices
                .iter()
                .find(|d| d.active && !d.triggered && d.kind == DeviceKind::Turngear && d.row == cr && d.col == cc)
            {
                cur_dir = tg.direction.rem_euclid(4);
            }
            let (dr, dc) = DIR_VECS[cur_dir as usize];
            let nr = cr + dr;
            let nc = cc + dc;
            if nr < 0 || nr >= rows || nc < 0 || nc >= cols {
                break;
            }
            if let Some(cl) = self.stage.cell(nr, nc) {
                if cl.is_wall || cl.is_fly_only || cl.is_hole {
                    break;
                }
            }
            cr = nr;
            cc = nc;
            let live_copy = self.live_eids.clone();
            for eid in live_copy {
                if hit.contains(&eid) {
                    continue;
                }
                let e = &self.enemies[eid];
                if e.alive
                    && !e.invisible
                    && e.revive_invuln <= 0.0
                    && self.stage.enemy_specs[e.spec_idx].motion != MotionMode::Fly
                    && (e.row - cr as f64).hypot(e.col - cc as f64) <= 0.85
                {
                    hit.push(eid);
                    self.enemies[eid].evade_left = 0.0;
                    self.damage_enemy(eid, 2000.0, DamageType::True, None);
                    if !self.stage.enemy_specs[self.enemies[eid].spec_idx].stun_immune {
                        self.enemies[eid].stun_left = self.enemies[eid].stun_left.max(4.0);
                    }
                }
            }
        }
    }

    fn arm_boom(&mut self, eid: usize, strong: bool) {
        let (eff_atk, _, _, _, _) = self.enemy_eff_stats(eid);
        let source = &mut self.enemies[eid];
        let Some(aura) = &self.stage.enemy_specs[source.spec_idx].boom_aura else { return };
        source.hp = 0.0; // Normal death bookkeeping still runs once.
        if source.silenced_left <= 0.0 {
            let scales = if strong { aura.strong } else { aura.normal };
            self.pending_booms.push((self.t + aura.delay_sec, eid, scales, eff_atk));
        }
    }

    fn find_boom_contact(
        &self,
        eid: usize,
        radius: f64,
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
    ) -> Option<(f64, f64, f64)> {
        let e = &self.enemies[eid];
        if e.invisible || e.hp <= 0.0 {
            return None;
        }
        let mut first = f64::INFINITY;
        for &uid in &self.deployed_uids {
            let a = &self.allies[uid];
            if !a.deployed
                || a.hp <= 0.0
                || a.spec.is_trap
                || a.spec.is_skadi2_seaborn
                || a.devoured_by_eid >= 0
                || a.skill_invuln_left > 0.0
            {
                continue;
            }
            if let Some((u, _, _)) = segment_circle_entry(
                x0, y0, x1, y1, a.col as f64, a.row as f64, radius,
            ) {
                first = first.min(u);
            }
        }
        if !first.is_finite() {
            return None;
        }
        // Keep the point of contact, without the offset used for blocking.
        Some((first, x0 + first * (x1 - x0), y0 + first * (y1 - y0)))
    }

    fn finish_enemy_route_end(&mut self, eid: usize) {
        let ends_at_goal = self.routes()[self.enemies[eid].route_idx].ends_at_defense_goal;
        self.enemies[eid].alive = false;
        let dev_auid = self.enemies[eid].devoured_ally_uid;
        if dev_auid >= 0 {
            self.enemies[eid].devoured_ally_uid = -1;
            let du = dev_auid as usize;
            if du < self.allies.len() && self.allies[du].devoured_by_eid == eid as i32 {
                self.allies[du].devoured_by_eid = -1;
                self.dismiss_unit(du, false, "포식자 이탈 — 강제 퇴각(재배치 쿨다운 시작)");
            }
        }
        if ends_at_goal {
            self.enemies[eid].leaked = true;
            let sp = &self.stage.enemy_specs[self.enemies[eid].spec_idx];
            if !sp.not_count_in_total {
                self.leaked += 1;
            }
            let lp_loss = sp.life_point_reduce.max(0);
            if lp_loss > 0 {
                self.life_points = (self.life_points - lp_loss).max(0);
                if self.record_events && self.events.len() < 80 {
                    let e = &self.enemies[eid];
                    self.events.push(SimEventOut {
                        time_sec: (self.t * 10.0).round() / 10.0,
                        kind: "LEAK".to_string(),
                        actor: sp.name.clone(),
                        col: e.col.round() as i32,
                        row: e.row.round() as i32,
                        detail: format!("방어선 돌파 (남은 HP {}/{})", self.life_points, self.stage.max_lp),
                    });
                }
            }
        }
    }

    fn resolve_boom_tracks(&mut self, tracks: &[(usize, f64, f64, f64, f64, bool, Option<(f64, f64, f64)>, bool)]) {
        // Resolve opposite-color pair collisions and ally contacts over the same tick by earliest `u`.
        let mut pair_hits: Vec<(f64, usize, usize)> = Vec::new();
        for (i, &(aid, asx, asy, aex, aey, a_pair, a_ally, _)) in tracks.iter().enumerate() {
            let a = &self.enemies[aid];
            if !a_pair || !a.alive || a.hp <= 0.0 || a.invisible {
                continue;
            }
            let Some(left) = &self.stage.enemy_specs[a.spec_idx].boom_aura else { continue };
            let a_max_u = a_ally.map_or(1.0, |h| h.0);
            for (j_off, &(bid, bsx, bsy, bex, bey, b_pair, b_ally, _)) in tracks[i + 1..].iter().enumerate() {
                let j = i + 1 + j_off;
                let b = &self.enemies[bid];
                let Some(right) = &self.stage.enemy_specs[b.spec_idx].boom_aura else { continue };
                if !b_pair || !b.alive || b.hp <= 0.0 || b.invisible
                    || left.prefab_key != right.prefab_key || left.yin_yang == right.yin_yang
                {
                    continue;
                }
                let max_u = a_max_u.min(b_ally.map_or(1.0, |h| h.0));
                if let Some((u, _, _)) = segment_circle_entry(
                    asx - bsx, asy - bsy, aex - bex, aey - bey, 0.0, 0.0,
                    left.pair_radius.max(right.pair_radius),
                ) {
                    if u <= max_u + 1e-9 {
                        pair_hits.push((u.min(max_u), i, j));
                    }
                }
            }
        }

        pair_hits.sort_by(|x, y| x.0.total_cmp(&y.0).then_with(|| x.1.cmp(&y.1)).then_with(|| x.2.cmp(&y.2)));
        let mut armed_u: Vec<Option<f64>> = vec![None; tracks.len()];
        for (u, i, j) in pair_hits {
            if armed_u[i].is_some_and(|t0| u > t0 + 1e-6) || armed_u[j].is_some_and(|t0| u > t0 + 1e-6) {
                continue;
            }
            for idx in [i, j] {
                if armed_u[idx].is_none() {
                    let (id, sx, sy, ex, ey, _, _, _) = tracks[idx];
                    if self.enemies[id].alive && self.enemies[id].hp > 0.0 {
                        armed_u[idx] = Some(u);
                        self.enemies[id].col = sx + u * (ex - sx);
                        self.enemies[id].row = sy + u * (ey - sy);
                        self.arm_boom(id, true);
                    }
                }
            }
        }

        for (idx, &(id, _, _, _, _, _, ally_hit, deferred_end)) in tracks.iter().enumerate() {
            if armed_u[idx].is_some() {
                continue;
            }
            if !self.enemies[id].alive || self.enemies[id].hp <= 0.0 {
                continue;
            }
            if let Some((_, hx, hy)) = ally_hit {
                self.enemies[id].col = hx;
                self.enemies[id].row = hy;
                self.arm_boom(id, false);
            } else if deferred_end {
                self.finish_enemy_route_end(id);
            }
        }
    }

    fn tick_pending_booms(&mut self) {
        if self.pending_booms.is_empty() {
            return;
        }
        for (due, eid, scales, eff_atk) in std::mem::take(&mut self.pending_booms) {
            if due > self.t + 1e-6 {
                self.pending_booms.push((due, eid, scales, eff_atk));
                continue;
            }
            let source = &self.enemies[eid];
            let spec = &self.stage.enemy_specs[source.spec_idx];
            let (col, row) = (source.col, source.row);
            let radius = spec.death_boom_radius;
            let color = spec.boom_aura.as_ref().and_then(|a| a.yin_yang);
            if self.record_frames {
                self.emit_blast(col, row, radius, true, spec.name.clone(), "circle", 0.9);
            }
            for i in 0..self.deployed_uids.len() {
                let uid = self.deployed_uids[i];
                let a = &self.allies[uid];
                if a.hp <= 0.0 || (a.col as f64 - col).hypot(a.row as f64 - row) > radius {
                    continue;
                }
                let target = self.stage.cell(a.row, a.col).and_then(|tile| tile.yin_yang);
                let scale = match (color, target) {
                    (Some(x), Some(y)) if x == y => scales[1],
                    (Some(_), Some(_)) => scales[2],
                    _ => scales[0],
                };
                self.apply_damage_to_ally(
                    uid, eff_atk * scale, DamageType::Arts, Some(eid), 0.0, 0.0, 0.0, ElemType::None, false,
                );
            }
        }
    }

    fn try_block_along_segment(
        &mut self,
        eid: usize,
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
        boom_tr: Option<&mut (usize, f64, f64, f64, f64, bool, Option<(f64, f64, f64)>, bool)>,
        tick_u_base: f64,
        tick_u_span: f64,
    ) -> bool {
        if let Some(aura) = &self.stage.enemy_specs[self.enemies[eid].spec_idx].boom_aura {
            let trig_r = aura.trigger_radius;
            if let Some((seg_u, hx_b, hy_b)) = self.find_boom_contact(eid, trig_r, x0, y0, x1, y1) {
                if let Some(tr) = boom_tr {
                    let tick_u = (tick_u_base + seg_u * tick_u_span).clamp(0.0, 1.0);
                    tr.6 = Some((tick_u, hx_b, hy_b));
                    if tick_u > 1e-9 {
                        tr.3 = tr.1 + (hx_b - tr.1) / tick_u;
                        tr.4 = tr.2 + (hy_b - tr.2) / tick_u;
                    } else {
                        tr.3 = tr.1;
                        tr.4 = tr.2;
                    }
                } else {
                    self.enemies[eid].col = hx_b;
                    self.enemies[eid].row = hy_b;
                    self.arm_boom(eid, false);
                }
                return true;
            }
        }
        let e = &self.enemies[eid];
        let esp = &self.stage.enemy_specs[e.spec_idx];
        let blk_cost = e.block_cost_override.unwrap_or(esp.block_cost);
        if esp.motion == MotionMode::Fly || e.invisible || blk_cost <= 0 {
            return false;
        }
        if esp.unblockable_on_creep {
            let (cr, cc) = enemy_tile_rc(e.row, e.col);
            if self.stage.cell(cr, cc).map_or(false, |cl| cl.is_creep) && !self.cleaned_creep.contains(cr, cc) {
                return false;
            }
        }
        let min_x = x0.min(x1);
        let max_x = x0.max(x1);
        let min_y = y0.min(y1);
        let max_y = y0.max(y1);

        let mut best: Option<(f64, f64, f64, usize)> = None;
        for &auid in &self.deployed_uids {
            let al = &self.allies[auid];
            if !al.deployed
                || al.spec.is_ranged
                || al.spec.is_trap
                || al.stun_left > 0.0
                || al.frozen_left > 0.0
                || al.doll_left > 0.0
                || al.devoured_by_eid >= 0
                || al.skill_invuln_left > 0.0
            {
                continue;
            }
            let ac = al.col as f64;
            let ar = al.row as f64;
            if max_x < ac - BLOCK_ENGAGE_RADIUS - 0.05
                || min_x > ac + BLOCK_ENGAGE_RADIUS + 0.05
                || max_y < ar - BLOCK_ENGAGE_RADIUS - 0.05
                || min_y > ar + BLOCK_ENGAGE_RADIUS + 0.05
            {
                continue;
            }
            let blk_cap = if al.block_override > 0 {
                al.block_override
            } else if al.is_skill_active() {
                al.spec.active_block
            } else {
                al.spec.base_block
            };
            let used_blk: i32 = al
                .blocked_enemy_ids
                .iter()
                .filter(|&&beid| self.enemies[beid].alive)
                .map(|&beid| {
                    let be = &self.enemies[beid];
                    let bsp = &self.stage.enemy_specs[be.spec_idx];
                    if bsp.grants_blocker_block {
                        0
                    } else {
                        be.block_cost_override.unwrap_or(bsp.block_cost).max(1)
                    }
                })
                .sum();
            let en_net_blk = if esp.grants_blocker_block { 0 } else { blk_cost };
            if blk_cap <= 0 || used_blk + en_net_blk > blk_cap {
                continue;
            }
            if let Some((u_h, hx, hy)) = segment_circle_entry(x0, y0, x1, y1, ac, ar, BLOCK_ENGAGE_RADIUS) {
                if best.map_or(true, |b| u_h < b.0) {
                    best = Some((u_h, hx, hy, auid));
                }
            }
        }

        let (_, hx, hy, blk_uid) = match best {
            Some(b) => b,
            None => return false,
        };

        self.allies[blk_uid]
            .blocked_enemy_ids
            .retain(|&beid| self.enemies[beid].alive);

        self.enemies[eid].col = hx;
        self.enemies[eid].row = hy;

        // Blink past blocker (Crownslayer)
        let blink_dist = self.stage.enemy_specs[self.enemies[eid].spec_idx].blink_dist;
        let blink_cd_spec = self.stage.enemy_specs[self.enemies[eid].spec_idx].blink_cooldown;
        if blink_dist > 0.0 && self.enemies[eid].blink_cd <= 0.0 && self.enemies[eid].silenced_left <= 0.0 {
            let routes: &[RouteSpec] = self.live_routes.as_deref().unwrap_or(&self.stage.routes);
            let e = &mut self.enemies[eid];
            e.blink_cd = (if blink_cd_spec > 0.0 { blink_cd_spec } else { 15.0 }).max(5.0);
            let mut blink_rem = blink_dist;
            let stps = &routes[e.route_idx].steps;
            while blink_rem > 1e-6 && e.step_idx + 1 < stps.len() {
                let nxt = &stps[e.step_idx + 1];
                if nxt.teleport_jump {
                    break;
                }
                let bdx = nxt.col - e.col;
                let bdy = nxt.row - e.row;
                let bseg = bdx.hypot(bdy);
                if bseg <= blink_rem + 1e-6 {
                    e.col = nxt.col;
                    e.row = nxt.row;
                    e.step_idx += 1;
                    blink_rem -= bseg;
                } else {
                    e.col += (bdx / bseg) * blink_rem;
                    e.row += (bdy / bseg) * blink_rem;
                    blink_rem = 0.0;
                }
            }
            if self.record_events && self.events.len() < 80 {
                let en_name = self.stage.enemy_specs[self.enemies[eid].spec_idx].name.clone();
                let blk_label = self.allies[blk_uid].spec.label.clone();
                let blk_col = self.allies[blk_uid].col;
                let blk_row = self.allies[blk_uid].row;
                self.events.push(SimEventOut {
                    time_sec: (self.t * 10.0).round() / 10.0,
                    kind: "BLINK".to_string(),
                    actor: en_name,
                    col: blk_col,
                    row: blk_row,
                    detail: format!("{blk_label} 저지 돌파 (점멸)"),
                });
            }
            return true;
        }

        // Devour first blocker (Sarkaz Rot Eater `enemy_1271_nhkodo`)
        let can_devour = self.stage.enemy_specs[self.enemies[eid].spec_idx].can_devour_blocker;
        if can_devour && !self.enemies[eid].devoured_once && self.enemies[eid].silenced_left <= 0.0 {
            self.enemies[eid].devoured_once = true;
            self.enemies[eid].devoured_ally_uid = blk_uid as i32;
            self.enemies[eid].charge_time = 0.0;
            self.allies[blk_uid].devoured_by_eid = eid as i32;
            let rel_ids: Vec<usize> = self.allies[blk_uid].blocked_enemy_ids.drain(..).collect();
            for beid in rel_ids {
                if self.enemies[beid].blocked_by_uid == blk_uid as i32 {
                    self.enemies[beid].blocked_by_uid = -1;
                }
            }
            return true;
        }

        // Charge impact (Sarkaz Lancer)
        let charge_scale = self.stage.enemy_specs[self.enemies[eid].spec_idx].charge_atk_scale;
        if self.enemies[eid].charge_time >= 1.5 && charge_scale > 1.0 {
            let (c_atk, _, _, _, _) = self.enemy_eff_stats(eid);
            let sp = &self.stage.enemy_specs[self.enemies[eid].spec_idx];
            let c_dt = if sp.deals_true_damage {
                DamageType::True
            } else if sp.deals_arts {
                DamageType::Arts
            } else {
                DamageType::Physical
            };
            self.apply_damage_to_ally(blk_uid, c_atk * charge_scale, c_dt, Some(eid), 0.0, 0.0, 0.0, ElemType::None, false);
        }
        self.enemies[eid].charge_time = 0.0;
        self.allies[blk_uid].blocked_enemy_ids.push(eid);
        self.enemies[eid].blocked_by_uid = blk_uid as i32;
        true
    }

    fn tick_enemies_move_and_block(&mut self, dt: f64, rows: i32, cols: i32) {
        let live_copy = self.live_eids.clone();
        let dep_copy = self.deployed_uids.clone();

        let mut boom_tracks: Vec<(usize, f64, f64, f64, f64, bool, Option<(f64, f64, f64)>, bool)> = Vec::new();
        for eid in live_copy {
            let boom_idx: Option<usize> = {
                let e = &self.enemies[eid];
                let sp = &self.stage.enemy_specs[e.spec_idx];
                if let Some(aura) = &sp.boom_aura {
                    if !e.invisible && e.revive_invuln <= 0.0 {
                        let can_pair = aura.pair_radius > 0.0
                            && aura.yin_yang.is_some()
                            && sp.motion == MotionMode::Fly;
                        boom_tracks.push((eid, e.col, e.row, e.col, e.row, can_pair, None, false));
                        Some(boom_tracks.len() - 1)
                    } else {
                        None
                    }
                } else {
                    None
                }
            };
            // Tick timers
            let mut dot_ticks: Vec<f64> = Vec::new();
            let mut necrosis_tick = false;
            let mut drown_dmg_tick = 0.0;
            let high_tide_now = self.has_tide_controller && ((self.t % 60.0) >= 35.0);
            {
                let e = &mut self.enemies[eid];
                if e.silenced_left > 0.0 { e.silenced_left = (e.silenced_left - dt).max(0.0); }
                if e.slow_left > 0.0 {
                    e.slow_left = (e.slow_left - dt).max(0.0);
                    if e.slow_left <= 0.0 {
                        e.slow_pct = 0.0;
                    }
                }
                if e.stun_left > 0.0 { e.stun_left = (e.stun_left - dt).max(0.0); }
                if e.bind_left > 0.0 { e.bind_left = (e.bind_left - dt).max(0.0); }
                if e.sluggish_left > 0.0 { e.sluggish_left = (e.sluggish_left - dt).max(0.0); }
                if e.cold_left > 0.0 { e.cold_left = (e.cold_left - dt).max(0.0); }
                if e.frozen_left > 0.0 { e.frozen_left = (e.frozen_left - dt).max(0.0); }
                if e.levitate_left > 0.0 { e.levitate_left = (e.levitate_left - dt).max(0.0); }
                if e.sleep_left > 0.0 { e.sleep_left = (e.sleep_left - dt).max(0.0); }
                if e.dormant_left > 0.0 {
                    e.dormant_left = (e.dormant_left - dt).max(0.0);
                    if e.dormant_left <= 1e-6 {
                        e.dormant_awake = true;
                    }
                }
                if e.evade_left > 0.0 {
                    e.evade_left = (e.evade_left - dt).max(0.0);
                }
                let sp_dw = &self.stage.enemy_specs[e.spec_idx];
                if sp_dw.drown_dps > 0.0 && e.revive_invuln <= 0.0 && sp_dw.motion != MotionMode::Fly {
                    let (dr_r, dr_c) = enemy_tile_rc(e.row, e.col);
                    let on_dw = self.stage.cell(dr_r, dr_c).map_or(false, |cl| cl.is_deepwater);
                    if on_dw || high_tide_now {
                        drown_dmg_tick = sp_dw.drown_dps * dt;
                    }
                }
                if e.fear_left > 0.0 { e.fear_left = (e.fear_left - dt).max(0.0); }
                if e.shred_left > 0.0 {
                    e.shred_left = (e.shred_left - dt).max(0.0);
                    if e.shred_left <= 0.0 {
                        e.def_shred_flat = 0.0;
                        e.def_shred_pct = 0.0;
                        e.res_shred_flat = 0.0;
                        e.res_shred_pct = 0.0;
                    }
                }
                if e.fragile_left > 0.0 {
                    e.fragile_left = (e.fragile_left - dt).max(0.0);
                    if e.fragile_left <= 0.0 {
                        e.fragile_pct = 0.0;
                        e.arts_fragile_pct = 0.0;
                    }
                }
                if e.burn_res_debuff_left > 0.0 {
                    e.burn_res_debuff_left = (e.burn_res_debuff_left - dt).max(0.0);
                }
                if !e.dot_sources.is_empty() && e.revive_invuln <= 0.0 {
                    for entry in &mut e.dot_sources {
                        entry.2 = (entry.2 - dt).max(0.0);
                        if entry.1 > 0.0 {
                            dot_ticks.push(entry.1 * dt);
                        }
                    }
                    e.dot_sources.retain(|entry| entry.2 > 0.0);
                    e.dot_dps = e.dot_sources.iter().map(|entry| entry.1).sum();
                    e.dot_left = e.dot_sources.iter().map(|entry| entry.2).fold(0.0_f64, f64::max);
                } else if e.dot_left > 0.0 && e.revive_invuln <= 0.0 {
                    e.dot_left = (e.dot_left - dt).max(0.0);
                    if e.dot_dps > 0.0 {
                        dot_ticks.push(e.dot_dps * dt);
                    }
                    if e.dot_left <= 0.0 {
                        e.dot_dps = 0.0;
                    }
                }
                if e.necrosis_left > 0.0 && e.revive_invuln <= 0.0 {
                    e.necrosis_left = (e.necrosis_left - dt).max(0.0);
                    necrosis_tick = true;
                }
                if e.blink_cd > 0.0 { e.blink_cd = (e.blink_cd - dt).max(0.0); }
                if e.stun_cd > 0.0 { e.stun_cd = (e.stun_cd - dt).max(0.0); }
                let sp = &self.stage.enemy_specs[e.spec_idx];
                if sp.enemy_shield_cooldown > 0.0 && e.shield_stacks < sp.enemy_shield_stacks {
                    e.shield_refresh_cd = (e.shield_refresh_cd - dt).max(0.0);
                    if e.shield_refresh_cd <= 0.0 {
                        e.shield_stacks = sp.enemy_shield_stacks;
                        e.shield_refresh_cd = sp.enemy_shield_cooldown;
                    }
                }
                if e.move_true_dmg_left > 0.0 {
                    e.move_true_dmg_left = (e.move_true_dmg_left - dt).max(0.0);
                    if e.move_true_dmg_left <= 0.0 {
                        e.move_true_dmg_per_tile = 0.0;
                    }
                }
            }
            if !dot_ticks.is_empty() {
                let (_, _, e_res, _, _) = self.enemy_eff_stats(eid);
                for dt_raw in dot_ticks {
                    let dd = calc_damage(dt_raw, DamageType::Arts, 0.0, e_res);
                    self.apply_enemy_hp_loss(eid, dd, dt, true);
                }
            }
            if necrosis_tick {
                self.apply_enemy_hp_loss(eid, 800.0 * dt, dt, true);
            }
            if drown_dmg_tick > 0.0 {
                self.apply_enemy_hp_loss(eid, drown_dmg_tick, dt, true);
            }

            // Reviving invulnerable phase (e.g. Patriot Phase 1->2 burning aura!)
            if self.enemies[eid].revive_invuln > 0.0 {
                self.enemies[eid].revive_invuln = (self.enemies[eid].revive_invuln - dt).max(0.0);
                let sp = &self.stage.enemy_specs[self.enemies[eid].spec_idx];
                if sp.aura_active_during_revive && sp.aura_dps > 0.0 && sp.aura_radius > 0.0 {
                    let a_rad = sp.aura_radius + 0.25;
                    let a_dps = sp.aura_dps * dt;
                    let a_dt = if sp.deals_true_damage { DamageType::True } else { DamageType::Arts };
                    let ec = self.enemies[eid].col;
                    let er = self.enemies[eid].row;
                    for &auid in &dep_copy {
                        if !self.allies[auid].spec.is_trap
                            && (self.allies[auid].col as f64 - ec).hypot(self.allies[auid].row as f64 - er) <= a_rad
                        {
                            self.apply_damage_to_ally(auid, a_dps, a_dt, Some(eid), 0.0, 0.0, 0.0, ElemType::None, true);
                        }
                    }
                }
                let e = &mut self.enemies[eid];
                if e.revive_invuln_total > 0.0 {
                    let prog = 1.0 - (e.revive_invuln / e.revive_invuln_total);
                    e.hp = (e.max_hp * prog).clamp(1.0, e.max_hp);
                }
                if e.revive_invuln <= 0.0 {
                    e.hp = e.max_hp;
                }
                continue;
            }

            // Passive enemy HP regen or self-drain (Possessed soldiers/throwers, Bloodwitches)
            {
                let e = &mut self.enemies[eid];
                let regen = self.stage.enemy_specs[e.spec_idx].hp_recovery_per_sec;
                if regen > 0.0 && e.hp < e.max_hp {
                    e.hp = (e.hp + regen * dt).min(e.max_hp);
                } else if regen < 0.0 && !e.invisible {
                    e.hp += regen * dt;
                }
            }

            // Periodic enemy aura DPS
            let aura_on = {
                let e = &self.enemies[eid];
                let sp = &self.stage.enemy_specs[e.spec_idx];
                sp.aura_dps > 0.0
                    && sp.aura_radius > 0.0
                    && !e.invisible
                    && e.silenced_left <= 0.0
                    && (!sp.has_phase_revive || e.revived_once || sp.phase1_def_bonus <= 0.0)
            };
            if aura_on {
                let sp = &self.stage.enemy_specs[self.enemies[eid].spec_idx];
                let a_rad = sp.aura_radius + 0.25;
                let a_dps = sp.aura_dps * dt;
                let a_dt = if sp.deals_true_damage { DamageType::True } else { DamageType::Arts };
                let ec = self.enemies[eid].col;
                let er = self.enemies[eid].row;
                for &auid in &dep_copy {
                    if !self.allies[auid].spec.is_trap
                        && (self.allies[auid].col as f64 - ec).hypot(self.allies[auid].row as f64 - er) <= a_rad
                    {
                        self.apply_damage_to_ally(auid, a_dps, a_dt, Some(eid), 0.0, 0.0, 0.0, ElemType::None, true);
                    }
                }
            }

            // Release dead/undeployed blocker
            if self.enemies[eid].blocked_by_uid >= 0 {
                let bu = self.enemies[eid].blocked_by_uid as usize;
                if !self.allies[bu].deployed {
                    self.enemies[eid].blocked_by_uid = -1;
                }
            }

            // Trap triggers on current tile
            let (er_t, ec_t) = enemy_tile_rc(self.enemies[eid].row, self.enemies[eid].col);
            if self.stage.enemy_specs[self.enemies[eid].spec_idx].motion != MotionMode::Fly && !self.enemies[eid].invisible {
                for &auid in &dep_copy {
                    if self.allies[auid].spec.is_trap
                        && self.allies[auid].deployed
                        && self.allies[auid].row == er_t
                        && self.allies[auid].col == ec_t
                    {
                        if self.allies[auid].is_auto_spawned {
                            let t_atk = self.allies[auid].spec.base_atk;
                            let t_dt = self.allies[auid].spec.damage_type;
                            let t_stun = self.allies[auid].auto_trap_stun_sec;
                            let t_slug = self.allies[auid].auto_trap_sluggish_sec;
                            let tr_c = self.allies[auid].col as f64;
                            let tr_r = self.allies[auid].row as f64;
                            let live_tr = self.live_eids.clone();
                            for te in live_tr {
                                let em = &self.enemies[te];
                                if em.alive && !em.invisible && em.revive_invuln <= 0.0 && (em.col - tr_c).hypot(em.row - tr_r) <= 1.35 {
                                    let (_, ed_tr, er_tr, _, _) = self.enemy_eff_stats(te);
                                    let dmg_tr = calc_damage(t_atk, t_dt, ed_tr, er_tr);
                                    self.damage_enemy(te, dmg_tr, t_dt, None);
                                    if t_stun > 0.0 && !self.stage.enemy_specs[self.enemies[te].spec_idx].stun_immune {
                                        self.enemies[te].stun_left = self.enemies[te].stun_left.max(t_stun);
                                    }
                                    if t_slug > 0.0 {
                                        self.enemies[te].sluggish_left = self.enemies[te].sluggish_left.max(t_slug);
                                    }
                                }
                            }
                            self.allies[auid].deployed = false;
                            self.allies[auid].permanently_retired = true;
                        } else {
                            let (_, e_def_t, e_res_t, _, _) = self.enemy_eff_stats(eid);
                            let t_atk = self.allies[auid].spec.base_atk;
                            let t_dt = self.allies[auid].spec.damage_type;
                            let dmg = calc_damage(t_atk, t_dt, e_def_t, e_res_t);
                            self.damage_enemy(eid, dmg, t_dt, None);
                            self.enemies[eid].slow_left = self.enemies[eid].slow_left.max(3.0);
                            self.allies[auid].deployed = false;
                            self.allies[auid].cooldown_left = self.allies[auid].spec.respawn_time.max(1.0);
                        }
                        break;
                    }
                }
            }

            // 2D Shift / Unbalance sliding physics
            if self.enemies[eid].unbalance_left > 0.0 {
                let spd_sh = self.enemies[eid].shift_vx.hypot(self.enemies[eid].shift_vy);
                let n_sub = (((spd_sh * dt).max(0.01) / 0.12).ceil() as usize).max(1);
                let sub_dt = dt / (n_sub as f64);
                let mut fell_in_pit = false;
                for sub_i in 0..n_sub {
                    let (prev_c_s, prev_r_s, nx_s, ny_s, step_len, cur_spd, new_spd, is_pull) = {
                        let e = &mut self.enemies[eid];
                        let cur_spd = e.shift_vx.hypot(e.shift_vy);
                        if cur_spd <= 1e-4 {
                            e.unbalance_left = 0.0;
                            break;
                        }
                        let (step_len, new_spd) = if e.shift_is_pull {
                            if e.shift_rem_dist <= 1e-4 {
                                e.shift_vx = 0.0;
                                e.shift_vy = 0.0;
                                e.unbalance_left = 0.0;
                                break;
                            }
                            let sl = (cur_spd * sub_dt).min(e.shift_rem_dist);
                            e.shift_rem_dist = (e.shift_rem_dist - sl).max(0.0);
                            (sl, cur_spd)
                        } else {
                            let ns = (cur_spd - SHIFT_FRICTION_ACCEL * sub_dt).max(0.0);
                            (0.5 * (cur_spd + ns) * sub_dt, ns)
                        };
                        let nx_s = e.col + (e.shift_vx / cur_spd) * step_len;
                        let ny_s = e.row + (e.shift_vy / cur_spd) * step_len;
                        (e.col, e.row, nx_s, ny_s, step_len, cur_spd, new_spd, e.shift_is_pull)
                    };
                    if nx_s < -0.45 || nx_s > (cols as f64) - 0.55 || ny_s < -0.45 || ny_s > (rows as f64) - 0.55 {
                        let e = &mut self.enemies[eid];
                        e.shift_vx = 0.0;
                        e.shift_vy = 0.0;
                        e.unbalance_left = 0.0;
                        break;
                    }
                    let nr_s = ny_s.round() as i32;
                    let nc_s = nx_s.round() as i32;
                    if self.stage.is_hole(nr_s, nc_s) {
                        let src_uid = {
                            let e = &mut self.enemies[eid];
                            e.col = nx_s;
                            e.row = ny_s;
                            e.hp = 0.0;
                            e.pit_killed = true;
                            e.unbalance_left = 0.0;
                            e.shift_vx = 0.0;
                            e.shift_vy = 0.0;
                            e.shift_source_uid
                        };
                        if self.record_events && self.events.len() < 80 {
                            let sp_name = self.stage.enemy_specs[self.enemies[eid].spec_idx].name.clone();
                            let actor = if src_uid >= 0 && (src_uid as usize) < self.allies.len() {
                                self.allies[src_uid as usize].spec.label.clone()
                            } else {
                                sp_name.clone()
                            };
                            let mode_kr = if is_pull { "끌어당기기" } else { "밀치기" };
                            self.events.push(SimEventOut {
                                time_sec: (self.t * 10.0).round() / 10.0,
                                kind: "PIT_KILL".to_string(),
                                actor,
                                col: nc_s,
                                row: nr_s,
                                detail: format!("{sp_name} 강제이동 구멍 낙사 ({mode_kr})"),
                            });
                        }
                        fell_in_pit = true;
                        break;
                    }
                    if self.stage.is_shift_wall(nr_s, nc_s) {
                        let e = &mut self.enemies[eid];
                        e.shift_vx = 0.0;
                        e.shift_vy = 0.0;
                        e.unbalance_left = 0.0;
                        if e.shift_wall_stun_sec > 0.0 && !self.stage.enemy_specs[e.spec_idx].stun_immune {
                            e.stun_left = e.stun_left.max(e.shift_wall_stun_sec);
                            e.shift_wall_stun_sec = 0.0;
                        }
                        break;
                    }
                    if let Some(bi) = boom_idx {
                        if let Some(aura) = &self.stage.enemy_specs[self.enemies[eid].spec_idx].boom_aura {
                            let trig_r = aura.trigger_radius;
                            if let Some((seg_u, hx_s, hy_s)) = self.find_boom_contact(eid, trig_r, prev_c_s, prev_r_s, nx_s, ny_s) {
                                let tick_u = ((sub_i as f64 + seg_u) / (n_sub as f64)).clamp(0.0, 1.0);
                                let tr = &mut boom_tracks[bi];
                                tr.6 = Some((tick_u, hx_s, hy_s));
                                if tick_u > 1e-9 {
                                    tr.3 = tr.1 + (hx_s - tr.1) / tick_u;
                                    tr.4 = tr.2 + (hy_s - tr.2) / tick_u;
                                } else {
                                    tr.3 = tr.1;
                                    tr.4 = tr.2;
                                }
                                let e = &mut self.enemies[eid];
                                e.shift_vx = 0.0;
                                e.shift_vy = 0.0;
                                e.unbalance_left = 0.0;
                                break;
                            }
                        }
                    }
                    let move_dmg = {
                        let e = &mut self.enemies[eid];
                        e.col = nx_s;
                        e.row = ny_s;
                        if e.move_true_dmg_left > 0.0 && e.move_true_dmg_per_tile > 0.0 && e.revive_invuln <= 0.0 {
                            step_len * e.move_true_dmg_per_tile
                        } else {
                            0.0
                        }
                    };
                    if move_dmg > 0.0 {
                        self.apply_enemy_hp_loss(eid, move_dmg, step_len, true);
                        if self.enemies[eid].hp <= 0.0 {
                            self.enemies[eid].unbalance_left = 0.0;
                            break;
                        }
                    }
                    if !is_pull {
                        let e = &mut self.enemies[eid];
                        if new_spd <= 0.10 {
                            e.shift_vx = 0.0;
                            e.shift_vy = 0.0;
                            e.unbalance_left = 0.0;
                            break;
                        }
                        let sc = new_spd / cur_spd;
                        e.shift_vx *= sc;
                        e.shift_vy *= sc;
                    }
                }
                if let Some(bi) = boom_idx {
                    if boom_tracks[bi].6.is_none() {
                        boom_tracks[bi].3 = self.enemies[eid].col;
                        boom_tracks[bi].4 = self.enemies[eid].row;
                    }
                }
                if !fell_in_pit {
                    self.enemies[eid].unbalance_left = (self.enemies[eid].unbalance_left - dt).max(0.0);
                    if self.enemies[eid].unbalance_left <= 1e-6 {
                        self.enemies[eid].shift_vx = 0.0;
                        self.enemies[eid].shift_vy = 0.0;
                        self.enemies[eid].shift_wall_stun_sec = 0.0;
                        self.reanchor_enemy_route_step(eid);
                    }
                }
                continue;
            }

            if self.enemies[eid].blocked_by_uid >= 0 {
                continue;
            }

            let (c0, r0) = (self.enemies[eid].col, self.enemies[eid].row);
            if self.try_block_along_segment(
                eid,
                c0,
                r0,
                c0,
                r0,
                boom_idx.map(|bi| &mut boom_tracks[bi]),
                0.0,
                0.0,
            ) {
                continue;
            }

            // Immobilized by CC
            {
                let e = &mut self.enemies[eid];
                if e.stun_left > 0.0
                    || e.bind_left > 0.0
                    || e.frozen_left > 0.0
                    || e.levitate_left > 0.0
                    || e.sleep_left > 0.0
                    || e.fear_left > 0.0
                    || e.dormant_left > 0.0
                    || (self.stage.enemy_specs[e.spec_idx].camera_zone_freezes
                        && self.has_camera_dev
                        && {
                            let (cr_z, cc_z) = enemy_tile_rc(e.row, e.col);
                            self.camera_zone.contains(cr_z, cc_z)
                        })
                {
                    e.charge_time = 0.0;
                    continue;
                }
                if e.firing_halt_left > 0.0 {
                    e.firing_halt_left = (e.firing_halt_left - dt).max(0.0);
                    continue;
                }
                if e.wait_until_play_time > 0.0 {
                    if self.t < e.wait_until_play_time - 1e-6 {
                        continue;
                    }
                    e.wait_until_play_time = 0.0;
                    if e.wait_left <= 0.0 && !self.stage.enemy_specs[e.spec_idx].is_untargetable {
                        e.invisible = false;
                    }
                }
                if e.wait_left > 0.0 {
                    e.wait_left = (e.wait_left - dt).max(0.0);
                    if e.wait_left <= 0.0 && !self.stage.enemy_specs[e.spec_idx].is_untargetable {
                        e.invisible = false;
                    }
                    continue;
                }
            }

            let (_, _, _, _, eff_move_spd) = self.enemy_eff_stats(eid);
            let charge_spd = {
                let e = &mut self.enemies[eid];
                let ch_b = self.stage.enemy_specs[e.spec_idx].charge_speed_bonus;
                if ch_b > 0.0 && e.silenced_left <= 0.0 {
                    e.charge_time = (e.charge_time + dt).min(6.0);
                    ch_b * 0.5 * (e.charge_time / 4.0).min(1.0)
                } else {
                    0.0
                }
            };
            let mut spd_mult = if self.enemies[eid].sluggish_left > 0.0 {
                0.20
            } else if self.enemies[eid].slow_left > 0.0 {
                let sp = self.enemies[eid].slow_pct;
                (1.0 - if sp > 0.0 { sp } else { 0.45 }).max(0.10)
            } else {
                1.0
            };
            let (er_s, ec_s) = enemy_tile_rc(self.enemies[eid].row, self.enemies[eid].col);
            let rt_idx = self.enemies[eid].route_idx;
            let is_walk_e = self.routes()[rt_idx].motion == MotionMode::Walk;
            if let Some(cl_s) = self.stage.cell(er_s, ec_s) {
                if cl_s.is_ice {
                    spd_mult *= 1.50;
                } else if is_walk_e && cl_s.tile_slow_pct > 0.0 {
                    spd_mult *= (1.0 - cl_s.tile_slow_pct).max(0.20);
                }
                if is_walk_e && cl_s.quicksand_sink_sec > 0.0 {
                    let is_boss = self.stage.enemy_specs[self.enemies[eid].spec_idx].level_type == LevelType::Boss;
                    if !is_boss {
                        self.enemies[eid].quicksand_sec += dt;
                        if self.enemies[eid].quicksand_sec >= cl_s.quicksand_sink_sec {
                            self.enemies[eid].hp = 0.0;
                            self.enemies[eid].pit_killed = true;
                            continue;
                        }
                    }
                } else if self.enemies[eid].quicksand_sec > 0.0 {
                    self.enemies[eid].quicksand_sec = (self.enemies[eid].quicksand_sec - dt * 2.0).max(0.0);
                }
            }
            let n_steps = self.routes()[rt_idx].steps.len();
            if self.gravity_dir >= 0
                && self.routes()[rt_idx].motion == MotionMode::Walk
                && self.enemies[eid].step_idx + 1 < n_steps
            {
                let nxt_g = &self.routes()[rt_idx].steps[self.enemies[eid].step_idx + 1];
                if !nxt_g.teleport_jump {
                    let gdx = nxt_g.col - self.enemies[eid].col;
                    let gdy = nxt_g.row - self.enemies[eid].row;
                    let gd = gdx.hypot(gdy);
                    if gd > 1e-6 {
                        const GRAV_VECS: [(f64, f64); 4] = [(0.0, 1.0), (1.0, 0.0), (0.0, -1.0), (-1.0, 0.0)];
                        let (gdr, gdc) = GRAV_VECS[(self.gravity_dir.rem_euclid(4)) as usize];
                        let dot = (gdy * gdr + gdx * gdc) / gd;
                        if dot > 0.3 {
                            spd_mult *= 1.50;
                        } else if dot < -0.3 {
                            spd_mult *= 0.50;
                        }
                    }
                }
            }
            let speed = ((eff_move_spd * 0.5).max(0.08) + charge_spd) * spd_mult;
            let move_total = speed * dt;
            let mut move_rem = move_total;

            while move_rem > 1e-6 && self.enemies[eid].step_idx + 1 < n_steps {
                let nxt = self.routes()[rt_idx].steps[self.enemies[eid].step_idx + 1].clone();
                if nxt.teleport_jump {
                    let e = &mut self.enemies[eid];
                    e.col = nxt.col;
                    e.row = nxt.row;
                    e.step_idx += 1;
                    e.wait_left = nxt.wait_sec;
                    e.wait_until_play_time = nxt.wait_until_play_time;
                    e.invisible = self.stage.enemy_specs[e.spec_idx].is_untargetable
                        || nxt.wait_sec > 0.0
                        || nxt.wait_until_play_time > self.t;
                    if let Some(bi) = boom_idx {
                        boom_tracks[bi].1 = e.col;
                        boom_tracks[bi].2 = e.row;
                        boom_tracks[bi].3 = e.col;
                        boom_tracks[bi].4 = e.row;
                    }
                    break;
                }
                let prev_c = self.enemies[eid].col;
                let prev_r = self.enemies[eid].row;
                let dx = nxt.col - prev_c;
                let dy = nxt.row - prev_r;
                let seg_d = dx.hypot(dy);
                let (cand_c, cand_r, reached_nxt, consumed) = if seg_d <= move_rem + 1e-6 {
                    (nxt.col, nxt.row, true, seg_d)
                } else {
                    (prev_c + (dx / seg_d) * move_rem, prev_r + (dy / seg_d) * move_rem, false, move_rem)
                };

                let u_base = if move_total > 1e-9 { (move_total - move_rem) / move_total } else { 0.0 };
                let u_span = if move_total > 1e-9 { consumed / move_total } else { 0.0 };
                if self.try_block_along_segment(
                    eid,
                    prev_c,
                    prev_r,
                    cand_c,
                    cand_r,
                    boom_idx.map(|bi| &mut boom_tracks[bi]),
                    u_base,
                    u_span,
                ) {
                    break;
                }

                let move_dmg = {
                    let e = &mut self.enemies[eid];
                    e.col = cand_c;
                    e.row = cand_r;
                    if e.move_true_dmg_left > 0.0 && e.move_true_dmg_per_tile > 0.0 && e.revive_invuln <= 0.0 {
                        consumed * e.move_true_dmg_per_tile
                    } else {
                        0.0
                    }
                };
                if move_dmg > 0.0 {
                    self.apply_enemy_hp_loss(eid, move_dmg, consumed, true);
                }
                move_rem = (move_rem - consumed).max(0.0);
                if reached_nxt {
                    let e = &mut self.enemies[eid];
                    e.step_idx += 1;
                    if nxt.wait_sec > 0.0 || nxt.wait_until_play_time > self.t {
                        e.wait_left = nxt.wait_sec;
                        e.wait_until_play_time = nxt.wait_until_play_time;
                        break;
                    }
                }
            }

            if let Some(bi) = boom_idx {
                if boom_tracks[bi].6.is_none() {
                    boom_tracks[bi].3 = self.enemies[eid].col;
                    boom_tracks[bi].4 = self.enemies[eid].row;
                }
            }

            // Reached route end? Only deduct LP / LEAK if route ends at a defense goal (`tile_end`)!
            let reached_end = {
                let e = &self.enemies[eid];
                e.step_idx + 1 >= n_steps
                    && e.wait_left <= 0.0
                    && e.wait_until_play_time <= self.t
                    && e.blocked_by_uid < 0
            };
            if reached_end {
                if let Some(bi) = boom_idx {
                    boom_tracks[bi].7 = true;
                } else {
                    self.finish_enemy_route_end(eid);
                }
            }
        }
        if !boom_tracks.is_empty() {
            self.resolve_boom_tracks(&boom_tracks);
        }
    }

    fn tick_ally_attacks_and_heals(&mut self, dt: f64) {
        let dep_copy = self.deployed_uids.clone();
        let w_red_global = if dep_copy
            .iter()
            .any(|&u| self.allies[u].spec.shift_global_weightless && self.allies[u].is_skill_active())
        {
            1
        } else {
            0
        };

        for &uid in &dep_copy {
            if !self.allies[uid].deployed
                || self.allies[uid].spec.is_trap
                || self.allies[uid].spec.is_bard
                || self.allies[uid].doll_left > 0.0
                || self.allies[uid].devoured_by_eid >= 0
            {
                continue;
            }
            self.allies[uid].atk_cd = (self.allies[uid].atk_cd - dt).max(0.0);
            if self.allies[uid].atk_cd > 1e-6 {
                continue;
            }
            let sk_on = self.allies[uid].is_skill_active();
            {
                let a = &self.allies[uid];
                if (a.spec.is_liberator || a.spec.is_phalanx) && !sk_on {
                    continue;
                }
                if a.stun_left > 0.0
                    || a.frozen_left > 0.0
                    || a.bind_left > 0.0
                    || a.skill_invuln_left > 0.0
                    || (sk_on && a.spec.skill_stops_attacking)
                {
                    continue;
                }
            }

            let ps_trigger = self.allies[uid].spec.is_power_strike
                && !(self.allies[uid].spec.is_hybrid_heal
                    && self.allies[uid].spec.active_damage_type == DamageType::Heal)
                && self.allies[uid].spec.sp_cost > 0.0
                && self.allies[uid].sp >= self.allies[uid].spec.sp_cost;
            let evolved_ps = self.allies[uid].spec.skill_evolve_cast_cnt > 0
                && self.allies[uid].skill_cast_count >= self.allies[uid].spec.skill_evolve_cast_cnt;
            let use_active = sk_on || ps_trigger;

            let prof_bonus = self.compute_prof_atk_bonus(&self.allies[uid].spec.profession);
            let (mut cur_atk, mut cur_bat, mut cur_targets, mut cur_dmg_t) = {
                let a = &self.allies[uid];
                let eff_act_atk = if a.infinite_on && a.spec.second_cast_atk > 0.0 {
                    a.spec.second_cast_atk
                } else {
                    a.spec.active_atk
                };
                let flat_add = (a.kill_stat_stacks as f64) * a.spec.on_kill_atk_flat + a.abyssal_bonus_atk_flat;
                let base_live_atk = if flat_add > 0.0 {
                    let scale = if use_active {
                        eff_act_atk / a.spec.base_atk.max(1.0)
                    } else {
                        1.0
                    };
                    (a.spec.base_atk + flat_add) * scale
                } else if use_active {
                    eff_act_atk
                } else {
                    a.spec.base_atk
                };
                let mut atk = base_live_atk * a.spec.talent_crit_mult * a.spec.tile_atk_mult;
                if self.has_carnival_env && self.t >= 20.0 {
                    let mut fw_b = 0.0_f64;
                    for fd in &self.devices {
                        if fd.active && !fd.triggered && fd.kind == DeviceKind::Fireworks
                            && ((a.row - fd.row) as f64).hypot((a.col - fd.col) as f64) <= 1.6
                        {
                            fw_b += 0.50;
                        }
                    }
                    if fw_b > 0.0 {
                        atk *= 1.0 + fw_b;
                    }
                }
                if a.spec.is_liberator && use_active {
                    let full_lib = 1.0 + 2.0 * a.spec.liberator_skill_trait_mult;
                    let cur_lib = 1.0 + 2.0 * a.liberator_charge * a.spec.liberator_skill_trait_mult;
                    atk *= cur_lib / full_lib;
                }
                if a.time_stacks > 0 && a.spec.time_stack_atk_pct > 0.0 {
                    atk *= 1.0 + (a.time_stacks as f64) * a.spec.time_stack_atk_pct;
                }
                if prof_bonus > 0.0 {
                    atk *= 1.0 + prof_bonus;
                }
                atk += self.buffs.insp_atk[uid];
                if a.necrosis_left > 0.0 {
                    atk *= 0.50;
                }
                let eff_act_bat = if a.infinite_on && a.spec.second_cast_bat > 0.0 {
                    a.spec.second_cast_bat
                } else {
                    a.spec.active_bat
                };
                let mut bat = if use_active { eff_act_bat } else { a.spec.base_bat };
                let mut dyn_aspd = a.spec.tile_aspd_bonus;
                if a.spec.berserk_max_aspd > 0.0 {
                    let hp_r = (a.hp / a.max_hp.max(1.0)).clamp(a.spec.berserk_min_hp_ratio, 1.0);
                    let span = (1.0 - a.spec.berserk_min_hp_ratio).max(0.05);
                    dyn_aspd += a.spec.berserk_max_aspd * ((1.0 - hp_r) / span);
                }
                if a.kill_aspd_stacks > 0 && a.spec.on_kill_aspd_step > 0.0 {
                    dyn_aspd += (a.kill_aspd_stacks as f64) * a.spec.on_kill_aspd_step;
                }
                if a.revived_second_life && a.spec.talent_revive_aspd > 0.0 {
                    dyn_aspd += a.spec.talent_revive_aspd;
                }
                if a.cold_left > 0.0 {
                    dyn_aspd -= 30.0;
                }
                if a.aspd_debuff_left > 0.0 && a.aspd_debuff < 0.0 {
                    dyn_aspd += a.aspd_debuff;
                }
                if dyn_aspd.abs() > 1e-6 {
                    bat = (bat / (1.0 + dyn_aspd / 100.0).max(0.20)).max(0.20);
                }
                let targets = if a.targets_override > 0 {
                    a.targets_override
                } else if use_active {
                    a.spec.active_targets
                } else {
                    a.spec.base_targets
                };
                let dmg_t = if use_active {
                    a.spec.active_damage_type
                } else {
                    a.spec.damage_type
                };
                (atk * a.atk_mult_override, bat, targets, dmg_t)
            };

            // Token / Mon3tr / Ling Dragon synergy
            if self.allies[uid].spec.is_token && self.allies[uid].spec.owner_uid >= 0 {
                let ouid = self.allies[uid].spec.owner_uid as usize;
                if self.allies[ouid].deployed && self.allies[ouid].is_skill_active() {
                    if self.allies[uid].spec.is_mon3tr {
                        match self.allies[ouid].spec.skill_slot {
                            3 => {
                                cur_atk *= 2.90;
                                cur_dmg_t = DamageType::True;
                            }
                            2 => {
                                cur_atk *= 1.75;
                                cur_bat = (cur_bat / 2.0).max(0.25);
                                cur_targets = cur_targets.max(3);
                            }
                            _ => cur_atk *= 1.25,
                        }
                    } else if self.allies[uid].spec.is_ling_dragon {
                        match self.allies[ouid].spec.skill_slot {
                            3 => {
                                cur_atk *= 2.0;
                                cur_dmg_t = DamageType::Arts;
                            }
                            2 => {
                                cur_atk *= 1.65;
                                cur_dmg_t = DamageType::Arts;
                            }
                            _ => cur_atk *= 1.35,
                        }
                    } else {
                        cur_atk *= 1.35;
                    }
                }
            }

            // Pure Heal / Hybrid Heal branch
            if self.allies[uid].spec.is_pure_heal
                || (self.allies[uid].spec.is_hybrid_heal && cur_dmg_t == DamageType::Heal)
            {
                let cur_mask = if use_active && !self.allies[uid].spec.skill_attacks_use_base_cells {
                    &self.allies[uid].skill_mask
                } else {
                    &self.allies[uid].base_mask
                };
                let is_wm = self.allies[uid].spec.is_wandering_medic;
                let mut inj: Vec<usize> = dep_copy
                    .iter()
                    .copied()
                    .filter(|&du| {
                        let al = &self.allies[du];
                        !al.spec.is_trap
                            && !al.spec.cannot_be_healed_by_allies
                            && al.doll_left <= 0.0
                            && al.devoured_by_eid < 0
                            && (al.hp < al.max_hp || (is_wm && al.elem_gauge > 0.0))
                            && cur_mask.contains(al.row, al.col)
                    })
                    .collect();
                if !inj.is_empty() {
                    let is_kal = self.allies[uid].spec.is_kaltsit;
                    inj.sort_by(|&i, &j| {
                        let ai = &self.allies[i];
                        let aj = &self.allies[j];
                        if is_kal {
                            let pi = if i == uid || ai.spec.is_mon3tr { 0 } else { 1 };
                            let pj = if j == uid || aj.spec.is_mon3tr { 0 } else { 1 };
                            pi.cmp(&pj).then_with(|| (ai.hp / ai.max_hp).total_cmp(&(aj.hp / aj.max_hp)))
                        } else if is_wm {
                            let ki = (ai.hp / ai.max_hp).min(1.0 - ai.elem_gauge / 1000.0);
                            let kj = (aj.hp / aj.max_hp).min(1.0 - aj.elem_gauge / 1000.0);
                            ki.total_cmp(&kj)
                        } else {
                            (ai.hp / ai.max_hp).total_cmp(&(aj.hp / aj.max_hp))
                        }
                    });
                    let is_cm = self.allies[uid].spec.is_chain_medic;
                    let is_th = self.allies[uid].spec.is_therapist;
                    let h_sp = self.allies[uid].spec.heal_sp_bonus;
                    let ammo_only_st = self.allies[uid].spec.ammo_only_on_status_heal;
                    let h_bar_sc = self.allies[uid].spec.heal_barrier_atk_scale;
                    let h_cnt_sc = self.allies[uid].spec.heal_counter_atk_scale;
                    let h_cnt_tgts = self.allies[uid].spec.heal_counter_targets.max(1) as usize;
                    let h_cnt_rad = self.allies[uid].spec.heal_counter_radius + 0.10;
                    let h_hot_r = self.allies[uid].spec.heal_hot_atk_ratio;
                    let h_hot_d = self.allies[uid].spec.heal_hot_dur;
                    let h_hot_max = self.allies[uid].spec.heal_hot_max_stacks.max(1);
                    let sk_cast_h = self.allies[uid].spec.skill_cast_heal_ratio;
                    let is_hp_ratio_ps = self.allies[uid].spec.is_pure_heal
                        && self.allies[uid].spec.is_power_strike
                        && sk_cast_h > 0.0;
                    let heal_ps_fire = ps_trigger
                        && (!is_hp_ratio_ps
                            || (self.allies[inj[0]].hp / self.allies[inj[0]].max_hp.max(1.0) < 0.55));
                    let heal_act_on = sk_on || heal_ps_fire;
                    let h_max_t = (if is_cm { cur_targets.max(3) } else { cur_targets }).max(1) as usize;
                    let mut hc_events: Vec<(f64, f64, f64)> = Vec::new();
                    for (j_idx, &tgt_u) in inj.iter().take(h_max_t).enumerate() {
                        let jump_m = if is_cm { 0.75_f64.powi(j_idx as i32) } else { 1.0 };
                        let mut heal_amt = cur_atk * jump_m;
                        if heal_ps_fire && is_hp_ratio_ps {
                            let tgt_hp_r = self.allies[tgt_u].hp / self.allies[tgt_u].max_hp.max(1.0);
                            if tgt_hp_r < 0.55 {
                                heal_amt += self.allies[tgt_u].max_hp * sk_cast_h;
                            }
                        }
                        let mut consumed_status_ammo = false;
                        let has_ammo_now = self.allies[uid].ammo_left > 0;
                        {
                            let tgt = &mut self.allies[tgt_u];
                            if ammo_only_st
                                && has_ammo_now
                                && (tgt.stun_left > 0.0 || tgt.cold_left > 0.0 || tgt.frozen_left > 0.0)
                            {
                                tgt.stun_left = 0.0;
                                tgt.cold_left = 0.0;
                                tgt.frozen_left = 0.0;
                                heal_amt *= 2.0;
                                consumed_status_ammo = true;
                            }
                        }
                        if consumed_status_ammo {
                            self.allies[uid].ammo_left = (self.allies[uid].ammo_left - 1).max(0);
                        }
                        let (tgt_r, tgt_c) = {
                            let tgt = &mut self.allies[tgt_u];
                            let was_hurt = tgt.hp < tgt.max_hp;
                            tgt.hp = (tgt.hp + heal_amt).min(tgt.max_hp);
                            if h_hot_r > 0.0 && h_hot_d > 0.0 {
                                tgt.hot_stacks = (tgt.hot_stacks + 1).min(h_hot_max);
                                let hot_v = cur_atk * h_hot_r * (tgt.hot_stacks as f64);
                                tgt.hot_hps = tgt.hot_hps.max(hot_v);
                                if is_wm {
                                    tgt.hot_elem_hps = tgt.hot_elem_hps.max(hot_v);
                                }
                                tgt.hot_left = tgt.hot_left.max(h_hot_d);
                            }
                            if heal_act_on && h_bar_sc > 0.0 {
                                tgt.barrier_hp = tgt.barrier_hp.max(cur_atk * h_bar_sc);
                            }
                            if is_wm && tgt.elem_gauge > 0.0 {
                                tgt.elem_gauge = (tgt.elem_gauge - cur_atk * 0.50).max(0.0);
                            }
                            if is_th {
                                tgt.status_res_left = tgt.status_res_left.max(4.0);
                            }
                            if h_sp > 0.0 && was_hurt && tgt.spec.sp_cost > 0.0 && !tgt.is_skill_active() {
                                tgt.sp = (tgt.sp + h_sp).min(tgt.spec.sp_cost);
                            }
                            (tgt.row as f64, tgt.col as f64)
                        };
                        if self.record_frames {
                            let a_r = self.allies[uid].row;
                            let a_c = self.allies[uid].col;
                            let fz = self.tile_z(a_r, a_c);
                            let tz = self.tile_z(tgt_r as i32, tgt_c as i32);
                            self.emit_projectile(
                                a_c as f64,
                                a_r as f64,
                                fz,
                                tgt_c,
                                tgt_r,
                                tz,
                                "ally_heal",
                                0.44,
                                heal_act_on,
                            );
                        }
                        if heal_act_on && h_cnt_sc > 0.0 {
                            hc_events.push((tgt_r, tgt_c, heal_amt * h_cnt_sc));
                        }
                    }
                    for (tr, tc, hc_raw) in hc_events {
                        let routes: &[RouteSpec] = self.live_routes.as_deref().unwrap_or(&self.stage.routes);
                        let mut hc_cands: Vec<usize> = self
                            .live_eids
                            .iter()
                            .copied()
                            .filter(|&eid| {
                                let e = &self.enemies[eid];
                                e.alive
                                    && !e.invisible
                                    && e.revive_invuln <= 0.0
                                    && (e.col - tc).hypot(e.row - tr) <= h_cnt_rad
                            })
                            .collect();
                        hc_cands.sort_by(|&i, &j| {
                            self.enemies[i]
                                .remaining_steps(routes)
                                .total_cmp(&self.enemies[j].remaining_steps(routes))
                        });
                        for &he_id in hc_cands.iter().take(h_cnt_tgts) {
                            let (_, h_def, h_res, _, _) = self.enemy_eff_stats(he_id);
                            let h_frag = 1.0 + self.enemies[he_id].fragile_pct + self.enemies[he_id].arts_fragile_pct;
                            let h_dmg = calc_damage(hc_raw, DamageType::Arts, h_def, h_res) * h_frag;
                            self.damage_enemy(he_id, h_dmg, DamageType::Arts, Some(uid));
                        }
                    }
                    let a = &mut self.allies[uid];
                    a.atk_cd = cur_bat;
                    if heal_ps_fire {
                        a.sp = if a.spec.max_charges > 1 {
                            (a.sp - a.spec.sp_cost).max(0.0)
                        } else {
                            0.0
                        };
                    } else if a.spec.sp_type == SpType::IncreaseWhenAttack && !sk_on && a.spec.sp_cost > 0.0 {
                        a.sp = (a.sp + 1.0).min(a.spec.sp_cost * a.spec.max_charges.max(1) as f64);
                    }
                }
                continue;
            }

            // Find valid enemies in range
            let fortress_melee = self.allies[uid].spec.is_fortress && !self.allies[uid].blocked_enemy_ids.is_empty();
            let ground_only = self.allies[uid].spec.ground_only;
            let mut in_range: Vec<usize> = Vec::new();
            for &eid in &self.live_eids {
                let e = &self.enemies[eid];
                if !e.alive || e.invisible || e.revive_invuln > 0.0 {
                    continue;
                }
                if fortress_melee && e.blocked_by_uid != uid as i32 {
                    continue;
                }
                let esp = &self.stage.enemy_specs[e.spec_idx];
                if e.hp <= 0.0 && esp.boom_aura.is_some() {
                    continue;
                }
                if ground_only && esp.motion == MotionMode::Fly {
                    continue;
                }
                let cur_mask = if evolved_ps || (use_active && !self.allies[uid].spec.skill_attacks_use_base_cells) {
                    &self.allies[uid].skill_mask
                } else {
                    &self.allies[uid].base_mask
                };
                if !self.enemy_in_ally_mask(e, &self.allies[uid], cur_mask) {
                    continue;
                }
                let (er, ec) = enemy_tile_rc(e.row, e.col);
                let eff_stealth = (esp.is_stealth && !(self.has_carnival_env && self.t >= 20.0 && esp.carnival_disables_stealth))
                    || (esp.stealth_on_creep && self.stage.cell(er, ec).map_or(false, |cl| cl.is_creep) && !self.cleaned_creep.contains(er, ec))
                    || (esp.stealth_on_polluted && self.stage.cell(er, ec).map_or(false, |cl| cl.is_polluted_farm));
                if eff_stealth && e.blocked_by_uid < 0 && !self.stealth_reveal.contains(er, ec) {
                    continue;
                }
                in_range.push(eid);
            }

            if in_range.is_empty() {
                // Attack destructible stage devices (`Pillar` adjacent in range, `Supply` in range)
                let ally_r = self.allies[uid].row;
                let ally_c = self.allies[uid].col;
                let dev_idx_opt = {
                    let cur_mask = if evolved_ps || (use_active && !self.allies[uid].spec.skill_attacks_use_base_cells) {
                        &self.allies[uid].skill_mask
                    } else {
                        &self.allies[uid].base_mask
                    };
                    self.devices.iter().enumerate().find_map(|(di, d)| {
                        if !d.active || d.triggered || d.hp <= 0.0 {
                            return None;
                        }
                        match d.kind {
                            DeviceKind::Pillar => {
                                if (d.row - ally_r).abs() + (d.col - ally_c).abs() == 1
                                    && cur_mask.contains(d.row, d.col)
                                {
                                    Some(di)
                                } else {
                                    None
                                }
                            }
                            DeviceKind::Supply => {
                                if cur_mask.contains(d.row, d.col) {
                                    Some(di)
                                } else {
                                    None
                                }
                            }
                            _ => None,
                        }
                    })
                };
                if let Some(di) = dev_idx_opt {
                    let hits_dev = if use_active { self.allies[uid].spec.hit_count.max(1) } else { 1 } as f64;
                    let dev_def = self.devices[di].defense;
                    let dmg_dev = calc_damage(cur_atk, cur_dmg_t, dev_def, 0.0) * hits_dev;
                    self.devices[di].hp -= dmg_dev;
                    {
                        let a = &mut self.allies[uid];
                        a.atk_cd = cur_bat;
                        if a.spec.sp_type == SpType::IncreaseWhenAttack && !sk_on && a.spec.sp_cost > 0.0 {
                            let sp_cap = a.spec.sp_cost * a.spec.max_charges.max(1) as f64;
                            a.sp = (a.sp + 1.0).min(sp_cap);
                        }
                    }
                    if self.devices[di].hp <= 0.0 {
                        self.devices[di].triggered = true;
                        self.devices[di].active = false;
                        let d_kind = self.devices[di].kind;
                        let d_row = self.devices[di].row;
                        let d_col = self.devices[di].col;
                        let d_dir = self.devices[di].direction;
                        match d_kind {
                            DeviceKind::Pillar => {
                                let (mut cdr, mut cdc) = (d_row - ally_r, d_col - ally_c);
                                if cdr.abs() + cdc.abs() != 1 {
                                    let dirs = [(0, 1), (1, 0), (0, -1), (-1, 0)];
                                    let pair = dirs[(d_dir.rem_euclid(4)) as usize];
                                    cdr = pair.0;
                                    cdc = pair.1;
                                }
                                let (t1_r, t1_c) = (d_row + cdr, d_col + cdc);
                                let (t2_r, t2_c) = (d_row + 2 * cdr, d_col + 2 * cdc);
                                let live_copy = self.live_eids.clone();
                                for eid_p in live_copy {
                                    let ep = &self.enemies[eid_p];
                                    if !ep.alive || ep.revive_invuln > 0.0 {
                                        continue;
                                    }
                                    if (ep.row - t1_r as f64).hypot(ep.col - t1_c as f64) <= 0.85
                                        || (ep.row - t2_r as f64).hypot(ep.col - t2_c as f64) <= 0.85
                                    {
                                        self.damage_enemy(eid_p, 4000.0, DamageType::True, Some(uid));
                                        if !self.stage.enemy_specs[self.enemies[eid_p].spec_idx].stun_immune {
                                            self.enemies[eid_p].stun_left = self.enemies[eid_p].stun_left.max(10.0);
                                        }
                                    }
                                }
                                if t1_r >= 0 && t1_r < self.stage.rows && t1_c >= 0 && t1_c < self.stage.cols {
                                    let tile_idx = (t1_r * self.stage.cols + t1_c) as usize;
                                    let tile_ok = self.stage.tiles.get(tile_idx).map_or(false, |c| {
                                        !c.is_hole && !c.is_wall && !c.is_forbidden && !c.is_fly_only
                                    });
                                    let occ_al = self.allies.iter().any(|al_c| {
                                        al_c.deployed && !al_c.spec.is_trap && al_c.row == t1_r && al_c.col == t1_c
                                    });
                                    if tile_ok && !occ_al {
                                        self.devices.push(DeviceState {
                                            kind: DeviceKind::Crate,
                                            row: t1_r,
                                            col: t1_c,
                                            direction: 0,
                                            level: 1,
                                            active: true,
                                            unlock_at_sec: 0.0,
                                            cd_left: 0.0,
                                            triggered: false,
                                            charge: 0.0,
                                            arm_left: 0.0,
                                            arm_total: 0.0,
                                            value: 0.0,
                                            duration: 0.0,
                                            is_player_card: false,
                                            hp: 0.0,
                                            max_hp: 0.0,
                                            defense: 0.0,
                                        });
                                        self.reroute_for_crates();
                                    }
                                }
                            }
                            DeviceKind::Supply => {
                                self.max_dp += 5.0;
                                self.dp = (self.dp + 5.0).min(self.max_dp);
                            }
                            _ => {}
                        }
                    }
                    continue;
                }
                let a = &mut self.allies[uid];
                a.was_engaging = false;
                if a.spec.is_mystic_caster && a.mystic_charges < 3 {
                    a.mystic_charges += 1;
                    a.atk_cd = cur_bat;
                } else if a.spec.is_hunter && a.hunter_ammo < a.spec.hunter_ammo_max {
                    a.hunter_ammo += 1;
                    a.atk_cd = cur_bat;
                }
                continue;
            }

            if !self.allies[uid].was_engaging && self.allies[uid].spec.frontswing_sec > 0.0 {
                self.allies[uid].was_engaging = true;
                self.allies[uid].atk_cd = self.allies[uid].spec.frontswing_sec;
                continue;
            }
            self.allies[uid].was_engaging = true;

            // Target priority sorting
            let is_deadeye = self.allies[uid].spec.is_deadeye;
            let is_besieger = self.allies[uid].spec.is_besieger;
            let air_prio = self.allies[uid].spec.air_priority;
            let routes: &[RouteSpec] = self.live_routes.as_deref().unwrap_or(&self.stage.routes);
            let especs = &self.stage.enemy_specs;
            in_range.sort_by(|&i, &j| {
                let ei = &self.enemies[i];
                let ej = &self.enemies[j];
                let si = &especs[ei.spec_idx];
                let sj = &especs[ej.spec_idx];
                let bi = if ei.blocked_by_uid == uid as i32 { 0 } else { 1 };
                let bj = if ej.blocked_by_uid == uid as i32 { 0 } else { 1 };
                let ti = if ei.revived_once { 0 } else { si.taunt_level };
                let tj = if ej.revived_once { 0 } else { sj.taunt_level };
                let ri = ei.remaining_steps(routes);
                let rj = ej.remaining_steps(routes);
                if is_deadeye {
                    bi.cmp(&bj)
                        .then_with(|| tj.cmp(&ti))
                        .then_with(|| si.defense.total_cmp(&sj.defense))
                        .then_with(|| ri.total_cmp(&rj))
                } else if is_besieger {
                    bi.cmp(&bj)
                        .then_with(|| tj.cmp(&ti))
                        .then_with(|| sj.mass_level.cmp(&si.mass_level))
                        .then_with(|| ri.total_cmp(&rj))
                } else {
                    let ai = if air_prio && si.motion == MotionMode::Fly { 0 } else { 1 };
                    let aj = if air_prio && sj.motion == MotionMode::Fly { 0 } else { 1 };
                    bi.cmp(&bj)
                        .then_with(|| ai.cmp(&aj))
                        .then_with(|| tj.cmp(&ti))
                        .then_with(|| ri.total_cmp(&rj))
                }
            });

            let hits_n = if use_active {
                self.allies[uid].spec.hit_count.max(1) + if evolved_ps { 1 } else { 0 }
            } else if evolved_ps {
                2
            } else {
                1
            };
            let mystic_mult = if self.allies[uid].spec.is_mystic_caster && self.allies[uid].mystic_charges > 0 {
                let m = 1.0 + (self.allies[uid].mystic_charges as f64) * self.allies[uid].spec.mystic_charge_scale;
                self.allies[uid].mystic_charges = 0;
                m
            } else {
                1.0
            };

            let splash_r = self.allies[uid]
                .spec
                .ally_splash_radius
                .max(if use_active { self.allies[uid].spec.skill_splash_radius } else { 0.0 });
            let hit_targets: Vec<usize> = if splash_r > 0.0 && !fortress_melee {
                let prim = in_range[0];
                let pc = self.enemies[prim].col;
                let pr = self.enemies[prim].row;
                let sp_r = splash_r + 0.10;
                let mut v: Vec<usize> = self
                    .live_eids
                    .iter()
                    .copied()
                    .filter(|&eid| {
                        let e = &self.enemies[eid];
                        e.alive
                            && !e.invisible
                            && e.revive_invuln <= 0.0
                            && (!ground_only || self.stage.enemy_specs[e.spec_idx].motion != MotionMode::Fly)
                            && (e.col - pc).hypot(e.row - pr) <= sp_r
                    })
                    .collect();
                if !v.contains(&prim) {
                    v.insert(0, prim);
                }
                v
            } else if self.allies[uid].spec.is_chain_caster {
                in_range.into_iter().take(cur_targets.max(4) as usize).collect()
            } else {
                in_range.into_iter().take(cur_targets.max(1) as usize).collect()
            };

            let funnel_mult = if self.allies[uid].spec.is_funnel_caster && !hit_targets.is_empty() {
                let p_eid = hit_targets[0] as i32;
                let a = &mut self.allies[uid];
                if p_eid == a.funnel_target_eid {
                    a.funnel_ramp_hits = (a.funnel_ramp_hits + 1).min(7);
                } else {
                    a.funnel_target_eid = p_eid;
                    a.funnel_ramp_hits = 1;
                }
                1.0 + 0.15 * (a.funnel_ramp_hits as f64)
            } else {
                1.0
            };

            let hunter_mult = if self.allies[uid].spec.is_hunter && self.allies[uid].hunter_ammo > 0 {
                self.allies[uid].hunter_ammo -= 1;
                1.20
            } else {
                1.0
            };

            if self.allies[uid].spec.is_loopshooter && !hit_targets.is_empty() {
                let t0 = &self.enemies[hit_targets[0]];
                let d_loop = (t0.col - self.allies[uid].col as f64).hypot(t0.row - self.allies[uid].row as f64);
                cur_bat = (cur_bat * (0.65 + 0.14 * d_loop).clamp(0.72, 1.15)).max(0.35);
            }

            let mut incant_total_dmg = 0.0;
            let a_col = self.allies[uid].col as f64;
            let a_row = self.allies[uid].row as f64;
            let a_spec = self.allies[uid].spec.clone();

            if self.record_frames && !hit_targets.is_empty() {
                let fz = self.tile_z(self.allies[uid].row, self.allies[uid].col);
                let is_splash_shot = a_spec.ally_splash_radius > 0.25;
                let max_vis = if is_splash_shot { 1 } else { 4 };
                for &teid in hit_targets.iter().take(max_vis) {
                    let tc = self.enemies[teid].col;
                    let tr = self.enemies[teid].row;
                    let e_fly = self.stage.enemy_specs[self.enemies[teid].spec_idx].motion == MotionMode::Fly;
                    let tz = if e_fly { 0.58 } else { 0.14 };
                    let dist = (tc - a_col).hypot(tr - a_row);
                    let (p_kind, p_dur) = if is_splash_shot {
                        ("ally_splash", (0.46 + dist * 0.045).min(0.70))
                    } else if dist <= 1.15 && !e_fly {
                        ("ally_melee", 0.28)
                    } else {
                        let k = match cur_dmg_t {
                            DamageType::True => "ally_true",
                            DamageType::Arts => "ally_arts",
                            _ => "ally_phys",
                        };
                        (k, (0.34 + dist * 0.05).min(0.64))
                    };
                    self.emit_projectile(a_col, a_row, fz, tc, tr, tz, p_kind, p_dur, use_active);
                    if is_splash_shot && (use_active || a_spec.ally_splash_radius >= 1.0) {
                        self.emit_blast(
                            (tc * 100.0).round() / 100.0,
                            (tr * 100.0).round() / 100.0,
                            a_spec.ally_splash_radius.clamp(0.7, 2.2),
                            cur_dmg_t == DamageType::Arts,
                            String::new(),
                            "circle",
                            0.36,
                        );
                    }
                }
            }

            for (t_idx, &teid) in hit_targets.iter().enumerate() {
                let is_fly = self.stage.enemy_specs[self.enemies[teid].spec_idx].motion == MotionMode::Fly;
                let mut eff_atk = cur_atk
                    * mystic_mult
                    * funnel_mult
                    * hunter_mult
                    * if is_fly { a_spec.tile_air_atk_mult } else { 1.0 };
                if a_spec.is_chain_caster && t_idx > 0 {
                    eff_atk *= 0.85_f64.powi(t_idx as i32);
                }
                if a_spec.is_spreadshooter
                    && ((use_active && a_spec.spreadshooter_full_range_skill)
                        || (self.enemies[teid].col - a_col).hypot(self.enemies[teid].row - a_row) <= 1.55)
                {
                    eff_atk *= 1.50;
                }
                if a_spec.lord_ranged_penalty && !use_active && self.enemies[teid].blocked_by_uid != uid as i32 {
                    eff_atk *= 0.80;
                }

                // Shared shred & CC
                if use_active
                    && (a_spec.skill_def_shred_flat > 0.0
                        || a_spec.skill_def_shred_pct > 0.0
                        || a_spec.skill_res_shred_flat > 0.0
                        || a_spec.skill_res_shred_pct > 0.0)
                {
                    let tgt = &mut self.enemies[teid];
                    tgt.def_shred_flat = tgt.def_shred_flat.max(a_spec.skill_def_shred_flat);
                    tgt.def_shred_pct = tgt.def_shred_pct.max(a_spec.skill_def_shred_pct);
                    tgt.res_shred_flat = tgt.res_shred_flat.max(a_spec.skill_res_shred_flat);
                    tgt.res_shred_pct = tgt.res_shred_pct.max(a_spec.skill_res_shred_pct);
                    tgt.shred_left = tgt.shred_left.max(4.0);
                }
                let slug_d = a_spec
                    .basic_sluggish_sec
                    .max(if use_active { a_spec.skill_sluggish_sec } else { 0.0 });
                if slug_d > 0.0 {
                    self.enemies[teid].sluggish_left = self.enemies[teid].sluggish_left.max(slug_d);
                }
                let cold_d = a_spec
                    .basic_cold_sec
                    .max(if use_active { a_spec.skill_cold_sec } else { 0.0 });
                if cold_d > 0.0 && !self.stage.enemy_specs[self.enemies[teid].spec_idx].frozen_immune {
                    let tgt = &mut self.enemies[teid];
                    if tgt.frozen_left <= 0.0 {
                        let eff_d = cold_d.min(5.0);
                        if tgt.cold_left > 0.0 {
                            tgt.frozen_left = tgt.frozen_left.max(eff_d);
                            tgt.cold_left = 0.0;
                        } else {
                            tgt.cold_left = tgt.cold_left.max(eff_d);
                        }
                    }
                }
                if a_spec.basic_bind_sec > 0.0 {
                    self.enemies[teid].bind_left = self.enemies[teid].bind_left.max(a_spec.basic_bind_sec);
                }
                if a_spec.first_hit_bind_sec > 0.0 && !self.allies[uid].first_hit_eids.contains(&teid) {
                    self.allies[uid].first_hit_eids.push(teid);
                    self.enemies[teid].bind_left = self.enemies[teid].bind_left.max(a_spec.first_hit_bind_sec);
                }
                if use_active
                    && (a_spec.first_hit_atk_mult > 1.0 || a_spec.first_hit_sluggish_sec > 0.0)
                    && !self.allies[uid].first_hit_eids.contains(&teid)
                {
                    self.allies[uid].first_hit_eids.push(teid);
                    if a_spec.first_hit_atk_mult > 1.0 {
                        eff_atk *= a_spec.first_hit_atk_mult;
                    }
                    if a_spec.first_hit_sluggish_sec > 0.0 {
                        self.enemies[teid].sluggish_left = self.enemies[teid].sluggish_left.max(a_spec.first_hit_sluggish_sec);
                    }
                }
                if use_active {
                    let tsp = &self.stage.enemy_specs[self.enemies[teid].spec_idx];
                    let tgt = &mut self.enemies[teid];
                    if a_spec.skill_stun_sec > 0.0 && !tsp.stun_immune {
                        tgt.stun_left = tgt.stun_left.max(a_spec.skill_stun_sec * a_spec.skill_stun_prob);
                    }
                    if a_spec.skill_bind_sec > 0.0 {
                        tgt.bind_left = tgt.bind_left.max(a_spec.skill_bind_sec);
                    }
                    if a_spec.skill_levitate_sec > 0.0 && !tsp.levitate_immune {
                        tgt.levitate_left = tgt.levitate_left.max(a_spec.skill_levitate_sec);
                    }
                    if a_spec.skill_sleep_sec > 0.0 && !tsp.sleep_immune {
                        tgt.sleep_left = tgt.sleep_left.max(a_spec.skill_sleep_sec);
                    }
                    if a_spec.skill_fear_sec > 0.0 && !tsp.feared_immune {
                        tgt.fear_left = tgt.fear_left.max(a_spec.skill_fear_sec);
                    }
                    if a_spec.skill_enemy_dot_dps > 0.0 && a_spec.skill_enemy_dot_dur > 0.0 {
                        let sk_key = (uid * 2) + 1;
                        if let Some(slot) = tgt.dot_sources.iter_mut().find(|entry| entry.0 == sk_key) {
                            slot.1 = slot.1.max(a_spec.skill_enemy_dot_dps);
                            slot.2 = slot.2.max(a_spec.skill_enemy_dot_dur);
                        } else {
                            tgt.dot_sources.push((sk_key, a_spec.skill_enemy_dot_dps, a_spec.skill_enemy_dot_dur));
                        }
                        tgt.dot_dps = tgt.dot_sources.iter().map(|entry| entry.1).sum();
                        tgt.dot_left = tgt.dot_sources.iter().map(|entry| entry.2).fold(0.0_f64, f64::max);
                    }
                    if a_spec.skill_fragile_pct > 0.0 {
                        tgt.fragile_pct = tgt.fragile_pct.max(a_spec.skill_fragile_pct);
                        tgt.fragile_left = tgt.fragile_left.max(4.0);
                    }
                }
                if a_spec.talent_enemy_dot_dps > 0.0 && a_spec.talent_enemy_dot_dur > 0.0 {
                    let tgt = &mut self.enemies[teid];
                    let tal_key = uid * 2;
                    if let Some(slot) = tgt.dot_sources.iter_mut().find(|entry| entry.0 == tal_key) {
                        slot.1 = slot.1.max(a_spec.talent_enemy_dot_dps);
                        slot.2 = slot.2.max(a_spec.talent_enemy_dot_dur);
                    } else {
                        tgt.dot_sources.push((tal_key, a_spec.talent_enemy_dot_dps, a_spec.talent_enemy_dot_dur));
                    }
                    tgt.dot_dps = tgt.dot_sources.iter().map(|entry| entry.1).sum();
                    tgt.dot_left = tgt.dot_sources.iter().map(|entry| entry.2).fold(0.0_f64, f64::max);
                }
                if a_spec.talent_on_hit_slow_pct > 0.0 && a_spec.talent_on_hit_slow_dur > 0.0 {
                    let tgt = &mut self.enemies[teid];
                    tgt.slow_pct = tgt.slow_pct.max(a_spec.talent_on_hit_slow_pct);
                    tgt.slow_left = tgt.slow_left.max(a_spec.talent_on_hit_slow_dur);
                }
                if a_spec.talent_fragile_pct > 0.0 {
                    let tgt = &mut self.enemies[teid];
                    let mut f_val = a_spec.talent_fragile_pct * if use_active { a_spec.skill_fragile_mult } else { 1.0 };
                    if tgt.frozen_left > 0.0 && a_spec.basic_cold_sec > 0.0 {
                        f_val *= 2.0;
                    }
                    if tgt.sluggish_left > 0.0 || tgt.cold_left > 0.0 || tgt.frozen_left > 0.0 || a_spec.basic_sluggish_sec <= 0.0 {
                        tgt.fragile_pct = tgt.fragile_pct.max(f_val.min(1.2));
                        tgt.fragile_left = tgt.fragile_left.max(1.5_f64.max(slug_d).max(cold_d));
                    }
                }

                let (_, base_e_def, base_e_res, _, _) = self.enemy_eff_stats(teid);
                let eff_e_def = ((base_e_def - a_spec.talent_def_ignore_flat) * (1.0 - a_spec.talent_def_ignore_pct).max(0.0)).max(0.0);
                let eff_e_res = ((base_e_res - a_spec.talent_res_ignore_flat) * (1.0 - a_spec.talent_res_ignore_pct).max(0.0)).clamp(0.0, 95.0);
                let frag_m = 1.0
                    + self.enemies[teid].fragile_pct
                    + if cur_dmg_t == DamageType::Arts {
                        self.enemies[teid].arts_fragile_pct
                    } else {
                        0.0
                    };
                let per_hit_dmg = calc_damage(eff_atk, cur_dmg_t, eff_e_def, eff_e_res) * frag_m;

                let was_alive = self.enemies[teid].hp > 0.0;
                let hp_before = self.enemies[teid].hp;
                let eff_hits_n = if use_active
                    && a_spec.focus_multi_target_on_single
                    && cur_targets >= 2
                    && hit_targets.len() == 1
                {
                    hits_n * cur_targets
                } else {
                    hits_n
                };
                for _ in 0..eff_hits_n {
                    if self.enemies[teid].hp <= 0.0 {
                        break;
                    }
                    self.damage_enemy(teid, per_hit_dmg, cur_dmg_t, Some(uid));
                }
                if use_active && a_spec.skill_bonus_true_atk_scale > 0.0 && self.enemies[teid].hp > 0.0 {
                    let td_hit = eff_atk * a_spec.skill_bonus_true_atk_scale * (1.0 + self.enemies[teid].fragile_pct);
                    self.damage_enemy(teid, td_hit, DamageType::True, Some(uid));
                }
                if a_spec.is_incantation_medic && cur_dmg_t == DamageType::Arts {
                    incant_total_dmg += (hp_before - self.enemies[teid].hp.max(0.0)).max(0.0);
                }

                // Elemental buildup on hit
                if a_spec.ally_ep_per_hit_ratio > 0.0 && a_spec.ally_elem_type != ElemType::None && self.enemies[teid].hp > 0.0 {
                    let ep_m = a_spec.ally_ep_scale * if use_active { a_spec.skill_ep_scale_mult } else { 1.0 };
                    let tsp = &self.stage.enemy_specs[self.enemies[teid].spec_idx];
                    let ep_res_m = (1.0 - tsp.ep_resistance / 100.0).max(0.05);
                    let ep_thresh = if tsp.level_type == LevelType::Boss { 2000.0 } else { 1000.0 };
                    let tgt = &mut self.enemies[teid];
                    tgt.elem_type_active = a_spec.ally_elem_type;
                    tgt.elem_gauge += eff_atk * a_spec.ally_ep_per_hit_ratio * ep_m * ep_res_m;
                    if tgt.elem_gauge >= ep_thresh {
                        tgt.elem_gauge = 0.0;
                        if a_spec.ally_elem_type == ElemType::Necrosis {
                            tgt.necrosis_left = tgt.necrosis_left.max(15.0);
                        } else if a_spec.ally_elem_type == ElemType::Burn {
                            tgt.burn_res_debuff_left = tgt.burn_res_debuff_left.max(10.0);
                            self.apply_enemy_hp_loss(teid, 7000.0, 1.0, false);
                        }
                    }
                }

                if a_spec.dp_on_hit > 0.0 {
                    self.dp = (self.dp + a_spec.dp_on_hit).min(self.max_dp);
                }
                if was_alive && self.enemies[teid].hp <= 0.0 {
                    if a_spec.dp_on_kill > 0.0 {
                        self.dp = (self.dp + a_spec.dp_on_kill).min(self.max_dp);
                    }
                    if a_spec.barrier_on_kill_ratio > 0.0 {
                        let a = &mut self.allies[uid];
                        let cap_b = a.max_hp * a.spec.barrier_max_ratio.max(1.0);
                        a.barrier_hp = (a.barrier_hp + a.max_hp * a.spec.barrier_on_kill_ratio).min(cap_b);
                    }
                    if a_spec.on_kill_aspd_step > 0.0 && self.allies[uid].kill_aspd_stacks < a_spec.on_kill_aspd_max_stacks {
                        self.allies[uid].kill_aspd_stacks += 1;
                    }
                    if a_spec.on_kill_sp > 0.0 && !sk_on && a_spec.sp_cost > 0.0 {
                        let a = &mut self.allies[uid];
                        a.sp = (a.sp + a_spec.on_kill_sp).min(a.spec.sp_cost * a.spec.max_charges.max(1) as f64);
                    }
                    self.award_ally_kill_stacks(uid);
                    if let Some(ref asp) = a_spec.auto_spawn {
                        if asp.trigger == AutoSpawnTrigger::OnKillInRange {
                            let rc = enemy_tile_rc(self.enemies[teid].row, self.enemies[teid].col);
                            self.spawn_auto_token_for_owner(uid, Some(rc));
                        }
                    }
                }
                if sk_on {
                    if let Some(ref asp) = a_spec.auto_spawn {
                        if asp.trigger == AutoSpawnTrigger::OnSkillAttack {
                            let rc = enemy_tile_rc(self.enemies[teid].row, self.enemies[teid].col);
                            self.spawn_auto_token_for_owner(uid, Some(rc));
                        }
                    }
                }
                let tsp = &self.stage.enemy_specs[self.enemies[teid].spec_idx];
                if a_spec.can_silence && tsp.has_silenceable_ability && !tsp.silence_immune {
                    self.enemies[teid].silenced_left = self.enemies[teid].silenced_left.max(5.0);
                }
                if use_active
                    && a_spec.shift_mode != ShiftMode::None
                    && !a_spec.shift_on_cast_instant
                    && !a_spec.shift_on_deploy
                    && self.enemies[teid].hp > 0.0
                {
                    self.apply_shift_impulse(uid, teid, w_red_global);
                }
            }

            // Skill on-hit DP (Ines S2, Cantabile, Puzzle, etc.) & Trait flat lifesteal (Musha / Reaper)
            if use_active && a_spec.skill_dp_on_hit > 0.0 && !hit_targets.is_empty() {
                self.dp = (self.dp + a_spec.skill_dp_on_hit).min(self.max_dp);
            }
            if a_spec.lifesteal_flat_per_hit > 0.0 && !hit_targets.is_empty() {
                let heal_hits = hit_targets.len().min(a_spec.lifesteal_max_targets.max(1) as usize) as f64;
                let a = &mut self.allies[uid];
                a.hp = (a.hp + a_spec.lifesteal_flat_per_hit * heal_hits).min(a.max_hp);
            }
            if use_active && a_spec.skill_lifesteal_ratio > 0.0 && incant_total_dmg > 0.0 {
                let a = &mut self.allies[uid];
                a.hp = (a.hp + incant_total_dmg * a_spec.skill_lifesteal_ratio).min(a.max_hp);
            }

            // Incantation Medic / Hybrid heal
            if a_spec.is_incantation_medic && incant_total_dmg > 0.0 {
                let cur_mask = if use_active && !self.allies[uid].spec.skill_attacks_use_base_cells {
                    &self.allies[uid].skill_mask
                } else {
                    &self.allies[uid].base_mask
                };
                if let Some(best_u) = dep_copy
                    .iter()
                    .copied()
                    .filter(|&du| {
                        let al = &self.allies[du];
                        !al.spec.is_trap && !al.spec.cannot_be_healed_by_allies && al.doll_left <= 0.0 && al.hp < al.max_hp && cur_mask.contains(al.row, al.col)
                    })
                    .min_by(|&i, &j| (self.allies[i].hp / self.allies[i].max_hp).total_cmp(&(self.allies[j].hp / self.allies[j].max_hp)))
                {
                    self.allies[best_u].hp = (self.allies[best_u].hp + incant_total_dmg * 0.50).min(self.allies[best_u].max_hp);
                }
            } else if a_spec.is_hybrid_heal {
                let cur_mask = if use_active && !self.allies[uid].spec.skill_attacks_use_base_cells {
                    &self.allies[uid].skill_mask
                } else {
                    &self.allies[uid].base_mask
                };
                if let Some(best_u) = dep_copy
                    .iter()
                    .copied()
                    .filter(|&du| {
                        let al = &self.allies[du];
                        !al.spec.is_trap && !al.spec.cannot_be_healed_by_allies && al.doll_left <= 0.0 && al.hp < al.max_hp && cur_mask.contains(al.row, al.col)
                    })
                    .min_by(|&i, &j| (self.allies[i].hp / self.allies[i].max_hp).total_cmp(&(self.allies[j].hp / self.allies[j].max_hp)))
                {
                    let tgt = &mut self.allies[best_u];
                    tgt.hp = (tgt.hp + cur_atk * 0.5).min(tgt.max_hp);
                    if a_spec.heal_sp_bonus > 0.0 && tgt.spec.sp_cost > 0.0 && !tgt.is_skill_active() {
                        tgt.sp = (tgt.sp + a_spec.heal_sp_bonus).min(tgt.spec.sp_cost);
                    }
                }
            }

            let mut ps_spawn_rc_out: Option<Option<(i32, i32)>> = None;
            {
                let a = &mut self.allies[uid];
                a.atk_cd = cur_bat;
                if a.ammo_left > 0 {
                    a.ammo_left = (a.ammo_left - a.spec.ammo_per_attack.max(1)).max(0);
                    if a.ammo_left <= 0 && a.skill_hp_applied > 0.0 {
                        a.max_hp = (a.max_hp - a.skill_hp_applied).max(300.0);
                        a.hp = a.hp.min(a.max_hp);
                        a.skill_hp_applied = 0.0;
                    }
                } else if ps_trigger {
                    a.sp = if a.spec.max_charges > 1 {
                        (a.sp - a.spec.sp_cost).max(0.0)
                    } else {
                        0.0
                    };
                    a.has_cast_skill = true;
                    a.skill_cast_count += 1;
                    if a.spec.dp_gen_amount > 0.0 {
                        self.dp = (self.dp + a.spec.dp_gen_amount).min(self.max_dp);
                    }
                    if a.spec.skill_cast_heal_ratio > 0.0 {
                        a.hp = (a.hp + a.max_hp * a.spec.skill_cast_heal_ratio).min(a.max_hp);
                    }
                    if a.spec.skill_cast_barrier_ratio > 0.0 {
                        let cap_b = a.max_hp
                            * a.spec
                                .barrier_max_ratio
                                .max(a.spec.skill_cast_barrier_ratio)
                                .max(3.0);
                        a.barrier_hp = (a.barrier_hp + a.max_hp * a.spec.skill_cast_barrier_ratio).min(cap_b);
                    }
                    if let Some(ref asp) = a_spec.auto_spawn {
                        if asp.trigger == AutoSpawnTrigger::OnSkillCast {
                            let rc = if !hit_targets.is_empty() {
                                Some(enemy_tile_rc(self.enemies[hit_targets[0]].row, self.enemies[hit_targets[0]].col))
                            } else {
                                None
                            };
                            ps_spawn_rc_out = Some(rc);
                        }
                    }
                } else if a.spec.sp_type == SpType::IncreaseWhenAttack && !sk_on && a.spec.sp_cost > 0.0 {
                    a.sp = (a.sp + 1.0 + a.spec.on_attack_sp).min(a.spec.sp_cost * a.spec.max_charges.max(1) as f64);
                } else if a.spec.on_attack_sp > 0.0 && !sk_on && a.spec.sp_cost > 0.0 {
                    a.sp = (a.sp + a.spec.on_attack_sp).min(a.spec.sp_cost * a.spec.max_charges.max(1) as f64);
                }
            }
            if let Some(rc) = ps_spawn_rc_out {
                self.spawn_auto_token_for_owner(uid, rc);
            }
        }
    }

    fn tick_enemy_deaths(&mut self) {
        let live_copy = self.live_eids.clone();
        let dep_copy = self.deployed_uids.clone();

        for eid in live_copy {
            if !self.enemies[eid].alive || self.enemies[eid].hp > 0.0 {
                continue;
            }
            let sp = &self.stage.enemy_specs[self.enemies[eid].spec_idx];

            // Phase 2 revive
            if sp.has_phase_revive && !self.enemies[eid].no_revive && !self.enemies[eid].revived_once && !self.enemies[eid].pit_killed {
                let old_blk = self.enemies[eid].blocked_by_uid;
                if old_blk >= 0 {
                    self.allies[old_blk as usize].blocked_enemy_ids.retain(|&x| x != eid);
                    self.enemies[eid].blocked_by_uid = -1;
                }
                let rev_dur = (if sp.phase_revive_duration > 0.0 {
                    sp.phase_revive_duration
                } else {
                    5.0
                })
                .max(3.0);
                let p2_hp = (sp.max_hp * (if sp.phase2_hp_ratio > 0.0 { sp.phase2_hp_ratio } else { 1.0 }).max(0.25)).max(100.0);
                let sh_stacks = sp.enemy_shield_stacks;
                let sp_name = sp.name.clone();
                let e = &mut self.enemies[eid];
                e.revived_once = true;
                e.max_hp = p2_hp;
                e.revive_invuln = rev_dur;
                e.revive_invuln_total = rev_dur;
                e.hp = (p2_hp * 0.01).max(1.0);
                e.shield_stacks = sh_stacks;
                if self.record_events && self.events.len() < 80 {
                    self.events.push(SimEventOut {
                        time_sec: (self.t * 10.0).round() / 10.0,
                        kind: "REVIVE".to_string(),
                        actor: sp_name,
                        col: e.col.round() as i32,
                        row: e.row.round() as i32,
                        detail: format!("2페이즈 전환 (무적·부동 {rev_dur:.0}s)"),
                    });
                }
                for (bi, grp) in self.stage.branch_spawns.iter().enumerate() {
                    if !self.triggered_branches[bi] {
                        self.triggered_branches[bi] = true;
                        for b_ev in &grp.spawns {
                            self.pending_branch_spawns.push((self.t + b_ev.rel_spawn_time, b_ev.clone()));
                        }
                    }
                }
                continue;
            }

            // Final death
            self.enemies[eid].alive = false;
            if !sp.not_count_in_total {
                self.killed += 1;
            }
            if self.stage.global_kill_dp_gain > 0.0 {
                self.dp = (self.dp + self.stage.global_kill_dp_gain).min(self.max_dp);
            }
            // Warfarin T1: enemy death in attack range grants +SP to self and 1 ally in range
            for &auid in &dep_copy {
                let k_sp = self.allies[auid].spec.kill_in_range_sp;
                if k_sp <= 0.0 || self.allies[auid].spec.is_trap {
                    continue;
                }
                let k_sk_on = self.allies[auid].is_skill_active();
                let in_k_rng = {
                    let k_mask = if k_sk_on {
                        &self.allies[auid].skill_mask
                    } else {
                        &self.allies[auid].base_mask
                    };
                    self.enemy_in_ally_mask(&self.enemies[eid], &self.allies[auid], k_mask)
                };
                if in_k_rng {
                    if !k_sk_on && self.allies[auid].spec.sp_cost > 0.0 {
                        let a = &mut self.allies[auid];
                        a.sp = (a.sp + k_sp).min(a.spec.sp_cost * a.spec.max_charges.max(1) as f64);
                    }
                    let mut best_u: Option<(usize, f64)> = None;
                    for &ouid in &dep_copy {
                        if ouid == auid || self.allies[ouid].spec.is_trap {
                            continue;
                        }
                        let ot = &self.allies[ouid];
                        let cap_sp = ot.spec.sp_cost * ot.spec.max_charges.max(1) as f64;
                        if ot.spec.sp_cost <= 0.0 || ot.is_skill_active() || ot.sp >= cap_sp {
                            continue;
                        }
                        let in_cells = if k_sk_on {
                            self.allies[auid].skill_mask.contains(ot.row, ot.col)
                        } else {
                            self.allies[auid].base_mask.contains(ot.row, ot.col)
                        };
                        if !in_cells {
                            continue;
                        }
                        let miss = ot.spec.sp_cost - ot.sp;
                        if best_u.is_none() || miss > best_u.unwrap().1 {
                            best_u = Some((ouid, miss));
                        }
                    }
                    if let Some((tu, _)) = best_u {
                        let ot = &mut self.allies[tu];
                        ot.sp = (ot.sp + k_sp).min(ot.spec.sp_cost * ot.spec.max_charges.max(1) as f64);
                    }
                }
            }
            let old_blk = self.enemies[eid].blocked_by_uid;
            if old_blk >= 0 {
                self.allies[old_blk as usize].blocked_enemy_ids.retain(|&x| x != eid);
                self.enemies[eid].blocked_by_uid = -1;
            }
            let dev_auid = self.enemies[eid].devoured_ally_uid;
            if dev_auid >= 0 {
                self.enemies[eid].devoured_ally_uid = -1;
                let du = dev_auid as usize;
                if du < self.allies.len() && self.allies[du].devoured_by_eid == eid as i32 {
                    self.allies[du].devoured_by_eid = -1;
                }
            }
            if sp.level_type == LevelType::Boss && self.record_events && self.events.len() < 80 {
                self.events.push(SimEventOut {
                    time_sec: (self.t * 10.0).round() / 10.0,
                    kind: "BOSS_KILL".to_string(),
                    actor: sp.name.clone(),
                    col: self.enemies[eid].col.round() as i32,
                    row: self.enemies[eid].row.round() as i32,
                    detail: "보스 처치".to_string(),
                });
            }

            // Death explosion & freeze on death
            let boom_scale = sp.death_boom_atk_scale;
            let freeze_death = sp.freeze_on_death_sec;
            if (boom_scale > 0.0 || freeze_death > 0.0) && self.enemies[eid].silenced_left <= 0.0 && !self.enemies[eid].pit_killed {
                let b_rad = (if sp.death_boom_radius > 0.0 { sp.death_boom_radius } else { 1.45 }).max(1.0) + 0.1;
                let boom_dmg = sp.atk * boom_scale;
                let ec = self.enemies[eid].col;
                let er = self.enemies[eid].row;
                for &auid in &dep_copy {
                    if !self.allies[auid].spec.is_trap
                        && (self.allies[auid].col as f64 - ec).hypot(self.allies[auid].row as f64 - er) <= b_rad
                    {
                        if boom_scale > 0.0 {
                            self.apply_damage_to_ally(auid, boom_dmg, DamageType::Arts, Some(eid), 0.0, 0.0, 0.0, ElemType::None, false);
                        }
                        if freeze_death > 0.0 {
                            self.apply_cold_to_ally(auid, freeze_death);
                        }
                    }
                }
            }
            if dev_auid >= 0 {
                let du = dev_auid as usize;
                if du < self.allies.len() && self.allies[du].deployed {
                    self.dismiss_unit(du, false, "포식자 처치 — 강제 퇴각(재배치 쿨다운 시작)");
                }
            }

            // Death-split child spawns
            let ds_sp = &self.stage.enemy_specs[self.enemies[eid].spec_idx];
            let ds_cnt = if ds_sp.death_spawn_consume_on_attack {
                self.enemies[eid].death_spawn_cnt_left
            } else {
                ds_sp.death_spawn_count
            };
            let ds_spec_opt = ds_sp.death_spawn_spec_idx;
            if ds_cnt > 0
                && !self.enemies[eid].no_death_spawn
                && !self.enemies[eid].is_spawned_child
                && self.enemies[eid].silenced_left <= 0.0
                && !self.enemies[eid].pit_killed
            {
                let (ec, er, rt_idx, step_idx, wave_idx, p_spec_idx) = {
                    let e = &self.enemies[eid];
                    (e.col, e.row, e.route_idx, e.step_idx, e.wave_idx, e.spec_idx)
                };
                for _ in 0..ds_cnt {
                    if let Some(c_idx) = ds_spec_opt {
                        let ceid = self.spawn_enemy_unit(c_idx, rt_idx, ec, er, step_idx, wave_idx, 0.0, 0.0, true);
                        self.enemies[ceid].no_death_spawn = true;
                        self.enemies[ceid].no_revive = true;
                        if !self.stage.enemy_specs[c_idx].not_count_in_total {
                            self.total_enemies += 1;
                        }
                    } else {
                        let ceid = self.spawn_enemy_unit(p_spec_idx, rt_idx, ec, er, step_idx, wave_idx, 0.0, 0.0, true);
                        let psp = &self.stage.enemy_specs[p_spec_idx];
                        let ce = &mut self.enemies[ceid];
                        ce.max_hp = (psp.max_hp * 0.35).max(200.0);
                        ce.hp = ce.max_hp;
                        ce.atk_override = Some((psp.atk * 0.65).max(50.0));
                        ce.speed_override = Some((psp.move_speed * 1.1).min(2.2));
                        ce.block_cost_override = Some(1);
                        ce.no_death_spawn = true;
                        ce.no_revive = true;
                        if !psp.not_count_in_total {
                            self.total_enemies += 1;
                        }
                    }
                }
            }
        }
    }

    fn tick_enemy_actions(&mut self, dt: f64) {
        let live_copy = self.live_eids.clone();
        let dep_copy = self.deployed_uids.clone();

        for eid in live_copy {
            {
                let e = &self.enemies[eid];
                if !e.alive
                    || e.invisible
                    || e.revive_invuln > 0.0
                    || e.unbalance_left > 0.0
                    || e.stun_left > 0.0
                    || e.frozen_left > 0.0
                    || e.levitate_left > 0.0
                    || e.sleep_left > 0.0
                    || e.fear_left > 0.0
                    || e.dormant_left > 0.0
                {
                    continue;
                }
            }

            let (eff_e_atk, _, _, eff_e_bat, _) = self.enemy_eff_stats(eid);
            let sp_idx = self.enemies[eid].spec_idx;
            let sp = &self.stage.enemy_specs[sp_idx];
            let e_dmg_t = if self.enemies[eid].altar_enhanced && sp.altar_immune_and_arts {
                DamageType::Arts
            } else if sp.deals_arts {
                DamageType::Arts
            } else if sp.has_physic_dmg_type {
                DamageType::Physical
            } else if sp.deals_true_damage {
                DamageType::True
            } else {
                DamageType::Physical
            };
            let e_ep_type = if sp.ep_damage_ratio > 0.0 && self.enemies[eid].silenced_left <= 0.0 {
                sp.elemental_type
            } else {
                ElemType::None
            };
            let e_ep_per_hit = if e_ep_type != ElemType::None {
                eff_e_atk * sp.ep_damage_ratio
            } else {
                0.0
            };

            // (8.0) Periodic Summon skill
            if let Some(sum_idx) = sp.summon_spec_idx {
                if !self.enemies[eid].no_summon
                    && sp.summon_cooldown > 0.0
                    && self.enemies[eid].summon_casts < 4
                    && self.enemies[eid].silenced_left <= 0.0
                {
                    self.enemies[eid].summon_cd = (self.enemies[eid].summon_cd - dt).max(0.0);
                    if self.enemies[eid].summon_cd <= 0.0 {
                        let (ec, er, rt_idx, step_idx, wave_idx) = {
                            let e = &self.enemies[eid];
                            (e.col, e.row, e.route_idx, e.step_idx, e.wave_idx)
                        };
                        let sum_cnt = sp.summon_count.max(1);
                        let sum_cd = sp.summon_cooldown;
                        for _ in 0..sum_cnt {
                            let ceid = self.spawn_enemy_unit(sum_idx, rt_idx, ec, er, step_idx, wave_idx, 0.0, 0.0, true);
                            self.enemies[ceid].no_summon = true;
                            self.enemies[ceid].no_death_spawn = true;
                            if !self.stage.enemy_specs[sum_idx].not_count_in_total {
                                self.total_enemies += 1;
                            }
                        }
                        self.enemies[eid].summon_casts += 1;
                        self.enemies[eid].summon_cd = sum_cd;
                    }
                }
            }

            let sp = &self.stage.enemy_specs[sp_idx];
            // (8.1) Enemy Healer
            if sp.is_enemy_healer && self.enemies[eid].silenced_left <= 0.0 {
                self.enemies[eid].heal_skill_cd = (self.enemies[eid].heal_skill_cd - dt).max(0.0);
                if self.enemies[eid].heal_skill_cd <= 0.0 {
                    let h_rad = (if sp.heal_radius > 0.0 {
                        sp.heal_radius
                    } else if sp.range_radius > 0.0 {
                        sp.range_radius
                    } else {
                        2.5
                    })
                    .max(1.8)
                        + 0.25;
                    let ec = self.enemies[eid].col;
                    let er = self.enemies[eid].row;
                    let mut hurt: Vec<usize> = self
                        .live_eids
                        .iter()
                        .copied()
                        .filter(|&oeid| {
                            let oe = &self.enemies[oeid];
                            oe.alive && oe.hp < oe.max_hp && (oe.col - ec).hypot(oe.row - er) <= h_rad
                        })
                        .collect();
                    if !hurt.is_empty() {
                        hurt.sort_by(|&i, &j| {
                            (self.enemies[i].hp / self.enemies[i].max_hp.max(1.0))
                                .total_cmp(&(self.enemies[j].hp / self.enemies[j].max_hp.max(1.0)))
                        });
                        let heal_amt = (eff_e_atk * sp.heal_scale.max(0.5)).max(50.0);
                        let h_tgts = sp.heal_targets.max(1) as usize;
                        for oeid in hurt.into_iter().take(h_tgts) {
                            let oe = &mut self.enemies[oeid];
                            oe.hp = (oe.hp + heal_amt).min(oe.max_hp);
                        }
                        self.enemies[eid].heal_skill_cd = (if sp.heal_cooldown > 0.0 {
                            sp.heal_cooldown
                        } else {
                            eff_e_bat
                        })
                        .max(1.0);
                        if sp.only_heal_dmg_type {
                            continue;
                        }
                    }
                }
            }

            if sp.apply_way == ApplyWay::None
                && sp.aoe_skill_radius <= 0.0
                && sp.power_skill_atk_scale <= 0.0
                && sp.dot_skill_dps <= 0.0
                && sp.bind_duration <= 0.0
            {
                continue;
            }

            let ec = self.enemies[eid].col;
            let er = self.enemies[eid].row;

            // (8.2) Bind skill
            if sp.bind_duration > 0.0 && sp.bind_cooldown > 0.0 && self.enemies[eid].silenced_left <= 0.0 {
                self.enemies[eid].bind_cd = (self.enemies[eid].bind_cd - dt).max(0.0);
                if self.enemies[eid].bind_cd <= 0.0 {
                    let b_rad = (if sp.bind_range > 0.0 {
                        sp.bind_range
                    } else if sp.range_radius > 0.0 {
                        sp.range_radius
                    } else {
                        2.8
                    })
                    .max(1.8)
                        + 0.25;
                    if let Some(bt) = dep_copy
                        .iter()
                        .copied()
                        .filter(|&auid| {
                            let al = &self.allies[auid];
                            !al.spec.is_trap
                                && !al.is_untargetable_ranged()
                                && al.bind_left <= 0.0
                                && (al.col as f64 - ec).hypot(al.row as f64 - er) <= b_rad
                        })
                        .max_by_key(|&auid| (self.allies[auid].spec.taunt, self.allies[auid].deploy_order))
                    {
                        self.allies[bt].bound_by_eid = eid as i32;
                        self.allies[bt].bind_left = sp.bind_duration;
                        self.allies[bt].bind_dps = eff_e_atk * (if sp.bind_dps_scale > 0.0 { sp.bind_dps_scale } else { 0.45 }).max(0.2);
                        self.enemies[eid].bind_cd = sp.bind_cooldown;
                    }
                }
            }

            // (8.3) Burning DoT skill (Talulah)
            if sp.dot_skill_dps > 0.0 && sp.dot_skill_cooldown > 0.0 && self.enemies[eid].silenced_left <= 0.0 {
                self.enemies[eid].dot_skill_cd = (self.enemies[eid].dot_skill_cd - dt).max(0.0);
                if self.enemies[eid].dot_skill_cd <= 0.0 {
                    let d_rad = (if sp.range_radius > 0.0 { sp.range_radius } else { 3.0 }).max(2.8) + 0.35;
                    if let Some(dt_u) = dep_copy
                        .iter()
                        .copied()
                        .filter(|&auid| {
                            let al = &self.allies[auid];
                            !al.spec.is_trap
                                && !al.is_untargetable_ranged()
                                && (al.col as f64 - ec).hypot(al.row as f64 - er) <= d_rad
                        })
                        .max_by_key(|&auid| (self.allies[auid].spec.taunt, self.allies[auid].deploy_order))
                    {
                        let al = &mut self.allies[dt_u];
                        al.dot_burn_dps = al.dot_burn_dps.max(sp.dot_skill_dps);
                        al.dot_burn_left = al.dot_burn_left.max(sp.dot_skill_duration);
                        al.dot_burn_burst = al.dot_burn_burst.max(sp.dot_skill_burst_dmg);
                        let cd_m = if self.enemies[eid].hp / self.enemies[eid].max_hp.max(1.0) <= 0.5 {
                            1.0
                        } else {
                            1.8
                        };
                        self.enemies[eid].dot_skill_cd = sp.dot_skill_cooldown * cd_m;
                    }
                }
            }

            // (8a) Boss / Elite AoE skill
            if sp.aoe_skill_radius > 0.0 && sp.aoe_skill_cooldown > 0.0 {
                self.enemies[eid].aoe_skill_cd = (self.enemies[eid].aoe_skill_cd - dt).max(0.0);
                if self.enemies[eid].aoe_skill_cd <= 0.0 {
                    let s_rad = sp.aoe_skill_radius + 0.25;
                    let hit_allies: Vec<usize> = dep_copy
                        .iter()
                        .copied()
                        .filter(|&auid| {
                            !self.allies[auid].spec.is_trap
                                && (self.allies[auid].col as f64 - ec).hypot(self.allies[auid].row as f64 - er) <= s_rad
                        })
                        .collect();
                    if !hit_allies.is_empty() {
                        let sk_atk = eff_e_atk * sp.aoe_skill_atk_scale;
                        let def_ign = sp.def_ignore_pct;
                        let res_ign = sp.res_ignore_flat;
                        let aspd_db = sp.skill_aspd_debuff;
                        let aspd_dur = sp.skill_aspd_debuff_dur;
                        let cold_d = sp.cold_duration;
                        let aoe_cd = sp.aoe_skill_cooldown;
                        let sil_off = self.enemies[eid].silenced_left <= 0.0;
                        for auid in hit_allies {
                            self.apply_damage_to_ally(auid, sk_atk, e_dmg_t, Some(eid), def_ign, res_ign, e_ep_per_hit, e_ep_type, false);
                            if aspd_db < 0.0 && aspd_dur > 0.0 {
                                self.allies[auid].aspd_debuff = self.allies[auid].aspd_debuff.min(aspd_db);
                                self.allies[auid].aspd_debuff_left = self.allies[auid].aspd_debuff_left.max(aspd_dur);
                            }
                            if cold_d > 0.0 && sil_off {
                                self.apply_cold_to_ally(auid, cold_d);
                            }
                        }
                        self.enemies[eid].aoe_skill_cd = aoe_cd;
                        self.enemies[eid].atk_cd = self.enemies[eid].atk_cd.max(1.0);
                        continue;
                    }
                }
            }

            // (8a-2) Power / Spear skill (Patriot throwspear!)
            let sp = &self.stage.enemy_specs[sp_idx];
            if sp.power_skill_atk_scale > 0.0 && sp.power_skill_cooldown > 0.0 {
                let pwr_ready = !sp.has_phase_revive || self.enemies[eid].revived_once || sp.phase1_def_bonus <= 0.0;
                if pwr_ready {
                    self.enemies[eid].power_skill_cd = (self.enemies[eid].power_skill_cd - dt).max(0.0);
                    if self.enemies[eid].power_skill_cd <= 0.0 {
                        let p_tgt = match sp.power_skill_target_mode {
                            PowerTargetMode::FarthestRanged => {
                                // Patriot Spear Throw strictly targets high-ground (ranged) units only.
                                dep_copy
                                    .iter()
                                    .copied()
                                    .filter(|&auid| {
                                        !self.allies[auid].spec.is_trap
                                            && !self.allies[auid].is_untargetable_ranged()
                                            && self
                                                .stage
                                                .cell(self.allies[auid].row, self.allies[auid].col)
                                                .map_or(false, |cl| cl.is_highland || cl.buildable == BuildableType::Ranged)
                                    })
                                    .max_by(|&i, &j| {
                                        let di = (self.allies[i].col as f64 - ec).hypot(self.allies[i].row as f64 - er);
                                        let dj = (self.allies[j].col as f64 - ec).hypot(self.allies[j].row as f64 - er);
                                        di.total_cmp(&dj)
                                            .then_with(|| self.allies[i].deploy_order.cmp(&self.allies[j].deploy_order))
                                    })
                            }
                            PowerTargetMode::Aggro => {
                                if sp.power_skill_range > 1.0 {
                                    let p_rad = sp.power_skill_range + 0.35;
                                    dep_copy
                                        .iter()
                                        .copied()
                                        .filter(|&auid| {
                                            let al = &self.allies[auid];
                                            !al.spec.is_trap
                                                && !al.is_untargetable_ranged()
                                                && (al.col as f64 - ec).hypot(al.row as f64 - er) <= p_rad
                                        })
                                        .max_by_key(|&auid| (self.allies[auid].spec.taunt, self.allies[auid].deploy_order))
                                } else if self.enemies[eid].blocked_by_uid >= 0
                                    && self.allies[self.enemies[eid].blocked_by_uid as usize].deployed
                                {
                                    Some(self.enemies[eid].blocked_by_uid as usize)
                                } else {
                                    None
                                }
                            }
                        };
                        if let Some(p_uid) = p_tgt {
                            let p_dt = if sp.power_skill_is_physical {
                                DamageType::Physical
                            } else if sp.power_skill_is_arts {
                                DamageType::Arts
                            } else if sp.deals_true_damage {
                                DamageType::True
                            } else {
                                e_dmg_t
                            };
                            let spear_dmg = eff_e_atk * sp.power_skill_atk_scale;
                            let def_ign = sp.def_ignore_pct;
                            let res_ign = sp.res_ignore_flat;
                            let p_cd = sp.power_skill_cooldown;
                            let is_spear = sp.power_skill_target_mode == PowerTargetMode::FarthestRanged;
                            let sp_name = sp.name.clone();
                            self.apply_damage_to_ally(p_uid, spear_dmg, p_dt, Some(eid), def_ign, res_ign, e_ep_per_hit, e_ep_type, false);
                            if self.record_frames {
                                let tgt_c = self.allies[p_uid].col as f64;
                                let tgt_r = self.allies[p_uid].row as f64;
                                let tz = self.tile_z(self.allies[p_uid].row, self.allies[p_uid].col);
                                self.emit_projectile(
                                    ec,
                                    er,
                                    0.24,
                                    tgt_c,
                                    tgt_r,
                                    tz,
                                    if is_spear { "enemy_spear" } else if p_dt == DamageType::Arts { "enemy_arts" } else { "enemy_phys" },
                                    if is_spear { 0.72 } else { 0.44 },
                                    true,
                                );
                                if is_spear {
                                    self.emit_blast(
                                        tgt_c,
                                        tgt_r,
                                        0.95,
                                        false,
                                        sp_name.clone(),
                                        "circle",
                                        0.65,
                                    );
                                }
                            }
                            if is_spear && self.record_events && self.events.len() < 80 {
                                let tgt_al = &self.allies[p_uid];
                                self.events.push(SimEventOut {
                                    time_sec: (self.t * 10.0).round() / 10.0,
                                    kind: "SKILL".to_string(),
                                    actor: sp_name,
                                    col: tgt_al.col,
                                    row: tgt_al.row,
                                    detail: format!("창던지기 → {} (물리 {})", tgt_al.spec.label, spear_dmg.round() as i32),
                                });
                            }
                            self.enemies[eid].power_skill_cd = p_cd;
                            self.enemies[eid].atk_cd = self.enemies[eid].atk_cd.max(0.8);
                            continue;
                        }
                    }
                }
            }

            // (8b) Standard attack cycle
            self.enemies[eid].atk_cd = (self.enemies[eid].atk_cd - dt).max(0.0);
            if self.enemies[eid].atk_cd > 1e-6 {
                continue;
            }
            let sp = &self.stage.enemy_specs[sp_idx];
            let eff_ranged_rad = if self.enemies[eid].revived_once && sp.phase2_range_radius > 0.5 {
                sp.phase2_range_radius
            } else if matches!(sp.apply_way, ApplyWay::Ranged | ApplyWay::All) {
                sp.range_radius
            } else {
                0.0
            };
            let eff_multi_cnt = (sp.multi_target_count
                + if self.enemies[eid].altar_enhanced {
                    sp.altar_buff_extra_targets
                } else {
                    0
                })
            .max(1) as usize;

            let mut target_allies: Vec<usize> = Vec::new();
            let mut is_ranged_shot = false;
            if self.enemies[eid].blocked_by_uid >= 0 && self.allies[self.enemies[eid].blocked_by_uid as usize].deployed {
                target_allies.push(self.enemies[eid].blocked_by_uid as usize);
            } else if eff_ranged_rad > 0.5 {
                let r_rad = eff_ranged_rad + 0.15;
                let mut cands: Vec<usize> = dep_copy
                    .iter()
                    .copied()
                    .filter(|&auid| {
                        let al = &self.allies[auid];
                        !al.spec.is_trap
                            && !al.is_untargetable_ranged()
                            && (al.col as f64 - ec).hypot(al.row as f64 - er) <= r_rad
                    })
                    .collect();
                if !cands.is_empty() {
                    cands.sort_by(|&i, &j| {
                        (self.allies[j].spec.taunt, self.allies[j].deploy_order)
                            .cmp(&(self.allies[i].spec.taunt, self.allies[i].deploy_order))
                    });
                    target_allies = cands.into_iter().take(eff_multi_cnt).collect();
                    is_ranged_shot = true;
                }
            }

            if !target_allies.is_empty() {
                let prim = target_allies[0];
                let e_hits = if sp.has_phase_revive && !self.enemies[eid].revived_once && sp.phase1_hit_count > 1 {
                    sp.phase1_hit_count
                } else {
                    sp.hit_count.max(1)
                };
                let sp_splash = sp.splash_radius;
                let def_ign = sp.def_ignore_pct;
                let res_ign = sp.res_ignore_flat;
                let sp_def_dn_pct = sp.splash_def_down_pct;
                let sp_def_dn_flat = sp.def_down_flat;
                let sp_cold = sp.cold_duration;
                let sp_stun = sp.stun_on_hit_sec;
                let sp_stun_cd = sp.stun_skill_cooldown;
                let sil_off = self.enemies[eid].silenced_left <= 0.0;
                let rng_rad_sp = sp.range_radius;

                if self.record_frames {
                    let e_fly = sp.motion == MotionMode::Fly;
                    let ez = if e_fly { 0.56 } else { 0.16 };
                    let p_targets: &[usize] = if is_ranged_shot && sp_splash > 0.0 {
                        &target_allies[..1]
                    } else {
                        &target_allies[..target_allies.len().min(3)]
                    };
                    for &auid in p_targets {
                        let tc = self.allies[auid].col as f64;
                        let tr = self.allies[auid].row as f64;
                        let tz = self.tile_z(self.allies[auid].row, self.allies[auid].col);
                        let dist = (tc - ec).hypot(tr - er);
                        let (ekind, edur) = if !is_ranged_shot && dist <= 1.2 {
                            ("enemy_melee", 0.26)
                        } else if e_dmg_t == DamageType::Arts {
                            ("enemy_arts", (0.36 + dist * 0.05).min(0.64))
                        } else {
                            ("enemy_phys", (0.36 + dist * 0.05).min(0.64))
                        };
                        self.emit_projectile(ec, er, ez, tc, tr, tz, ekind, edur, sp_splash > 0.0);
                    }
                    if is_ranged_shot && sp_splash > 0.0 {
                        let pc = self.allies[prim].col as f64;
                        let pr = self.allies[prim].row as f64;
                        let e_actor = self.stage.enemy_specs[self.enemies[eid].spec_idx].name.clone();
                        self.emit_blast(
                            pc,
                            pr,
                            sp_splash.clamp(0.6, 2.0),
                            e_dmg_t == DamageType::Arts,
                            e_actor,
                            "circle",
                            0.40,
                        );
                    }
                }

                if is_ranged_shot && sp_splash > 0.0 {
                    let sp_r = sp_splash + 0.08;
                    let pc = self.allies[prim].col as f64;
                    let pr = self.allies[prim].row as f64;
                    let mut victims: Vec<usize> = dep_copy
                        .iter()
                        .copied()
                        .filter(|&auid| {
                            !self.allies[auid].spec.is_trap
                                && (self.allies[auid].col as f64 - pc).hypot(self.allies[auid].row as f64 - pr) <= sp_r
                        })
                        .collect();
                    if !victims.contains(&prim) {
                        victims.push(prim);
                    }
                    for auid in victims {
                        for _ in 0..e_hits {
                            self.apply_damage_to_ally(auid, eff_e_atk, e_dmg_t, Some(eid), def_ign, res_ign, e_ep_per_hit, e_ep_type, false);
                        }
                        if sp_def_dn_pct > 0.0 {
                            self.allies[auid].def_debuff_pct = self.allies[auid].def_debuff_pct.max(sp_def_dn_pct);
                            self.allies[auid].def_debuff_left = self.allies[auid].def_debuff_left.max(5.0);
                        }
                        if sp_def_dn_flat > 0.0 {
                            self.allies[auid].def_debuff_flat = (self.allies[auid].def_debuff_flat + sp_def_dn_flat).min(400.0);
                            self.allies[auid].def_debuff_flat_left = self.allies[auid].def_debuff_flat_left.max(10.0);
                        }
                        if sp_cold > 0.0 && sil_off {
                            self.apply_cold_to_ally(auid, sp_cold);
                        }
                    }
                } else {
                    let apply_stun = sp_stun > 0.0 && self.enemies[eid].stun_cd <= 0.0 && sil_off;
                    for &auid in &target_allies {
                        for _ in 0..e_hits {
                            self.apply_damage_to_ally(auid, eff_e_atk, e_dmg_t, Some(eid), def_ign, res_ign, e_ep_per_hit, e_ep_type, false);
                        }
                        if apply_stun {
                            self.allies[auid].stun_left = self.allies[auid].stun_left.max(sp_stun);
                        }
                        if sp_def_dn_pct > 0.0 {
                            self.allies[auid].def_debuff_pct = self.allies[auid].def_debuff_pct.max(sp_def_dn_pct);
                            self.allies[auid].def_debuff_left = self.allies[auid].def_debuff_left.max(5.0);
                        }
                        if sp_def_dn_flat > 0.0 {
                            self.allies[auid].def_debuff_flat = (self.allies[auid].def_debuff_flat + sp_def_dn_flat).min(400.0);
                            self.allies[auid].def_debuff_flat_left = self.allies[auid].def_debuff_flat_left.max(10.0);
                        }
                        if sp_cold > 0.0 && sil_off {
                            self.apply_cold_to_ally(auid, sp_cold);
                        }
                    }
                    if apply_stun {
                        self.enemies[eid].stun_cd = (if sp_stun_cd > 0.0 { sp_stun_cd } else { 8.0 }).max(4.0);
                    }
                }

                self.enemies[eid].atk_cd = eff_e_bat;
                if self.stage.enemy_specs[self.enemies[eid].spec_idx].death_spawn_consume_on_attack
                    && self.enemies[eid].death_spawn_cnt_left > 1
                {
                    self.enemies[eid].death_spawn_cnt_left -= 1;
                }
                let sd_on_atk = self.stage.enemy_specs[self.enemies[eid].spec_idx].self_destruct_on_attack;
                if sd_on_atk && sil_off {
                    let sd_rad_base = self.stage.enemy_specs[self.enemies[eid].spec_idx].death_boom_radius.max(1.25);
                    let sd_r = sd_rad_base + 0.08;
                    let pc = self.allies[prim].col as f64;
                    let pr = self.allies[prim].row as f64;
                    let extra_victims: Vec<usize> = dep_copy
                        .iter()
                        .copied()
                        .filter(|&auid| {
                            !self.allies[auid].spec.is_trap
                                && !target_allies.contains(&auid)
                                && (self.allies[auid].col as f64 - pc).hypot(self.allies[auid].row as f64 - pr) <= sd_r
                        })
                        .collect();
                    for auid in extra_victims {
                        self.apply_damage_to_ally(auid, eff_e_atk, e_dmg_t, Some(eid), def_ign, res_ign, e_ep_per_hit, e_ep_type, false);
                    }
                    let blk_uid = self.enemies[eid].blocked_by_uid;
                    if blk_uid >= 0 {
                        self.allies[blk_uid as usize].blocked_enemy_ids.retain(|&x| x != eid);
                        self.enemies[eid].blocked_by_uid = -1;
                    }
                    self.enemies[eid].hp = 0.0;
                    self.enemies[eid].alive = false;
                    if self.record_frames {
                        let e_actor = self.stage.enemy_specs[self.enemies[eid].spec_idx].name.clone();
                        self.emit_blast(
                            (self.enemies[eid].col * 100.0).round() / 100.0,
                            (self.enemies[eid].row * 100.0).round() / 100.0,
                            sd_rad_base,
                            e_dmg_t == DamageType::Arts,
                            e_actor,
                            "circle",
                            0.9,
                        );
                    }
                } else if is_ranged_shot && rng_rad_sp <= 4.5 {
                    self.enemies[eid].firing_halt_left = (eff_e_bat * 0.65).min(1.35);
                }
            }
        }
    }

    pub fn record_frame(&mut self) {
        let cur_t = self.t;
        let rows = self.stage.rows;
        let cols = self.stage.cols;

        let mut fr_e: Vec<SimFrameEnemyOut> = Vec::new();
        for (eid, e) in self.enemies.iter().enumerate() {
            if !e.alive || e.invisible {
                continue;
            }
            let sp = &self.stage.enemy_specs[e.spec_idx];
            fr_e.push(SimFrameEnemyOut {
                uid: eid as i32,
                col: (e.col * 100.0).round() / 100.0,
                row: (e.row * 100.0).round() / 100.0,
                hp_ratio: ((e.hp / e.max_hp.max(1.0)).clamp(0.0, 1.0) * 100.0).round() / 100.0,
                is_fly: sp.motion == MotionMode::Fly,
                is_boss: sp.level_type == LevelType::Boss,
                is_stealth: sp.is_stealth,
                name: sp.name.clone(),
                is_reviving: e.revive_invuln > 0.0,
                enemy_id: sp.enemy_id.clone(),
            });
        }

        let mut fr_a: Vec<SimFrameAllyOut> = Vec::new();
        for a in &self.allies {
            if !a.deployed {
                continue;
            }
            let own_active = a.is_skill_active();
            let tok_owner_active = a.spec.is_token
                && a.spec.owner_uid >= 0
                && (a.spec.owner_uid as usize) < self.allies.len()
                && self.allies[a.spec.owner_uid as usize].is_skill_active();
            let sk_act = own_active || tok_owner_active;
            let has_sk = !a.spec.is_token
                && !a.spec.is_trap
                && (a.spec.sp_cost > 0.0 || a.spec.is_ammo_skill || a.spec.duration > 0.0);
            let sp_r = if has_sk && a.spec.sp_cost > 0.0 && !own_active {
                ((a.sp / a.spec.sp_cost).clamp(0.0, 1.0) * 100.0).round() / 100.0
            } else {
                0.0
            };
            let sp_rdy = has_sk && a.spec.sp_cost > 0.0 && !own_active && a.sp >= a.spec.sp_cost - 1e-6;
            let sk_r = if a.ammo_left > 0 && a.spec.ammo_max > 0 {
                ((a.ammo_left as f64 / a.spec.ammo_max as f64).clamp(0.0, 1.0) * 100.0).round() / 100.0
            } else if a.skill_left > 0.0 && a.spec.duration > 0.0 {
                ((a.skill_left / a.spec.duration).clamp(0.0, 1.0) * 100.0).round() / 100.0
            } else if a.infinite_on {
                1.0
            } else {
                0.0
            };
            fr_a.push(SimFrameAllyOut {
                col: a.col,
                row: a.row,
                hp_ratio: ((a.hp / a.max_hp.max(1.0)).clamp(0.0, 1.0) * 100.0).round() / 100.0,
                skill_active: sk_act,
                is_token: a.spec.is_token,
                label: a.spec.label.clone(),
                direction: a.direction,
                role_tag: a.spec.role_tag.clone(),
                deploy_order: a.deploy_order,
                owner_rc: a.spec.owner_rc,
                shield_stacks: a.shield_stacks,
                barrier_ratio: ((a.barrier_hp / a.max_hp.max(1.0)).clamp(0.0, 3.0) * 100.0).round() / 100.0,
                has_skill: has_sk,
                sp_ratio: sp_r,
                sp_ready: sp_rdy,
                skill_ratio: sk_r,
                ammo_left: a.ammo_left,
                ammo_max: if a.spec.is_ammo_skill { a.spec.ammo_max } else { 0 },
                is_infinite_active: a.infinite_on,
                icon_id: a.spec.icon_id.clone(),
            });
            // Render Ulpianus S3 / return-position marker ONLY while dashed away from original tile
            if a.spec.is_anchor_dash_skill && a.anchor_dashed {
                fr_a.push(SimFrameAllyOut {
                    col: a.orig_col,
                    row: a.orig_row,
                    hp_ratio: 1.0,
                    skill_active: true,
                    is_token: true,
                    label: if a.spec.return_marker_label.is_empty() {
                        "헷갈리지 않는 방향".to_string()
                    } else {
                        a.spec.return_marker_label.clone()
                    },
                    direction: a.direction,
                    role_tag: "복귀 위치".to_string(),
                    deploy_order: 0,
                    owner_rc: Some((a.row, a.col)),
                    shield_stacks: 0,
                    barrier_ratio: 0.0,
                    has_skill: false,
                    sp_ratio: 0.0,
                    sp_ready: false,
                    skill_ratio: 0.0,
                    ammo_left: 0,
                    ammo_max: 0,
                    is_infinite_active: false,
                    icon_id: if a.spec.return_marker_icon_id.is_empty() {
                        "token_10039_ulpia_block".to_string()
                    } else {
                        a.spec.return_marker_icon_id.clone()
                    },
                });
            }
        }

        // Player-placed mine/bomb cards
        for dev in &self.devices {
            if dev.active && !dev.triggered && dev.is_player_card && matches!(dev.kind, DeviceKind::Mine | DeviceKind::Bomb) {
                let arm_r = if dev.arm_total <= 0.0 {
                    1.0
                } else {
                    (((1.0 - dev.arm_left / dev.arm_total).clamp(0.0, 1.0)) * 100.0).round() / 100.0
                };
                let ready = dev.arm_left <= 1e-6;
                fr_a.push(SimFrameAllyOut {
                    col: dev.col,
                    row: dev.row,
                    hp_ratio: 1.0,
                    skill_active: ready,
                    is_token: true,
                    label: if dev.kind == DeviceKind::Mine { "지뢰".to_string() } else { "폭탄".to_string() },
                    direction: 0,
                    role_tag: "방해지뢰".to_string(),
                    deploy_order: 0,
                    owner_rc: None,
                    shield_stacks: 0,
                    barrier_ratio: 0.0,
                    has_skill: true,
                    sp_ratio: arm_r,
                    sp_ready: ready,
                    skill_ratio: if ready { 1.0 } else { 0.0 },
                    ammo_left: 0,
                    ammo_max: 0,
                    is_infinite_active: false,
                    icon_id: if dev.kind == DeviceKind::Mine {
                        "trap_012_mine".to_string()
                    } else {
                        "trap_018_bomb".to_string()
                    },
                });
            }
        }

        let (next_deploy_label, next_deploy_cost) = match self.next_waiting_unit() {
            Some(uid) => (
                self.allies[uid].spec.label.clone(),
                self.effective_deploy_cost(uid).round() as i32,
            ),
            None => (String::new(), 0),
        };

        self.active_blasts.retain(|b| cur_t <= b.start_t + b.dur + 1e-6);
        let cur_blasts: Vec<SimFrameBlastOut> = self
            .active_blasts
            .iter()
            .map(|b| {
                let prog = ((cur_t - b.start_t) / b.dur).clamp(0.0, 1.0);
                SimFrameBlastOut {
                    id: b.id,
                    col: b.col,
                    row: b.row,
                    radius: b.radius,
                    is_arts: b.is_arts,
                    actor: b.actor.clone(),
                    shape: b.shape,
                    progress: (prog * 1000.0).round() / 1000.0,
                    dur: (b.dur * 100.0).round() / 100.0,
                }
            })
            .collect();

        self.active_projectiles.retain(|p| cur_t <= p.start_t + p.dur + 0.06);
        let cur_projectiles: Vec<SimFrameProjectileOut> = self
            .active_projectiles
            .iter()
            .take(48)
            .map(|p| {
                let raw_u = (cur_t - p.start_t) / p.dur;
                // Offset slightly above 0 on the spawn frame so the bolt is already leaving the muzzle
                let prog = (raw_u * 0.90 + 0.10).clamp(0.08, 1.0);
                SimFrameProjectileOut {
                    id: p.id,
                    from_col: (p.from_col * 100.0).round() / 100.0,
                    from_row: (p.from_row * 100.0).round() / 100.0,
                    from_z: (p.from_z * 100.0).round() / 100.0,
                    to_col: (p.to_col * 100.0).round() / 100.0,
                    to_row: (p.to_row * 100.0).round() / 100.0,
                    to_z: (p.to_z * 100.0).round() / 100.0,
                    progress: (prog * 100.0).round() / 100.0,
                    dur: (p.dur * 100.0).round() / 100.0,
                    kind: p.kind.to_string(),
                    skill_boost: p.skill_boost,
                }
            })
            .collect();

        let mut cur_cds: Vec<(String, f64)> = self
            .allies
            .iter()
            .filter(|u| !u.deployed && !u.spec.is_token && !u.spec.is_trap && u.cooldown_left > 1e-6)
            .map(|u| (u.spec.label.clone(), (u.cooldown_left * 10.0).round() / 10.0))
            .collect();
        cur_cds.sort_by(|a, b| a.1.total_cmp(&b.1));

        // Dynamic per-frame Danger Zone cells
        let cell_n = (rows * cols).max(1) as usize;
        let mut dyn_th = vec![0.0_f64; cell_n];
        let mut dyn_ex = vec![0.0_f64; cell_n];
        for e in &self.enemies {
            if !e.alive || e.invisible {
                continue;
            }
            let er = e.row.round() as i32;
            let ec = e.col.round() as i32;
            if er < 0 || er >= rows || ec < 0 || ec >= cols {
                continue;
            }
            let sp = &self.stage.enemy_specs[e.spec_idx];
            let state_mult = if e.wait_left > 0.0 {
                1.45
            } else if e.blocked_by_uid >= 0 {
                1.25
            } else {
                1.0
            };
            let val_th = sp.threat_weight * state_mult;
            dyn_th[(er * cols + ec) as usize] += val_th;
            for (dr, dc) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let nr = er + dr;
                let nc = ec + dc;
                if nr >= 0 && nr < rows && nc >= 0 && nc < cols {
                    dyn_th[(nr * cols + nc) as usize] += val_th * 0.28;
                }
            }
            if sp.apply_way != ApplyWay::None {
                let mut e_atk_f = (sp.atk / 350.0) * if sp.deals_arts || sp.deals_true_damage { 1.35 } else { 1.0 };
                e_atk_f *= 1.0
                    + if sp.splash_radius > 0.0 { 0.6 } else { 0.0 }
                    + if sp.aoe_skill_radius > 0.0 { 0.5 } else { 0.0 };
                dyn_ex[(er * cols + ec) as usize] += e_atk_f * if sp.level_type == LevelType::Boss { 1.8 } else { 0.9 };
                let is_r_e = matches!(sp.apply_way, ApplyWay::Ranged | ApplyWay::All) && sp.range_radius > 0.5;
                let p_rad = (if is_r_e { sp.range_radius } else { 0.0 })
                    .max(sp.aoe_skill_radius)
                    .max(sp.aura_radius);
                if p_rad >= 0.9 {
                    let r_int = p_rad.min(4.0).ceil() as i32;
                    for nr in (er - r_int).max(0)..=(er + r_int).min(rows - 1) {
                        for nc in (ec - r_int).max(0)..=(ec + r_int).min(cols - 1) {
                            let d_pt = ((nr - er) as f64).hypot((nc - ec) as f64);
                            if d_pt <= p_rad + 0.15 {
                                let fall = 1.0 - 0.35 * (d_pt / (p_rad + 0.15).max(1.0));
                                dyn_ex[(nr * cols + nc) as usize] += e_atk_f * 0.55 * fall;
                            }
                        }
                    }
                }
            }
        }
        let mut danger_cells: Vec<(i32, i32, f64, f64)> = Vec::new();
        for rr in 0..rows {
            for cc in 0..cols {
                let idx = (rr * cols + cc) as usize;
                let tn = (dyn_th[idx] / self.stage_ref_threat).min(1.0);
                let en_v = (dyn_ex[idx] / 3.0).min(1.0);
                if tn.max(en_v) >= 0.24 {
                    danger_cells.push((rr, cc, (tn * 100.0).round() / 100.0, (en_v * 100.0).round() / 100.0));
                }
            }
        }

        self.frames.push(SimFrameOut {
            time_sec: (cur_t * 10.0).round() / 10.0,
            dp: (self.dp * 10.0).round() / 10.0,
            life_points: self.life_points,
            killed: self.killed,
            total_enemies: self.total_enemies,
            enemies: fr_e,
            allies: fr_a,
            deploy_used: self.active_deploy_used(),
            deploy_limit: self.stage.char_limit,
            next_deploy_label,
            next_deploy_cost,
            retreat_count: self.retreats,
            blasts: cur_blasts,
            projectiles: cur_projectiles,
            cooldowns: cur_cds,
            danger_cells,
        });
    }

    pub fn run_to_end(&mut self, dt: f64) -> SimResultOut {
        if self.record_frames {
            self.record_frame();
        }
        while !self.is_done() {
            self.step_tick(dt);
            if self.record_frames && self.t >= self.next_snap_t - 1e-6 {
                self.record_frame();
                self.next_snap_t += self.snapshot_interval;
            }
        }
        if self.record_frames {
            let need_final = self
                .frames
                .last()
                .map_or(true, |f| (f.time_sec - (self.t * 10.0).round() / 10.0).abs() > 1e-6);
            if need_final {
                self.record_frame();
            }
        }
        self.build_result()
    }

    pub fn build_result(&self) -> SimResultOut {
        let all_resolved = self.next_spawn_idx >= self.stage.spawns.len()
            && self.pending_branch_spawns.is_empty()
            && self.pending_booms.is_empty()
            && self.enemies.iter().all(|e| {
                let sp = &self.stage.enemy_specs[e.spec_idx];
                !e.alive || (sp.is_untargetable && sp.not_count_in_total)
            });
        let cleared = self.life_points > 0 && all_resolved;
        let stars = if !cleared {
            0
        } else if self.life_points >= self.stage.max_lp {
            3
        } else {
            2
        };

        let mut unkilled_dmg_prog = 0.0_f64;
        let mut boss_dmg_prog = 0.0_f64;
        for e in &self.enemies {
            let sp = &self.stage.enemy_specs[e.spec_idx];
            if sp.not_count_in_total {
                continue;
            }
            let is_killed = !e.alive && !e.leaked;
            let rem_hp_r = if is_killed {
                0.0
            } else {
                (e.hp / e.max_hp.max(1.0)).clamp(0.0, 1.0)
            };
            if !is_killed {
                if sp.has_phase_revive && !e.no_revive {
                    if !e.revived_once {
                        unkilled_dmg_prog += 0.5 * (1.0 - rem_hp_r);
                    } else if e.revive_invuln > 0.0 {
                        unkilled_dmg_prog += 0.5;
                    } else {
                        unkilled_dmg_prog += 0.5 + 0.5 * (1.0 - rem_hp_r);
                    }
                } else {
                    unkilled_dmg_prog += 1.0 - rem_hp_r;
                }
            }
            if sp.level_type == LevelType::Boss {
                if is_killed {
                    boss_dmg_prog += if sp.has_phase_revive && !e.no_revive { 2.0 } else { 1.0 };
                } else if sp.has_phase_revive && !e.no_revive {
                    if !e.revived_once {
                        boss_dmg_prog += 1.0 - rem_hp_r;
                    } else if e.revive_invuln > 0.0 {
                        boss_dmg_prog += 1.0;
                    } else {
                        boss_dmg_prog += 1.0 + (1.0 - rem_hp_r);
                    }
                } else {
                    boss_dmg_prog += 1.0 - rem_hp_r;
                }
            }
        }

        SimResultOut {
            cleared,
            stars,
            life_points_left: self.life_points,
            max_life_points: self.stage.max_lp,
            enemies_killed: self.killed,
            total_enemies: self.total_enemies,
            leaked_count: self.leaked,
            ally_deaths: self.ally_deaths,
            duration_sec: (self.t * 10.0).round() / 10.0,
            peak_dp_wait_sec: (self.peak_dp_wait * 10.0).round() / 10.0,
            retreats: self.retreats,
            unkilled_damage_progress: (unkilled_dmg_prog * 10000.0).round() / 10000.0,
            boss_damage_progress: (boss_dmg_prog * 10000.0).round() / 10000.0,
            events: self.events.clone(),
            frames_json: if self.record_frames {
                serde_json::to_string(&self.frames).unwrap_or_default()
            } else {
                String::new()
            },
        }
    }
}
