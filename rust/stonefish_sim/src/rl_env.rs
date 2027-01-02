use std::sync::Arc;

use pyo3::prelude::*;
use rayon::prelude::*;

use crate::engine::SimWorld;
use crate::types::{CompiledStage, EpisodeInput, LevelType, SimResultOut, StageData};

/// Bitmask flags controlling early-stop events for `step_until` / `step_until_all`.
pub const RL_EVENT_MASK_CHANGE: u32 = 1 << 0;
pub const RL_EVENT_ENEMY_SPAWN: u32 = 1 << 1;
pub const RL_EVENT_ALLY_DOWN: u32 = 1 << 2;
pub const RL_EVENT_LEAK: u32 = 1 << 3;
pub const RL_EVENT_SKILL_READY: u32 = 1 << 4;
pub const RL_EVENT_ALLY_LOW_HP: u32 = 1 << 5;
pub const RL_EVENT_ALL: u32 = RL_EVENT_MASK_CHANGE
    | RL_EVENT_ENEMY_SPAWN
    | RL_EVENT_ALLY_DOWN
    | RL_EVENT_LEAK
    | RL_EVENT_SKILL_READY
    | RL_EVENT_ALLY_LOW_HP;

/// Compact dense RL observation vector extracted from `SimWorld`:
/// - Global (8 floats): [t/300, dp/99, lp/max_lp, killed/total, leaked/max_lp, deploy_used/char_limit, active_enemies/20, boss_hp_ratio]
/// - Per-ally (K x 10 floats): [deployed, hp_ratio, sp_ratio, skill_active, cd_ratio, cost/40, blocked_cnt/4, row/12, col/16, is_ready_deploy]
/// - Nearest 12 live enemies sorted by remaining_steps (12 x 7 floats): [alive, hp_ratio, rem_steps/20, row/12, col/16, is_boss, is_blocked]
pub fn extract_obs(world: &SimWorld) -> Vec<f32> {
    let k = world.allies.len();
    let max_e = 12usize;
    let mut obs = Vec::with_capacity(8 + k * 10 + max_e * 7);

    let active_enemies = world.enemies.iter().filter(|e| e.alive && !e.invisible).count();
    let boss_hp_r = world
        .enemies
        .iter()
        .filter(|e| e.alive && world.stage.enemy_specs[e.spec_idx].level_type == LevelType::Boss)
        .map(|e| (e.hp / e.max_hp.max(1.0)).clamp(0.0, 1.0))
        .fold(0.0_f64, f64::max);
    let deploy_used = world.active_deploy_used() as f64;

    obs.push((world.t / 300.0) as f32);
    obs.push((world.dp / 99.0) as f32);
    obs.push((world.life_points as f64 / world.stage.max_lp.max(1) as f64) as f32);
    obs.push((world.killed as f64 / world.total_enemies.max(1) as f64) as f32);
    obs.push((world.leaked as f64 / world.stage.max_lp.max(1) as f64) as f32);
    obs.push((deploy_used / world.stage.char_limit.max(1) as f64) as f32);
    obs.push((active_enemies as f64 / 20.0).min(1.5) as f32);
    obs.push(boss_hp_r as f32);

    for (uid, a) in world.allies.iter().enumerate() {
        let hp_r = if a.deployed {
            (a.hp / a.max_hp.max(1.0)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let sp_r = if a.deployed && a.spec.sp_cost > 0.0 {
            (a.sp / a.spec.sp_cost).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let sk_act = if a.deployed && a.is_skill_active() { 1.0 } else { 0.0 };
        let cd_r = (a.cooldown_left / a.spec.respawn_time.max(1.0)).clamp(0.0, 1.0);
        let cost = a.current_deploy_cost();
        let ready_dep = if world.can_deploy_unit(uid) { 1.0 } else { 0.0 };
        obs.push(if a.deployed { 1.0 } else { 0.0 });
        obs.push(hp_r as f32);
        obs.push(sp_r as f32);
        obs.push(sk_act as f32);
        obs.push(cd_r as f32);
        obs.push((cost / 40.0) as f32);
        obs.push((a.blocked_enemy_ids.len() as f64 / 4.0).min(1.5) as f32);
        obs.push((a.row as f64 / world.stage.rows.max(1) as f64) as f32);
        obs.push((a.col as f64 / world.stage.cols.max(1) as f64) as f32);
        obs.push(ready_dep as f32);
    }

    let mut live_sorted: Vec<(usize, f64)> = world
        .enemies
        .iter()
        .filter(|e| e.alive && !e.invisible)
        .map(|e| (e.eid, e.remaining_steps(world.routes())))
        .collect();
    live_sorted.sort_by(|a, b| a.1.total_cmp(&b.1));

    for i in 0..max_e {
        if let Some(&(eid, rem)) = live_sorted.get(i) {
            let e = &world.enemies[eid];
            let is_boss = if world.stage.enemy_specs[e.spec_idx].level_type == LevelType::Boss {
                1.0
            } else {
                0.0
            };
            obs.push(1.0);
            obs.push((e.hp / e.max_hp.max(1.0)).clamp(0.0, 1.0) as f32);
            obs.push((rem / 20.0).min(2.0) as f32);
            obs.push((e.row / world.stage.rows.max(1) as f64) as f32);
            obs.push((e.col / world.stage.cols.max(1) as f64) as f32);
            obs.push(is_boss);
            obs.push(if e.blocked_by_uid >= 0 { 1.0 } else { 0.0 });
        } else {
            obs.extend_from_slice(&[0.0; 7]);
        }
    }
    obs
}

/// Legal action mask of length `1 + 3 * K`:
/// - `0`: NOOP (always valid)
/// - `1..=K`: Deploy ally `uid = idx - 1`
/// - `(K+1)..=(2K)`: Cast manual skill on deployed ally `uid = idx - 1 - K`
/// - `(2K+1)..=(3K)`: Retreat deployed ally `uid = idx - 1 - 2K`
pub fn compute_action_mask(world: &SimWorld) -> Vec<bool> {
    let k = world.allies.len();
    let mut mask = vec![false; 1 + 3 * k];
    mask[0] = true;

    for (uid, a) in world.allies.iter().enumerate() {
        // Deploy (uses the exact same legality check as `SimWorld::deploy_unit`)
        if world.can_deploy_unit(uid) {
            mask[1 + uid] = true;
        }
        // Cast skill
        if a.deployed
            && !a.spec.is_trap
            && !a.is_skill_active()
            && a.spec.sp_cost > 0.0
            && a.sp >= a.spec.sp_cost
            && a.doll_left <= 0.0
        {
            mask[1 + k + uid] = true;
        }
        // Retreat
        if a.deployed && !a.spec.is_trap && !a.spec.pre_deployed {
            mask[1 + 2 * k + uid] = true;
        }
    }
    mask
}

/// Tile-aware legal action mask of length `1 + 3 * K`:
/// identical to `compute_action_mask`, except deploy bits check `can_deploy_unit_ready`
/// (DP/cooldown/deploy-limit/owner) instead of the compiled template tile.
pub fn compute_tile_aware_action_mask(world: &SimWorld) -> Vec<bool> {
    let k = world.allies.len();
    let mut mask = vec![false; 1 + 3 * k];
    mask[0] = true;

    for (uid, a) in world.allies.iter().enumerate() {
        if world.can_deploy_unit_ready(uid) {
            mask[1 + uid] = true;
        }
        if a.deployed
            && !a.spec.is_trap
            && !a.is_skill_active()
            && a.spec.sp_cost > 0.0
            && a.sp >= a.spec.sp_cost
            && a.doll_left <= 0.0
        {
            mask[1 + k + uid] = true;
        }
        if a.deployed && !a.spec.is_trap && !a.spec.pre_deployed {
            mask[1 + 2 * k + uid] = true;
        }
    }
    mask
}

pub struct RlEnvCore {
    pub stage: Arc<StageData>,
    pub base_input: EpisodeInput,
    pub world: SimWorld,
    pub dt: f64,
    pub ticks_per_step: usize,
    prev_killed: i32,
    prev_lp: i32,
    prev_ally_deaths: i32,
    terminal_scored: bool,
}

impl RlEnvCore {
    pub fn new(stage: Arc<StageData>, mut base_input: EpisodeInput, dt: f64, ticks_per_step: usize) -> Self {
        base_input.manual_control = true;
        let world = SimWorld::new(Arc::clone(&stage), &base_input, false);
        let lp = world.life_points;
        Self {
            stage,
            base_input,
            world,
            dt: dt.max(1.0 / 60.0),
            ticks_per_step: ticks_per_step.max(1),
            prev_killed: 0,
            prev_lp: lp,
            prev_ally_deaths: 0,
            terminal_scored: false,
        }
    }

    pub fn reset(&mut self) -> (Vec<f32>, Vec<bool>) {
        self.world = SimWorld::new(Arc::clone(&self.stage), &self.base_input, false);
        self.prev_killed = 0;
        self.prev_lp = self.world.life_points;
        self.prev_ally_deaths = 0;
        self.terminal_scored = false;
        (extract_obs(&self.world), compute_action_mask(&self.world))
    }

    fn apply_action(&mut self, action: usize) {
        let k = self.world.allies.len();
        if action >= 1 && action <= k {
            self.world.deploy_unit(action - 1);
        } else if action > k && action <= 2 * k {
            self.world.cast_skill(action - 1 - k);
        } else if action > 2 * k && action <= 3 * k {
            self.world.dismiss_unit(action - 1 - 2 * k, true, "RL 퇴각");
        }
    }

    fn compute_step_reward(&mut self) -> (f32, bool) {
        let dk = self.world.killed - self.prev_killed;
        let dlp = self.world.life_points - self.prev_lp; // <= 0
        let ddeath = self.world.ally_deaths - self.prev_ally_deaths;
        self.prev_killed = self.world.killed;
        self.prev_lp = self.world.life_points;
        self.prev_ally_deaths = self.world.ally_deaths;

        let total_e = self.world.total_enemies.max(1) as f64;
        let mut reward = (dk as f64 / total_e) * 10.0 + (dlp as f64) * 4.0 - (ddeath as f64) * 0.5;
        let done = self.world.is_done();
        if done && !self.terminal_scored {
            let res = self.world.build_result();
            if res.cleared {
                reward += if res.stars == 3 { 15.0 } else { 8.0 };
            } else {
                reward -= 10.0;
            }
            self.terminal_scored = true;
        }
        (reward as f32, done)
    }

    /// Advance `ticks` ticks without acting, accumulating reward (used by WAIT/HOLD).
    fn advance_ticks(&mut self, ticks: usize) -> (Vec<f32>, f32, bool, Vec<bool>) {
        for _ in 0..ticks.max(1) {
            if self.world.is_done() {
                break;
            }
            self.world.step_tick(self.dt);
        }
        let (reward, done) = self.compute_step_reward();
        (
            extract_obs(&self.world),
            reward,
            done,
            compute_action_mask(&self.world),
        )
    }

    /// Deploy `uid` onto an explicit tile/facing (the action the policy's tile pointer selects).
    ///
    /// `base_cells`/`skill_cells` come from the Python range projection for `(operator, row, col,
    /// direction)`; passing empty lists keeps the range compiled for the original tile.
    /// Returns `(ok, obs, reward, done, mask)`.
    pub fn deploy_at(
        &mut self,
        uid: usize,
        row: i32,
        col: i32,
        direction: i32,
        base_cells: Vec<(i32, i32)>,
        skill_cells: Vec<(i32, i32)>,
    ) -> (bool, Vec<f32>, f32, bool, Vec<bool>) {
        if self.world.is_done() {
            let (reward, done) = self.compute_step_reward();
            return (false, extract_obs(&self.world), reward, done, compute_action_mask(&self.world));
        }
        let ok = self
            .world
            .deploy_unit_at(uid, row, col, direction, &base_cells, &skill_cells);
        let (obs, reward, done, mask) = self.advance_ticks(self.ticks_per_step);
        (ok, obs, reward, done, mask)
    }

    /// Tile-aware deploy followed by the same event-driven advance as `step_until`,
    /// watching `compute_tile_aware_action_mask` so readiness changes fire even when
    /// another operator occupies the compiled template tile.
    pub fn deploy_at_until(
        &mut self,
        uid: usize,
        row: i32,
        col: i32,
        direction: i32,
        base_cells: Vec<(i32, i32)>,
        skill_cells: Vec<(i32, i32)>,
        max_ticks: usize,
        event_mask: u32,
    ) -> (bool, Vec<f32>, f32, bool, Vec<bool>, usize) {
        if self.world.is_done() {
            let (obs, reward, done, mask, elapsed) =
                self.step_until_internal(0, max_ticks, event_mask, true);
            return (false, obs, reward, done, mask, elapsed);
        }
        let ok = self
            .world
            .deploy_unit_at(uid, row, col, direction, &base_cells, &skill_cells);
        let (obs, reward, done, mask, elapsed) =
            self.step_until_internal(0, max_ticks, event_mask, true);
        (ok, obs, reward, done, mask, elapsed)
    }

    pub fn step(&mut self, action: usize) -> (Vec<f32>, f32, bool, Vec<bool>) {
        if !self.world.is_done() {
            self.apply_action(action);
            for _ in 0..self.ticks_per_step {
                if self.world.is_done() {
                    break;
                }
                self.world.step_tick(self.dt);
            }
        }
        let (reward, done) = self.compute_step_reward();
        (
            extract_obs(&self.world),
            reward,
            done,
            compute_action_mask(&self.world),
        )
    }

    /// Event-driven step: applies `action`, then advances tick-by-tick until the episode ends,
    /// `max_ticks` is reached, or any event bit enabled in `event_mask` triggers.
    /// Returns `(obs, reward, done, mask, elapsed_ticks)`.
    pub fn step_until(
        &mut self,
        action: usize,
        max_ticks: usize,
        event_mask: u32,
    ) -> (Vec<f32>, f32, bool, Vec<bool>, usize) {
        self.step_until_internal(action, max_ticks, event_mask, false)
    }

    pub fn step_until_internal(
        &mut self,
        action: usize,
        max_ticks: usize,
        event_mask: u32,
        tile_aware: bool,
    ) -> (Vec<f32>, f32, bool, Vec<bool>, usize) {
        let mask_of = |w: &SimWorld| {
            if tile_aware {
                compute_tile_aware_action_mask(w)
            } else {
                compute_action_mask(w)
            }
        };
        if self.world.is_done() {
            let (reward, done) = self.compute_step_reward();
            return (extract_obs(&self.world), reward, done, mask_of(&self.world), 0);
        }

        self.apply_action(action);

        let k = self.world.allies.len();
        let watch_mask = (event_mask & RL_EVENT_MASK_CHANGE) != 0;
        let watch_skill = (event_mask & RL_EVENT_SKILL_READY) != 0;
        let watch_spawn = (event_mask & RL_EVENT_ENEMY_SPAWN) != 0;
        let watch_down = (event_mask & RL_EVENT_ALLY_DOWN) != 0;
        let watch_leak = (event_mask & RL_EVENT_LEAK) != 0;
        let watch_low_hp = (event_mask & RL_EVENT_ALLY_LOW_HP) != 0;

        let base_mask = if watch_mask || watch_skill {
            Some(mask_of(&self.world))
        } else {
            None
        };
        let base_enemies_len = self.world.enemies.len();
        let base_ally_deaths = self.world.ally_deaths;
        let base_leaked = self.world.leaked;
        let base_low_hp: Vec<bool> = if watch_low_hp {
            self.world
                .allies
                .iter()
                .map(|a| a.deployed && a.hp < a.max_hp * 0.35)
                .collect()
        } else {
            Vec::new()
        };

        let cap = max_ticks.max(1);
        let mut elapsed_ticks = 0usize;
        let mut cached_mask: Option<Vec<bool>> = None;

        for tick_i in 1..=cap {
            if self.world.is_done() {
                break;
            }
            self.world.step_tick(self.dt);
            elapsed_ticks = tick_i;
            if self.world.is_done() {
                cached_mask = None;
                break;
            }

            let mut triggered = false;
            if watch_down && self.world.ally_deaths > base_ally_deaths {
                triggered = true;
            } else if watch_leak && self.world.leaked > base_leaked {
                triggered = true;
            } else if watch_spawn && self.world.enemies.len() > base_enemies_len {
                triggered = true;
            } else if watch_low_hp {
                for (i, a) in self.world.allies.iter().enumerate() {
                    if a.deployed && a.hp < a.max_hp * 0.35 && !base_low_hp.get(i).copied().unwrap_or(false) {
                        triggered = true;
                        break;
                    }
                }
            }

            if !triggered && (watch_mask || watch_skill) {
                let cur_mask = mask_of(&self.world);
                if let Some(ref bm) = base_mask {
                    if watch_mask && cur_mask != *bm {
                        triggered = true;
                    } else if watch_skill {
                        for idx in (1 + k)..=(2 * k) {
                            if cur_mask[idx] && !bm[idx] {
                                triggered = true;
                                break;
                            }
                        }
                    }
                }
                if triggered || tick_i == cap {
                    cached_mask = Some(cur_mask);
                }
            }

            if triggered {
                break;
            }
        }

        let (reward, done) = self.compute_step_reward();
        let final_mask = cached_mask.unwrap_or_else(|| mask_of(&self.world));
        (
            extract_obs(&self.world),
            reward,
            done,
            final_mask,
            elapsed_ticks,
        )
    }

    #[allow(dead_code)]
    pub fn result(&self) -> SimResultOut {
        self.world.build_result()
    }
}

#[pyclass]
#[derive(Clone)]
pub struct NativeEnvSnapshot {
    world: SimWorld,
    prev_killed: i32,
    prev_lp: i32,
    prev_ally_deaths: i32,
    terminal_scored: bool,
    #[pyo3(get)]
    pub time_sec: f64,
}

#[pyclass]
pub struct NativeBattleEnv {
    core: RlEnvCore,
}

#[pymethods]
impl NativeBattleEnv {
    #[new]
    #[pyo3(signature = (stage, episode_json, dt = 0.03333333333333333, ticks_per_step = 15))]
    pub fn new(
        stage: &CompiledStage,
        episode_json: &str,
        dt: f64,
        ticks_per_step: usize,
    ) -> PyResult<Self> {
        let input = EpisodeInput::from_json_str(episode_json)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        Ok(Self {
            core: RlEnvCore::new(Arc::clone(&stage.data), input, dt, ticks_per_step),
        })
    }

    pub fn reset(&mut self) -> (Vec<f32>, Vec<bool>) {
        self.core.reset()
    }

    pub fn step(&mut self, action: usize) -> (Vec<f32>, f32, bool, Vec<bool>) {
        self.core.step(action)
    }

    #[pyo3(signature = (action, max_ticks = 300, event_mask = RL_EVENT_MASK_CHANGE))]
    pub fn step_until(
        &mut self,
        action: usize,
        max_ticks: usize,
        event_mask: u32,
    ) -> (Vec<f32>, f32, bool, Vec<bool>, usize) {
        self.core.step_until(action, max_ticks, event_mask)
    }

    #[pyo3(signature = (action, max_ticks = 300, event_mask = RL_EVENT_MASK_CHANGE))]
    pub fn step_until_tile_aware(
        &mut self,
        action: usize,
        max_ticks: usize,
        event_mask: u32,
    ) -> (Vec<f32>, f32, bool, Vec<bool>, usize) {
        self.core
            .step_until_internal(action, max_ticks, event_mask, true)
    }

    #[pyo3(signature = (uid, row, col, direction, base_cells = Vec::new(), skill_cells = Vec::new()))]
    pub fn deploy_at(
        &mut self,
        uid: usize,
        row: i32,
        col: i32,
        direction: i32,
        base_cells: Vec<(i32, i32)>,
        skill_cells: Vec<(i32, i32)>,
    ) -> (bool, Vec<f32>, f32, bool, Vec<bool>) {
        self.core
            .deploy_at(uid, row, col, direction, base_cells, skill_cells)
    }

    #[pyo3(signature = (uid, row, col, direction, max_ticks = 300, event_mask = RL_EVENT_MASK_CHANGE, base_cells = Vec::new(), skill_cells = Vec::new()))]
    pub fn deploy_at_until(
        &mut self,
        uid: usize,
        row: i32,
        col: i32,
        direction: i32,
        max_ticks: usize,
        event_mask: u32,
        base_cells: Vec<(i32, i32)>,
        skill_cells: Vec<(i32, i32)>,
    ) -> (bool, Vec<f32>, f32, bool, Vec<bool>, usize) {
        self.core.deploy_at_until(
            uid,
            row,
            col,
            direction,
            base_cells,
            skill_cells,
            max_ticks,
            event_mask,
        )
    }

    /// WAIT: advance without acting (default one `ticks_per_step`).
    #[pyo3(signature = (ticks = None))]
    pub fn wait(&mut self, ticks: Option<usize>) -> (Vec<f32>, f32, bool, Vec<bool>) {
        self.core.advance_ticks(ticks.unwrap_or(self.core.ticks_per_step))
    }

    /// HOLD: run to the end (or `max_ticks`) without acting, returning accumulated reward.
    #[pyo3(signature = (max_ticks = None))]
    pub fn hold(&mut self, max_ticks: Option<usize>) -> (Vec<f32>, f32, bool, Vec<bool>) {
        let cap = max_ticks.unwrap_or(usize::MAX / 2);
        let mut total = 0.0_f32;
        let mut steps = 0usize;
        loop {
            if self.core.world.is_done() || steps >= cap {
                break;
            }
            let (obs, reward, done, mask) = self.core.advance_ticks(self.core.ticks_per_step);
            total += reward;
            steps += self.core.ticks_per_step;
            if done {
                return (obs, total, true, mask);
            }
        }
        (
            extract_obs(&self.core.world),
            total,
            self.core.world.is_done(),
            compute_action_mask(&self.core.world),
        )
    }

    pub fn action_space_size(&self) -> usize {
        1 + 3 * self.core.world.allies.len()
    }

    pub fn obs_size(&self) -> usize {
        8 + self.core.world.allies.len() * 10 + 12 * 7
    }

    pub fn current_time(&self) -> f64 {
        self.core.world.t
    }

    pub fn is_done(&self) -> bool {
        self.core.world.is_done()
    }

    /// Capture a lightweight deterministic snapshot of the full battle state (`SimWorld` + reward counters).
    pub fn snapshot(&self) -> NativeEnvSnapshot {
        NativeEnvSnapshot {
            world: self.core.world.clone(),
            prev_killed: self.core.prev_killed,
            prev_lp: self.core.prev_lp,
            prev_ally_deaths: self.core.prev_ally_deaths,
            terminal_scored: self.core.terminal_scored,
            time_sec: self.core.world.t,
        }
    }

    /// Restore the battle environment to a previously captured `NativeEnvSnapshot`, returning `(obs, mask)`.
    pub fn restore(&mut self, snap: &NativeEnvSnapshot) -> (Vec<f32>, Vec<bool>) {
        self.core.world = snap.world.clone();
        self.core.prev_killed = snap.prev_killed;
        self.core.prev_lp = snap.prev_lp;
        self.core.prev_ally_deaths = snap.prev_ally_deaths;
        self.core.terminal_scored = snap.terminal_scored;
        (
            extract_obs(&self.core.world),
            compute_tile_aware_action_mask(&self.core.world),
        )
    }

    /// Terminal (or current) simulation result — required by the Python rollout/eval stack
    /// (`src/ml/rl_eval.py`, `src/ml/rcsp/rl_v2.py`). Wrapped into the pyclass result type,
    /// because `SimResultOut` itself is not exposed to Python.
    pub fn result(&self) -> crate::NativeSimResult {
        crate::NativeSimResult::from(self.core.world.build_result())
    }

    /// Tile-independent deploy readiness for tile-aware Python action masks.
    pub fn deploy_ready_mask(&self) -> Vec<bool> {
        (0..self.core.world.allies.len())
            .map(|uid| self.core.world.can_deploy_unit_ready(uid))
            .collect()
    }

    /// Exact current legality of every row-major tile for one unit, including DP/cooldown,
    /// buildability and occupancy. Python intersects this with its direction/range candidates.
    pub fn legal_deploy_tile_mask(&self, uid: usize) -> Vec<bool> {
        let rows = self.core.world.stage.rows as usize;
        let cols = self.core.world.stage.cols as usize;
        let mut mask = vec![false; rows * cols];
        for row in 0..rows {
            for col in 0..cols {
                mask[row * cols + col] = self
                    .core
                    .world
                    .can_deploy_unit_at(uid, row as i32, col as i32);
            }
        }
        mask
    }
}

/// GIL-free multi-threaded parallel RL environment batch (`rayon::par_iter_mut`).
#[pyclass]
pub struct NativeVecEnv {
    envs: Vec<RlEnvCore>,
}

#[pymethods]
impl NativeVecEnv {
    #[new]
    #[pyo3(signature = (stage, episode_jsons, dt = 0.03333333333333333, ticks_per_step = 15))]
    pub fn new(
        stage: &CompiledStage,
        episode_jsons: Vec<String>,
        dt: f64,
        ticks_per_step: usize,
    ) -> PyResult<Self> {
        let mut envs = Vec::with_capacity(episode_jsons.len());
        for j in episode_jsons {
            let input = EpisodeInput::from_json_str(&j)
                .map_err(pyo3::exceptions::PyValueError::new_err)?;
            envs.push(RlEnvCore::new(Arc::clone(&stage.data), input, dt, ticks_per_step));
        }
        Ok(Self { envs })
    }

    pub fn num_envs(&self) -> usize {
        self.envs.len()
    }

    pub fn reset_all(&mut self, py: Python<'_>) -> (Vec<Vec<f32>>, Vec<Vec<bool>>) {
        let results: Vec<(Vec<f32>, Vec<bool>)> = py.allow_threads(|| {
            self.envs.par_iter_mut().map(|env| env.reset()).collect()
        });
        let mut obs = Vec::with_capacity(results.len());
        let mut masks = Vec::with_capacity(results.len());
        for (o, m) in results {
            obs.push(o);
            masks.push(m);
        }
        (obs, masks)
    }

    pub fn step_all(
        &mut self,
        py: Python<'_>,
        actions: Vec<usize>,
    ) -> PyResult<(Vec<Vec<f32>>, Vec<f32>, Vec<bool>, Vec<Vec<bool>>)> {
        if actions.len() != self.envs.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "actions len {} != num_envs {}",
                actions.len(),
                self.envs.len()
            )));
        }
        let results: Vec<(Vec<f32>, f32, bool, Vec<bool>)> = py.allow_threads(|| {
            self.envs
                .par_iter_mut()
                .zip(actions.par_iter())
                .map(|(env, &act)| env.step(act))
                .collect()
        });
        let mut obs = Vec::with_capacity(results.len());
        let mut rewards = Vec::with_capacity(results.len());
        let mut dones = Vec::with_capacity(results.len());
        let mut masks = Vec::with_capacity(results.len());
        for (o, r, d, m) in results {
            obs.push(o);
            rewards.push(r);
            dones.push(d);
            masks.push(m);
        }
        Ok((obs, rewards, dones, masks))
    }

    #[pyo3(signature = (actions, max_ticks = 300, event_mask = RL_EVENT_MASK_CHANGE))]
    pub fn step_until_all(
        &mut self,
        py: Python<'_>,
        actions: Vec<usize>,
        max_ticks: usize,
        event_mask: u32,
    ) -> PyResult<(Vec<Vec<f32>>, Vec<f32>, Vec<bool>, Vec<Vec<bool>>, Vec<usize>)> {
        if actions.len() != self.envs.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "actions len {} != num_envs {}",
                actions.len(),
                self.envs.len()
            )));
        }
        let results: Vec<(Vec<f32>, f32, bool, Vec<bool>, usize)> = py.allow_threads(|| {
            self.envs
                .par_iter_mut()
                .zip(actions.par_iter())
                .map(|(env, &act)| env.step_until(act, max_ticks, event_mask))
                .collect()
        });
        let mut obs = Vec::with_capacity(results.len());
        let mut rewards = Vec::with_capacity(results.len());
        let mut dones = Vec::with_capacity(results.len());
        let mut masks = Vec::with_capacity(results.len());
        let mut elapsed = Vec::with_capacity(results.len());
        for (o, r, d, m, t) in results {
            obs.push(o);
            rewards.push(r);
            dones.push(d);
            masks.push(m);
            elapsed.push(t);
        }
        Ok((obs, rewards, dones, masks, elapsed))
    }
}
