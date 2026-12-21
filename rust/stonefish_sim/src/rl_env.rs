use std::sync::Arc;

use pyo3::prelude::*;
use rayon::prelude::*;

use crate::engine::SimWorld;
use crate::types::{CompiledStage, EpisodeInput, LevelType, SimResultOut, StageData};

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
    let deploy_used = world
        .allies
        .iter()
        .filter(|a| a.deployed && a.spec.uses_deploy_limit)
        .count() as f64;

    obs.push((world.t / 300.0) as f32);
    obs.push((world.dp / 99.0) as f32);
    obs.push((world.life_points as f64 / world.stage.max_lp.max(1) as f64) as f32);
    obs.push((world.killed as f64 / world.total_enemies.max(1) as f64) as f32);
    obs.push((world.leaked as f64 / world.stage.max_lp.max(1) as f64) as f32);
    obs.push((deploy_used / world.stage.char_limit.max(1) as f64) as f32);
    obs.push((active_enemies as f64 / 20.0).min(1.5) as f32);
    obs.push(boss_hp_r as f32);

    let can_more_deploy = (deploy_used as i32) < world.stage.char_limit;
    for a in &world.allies {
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
        let ready_dep = if !a.deployed
            && !a.permanently_retired
            && a.cooldown_left <= 0.0
            && world.dp >= cost
            && (!a.spec.uses_deploy_limit || can_more_deploy)
        {
            1.0
        } else {
            0.0
        };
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
        .map(|e| (e.eid, e.remaining_steps(&world.stage.routes)))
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
    let dep_used = world
        .allies
        .iter()
        .filter(|a| a.deployed && a.spec.uses_deploy_limit)
        .count() as i32;

    for (uid, a) in world.allies.iter().enumerate() {
        // Deploy
        if !a.deployed
            && !a.permanently_retired
            && a.cooldown_left <= 0.0
            && !a.spec.excluded
            && (a.spec.unlock_at_sec <= 0.0 || world.t >= a.spec.unlock_at_sec - 1e-6)
            && (!a.spec.is_trap || a.trap_stock > 0)
            && (!a.spec.is_token || (a.spec.owner_uid >= 0 && world.allies[a.spec.owner_uid as usize].deployed))
            && (!a.spec.uses_deploy_limit || dep_used < world.stage.char_limit)
            && world.dp >= a.current_deploy_cost()
        {
            let occ = !a.spec.is_trap
                && world
                    .allies
                    .iter()
                    .any(|o| o.deployed && !o.spec.is_trap && o.row == a.row && o.col == a.col);
            if !occ {
                mask[1 + uid] = true;
            }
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

    pub fn step(&mut self, action: usize) -> (Vec<f32>, f32, bool, Vec<bool>) {
        let k = self.world.allies.len();
        if action >= 1 && action <= k {
            self.world.deploy_unit(action - 1);
        } else if action > k && action <= 2 * k {
            self.world.cast_skill(action - 1 - k);
        } else if action > 2 * k && action <= 3 * k {
            self.world.dismiss_unit(action - 1 - 2 * k, true, "RL 퇴각");
        }
        self.advance(self.ticks_per_step)
    }

    /// Deploy `uid` onto an explicit tile/facing (the action the policy's tile pointer selects).
    ///
    /// `base_cells`/`skill_cells` come from the Python range projection for `(operator, row, col,
    /// direction)`; passing empty lists keeps the range compiled for the original tile.
    pub fn deploy_at(
        &mut self,
        uid: usize,
        row: i32,
        col: i32,
        direction: i32,
        base_cells: Vec<(i32, i32)>,
        skill_cells: Vec<(i32, i32)>,
    ) -> (bool, Vec<f32>, f32, bool, Vec<bool>) {
        let ok = self
            .world
            .deploy_unit_at(uid, row, col, direction, &base_cells, &skill_cells);
        let (obs, reward, done, mask) = self.advance(self.ticks_per_step);
        (ok, obs, reward, done, mask)
    }

    /// `WAIT`: advance `ticks` ticks (default one step) without acting.
    pub fn wait(&mut self, ticks: Option<usize>) -> (Vec<f32>, f32, bool, Vec<bool>) {
        let n = ticks.unwrap_or(self.ticks_per_step).max(1);
        self.advance(n)
    }

    /// `HOLD`: run to episode end (or `max_ticks`) without acting — the hands-free finish.
    pub fn hold(&mut self, max_ticks: Option<usize>) -> (Vec<f32>, f32, bool, Vec<bool>) {
        let cap = max_ticks.unwrap_or(1_000_000);
        let mut total_reward = 0.0_f32;
        let mut ticks = 0usize;
        loop {
            if self.world.is_done() || ticks >= cap {
                break;
            }
            let step_ticks = self.ticks_per_step;
            let (_obs, reward, done, mask) = self.advance(step_ticks);
            total_reward += reward;
            ticks += step_ticks;
            if done {
                return (
                    extract_obs(&self.world),
                    total_reward,
                    true,
                    mask,
                );
            }
        }
        (
            extract_obs(&self.world),
            total_reward,
            self.world.is_done(),
            compute_action_mask(&self.world),
        )
    }

    /// Step the world `ticks` times and score the delta since the previous observation.
    fn advance(&mut self, ticks: usize) -> (Vec<f32>, f32, bool, Vec<bool>) {
        for _ in 0..ticks.max(1) {
            if self.world.is_done() {
                break;
            }
            self.world.step_tick(self.dt);
        }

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
            self.terminal_scored = true;
            let res = self.world.build_result();
            if res.cleared {
                reward += if res.stars == 3 { 15.0 } else { 8.0 };
            } else {
                reward -= 10.0;
            }
        }
        (
            extract_obs(&self.world),
            reward as f32,
            done,
            compute_action_mask(&self.world),
        )
    }

    pub fn result(&self) -> SimResultOut {
        self.world.build_result()
    }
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

    /// DEPLOY with an explicit tile + facing. Returns `(ok, obs, reward, done, mask)`.
    #[pyo3(signature = (uid, row, col, direction, base_cells = None, skill_cells = None))]
    pub fn deploy_at(
        &mut self,
        uid: usize,
        row: i32,
        col: i32,
        direction: i32,
        base_cells: Option<Vec<(i32, i32)>>,
        skill_cells: Option<Vec<(i32, i32)>>,
    ) -> (bool, Vec<f32>, f32, bool, Vec<bool>) {
        self.core.deploy_at(
            uid,
            row,
            col,
            direction,
            base_cells.unwrap_or_default(),
            skill_cells.unwrap_or_default(),
        )
    }

    /// WAIT: advance `ticks` (default `ticks_per_step`) without acting.
    pub fn wait(&mut self, ticks: Option<usize>) -> (Vec<f32>, f32, bool, Vec<bool>) {
        self.core.wait(ticks)
    }

    /// HOLD: advance to episode end (or `max_ticks`) without acting.
    pub fn hold(&mut self, max_ticks: Option<usize>) -> (Vec<f32>, f32, bool, Vec<bool>) {
        self.core.hold(max_ticks)
    }

    pub fn ticks_per_step(&self) -> usize {
        self.core.ticks_per_step
    }

    /// Terminal/partial outcome of the current episode (`cleared`, `stars`, kills, leaks, deaths).
    pub fn result(&self) -> crate::NativeSimResult {
        crate::NativeSimResult::from(self.core.result())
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
}
