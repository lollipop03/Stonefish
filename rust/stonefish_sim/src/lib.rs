mod engine;
mod physics;
mod rl_env;
mod types;

use std::sync::Arc;

use pyo3::prelude::*;
use rayon::prelude::*;

use engine::SimWorld;
use rl_env::{
    NativeBattleEnv, NativeEnvSnapshot, NativeVecEnv, RL_EVENT_ALL, RL_EVENT_ALLY_DOWN,
    RL_EVENT_ALLY_LOW_HP, RL_EVENT_ENEMY_SPAWN, RL_EVENT_LEAK, RL_EVENT_MASK_CHANGE,
    RL_EVENT_SKILL_READY,
};
use types::{
    materialize_gene_episode, CompiledLoadoutPool, CompiledStage, EpisodeInput, GeneEpisodeInput,
    GeneUnitInput, SimEventOut, SimResultOut,
};

#[pyclass]
#[derive(Clone)]
pub struct NativeSimEvent {
    #[pyo3(get)]
    pub time_sec: f64,
    #[pyo3(get)]
    pub kind: String,
    #[pyo3(get)]
    pub actor: String,
    #[pyo3(get)]
    pub col: i32,
    #[pyo3(get)]
    pub row: i32,
    #[pyo3(get)]
    pub detail: String,
}

impl From<SimEventOut> for NativeSimEvent {
    fn from(e: SimEventOut) -> Self {
        Self {
            time_sec: e.time_sec,
            kind: e.kind,
            actor: e.actor,
            col: e.col,
            row: e.row,
            detail: e.detail,
        }
    }
}

#[pyclass]
#[derive(Clone)]
pub struct NativeSimResult {
    #[pyo3(get)]
    pub cleared: bool,
    #[pyo3(get)]
    pub stars: i32,
    #[pyo3(get)]
    pub life_points_left: i32,
    #[pyo3(get)]
    pub max_life_points: i32,
    #[pyo3(get)]
    pub enemies_killed: i32,
    #[pyo3(get)]
    pub total_enemies: i32,
    #[pyo3(get)]
    pub leaked_count: i32,
    #[pyo3(get)]
    pub ally_deaths: i32,
    #[pyo3(get)]
    pub duration_sec: f64,
    #[pyo3(get)]
    pub peak_dp_wait_sec: f64,
    #[pyo3(get)]
    pub retreats: i32,
    #[pyo3(get)]
    pub unkilled_damage_progress: f64,
    #[pyo3(get)]
    pub boss_damage_progress: f64,
    #[pyo3(get)]
    pub events: Vec<NativeSimEvent>,
    #[pyo3(get)]
    pub frames_json: String,
}

impl From<SimResultOut> for NativeSimResult {
    fn from(r: SimResultOut) -> Self {
        Self {
            cleared: r.cleared,
            stars: r.stars,
            life_points_left: r.life_points_left,
            max_life_points: r.max_life_points,
            enemies_killed: r.enemies_killed,
            total_enemies: r.total_enemies,
            leaked_count: r.leaked_count,
            ally_deaths: r.ally_deaths,
            duration_sec: r.duration_sec,
            peak_dp_wait_sec: r.peak_dp_wait_sec,
            retreats: r.retreats,
            unkilled_damage_progress: r.unkilled_damage_progress,
            boss_damage_progress: r.boss_damage_progress,
            events: r.events.into_iter().map(NativeSimEvent::from).collect(),
            frames_json: r.frames_json,
        }
    }
}

#[pyfunction]
fn engine_info() -> &'static str {
    "stonefish_sim 0.1.0 (Rust PyO3 + rayon 30Hz combat kernel & VecEnv)"
}

#[pyfunction]
#[pyo3(signature = (stage, episode_json, record_events = false))]
fn run_episode(
    py: Python<'_>,
    stage: &CompiledStage,
    episode_json: &str,
    record_events: bool,
) -> PyResult<NativeSimResult> {
    let input = EpisodeInput::from_json_str(episode_json)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    let stage_arc = Arc::clone(&stage.data);
    let dt = input.dt.max(1.0 / 60.0);
    let out = py.allow_threads(move || {
        let mut world = SimWorld::new(stage_arc, &input, record_events);
        world.run_to_end(dt)
    });
    Ok(NativeSimResult::from(out))
}

#[pyfunction]
#[pyo3(signature = (stage, episode_jsons, record_events = false))]
fn run_batch_episodes(
    py: Python<'_>,
    stage: &CompiledStage,
    episode_jsons: Vec<String>,
    record_events: bool,
) -> PyResult<Vec<NativeSimResult>> {
    let mut inputs = Vec::with_capacity(episode_jsons.len());
    for j in episode_jsons {
        let inp = EpisodeInput::from_json_str(&j)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        inputs.push(inp);
    }
    let stage_arc = Arc::clone(&stage.data);
    let outs: Vec<SimResultOut> = py.allow_threads(move || {
        inputs
            .par_iter()
            .map(|inp| {
                let mut world = SimWorld::new(Arc::clone(&stage_arc), inp, record_events);
                world.run_to_end(inp.dt.max(1.0 / 60.0))
            })
            .collect()
    });
    Ok(outs.into_iter().map(NativeSimResult::from).collect())
}

type GeneUnitTuple = (
    usize,                             // pool_idx
    i32,                               // row
    i32,                               // col
    i32,                               // direction
    i32,                               // level (<0 = template default)
    i32,                               // favor (<0 = template default)
    u8,                                // skill_timing_id (0..4)
    u8,                                // retreat_policy_id (0..4)
    i32,                               // owner_slot (-1 or unit index)
    bool,                              // pre_deployed
    Option<(f64, i32, i32, i32, i32)>, // redeploy (time, kills, new_r, new_c, new_dir)
    Option<(f64, i32)>,                // mine (delay_sec, trigger_kills)
);

type GeneEpisodeTuple = (f64, bool, Vec<GeneUnitTuple>);

#[pyfunction]
#[pyo3(signature = (stage, pool, episodes, record_events = false))]
fn run_batch_genes(
    py: Python<'_>,
    stage: &CompiledStage,
    pool: &CompiledLoadoutPool,
    episodes: Vec<GeneEpisodeTuple>,
    record_events: bool,
) -> PyResult<Vec<NativeSimResult>> {
    let parsed: Vec<GeneEpisodeInput> = episodes
        .into_iter()
        .map(|(dt, respect_input_order, raw_units)| GeneEpisodeInput {
            dt,
            respect_input_order,
            units: raw_units
                .into_iter()
                .map(
                    |(
                        pool_idx,
                        row,
                        col,
                        direction,
                        level,
                        favor,
                        skill_timing_id,
                        retreat_policy_id,
                        owner_slot,
                        pre_deployed,
                        redeploy,
                        mine_opt,
                    )| GeneUnitInput {
                        pool_idx,
                        row,
                        col,
                        direction,
                        level,
                        favor,
                        skill_timing_id,
                        retreat_policy_id,
                        owner_slot,
                        pre_deployed,
                        redeploy,
                        mine_delay: mine_opt.map_or(0.0, |m| m.0),
                        mine_kills: mine_opt.map_or(0, |m| m.1),
                    },
                )
                .collect(),
        })
        .collect();

    let stage_arc = Arc::clone(&stage.data);
    let pool_arc = Arc::clone(&pool.data);
    let outs: Vec<SimResultOut> = py.allow_threads(move || {
        parsed
            .par_iter()
            .map(|ep| {
                let inp = materialize_gene_episode(&stage_arc, &pool_arc, ep);
                let mut world = SimWorld::new(Arc::clone(&stage_arc), &inp, record_events);
                world.run_to_end(inp.dt.max(1.0 / 60.0))
            })
            .collect()
    });
    Ok(outs.into_iter().map(NativeSimResult::from).collect())
}

#[pymodule]
fn stonefish_sim(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(engine_info, m)?)?;
    m.add_function(wrap_pyfunction!(run_episode, m)?)?;
    m.add_function(wrap_pyfunction!(run_batch_episodes, m)?)?;
    m.add_function(wrap_pyfunction!(run_batch_genes, m)?)?;
    m.add_class::<CompiledStage>()?;
    m.add_class::<CompiledLoadoutPool>()?;
    m.add_class::<NativeSimEvent>()?;
    m.add_class::<NativeSimResult>()?;
    m.add_class::<NativeBattleEnv>()?;
    m.add_class::<NativeEnvSnapshot>()?;
    m.add_class::<NativeVecEnv>()?;
    m.add("RL_EVENT_MASK_CHANGE", RL_EVENT_MASK_CHANGE)?;
    m.add("RL_EVENT_ENEMY_SPAWN", RL_EVENT_ENEMY_SPAWN)?;
    m.add("RL_EVENT_ALLY_DOWN", RL_EVENT_ALLY_DOWN)?;
    m.add("RL_EVENT_LEAK", RL_EVENT_LEAK)?;
    m.add("RL_EVENT_SKILL_READY", RL_EVENT_SKILL_READY)?;
    m.add("RL_EVENT_ALLY_LOW_HP", RL_EVENT_ALLY_LOW_HP)?;
    m.add("RL_EVENT_ALL", RL_EVENT_ALL)?;
    Ok(())
}
