"""Unit & integration tests for the minimal RL TacticalTransformer, MDP env, C++17 fast_sim & CLI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.config import ARTIFACTS_DIR
from src.danger_zone import compute_stage_danger_map
from src.fast_sim import compile_fast_sim, is_fast_sim_available
from src.loadout import LoadoutSimilarityEngine
from src.main import main as cli_main
from src.placement import can_place_loadout_on_cell, create_manual_placement_hint, route_passes_cell
from src.rl_env import (
    SYNTH_STAGE_NAMES,
    PreparedStage,
    TacticalDeploymentEnv,
    build_synthetic_stage,
    load_prepared_stages,
    render_ascii_map,
    select_diverse_loadout_pool,
)
from src.rl_model import MODEL_PRESETS, TacticalTransformer, TransformerConfig
from src.rl_train import (
    PPOConfig,
    evaluate_greedy_baseline,
    evaluate_policy,
    evaluate_random_baseline,
    train_ppo,
)
from src.stage import StageRoutePreview


@pytest.fixture(scope="module")
def loadout_pool():
    engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    return select_diverse_loadout_pool(engine.bundle.loadouts, pool_size=10, seed=0)


def test_placement_helpers_pure_python(loadout_pool) -> None:
    route = StageRoutePreview(motion_mode="WALK", points=[(0, 2), (3, 2), (5, 4)])
    assert route_passes_cell(route, 2, 2)
    assert route_passes_cell(route, 4, 3)  # diagonal lattice segment
    assert not route_passes_cell(route, 2, 0)

    prof, _ = build_synthetic_stage("synth:corridor")
    melee_cell = prof.tile_grid[2][3]
    ranged_cell = prof.tile_grid[1][3]
    wall_cell = prof.tile_grid[0][0]

    ranged_op = next(lo for lo in loadout_pool if lo.features["is_ranged"] >= 0.5)
    melee_op = next(
        lo
        for lo in loadout_pool
        if lo.features["is_ranged"] < 0.5 and lo.features.get("high_ground_melee", 0.0) < 0.5
    )

    assert can_place_loadout_on_cell(ranged_op, ranged_cell)[0]
    assert not can_place_loadout_on_cell(ranged_op, melee_cell)[0]
    assert can_place_loadout_on_cell(melee_op, melee_cell)[0]
    assert not can_place_loadout_on_cell(melee_op, ranged_cell)[0]
    assert not can_place_loadout_on_cell(melee_op, wall_cell)[0]

    hint = create_manual_placement_hint(prof, ranged_op, row=1, col=3, direction=1)
    assert (1, 3) in hint.base_range_cells
    assert hint.direction == 1


def test_synthetic_stage_suite_and_danger_maps() -> None:
    for name in SYNTH_STAGE_NAMES:
        prof, sched = build_synthetic_stage(name)
        assert prof.tiles.rows >= 4 and prof.tiles.cols >= 6
        assert len(sched.spawns) == prof.enemies.total_enemies
        dmap = compute_stage_danger_map(prof)
        assert dmap.enemy_threat.shape == (prof.tiles.rows, prof.tiles.cols)
        assert np.all(np.isfinite(dmap.enemy_threat))
        assert float(dmap.enemy_threat.max()) > 0.0
        txt = render_ascii_map(prof)
        assert "SS" in txt and "GG" in txt


def test_cpp_fast_sim_compiles_and_matches_python_signals(loadout_pool) -> None:
    so_path = compile_fast_sim(force=False)
    assert so_path.exists()
    assert is_fast_sim_available()

    prof, sched = build_synthetic_stage("synth:corridor")
    ps = PreparedStage(prof, loadout_pool, schedule=sched, dt=0.25)

    # Empty squad must leak & fail in both C++ and Python simulators
    env_cpp = TacticalDeploymentEnv([ps], backend="cpp", allow_empty_stop=True)
    env_cpp.reset(0)
    empty_cpp = env_cpp.evaluate_current(backend="cpp")
    empty_py = env_cpp.evaluate_current(backend="python")
    assert not empty_cpp.cleared and empty_cpp.stars == 0 and empty_cpp.enemies_killed == 0
    assert not empty_py.cleared and empty_py.stars == 0 and empty_py.enemies_killed == 0

    # Balanced squad (2 melee blockers + 2 ranged DPS) should deal substantial kills in both backends
    melee_tile_a = next(i for i, c in enumerate(ps.tiles) if c.row == 2 and c.col == 3)
    melee_tile_b = next(i for i, c in enumerate(ps.tiles) if c.row == 2 and c.col == 5)
    ranged_tile_a = next(i for i, c in enumerate(ps.tiles) if c.row == 1 and c.col == 4)
    ranged_tile_b = next(i for i, c in enumerate(ps.tiles) if c.row == 3 and c.col == 4)
    melee_idxs = sorted(
        [i for i in range(len(loadout_pool)) if ps.unit_tile_legal[i, melee_tile_a]],
        key=lambda i: loadout_pool[i].operator.cost,
    )
    ranged_idxs = [
        i
        for i, lo in enumerate(loadout_pool)
        if ps.unit_tile_legal[i, ranged_tile_a] and lo.operator.profession != "MEDIC" and lo.operator.cost <= 24
    ]

    env_cpp.reset(0)
    env_cpp.step(melee_idxs[0], melee_tile_a, 2)
    if len(melee_idxs) >= 2:
        env_cpp.step(melee_idxs[1], melee_tile_b, 2)
    if len(ranged_idxs) >= 1:
        env_cpp.step(ranged_idxs[0], ranged_tile_a, 1)
    if len(ranged_idxs) >= 2:
        env_cpp.step(ranged_idxs[1], ranged_tile_b, 3)
    _, _, done, squad_cpp = env_cpp.step(env_cpp.max_units, 0, 0)
    assert done and squad_cpp is not None
    squad_py = env_cpp.evaluate_current(backend="python")

    assert squad_cpp.enemies_killed >= 5
    assert squad_py.enemies_killed >= 5
    assert squad_cpp.reward > empty_cpp.reward + 0.5
    assert squad_py.reward > empty_py.reward + 0.5


def test_transformer_presets_are_lightweight_and_exact_ppo_logprobs(loadout_pool, tmp_path: Path) -> None:
    limits = {"nano": 25_000, "tiny": 65_000, "small": 120_000}
    for preset, limit in limits.items():
        m = TacticalTransformer(TransformerConfig.from_preset(preset))
        assert m.num_parameters < limit, f"{preset} too large: {m.num_parameters}"

    prof, sched = build_synthetic_stage("synth:split")
    ps = PreparedStage(prof, loadout_pool, schedule=sched, dt=0.25)
    env = TacticalDeploymentEnv([ps], backend="cpp")
    model = TacticalTransformer(TransformerConfig.from_preset("tiny"))
    model.eval()

    torch.manual_seed(7)
    obs = env.reset(0)
    transitions = []
    while True:
        u_i, t_i, d_i, lp, val, df = model.act(obs, env.dir_features, deterministic=False)
        # Verify strict legal masking
        assert bool(obs["unit_action_mask"][u_i].item())
        if u_i < env.max_units:
            assert bool(obs["tile_action_mask"][u_i, t_i].item())
            assert 0 <= d_i < 4
        safe_u = min(u_i, env.max_units - 1)
        transitions.append((obs, obs["tile_action_mask"][safe_u], df, u_i, t_i, d_i, lp, val))
        obs, _, done, _ = env.step(u_i, t_i, d_i)
        if done:
            break

    batch = {
        "meta": torch.stack([tr[0]["meta"] for tr in transitions]),
        "tiles": torch.stack([tr[0]["tiles"] for tr in transitions]),
        "tile_valid": torch.stack([tr[0]["tile_valid"] for tr in transitions]),
        "units": torch.stack([tr[0]["units"] for tr in transitions]),
        "unit_valid": torch.stack([tr[0]["unit_valid"] for tr in transitions]),
        "enemies": torch.stack([tr[0]["enemies"] for tr in transitions]),
        "enemy_valid": torch.stack([tr[0]["enemy_valid"] for tr in transitions]),
        "unit_action_mask": torch.stack([tr[0]["unit_action_mask"] for tr in transitions]),
        "tile_action_mask": torch.stack([tr[1] for tr in transitions]),
        "dir_feats": torch.stack([tr[2] for tr in transitions]),
        "u_act": torch.tensor([tr[3] for tr in transitions], dtype=torch.long),
        "t_act": torch.tensor([tr[4] for tr in transitions], dtype=torch.long),
        "d_act": torch.tensor([tr[5] for tr in transitions], dtype=torch.long),
    }
    eval_lp, eval_ent, eval_val = model.evaluate_actions(batch)
    old_lp = torch.tensor([tr[6] for tr in transitions], dtype=torch.float32)
    old_val = torch.tensor([tr[7] for tr in transitions], dtype=torch.float32)

    assert torch.allclose(eval_lp, old_lp, atol=1e-5)
    assert torch.allclose(eval_val, old_val, atol=1e-5)
    assert torch.all(torch.isfinite(eval_ent)) and torch.all(eval_ent >= 0.0)

    # Checkpoint round-trip exact equality
    ckpt = tmp_path / "tiny.pt"
    model.save_checkpoint(ckpt, extra={"tag": "unit-test"})
    assert ckpt.stat().st_size < 300_000
    reloaded, meta = TacticalTransformer.load_checkpoint(ckpt)
    assert meta["tag"] == "unit-test"
    r_lp, _, r_val = reloaded.evaluate_actions(batch)
    assert torch.allclose(r_lp, eval_lp, atol=1e-6)
    assert torch.allclose(r_val, eval_val, atol=1e-6)


def test_ppo_smoke_training_and_cli(tmp_path: Path) -> None:
    prepared, _ = load_prepared_stages(["synth:corridor", "synth:armor"], pool_size=8, dt=0.25)
    env = TacticalDeploymentEnv(prepared, backend="cpp", max_deploy=4)
    rand_base = evaluate_random_baseline(env, trials_per_stage=3, seed=1)

    p_cfg = PPOConfig(
        updates=4,
        episodes_per_update=10,
        ppo_epochs=2,
        minibatch_size=16,
        lr=3e-3,
        seed=1,
        threads=2,
        checkpoint_dir=tmp_path,
        run_name="smoke",
    )
    model, hist, best_path = train_ppo(env, TransformerConfig.from_preset("nano"), p_cfg)
    assert len(hist) == 4
    assert best_path.exists()
    assert (tmp_path / "smoke.metrics.jsonl").exists()
    for m in hist:
        assert np.isfinite(m.policy_loss) and np.isfinite(m.value_loss) and np.isfinite(m.mean_reward)
    ev = evaluate_policy(model, env)
    assert np.isfinite(ev.mean_reward)
    assert rand_base.mean_reward > -10.0

    # CLI commands
    assert cli_main(["info"]) == 0
    assert cli_main(["stage-info", "synth:corridor"]) == 0
    assert cli_main(["eval", str(best_path), "--stages", "synth:corridor", "--pool-size", "8"]) == 0
