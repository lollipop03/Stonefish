"""Unit & integration tests for the v2 spatial-bias RL TacticalTransformer, MDP env, C++17 fast_sim & CLI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.config import ARTIFACTS_DIR
from src.danger_zone import compute_stage_danger_map
from src.fast_sim import (
    TRIGGER_AUTO_OR_PASSIVE,
    TRIGGER_MANUAL_TIMED,
    compile_fast_sim,
    is_fast_sim_available,
)
from src.main import main as cli_main
from src.placement import can_place_loadout_on_cell, create_manual_placement_hint, route_passes_cell
from src.rl_env import (
    REAL_LOWSTAR_TRAIN_STAGES,
    REAL_LOWSTAR_VAL_STAGES,
    SYNTH_STAGE_NAMES,
    PreparedStage,
    TacticalDeploymentEnv,
    UnitCatalog,
    build_synthetic_stage,
    compute_complexity_score,
    compute_rl_reward,
    load_prepared_stages,
    render_ascii_map,
)
from src.rl_model import TacticalTransformer, TransformerConfig
from src.rl_train import (
    PPOConfig,
    evaluate_greedy_baseline,
    evaluate_policy,
    evaluate_random_baseline,
    train_ppo,
)
from src.stage import StageRoutePreview


@pytest.fixture(scope="module")
def lowstar_catalog() -> UnitCatalog:
    return UnitCatalog.from_artifacts(ARTIFACTS_DIR, min_rarity=1, max_rarity=4)


def test_placement_helpers_pure_python(lowstar_catalog: UnitCatalog) -> None:
    route = StageRoutePreview(motion_mode="WALK", points=[(0, 2), (3, 2), (5, 4)])
    assert route_passes_cell(route, 2, 2)
    assert route_passes_cell(route, 4, 3)  # diagonal lattice segment
    assert not route_passes_cell(route, 2, 0)

    prof, _ = build_synthetic_stage("synth:corridor")
    melee_cell = prof.tile_grid[2][3]
    ranged_cell = prof.tile_grid[1][3]
    wall_cell = prof.tile_grid[0][0]

    ranged_op = next(lo for i, lo in enumerate(lowstar_catalog.loadouts) if lowstar_catalog.is_ranged[i])
    melee_op = next(
        lo
        for i, lo in enumerate(lowstar_catalog.loadouts)
        if not lowstar_catalog.is_ranged[i] and not lowstar_catalog.can_high_melee[i]
    )

    assert can_place_loadout_on_cell(ranged_op, ranged_cell)[0]
    assert not can_place_loadout_on_cell(ranged_op, melee_cell)[0]
    assert can_place_loadout_on_cell(melee_op, melee_cell)[0]
    assert not can_place_loadout_on_cell(melee_op, ranged_cell)[0]
    assert not can_place_loadout_on_cell(melee_op, wall_cell)[0]

    hint = create_manual_placement_hint(prof, ranged_op, row=1, col=3, direction=1)
    assert (1, 3) in hint.base_range_cells
    assert hint.direction == 1


def test_lowstar_unit_catalog_and_sampling(lowstar_catalog: UnitCatalog) -> None:
    assert lowstar_catalog.unique_char_count >= 80
    assert lowstar_catalog.size >= 120
    assert all(1 <= tpl.rarity <= 4 for tpl in lowstar_catalog.templates)
    assert lowstar_catalog.auto_loadout_count > 0

    canon = lowstar_catalog.sample_pool(pool_size=12, canonical=True)
    assert len(canon) == 12
    assert len({lowstar_catalog.char_ids[i] for i in canon}) == 12
    roles_covered = {lowstar_catalog.roles[i] for i in canon}
    assert {"vanguard", "defender", "healer", "sniper", "caster", "guard"}.issubset(roles_covered)

    p1 = lowstar_catalog.sample_pool(pool_size=12, rng=np.random.default_rng(101))
    p2 = lowstar_catalog.sample_pool(pool_size=12, rng=np.random.default_rng(202))
    assert len({lowstar_catalog.char_ids[i] for i in p1}) == 12
    assert len({lowstar_catalog.char_ids[i] for i in p2}) == 12
    assert p1 != p2

    auto_cat = UnitCatalog.from_artifacts(ARTIFACTS_DIR, min_rarity=1, max_rarity=4, auto_only=True)
    assert auto_cat.size > 0
    assert all(tpl.skill_trigger != TRIGGER_MANUAL_TIMED for tpl in auto_cat.templates)


def test_synthetic_stage_suite_and_presets() -> None:
    assert len(REAL_LOWSTAR_TRAIN_STAGES) == 45
    assert len(REAL_LOWSTAR_VAL_STAGES) == 12
    assert set(REAL_LOWSTAR_TRAIN_STAGES).isdisjoint(set(REAL_LOWSTAR_VAL_STAGES))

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


def test_reward_hierarchy_and_complexity_score() -> None:
    common = dict(
        total_enemies=20,
        max_life_points=3,
        max_deploy=8,
        duration_sec=80.0,
        last_spawn_time=60.0,
        complexity_weight=1.0,
    )
    r_fail = compute_rl_reward(
        cleared=False, stars=0, enemies_killed=12, leaked_count=3, ally_deaths=2,
        damage_ratio=0.7, num_deployed=4, manual_skill_casts=0, auto_unit_ratio=1.0,
        fast_redeploy_count=0, avg_rarity=3.0, min_ally_hp_ratio=0.0, **common,
    )
    r_1star = compute_rl_reward(
        cleared=True, stars=1, enemies_killed=18, leaked_count=2, ally_deaths=1,
        damage_ratio=0.95, num_deployed=2, manual_skill_casts=0, auto_unit_ratio=1.0,
        fast_redeploy_count=0, avg_rarity=2.0, min_ally_hp_ratio=0.9, **common,
    )
    r_2star = compute_rl_reward(
        cleared=True, stars=2, enemies_killed=19, leaked_count=1, ally_deaths=0,
        damage_ratio=0.98, num_deployed=2, manual_skill_casts=0, auto_unit_ratio=1.0,
        fast_redeploy_count=0, avg_rarity=2.0, min_ally_hp_ratio=1.0, **common,
    )
    r_3star_complex = compute_rl_reward(
        cleared=True, stars=3, enemies_killed=20, leaked_count=0, ally_deaths=0,
        damage_ratio=1.0, num_deployed=8, manual_skill_casts=20, auto_unit_ratio=0.0,
        fast_redeploy_count=3, avg_rarity=4.0, min_ally_hp_ratio=0.1, **common,
    )
    r_3star_simple = compute_rl_reward(
        cleared=True, stars=3, enemies_killed=20, leaked_count=0, ally_deaths=0,
        damage_ratio=1.0, num_deployed=3, manual_skill_casts=0, auto_unit_ratio=1.0,
        fast_redeploy_count=0, avg_rarity=3.0, min_ally_hp_ratio=0.85, **common,
    )
    assert r_fail < r_1star < r_2star < r_3star_complex < r_3star_simple

    c_simple = compute_complexity_score(
        num_deployed=3, max_deploy=8, manual_skill_casts=0, fast_redeploy_count=0, min_ally_hp_ratio=0.85
    )
    c_complex = compute_complexity_score(
        num_deployed=8, max_deploy=8, manual_skill_casts=20, fast_redeploy_count=3, min_ally_hp_ratio=0.10
    )
    assert 0.0 <= c_simple < c_complex <= 1.0


def test_cpp_fast_sim_compiles_complexity_and_python_parity(lowstar_catalog: UnitCatalog) -> None:
    so_path = compile_fast_sim(force=False)
    assert so_path.exists()
    assert is_fast_sim_available()

    prof, sched = build_synthetic_stage("synth:corridor")
    ps = PreparedStage(prof, schedule=sched, dt=0.25)

    # Pick deterministic non-fast-redeploy AUTO/S0 low-star operators (2 melee blockers + 2 ranged DPS)
    auto_melee = sorted(
        [
            i for i, tpl in enumerate(lowstar_catalog.templates)
            if not lowstar_catalog.is_ranged[i]
            and not tpl.is_fast_redeploy
            and tpl.block_cnt >= 2
            and tpl.skill_trigger == TRIGGER_AUTO_OR_PASSIVE
        ],
        key=lambda i: (lowstar_catalog.templates[i].cost, -lowstar_catalog.templates[i].rarity),
    )
    auto_ranged = sorted(
        [
            i for i, tpl in enumerate(lowstar_catalog.templates)
            if lowstar_catalog.is_ranged[i]
            and not lowstar_catalog.is_healer[i]
            and not tpl.is_fast_redeploy
            and tpl.cost <= 22
            and tpl.skill_trigger == TRIGGER_AUTO_OR_PASSIVE
        ],
        key=lambda i: (-lowstar_catalog.templates[i].rarity, lowstar_catalog.templates[i].cost),
    )
    pool_idx: list[int] = []
    seen_c: set[str] = set()
    for bucket, target in ((auto_melee, 3), (auto_ranged, 3)):
        added = 0
        for ci in bucket:
            cid = lowstar_catalog.char_ids[ci]
            if cid in seen_c:
                continue
            pool_idx.append(ci)
            seen_c.add(cid)
            added += 1
            if added >= target:
                break
    assert len(pool_idx) >= 4

    env = TacticalDeploymentEnv(
        [ps], lowstar_catalog, pool_size=len(pool_idx), default_pool_indices=pool_idx,
        backend="cpp", allow_empty_stop=True,
    )
    env.reset(0, pool_indices=pool_idx)
    empty_cpp = env.evaluate_current(backend="cpp")
    empty_py = env.evaluate_current(backend="python")
    assert not empty_cpp.cleared and empty_cpp.stars == 0 and empty_cpp.enemies_killed == 0
    assert not empty_py.cleared and empty_py.stars == 0 and empty_py.enemies_killed == 0

    melee_tile_a = next(i for i, c in enumerate(ps.tiles) if c.row == 2 and c.col == 3)
    melee_tile_b = next(i for i, c in enumerate(ps.tiles) if c.row == 2 and c.col == 5)
    ranged_tile_a = next(i for i, c in enumerate(ps.tiles) if c.row == 1 and c.col == 4)
    ranged_tile_b = next(i for i, c in enumerate(ps.tiles) if c.row == 3 and c.col == 4)

    env.reset(0, pool_indices=pool_idx)
    env.step(0, melee_tile_a, 2)
    env.step(1, melee_tile_b, 2)
    env.step(3, ranged_tile_a, 1)
    env.step(4, ranged_tile_b, 3)
    _, _, done, squad_cpp = env.step(env.max_units, 0, 0)
    assert done and squad_cpp is not None
    squad_py = env.evaluate_current(backend="python")

    assert squad_cpp.manual_skill_casts == 0
    assert squad_cpp.auto_unit_ratio == pytest.approx(1.0)
    assert squad_cpp.fast_redeploy_count == 0
    assert 0.0 <= squad_cpp.min_ally_hp_ratio <= 1.0
    assert squad_cpp.peak_dp_wait_sec >= 0.0
    assert squad_cpp.enemies_killed >= 5
    assert squad_py.enemies_killed >= 5
    assert squad_cpp.reward > empty_cpp.reward + 0.5
    assert squad_py.reward > empty_py.reward + 0.5


def test_fast_sim_power_strike_deals_bonus_damage(lowstar_catalog: UnitCatalog) -> None:
    """Instant/power-strike AUTO skills (`duration == 0`, e.g. Jessica S1 / Kroos S1) must fire bonus ATK."""
    from dataclasses import replace

    ps_idx = next(
        i
        for i, tpl in enumerate(lowstar_catalog.templates)
        if tpl.skill_trigger == TRIGGER_AUTO_OR_PASSIVE
        and tpl.skill_duration == 0.0
        and tpl.skill_dp_gain == 0.0
        and tpl.sp_cost > 0.0
        and tpl.skill_atk > tpl.base_atk * 1.35
        and not lowstar_catalog.is_healer[i]
        and lowstar_catalog.is_ranged[i]
    )
    tpl_ps = lowstar_catalog.templates[ps_idx]
    tpl_flat = replace(tpl_ps, sp_cost=0.0, sp_mode=3, skill_atk=tpl_ps.base_atk)

    prof, sched = build_synthetic_stage("synth:armor")
    ps = PreparedStage(prof, schedule=sched, dt=0.25)
    t_i = next(i for i, c in enumerate(ps.tiles) if c.buildable_type in ("RANGED", "ALL"))
    cell = ps.tiles[t_i]
    cells = ps.get_range_proj(lowstar_catalog.base_shapes[ps_idx]).flat_lists[t_i][1]
    out_ps = ps.packed_sim.run_packed([(cell.row, cell.col, tpl_ps, cells, cells)])
    out_flat = ps.packed_sim.run_packed([(cell.row, cell.col, tpl_flat, cells, cells)])
    assert out_ps.manual_skill_casts == 0
    assert out_ps.damage_ratio > out_flat.damage_ratio


def test_transformer_v2_spatial_bias_batched_logprobs_and_checkpoint(
    lowstar_catalog: UnitCatalog, tmp_path: Path
) -> None:
    limits = {"nano": 30_000, "tiny": 85_000, "small": 140_000}
    for preset, limit in limits.items():
        m = TacticalTransformer(TransformerConfig.from_preset(preset))
        assert m.num_parameters < limit, f"{preset} too large: {m.num_parameters}"

    prof, sched = build_synthetic_stage("synth:split")
    ps = PreparedStage(prof, schedule=sched, dt=0.25)
    env = TacticalDeploymentEnv([ps], lowstar_catalog, pool_size=10, backend="cpp")

    torch.manual_seed(7)
    model = TacticalTransformer(TransformerConfig.from_preset("tiny", spatial_bias=True))
    model.eval()
    assert all(blk.raw_slopes is not None for blk in model.blocks)

    obs = env.reset(0)
    transitions = []
    while True:
        u_i, t_i, d_i, lp, val, pf, df = model.act(
            obs, env.tile_pair_features, env.dir_features, deterministic=False
        )
        assert bool(obs["unit_action_mask"][u_i].item())
        if u_i < env.max_units:
            assert bool(obs["tile_action_mask"][u_i, t_i].item())
            assert 0 <= d_i < 4
        safe_u = min(u_i, env.max_units - 1)
        transitions.append((obs, obs["tile_action_mask"][safe_u], pf, df, u_i, t_i, d_i, lp, val))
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
        "tile_pair_feats": torch.stack([tr[2] for tr in transitions]),
        "dir_feats": torch.stack([tr[3] for tr in transitions]),
        "u_act": torch.tensor([tr[4] for tr in transitions], dtype=torch.long),
        "t_act": torch.tensor([tr[5] for tr in transitions], dtype=torch.long),
        "d_act": torch.tensor([tr[6] for tr in transitions], dtype=torch.long),
    }
    eval_lp, eval_ent, eval_val = model.evaluate_actions(batch)
    old_lp = torch.tensor([tr[7] for tr in transitions], dtype=torch.float32)
    old_val = torch.tensor([tr[8] for tr in transitions], dtype=torch.float32)

    assert torch.allclose(eval_lp, old_lp, atol=1e-5)
    assert torch.allclose(eval_val, old_val, atol=1e-5)
    assert torch.all(torch.isfinite(eval_ent)) and torch.all(eval_ent >= 0.0)

    # Verify deterministic act_batch matches single-env act across 2 cloned envs
    e1, e2 = env.clone_shared(), env.clone_shared()
    o1, o2 = e1.reset(0), e2.reset(0)
    b_res = model.act_batch(
        [o1, o2],
        [e1.tile_pair_features, e2.tile_pair_features],
        [e1.dir_features, e2.dir_features],
        deterministic=True,
    )
    s_res = model.act(o1, e1.tile_pair_features, e1.dir_features, deterministic=True)
    assert b_res[0][:3] == s_res[:3] and b_res[1][:3] == s_res[:3]
    assert b_res[0][3] == pytest.approx(s_res[3], abs=1e-5)
    assert b_res[0][4] == pytest.approx(s_res[4], abs=1e-5)

    # Verify spatial bias actually contributes distinct values vs disabled bias
    model_nobias = TacticalTransformer(TransformerConfig.from_preset("tiny", spatial_bias=False))
    sd = {k: v for k, v in model.state_dict().items() if "raw_slopes" not in k}
    model_nobias.load_state_dict(sd, strict=True)
    model_nobias.eval()
    nb_lp, _, nb_val = model_nobias.evaluate_actions(batch)
    assert not torch.allclose(nb_lp, eval_lp, atol=1e-5) or not torch.allclose(nb_val, eval_val, atol=1e-5)

    # Checkpoint v2 round-trip exact equality
    ckpt = tmp_path / "tiny_v2.pt"
    model.save_checkpoint(ckpt, extra={"tag": "unit-test-v2"})
    assert ckpt.stat().st_size < 400_000
    reloaded, meta = TacticalTransformer.load_checkpoint(ckpt)
    assert meta["tag"] == "unit-test-v2"
    r_lp, _, r_val = reloaded.evaluate_actions(batch)
    assert torch.allclose(r_lp, eval_lp, atol=1e-6)
    assert torch.allclose(r_val, eval_val, atol=1e-6)

    # Reject legacy v1 checkpoint cleanly
    bad_ckpt = tmp_path / "legacy_v1.pt"
    torch.save({"format": "stonefish-rl-transformer-v1", "config": {}, "state_dict": {}}, bad_ckpt)
    with pytest.raises(ValueError, match="Incompatible checkpoint format"):
        TacticalTransformer.load_checkpoint(bad_ckpt)


def test_batched_ppo_smoke_training_and_cli(tmp_path: Path) -> None:
    prepared, cat = load_prepared_stages(
        ["synth:corridor", "synth:armor"], min_rarity=1, max_rarity=4, dt=0.25
    )
    val_prep, _ = load_prepared_stages(["synth:split"], catalog=cat, dt=0.25)
    max_t = max(max(s.num_tiles for s in prepared), max(s.num_tiles for s in val_prep))
    max_e = max(max(s.num_enemies for s in prepared), max(s.num_enemies for s in val_prep))

    env = TacticalDeploymentEnv(
        prepared, cat, pool_size=8, backend="cpp", max_deploy=4, max_tiles=max_t, max_enemies=max_e
    )
    val_env = TacticalDeploymentEnv(
        val_prep, cat, pool_size=8, backend="cpp", max_deploy=4, max_tiles=max_t, max_enemies=max_e
    )
    rand_base = evaluate_random_baseline(env, trials_per_stage=2, seed=1)
    greedy_base = evaluate_greedy_baseline(env)

    p_cfg = PPOConfig(
        updates=3,
        episodes_per_update=8,
        batch_envs=4,
        ppo_epochs=2,
        minibatch_size=16,
        lr=3e-3,
        randomize_pool=True,
        curriculum=True,
        eval_every=2,
        seed=1,
        threads=1,
        checkpoint_dir=tmp_path,
        run_name="smoke_v2",
    )
    model, hist, best_path = train_ppo(
        env, TransformerConfig.from_preset("nano"), p_cfg, val_env=val_env
    )
    assert len(hist) == 3
    assert best_path.exists()
    assert (tmp_path / "smoke_v2.metrics.jsonl").exists()
    for m in hist:
        assert np.isfinite(m.policy_loss) and np.isfinite(m.value_loss) and np.isfinite(m.mean_reward)
        assert 0.0 <= m.mean_complexity <= 1.0
    ev = evaluate_policy(model, env, pool_seeds=[0, 1])
    assert np.isfinite(ev.mean_reward)
    assert rand_base.mean_reward > -10.0
    assert greedy_base.mean_reward > -10.0

    # CLI commands
    assert cli_main(["info"]) == 0
    assert cli_main(["list-stages", "--limit", "5"]) == 0
    assert cli_main(["stage-info", "synth:corridor"]) == 0
    assert cli_main(["eval", str(best_path), "--stages", "synth:corridor", "--pool-size", "8", "--threads", "1"]) == 0
