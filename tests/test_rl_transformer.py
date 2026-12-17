"""Unit & integration tests for the v3 real-time interactive RL Transformer, C++17 SimSession & CLI."""

from __future__ import annotations

import math
from dataclasses import replace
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
    REAL_HARD_VAL_STAGES,
    REAL_LOWSTAR_TRAIN_STAGES,
    REAL_LOWSTAR_VAL_STAGES,
    STAGE_PRESETS,
    SYNTH_STAGE_NAMES,
    PreparedStage,
    TacticalDeploymentEnv,
    UnitCatalog,
    build_series_number_index,
    build_synthetic_stage,
    classify_stage_difficulty,
    compute_complexity_score,
    compute_rl_reward,
    load_prepared_stages,
    render_ascii_map,
)
from src.rl_model import (
    DIR_FEAT_DIM,
    ENEMY_DIM,
    PAIR_TILE_FEAT_DIM,
    TacticalTransformer,
    TransformerConfig,
    UNIT_COL_IS_COOLDOWN,
    UNIT_COL_IS_DEPLOYED,
    UNIT_COL_IS_READY,
)
from src.rl_train import (
    EliteStar3Buffer,
    PPOConfig,
    ReSTConfig,
    evaluate_greedy_baseline,
    evaluate_policy,
    evaluate_random_baseline,
    train_ppo,
    train_rest_em,
)
from src.stage import StageRoutePreview


@pytest.fixture(scope="module")
def lowstar_catalog() -> UnitCatalog:
    return UnitCatalog.from_artifacts(ARTIFACTS_DIR, min_rarity=1, max_rarity=4)


def test_placement_helpers_pure_python(lowstar_catalog: UnitCatalog) -> None:
    route = StageRoutePreview(motion_mode="WALK", points=[(0, 2), (3, 2), (5, 4)])
    assert route_passes_cell(route, 2, 2)
    assert route_passes_cell(route, 4, 3)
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


def test_lowstar_unit_catalog_sampling_and_subset(lowstar_catalog: UnitCatalog) -> None:
    assert lowstar_catalog.unique_char_count >= 80
    assert lowstar_catalog.size >= 120
    assert all(1 <= tpl.rarity <= 4 for tpl in lowstar_catalog.templates)
    assert lowstar_catalog.auto_loadout_count > 0

    canon = lowstar_catalog.sample_pool(pool_size=12, canonical=True)
    assert len(canon) == 12
    assert len({lowstar_catalog.char_ids[i] for i in canon}) == 12
    roles_covered = {lowstar_catalog.roles[i] for i in canon}
    assert {"vanguard", "defender", "healer", "sniper", "caster", "guard"}.issubset(roles_covered)

    # Healing defenders (e.g. Gummy/Spot) must NOT be misclassified as pure Medics
    for i, tpl in enumerate(lowstar_catalog.templates):
        if tpl.is_heal == 0 and tpl.skill_is_heal == 1:
            assert not lowstar_catalog.is_healer[i]
            assert lowstar_catalog.is_hybrid_healer[i]

    # Limited player account subset works cleanly
    subset_ids = {lowstar_catalog.char_ids[i] for i in canon}
    sub_cat = lowstar_catalog.subset_chars(subset_ids)
    assert sub_cat.unique_char_count == 12
    assert set(sub_cat.char_ids) == subset_ids

    p1 = lowstar_catalog.sample_pool(pool_size=12, rng=np.random.default_rng(101))
    p2 = lowstar_catalog.sample_pool(pool_size=12, rng=np.random.default_rng(202))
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


def test_star3_dominant_reward_hierarchy() -> None:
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
        cleared=True, stars=1, enemies_killed=19, leaked_count=1, ally_deaths=0,
        damage_ratio=0.98, num_deployed=2, manual_skill_casts=0, auto_unit_ratio=1.0,
        fast_redeploy_count=0, avg_rarity=2.0, min_ally_hp_ratio=1.0, **common,
    )
    r_2star = compute_rl_reward(
        cleared=True, stars=2, enemies_killed=20, leaked_count=0, ally_deaths=1,
        damage_ratio=1.0, num_deployed=2, manual_skill_casts=0, auto_unit_ratio=1.0,
        fast_redeploy_count=0, avg_rarity=2.0, min_ally_hp_ratio=0.0, **common,
    )
    r_3star_complex = compute_rl_reward(
        cleared=True, stars=3, enemies_killed=20, leaked_count=0, ally_deaths=0,
        damage_ratio=1.0, num_deployed=8, manual_skill_casts=16, auto_unit_ratio=0.0,
        fast_redeploy_count=2, retreat_count=4, redeploy_count=3,
        avg_rarity=4.0, min_ally_hp_ratio=0.1, **common,
    )
    r_3star_simple = compute_rl_reward(
        cleared=True, stars=3, enemies_killed=20, leaked_count=0, ally_deaths=0,
        damage_ratio=1.0, num_deployed=3, manual_skill_casts=0, auto_unit_ratio=1.0,
        fast_redeploy_count=0, retreat_count=0, redeploy_count=0,
        avg_rarity=3.0, min_ally_hp_ratio=0.85, **common,
    )
    assert r_fail < r_1star < r_2star < r_3star_complex < r_3star_simple
    # Strong 3★ cliff over 2★ even when 3★ used heavy micro!
    assert (r_3star_complex - r_2star) >= 5.0

    c_simple = compute_complexity_score(
        num_deployed=3, max_deploy=8, manual_skill_casts=0, fast_redeploy_count=0, min_ally_hp_ratio=0.85
    )
    c_complex = compute_complexity_score(
        num_deployed=8, max_deploy=8, manual_skill_casts=16, fast_redeploy_count=2,
        retreat_count=4, redeploy_count=3, min_ally_hp_ratio=0.10,
    )
    assert 0.0 <= c_simple < c_complex <= 1.0


def test_interactive_sim_deploy_retreat_redeploy_skill_and_python_replay(lowstar_catalog: UnitCatalog) -> None:
    so_path = compile_fast_sim(force=False)
    assert so_path.exists()
    assert is_fast_sim_available()

    prof, sched = build_synthetic_stage("synth:corridor")
    ps = PreparedStage(prof, schedule=sched, dt=0.25)

    # Pick a cheap fast-redeploy or short-respawn melee + a manual TIME-SP melee + AUTO ranged DPS
    man_melee = next(
        i
        for i, tpl in enumerate(lowstar_catalog.templates)
        if not lowstar_catalog.is_ranged[i]
        and tpl.cost <= 14
        and tpl.skill_trigger == TRIGGER_MANUAL_TIMED
        and tpl.sp_mode == 0
        and tpl.sp_cost > 0
        and tpl.sp_cost <= 30
    )
    fast_melee = next(
        i
        for i, tpl in enumerate(lowstar_catalog.templates)
        if not lowstar_catalog.is_ranged[i]
        and tpl.respawn_time <= 25.0
        and tpl.cost <= 14
        and lowstar_catalog.char_ids[i] != lowstar_catalog.char_ids[man_melee]
    )
    auto_ranged = [
        i
        for i, tpl in enumerate(lowstar_catalog.templates)
        if lowstar_catalog.is_ranged[i]
        and not lowstar_catalog.is_healer[i]
        and tpl.cost <= 18
        and tpl.skill_trigger == TRIGGER_AUTO_OR_PASSIVE
    ]
    pool_idx = [man_melee, fast_melee]
    seen = {lowstar_catalog.char_ids[i] for i in pool_idx}
    for ci in auto_ranged:
        if lowstar_catalog.char_ids[ci] not in seen:
            pool_idx.append(ci)
            seen.add(lowstar_catalog.char_ids[ci])
        if len(pool_idx) >= 4:
            break

    env = TacticalDeploymentEnv(
        [ps], lowstar_catalog, pool_size=len(pool_idx), default_pool_indices=pool_idx,
        backend="cpp", max_steps=60, retreat_min_stay_sec=0.0, allow_empty_stop=True,
    )
    try:
        # 1) Empty squad via HOLD must fail with 0 kills in both C++ and Python
        env.reset(0, pool_indices=pool_idx)
        _, _, done, empty_cpp = env.step(env.act_hold_id)
        assert done and empty_cpp is not None
        empty_py = env.evaluate_current(backend="python")
        assert not empty_cpp.cleared and empty_cpp.enemies_killed == 0
        assert not empty_py.cleared and empty_py.enemies_killed == 0

        # 2) Deploy manual-SP unit (slot 0), wait for SP, activate manual SKILL, then deploy/retreat/redeploy slot 1
        obs = env.reset(0, pool_indices=pool_idx)
        melee_a = next(i for i, c in enumerate(ps.tiles) if c.row == 2 and c.col == 4)
        melee_b = next(i for i, c in enumerate(ps.tiles) if c.row == 2 and c.col == 5)
        ranged_a = next(i for i, c in enumerate(ps.tiles) if c.row == 1 and c.col == 4)
        ranged_b = next(i for i, c in enumerate(ps.tiles) if c.row == 3 and c.col == 4)

        obs, _, done, _ = env.step(0, melee_a, 2)
        assert not done
        assert obs["units"][0, UNIT_COL_IS_DEPLOYED].item() == pytest.approx(1.0)

        # Advance until slot 0 manual skill is ready (also place slot 2 & 3 ranged once affordable)
        fired_skill = False
        placed_ranged = set()
        retreated_1 = False
        redeployed_1 = False
        cost1 = lowstar_catalog.templates[fast_melee].cost
        refund1_ratio = lowstar_catalog.templates[fast_melee].retreat_refund_ratio
        for _ in range(45):
            am = obs["action_mask"].numpy()
            if not fired_skill and am[env.act_skill_offset + 0]:
                obs, _, done, _ = env.step(env.act_skill_offset + 0)
                fired_skill = True
            elif 2 not in placed_ranged and am[2]:
                obs, _, done, _ = env.step(2, ranged_a, 1)
                placed_ranged.add(2)
            elif 3 not in placed_ranged and am[3]:
                obs, _, done, _ = env.step(3, ranged_b, 3)
                placed_ranged.add(3)
            elif not retreated_1 and obs["units"][1, UNIT_COL_IS_READY].item() > 0.5 and am[1]:
                obs, _, done, _ = env.step(1, melee_b, 2)
                dp_before = env.current_dp
                obs, _, done, _ = env.step(env.act_retreat_offset + 1)
                dp_after = env.current_dp
                expected_ref = math.floor(cost1 * refund1_ratio)
                assert dp_after == pytest.approx(min(ps.stage.max_cost, dp_before + expected_ref), abs=1e-2)
                assert obs["units"][1, UNIT_COL_IS_COOLDOWN].item() == pytest.approx(1.0)
                retreated_1 = True
            elif retreated_1 and not redeployed_1 and am[1]:
                dp_before = env.current_dp
                obs, _, done, _ = env.step(1, melee_b, 2)
                dp_after = env.current_dp
                assert dp_before - dp_after == pytest.approx(math.floor(cost1 * 1.5), abs=1e-2)
                redeployed_1 = True
                break
            else:
                obs, _, done, _ = env.step(env.act_wait_id)
            if done:
                break

        if not done:
            _, _, done, out_cpp = env.step(env.act_hold_id)
        else:
            out_cpp = env.evaluate_current(backend="cpp")
        assert out_cpp is not None
        assert fired_skill and out_cpp.manual_skill_casts == 1
        assert retreated_1 and out_cpp.retreat_count == 1
        assert redeployed_1 and out_cpp.redeploy_count == 1
        assert out_cpp.enemies_killed >= 5
        assert out_cpp.timeline

        # Exact interactive timeline replay in Python battle_sim
        out_py = env.evaluate_current(backend="python")
        assert out_py.enemies_killed >= 5
        assert out_py.retreat_count >= 1
        assert out_py.reward > empty_py.reward + 0.5
        rendered = render_ascii_map(ps.stage, out_cpp.placements, out_cpp.timeline)
        assert "Interactive timeline:" in rendered and "RETREAT" in rendered and "REDEPLOY" in rendered
    finally:
        env.close()


def test_fast_sim_power_strike_and_skill_defense(lowstar_catalog: UnitCatalog) -> None:
    """Verify both instant power-strike bonus ATK and active Defender `skill_defense` reduction."""
    ps_idx = next(
        i
        for i, tpl in enumerate(lowstar_catalog.templates)
        if tpl.skill_trigger == TRIGGER_AUTO_OR_PASSIVE
        and tpl.skill_duration == 0.0
        and tpl.skill_dp_gain == 0.0
        and tpl.sp_cost > 0.0
        and tpl.skill_atk * tpl.skill_hits > tpl.base_atk * tpl.base_hits * 1.35
        and not lowstar_catalog.is_healer[i]
        and lowstar_catalog.is_ranged[i]
    )
    tpl_ps = lowstar_catalog.templates[ps_idx]
    tpl_flat = replace(tpl_ps, sp_cost=0.0, sp_mode=3, skill_atk=tpl_ps.base_atk, skill_hits=tpl_ps.base_hits)

    prof, sched = build_synthetic_stage("synth:armor")
    ps = PreparedStage(prof, schedule=sched, dt=0.25)
    t_r = next(i for i, c in enumerate(ps.tiles) if c.buildable_type in ("RANGED", "ALL"))
    cr = ps.tiles[t_r]
    cells = ps.get_range_proj(lowstar_catalog.base_shapes[ps_idx]).flat_lists[t_r][1]
    out_ps = ps.packed_sim.run_packed([(cr.row, cr.col, tpl_ps, cells, cells)])
    out_flat = ps.packed_sim.run_packed([(cr.row, cr.col, tpl_flat, cells, cells)])
    assert out_ps.manual_skill_casts == 0
    assert out_ps.damage_ratio > out_flat.damage_ratio

    # Defender active skill_defense keeps higher HP against Heavy Armor enemies
    def_idx = next(
        i for i, tpl in enumerate(lowstar_catalog.templates)
        if not lowstar_catalog.is_ranged[i] and tpl.block_cnt >= 3 and tpl.skill_defense > tpl.defense * 1.3
    )
    tpl_def = replace(lowstar_catalog.templates[def_idx], sp_cost=5.0, init_sp=5.0, sp_mode=0, skill_duration=25.0)
    tpl_nodef = replace(tpl_def, skill_defense=tpl_def.defense * 0.5, skill_hp_regen=0.0)
    t_m = next(i for i, c in enumerate(ps.tiles) if c.row == 3 and c.col == 3)
    cm = ps.tiles[t_m]
    mcells = [cm.row * ps.cols + cm.col]
    o_hi = ps.packed_sim.run_packed([(cm.row, cm.col, tpl_def, mcells, mcells)])
    o_lo = ps.packed_sim.run_packed([(cm.row, cm.col, tpl_nodef, mcells, mcells)])
    assert o_hi.min_ally_hp_ratio >= o_lo.min_ally_hp_ratio
    assert o_hi.ally_deaths <= o_lo.ally_deaths


def test_transformer_v3_presets_spatial_bias_batched_logprobs_and_checkpoint(
    lowstar_catalog: UnitCatalog, tmp_path: Path
) -> None:
    limits = {"nano": 40_000, "micro": 80_000, "tiny": 105_000, "small": 170_000}
    for preset, limit in limits.items():
        m = TacticalTransformer(TransformerConfig.from_preset(preset))
        assert m.num_parameters < limit, f"{preset} too large: {m.num_parameters}"
    m_swi = TacticalTransformer(TransformerConfig.from_preset("tiny", ffn_type="swiglu"))
    assert m_swi.num_parameters < 105_000

    prof, sched = build_synthetic_stage("synth:split")
    ps = PreparedStage(prof, schedule=sched, dt=0.25)
    env = TacticalDeploymentEnv([ps], lowstar_catalog, pool_size=10, max_steps=16, backend="cpp")
    try:
        torch.manual_seed(7)
        model = TacticalTransformer(TransformerConfig.from_preset("tiny", spatial_bias=True))
        model.eval()
        assert all(blk.raw_slopes is not None for blk in model.blocks)

        obs = env.reset(0)
        transitions = []
        while True:
            a_i, t_i, d_i, lp, val, pf, df = model.act(
                obs, env.tile_pair_features, env.dir_features, deterministic=False
            )
            assert bool(obs["action_mask"][a_i].item())
            if a_i < env.max_units:
                assert bool(obs["tile_action_mask"][a_i, t_i].item())
                assert 0 <= d_i < 4
            safe_u = min(a_i, env.max_units - 1)
            transitions.append((obs, obs["tile_action_mask"][safe_u], pf, df, a_i, t_i, d_i, lp, val))
            obs, _, done, _ = env.step(a_i, t_i, d_i)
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
            "action_mask": torch.stack([tr[0]["action_mask"] for tr in transitions]),
            "tile_action_mask": torch.stack([tr[1] for tr in transitions]),
            "tile_pair_feats": torch.stack([tr[2] for tr in transitions]),
            "dir_feats": torch.stack([tr[3] for tr in transitions]),
            "act_id": torch.tensor([tr[4] for tr in transitions], dtype=torch.long),
            "t_act": torch.tensor([tr[5] for tr in transitions], dtype=torch.long),
            "d_act": torch.tensor([tr[6] for tr in transitions], dtype=torch.long),
        }
        eval_lp, eval_ent, eval_val, s3_logit = model.evaluate_actions(batch, return_star3_logit=True)
        old_lp = torch.tensor([tr[7] for tr in transitions], dtype=torch.float32)
        old_val = torch.tensor([tr[8] for tr in transitions], dtype=torch.float32)

        assert torch.allclose(eval_lp, old_lp, atol=1e-5)
        assert torch.allclose(eval_val, old_val, atol=1e-5)
        assert torch.all(torch.isfinite(eval_ent)) and torch.all(eval_ent >= 0.0)
        assert s3_logit.shape == (len(transitions),) and torch.all(torch.isfinite(s3_logit))

        # Deterministic act_batch matches single act
        e1, e2 = env.clone_shared(), env.clone_shared()
        try:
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
        finally:
            e1.close()
            e2.close()

        # Spatial bias contributes distinct logits/values
        model_nb = TacticalTransformer(TransformerConfig.from_preset("tiny", spatial_bias=False))
        model_nb.load_state_dict({k: v for k, v in model.state_dict().items() if "raw_slopes" not in k}, strict=True)
        model_nb.eval()
        nb_lp, _, nb_val = model_nb.evaluate_actions(batch)
        assert not torch.allclose(nb_lp, eval_lp, atol=1e-5) or not torch.allclose(nb_val, eval_val, atol=1e-5)

        # Checkpoint v3 round-trip & v2 rejection
        ckpt = tmp_path / "tiny_v3.pt"
        model.save_checkpoint(ckpt, extra={"tag": "unit-test-v3"})
        assert ckpt.stat().st_size < 460_000
        reloaded, meta = TacticalTransformer.load_checkpoint(ckpt)
        assert meta["tag"] == "unit-test-v3"
        r_lp, _, r_val = reloaded.evaluate_actions(batch)
        assert torch.allclose(r_lp, eval_lp, atol=1e-6)
        assert torch.allclose(r_val, eval_val, atol=1e-6)

        bad_ckpt = tmp_path / "legacy_v2.pt"
        torch.save({"format": "stonefish-rl-transformer-v2", "config": {}, "state_dict": {}}, bad_ckpt)
        with pytest.raises(ValueError, match="Incompatible checkpoint format"):
            TacticalTransformer.load_checkpoint(bad_ckpt)
    finally:
        env.close()


def test_bc_ppo_sil_exit_smoke_and_cli(tmp_path: Path) -> None:
    prepared, cat = load_prepared_stages(["synth:corridor", "synth:armor"], min_rarity=1, max_rarity=4, dt=0.25)
    val_prep, _ = load_prepared_stages(["synth:split"], catalog=cat, dt=0.25)
    max_t = max(max(s.num_tiles for s in prepared), max(s.num_tiles for s in val_prep))
    max_e = max(max(s.num_enemies for s in prepared), max(s.num_enemies for s in val_prep))

    env = TacticalDeploymentEnv(
        prepared, cat, pool_size=8, backend="cpp", max_deploy=5, max_steps=18, max_tiles=max_t, max_enemies=max_e
    )
    val_env = TacticalDeploymentEnv(
        val_prep, cat, pool_size=8, backend="cpp", max_deploy=5, max_steps=18, max_tiles=max_t, max_enemies=max_e
    )
    try:
        rand_base = evaluate_random_baseline(env, trials_per_stage=2, seed=1)
        greedy_base = evaluate_greedy_baseline(env)
        assert rand_base.mean_reward > -15.0
        assert greedy_base.mean_reward > -15.0

        p_cfg = PPOConfig(
            updates=3,
            episodes_per_update=6,
            batch_envs=3,
            ppo_epochs=2,
            minibatch_size=16,
            lr=3e-3,
            randomize_pool=True,
            curriculum=True,
            bc_trials_per_stage=2,
            bc_epochs=2,
            sil_coef=0.20,
            exit_every=2,
            exit_num_stages=2,
            exit_samples=2,
            eval_every=2,
            val_pool_seeds=(0, 101),
            seed=1,
            threads=1,
            checkpoint_dir=tmp_path,
            run_name="smoke_v3",
        )
        model, hist, best_path = train_ppo(
            env, TransformerConfig.from_preset("nano"), p_cfg, val_env=val_env
        )
        assert len(hist) == 3
        assert best_path.exists()
        assert (tmp_path / "smoke_v3.metrics.jsonl").exists()
        for m in hist:
            assert np.isfinite(m.policy_loss) and np.isfinite(m.value_loss) and np.isfinite(m.mean_reward)
            assert 0.0 <= m.mean_complexity <= 1.0
        ev = evaluate_policy(model, env, pool_seeds=[0, 1], search_k=2)
        assert np.isfinite(ev.mean_reward)
    finally:
        env.close()
        val_env.close()

    assert cli_main(["info"]) == 0
    assert cli_main(["list-stages", "--limit", "5"]) == 0
    assert cli_main(["stage-info", "synth:corridor"]) == 0
    assert cli_main(["eval", str(best_path), "--stages", "synth:corridor", "--pool-size", "8", "--search-k", "2", "--threads", "1"]) == 0


def test_stage_presets_disjoint_from_val() -> None:
    """Every real training preset must have unique stage codes and zero overlap with held-out val."""
    val_set = set(REAL_LOWSTAR_VAL_STAGES)
    assert len(val_set) == 12
    expected_counts = {
        "real:lowstar-quick": 18,
        "real:lowstar-train": 45,
        "real:lowstar-wide": 76,
        "real:lowstar-mega": 89,
    }
    for key, count in expected_counts.items():
        stages = STAGE_PRESETS[key]
        assert len(stages) == count, f"{key}: expected {count}, got {len(stages)}"
        assert len(set(stages)) == count, f"{key} contains duplicate stages"
        assert set(stages).isdisjoint(val_set), f"{key} overlaps with held-out val: {set(stages) & val_set}"


def test_rest_em_smoke(lowstar_catalog: UnitCatalog, tmp_path: Path) -> None:
    """Verify clean ReST-EM (unlik_coef=0.0 default) completes rounds and writes expected checkpoints."""
    prof, sched = build_synthetic_stage("synth:corridor")
    ps = PreparedStage(prof, schedule=sched, dt=0.25)
    env = TacticalDeploymentEnv([ps], lowstar_catalog, pool_size=8, backend="cpp", max_deploy=5, max_steps=18)
    try:
        cfg = ReSTConfig(
            rounds=2,
            seed_heur_trials=2,
            seed_hard_extra=0,
            samples_canon=2,
            samples_rand=1,
            miss_mult=1,
            temperatures=(0.8,),
            m_steps_per_round=4,
            batch_size=16,
            lr=1e-3,
            batch_envs=2,
            seed=3,
            threads=1,
            checkpoint_dir=tmp_path,
            run_name="smoke_rest",
        )
        assert cfg.unlik_coef == 0.0
        model, hist, best_path = train_rest_em(env, TransformerConfig.from_preset("nano"), cfg, val_env=env)
        assert len(hist) == 2
        assert best_path.exists()
        assert (tmp_path / "smoke_rest.best_train.pt").exists()
        assert (tmp_path / "smoke_rest.best_val.pt").exists()
        assert (tmp_path / "smoke_rest.last.pt").exists()
        assert all(np.isfinite(rm.ce_loss) and np.isfinite(rm.entropy) for rm in hist)
        ev = evaluate_policy(model, env, batch_size=1)
        assert np.isfinite(ev.mean_reward)
    finally:
        env.close()


def test_wave_lookahead_and_legacy_enemy_dim_compat(lowstar_catalog: UnitCatalog, tmp_path: Path) -> None:
    """Verify 22-dim wave-timing lookahead features and exact step-0 parity for legacy 16-dim checkpoints."""
    prof, sched = build_synthetic_stage("synth:split")
    ps = PreparedStage(prof, schedule=sched, dt=0.25)
    env = TacticalDeploymentEnv([ps], lowstar_catalog, pool_size=8, backend="cpp", max_steps=16)
    try:
        obs0 = env.reset(0)
        en0 = obs0["enemies"]
        assert en0.shape[-1] == ENEMY_DIM == 22
        valid_en = obs0["enemy_valid"]
        wave_slice = en0[valid_en, 16:22]
        assert torch.all(torch.isfinite(wave_slice))
        assert torch.all((wave_slice >= 0.0) & (wave_slice <= 1.0))
        # At least one enemy type has imminent/soon spawn at t=0 or after waiting
        obs1, _, done, _ = env.step(env.act_wait_id)
        if not done:
            w1 = obs1["enemies"][valid_en, 16:22]
            assert torch.all((w1 >= 0.0) & (w1 <= 1.0))
            assert torch.allclose(en0[valid_en, 16:20], w1[:, :4], atol=1e-6)

        # Build a legacy (16, 8, 6)-dim v3 checkpoint and verify zero-padded load matches bit-for-bit
        torch.manual_seed(11)
        m_old = TacticalTransformer(
            TransformerConfig.from_preset("nano", enemy_dim=16, pair_tile_dim=8, dir_feat_dim=6)
        )
        m_old.eval()
        legacy_path = tmp_path / "legacy_ed16.pt"
        m_old.save_checkpoint(legacy_path, extra={"legacy": True})

        m_new, meta = TacticalTransformer.load_checkpoint(legacy_path)
        m_new.eval()
        assert meta["legacy"] is True
        assert m_new.cfg.enemy_dim == ENEMY_DIM == 22
        assert m_new.cfg.pair_tile_dim == PAIR_TILE_FEAT_DIM == 12
        assert m_new.cfg.dir_feat_dim == DIR_FEAT_DIM == 9
        assert torch.all(m_new.enemy_proj.weight[:, 16:] == 0.0)
        assert torch.all(m_new.pair_gate.weight[8:, :] == 0.0)
        assert torch.all(m_new.dir_feat_proj.weight[:, 6:] == 0.0)

        obs_old = dict(obs0)
        obs_old["enemies"] = obs0["enemies"][:, :16].clone()
        r_old = m_old.act(
            obs_old,
            lambda u: env.tile_pair_features(u)[:, :8],
            lambda u, t: env.dir_features(u, t)[:, :6],
            deterministic=True,
        )
        r_new = m_new.act(obs0, env.tile_pair_features, env.dir_features, deterministic=True)
        assert r_new[:3] == r_old[:3]
        assert r_new[3] == pytest.approx(r_old[3], abs=1e-6)
        assert r_new[4] == pytest.approx(r_old[4], abs=1e-6)
    finally:
        env.close()


def test_elite_buffer_safety_ranking_and_persistence(lowstar_catalog: UnitCatalog, tmp_path: Path) -> None:
    """Verify `safety` vs `reward` 3★ tie-breaking and shape-padding save/load round-trip."""
    prof, sched = build_synthetic_stage("synth:corridor")
    ps = PreparedStage(prof, schedule=sched, dt=0.25)
    env = TacticalDeploymentEnv([ps], lowstar_catalog, pool_size=6, backend="cpp", max_steps=10, allow_empty_stop=True)
    try:
        obs = env.reset(0)
        pf = env.tile_pair_features(0)
        df = env.dir_features(0, 0)
        tr_dummy = [(obs, obs["tile_action_mask"][0], pf, df, env.act_hold_id, 0, 0, -0.5, 1.0, 7.0)]
        _, _, _, base_out = env.step(env.act_hold_id)
        assert base_out is not None
        out_fragile = replace(base_out, cleared=True, stars=3, reward=7.90, min_ally_hp_ratio=0.05)
        out_safe = replace(base_out, cleared=True, stars=3, reward=7.20, min_ally_hp_ratio=0.92)

        buf_rew = EliteStar3Buffer(max_per_stage=2, max_total_eps=8, rank_mode="reward")
        assert buf_rew.add(0, env.default_pool, out_fragile, tr_dummy)
        assert not buf_rew.add(0, env.default_pool, out_safe, tr_dummy)
        assert buf_rew.by_stage[0][0].min_hp == pytest.approx(0.05)

        buf_safe = EliteStar3Buffer(max_per_stage=2, max_total_eps=8, rank_mode="safety")
        assert buf_safe.add(0, env.default_pool, out_fragile, tr_dummy)
        assert buf_safe.add(0, env.default_pool, out_safe, tr_dummy)
        assert buf_safe.by_stage[0][0].min_hp == pytest.approx(0.92)

        bpath = tmp_path / "test.elite_buf.pt"
        buf_safe.save(bpath, [ps.stage.code])
        buf_wide = EliteStar3Buffer(max_per_stage=2, max_total_eps=8, rank_mode="balanced")
        n_loaded = buf_wide.load(
            bpath,
            ["OTHER-1", ps.stage.code],
            max_tiles=env.max_tiles + 4,
            max_enemies=env.max_enemies + 2,
            max_units=env.max_units,
            enemy_dim=ENEMY_DIM,
        )
        assert n_loaded == 1
        assert 1 in buf_wide.by_stage and 0 not in buf_wide.by_stage
        ep = buf_wide.by_stage[1][0]
        assert ep.tensors["tiles"].shape[1] == env.max_tiles + 4
        assert ep.tensors["enemies"].shape[1] == env.max_enemies + 2
        assert ep.tensors["enemies"].shape[2] == ENEMY_DIM
    finally:
        env.close()


def test_easy_hard_classifier_and_disjoint_hard_presets() -> None:
    """Story Ch.<=6 is easy, Ch.>=7 is hard; other numbered series split first half easy / rest hard."""
    assert classify_stage_difficulty("0-1", stage_type="MAIN") == "easy"
    assert classify_stage_difficulty("6-16", stage_type="MAIN") == "easy"
    assert classify_stage_difficulty("S6-4", stage_type="SUB") == "easy"
    assert classify_stage_difficulty("7-2", stage_type="MAIN") == "hard"
    assert classify_stage_difficulty("R8-5", stage_type="MAIN") == "hard"
    assert classify_stage_difficulty("JT8-3", stage_type="MAIN") == "hard"
    assert classify_stage_difficulty("12-10", stage_type="MAIN") == "hard"

    ser = build_series_number_index(
        [(f"LS-{i}", "DAILY") for i in range(1, 7)]
        + [(f"SK-{i}", "DAILY") for i in range(1, 6)]
        + [(f"PR-A-{i}", "DAILY") for i in (1, 2)]
        + [(f"OF-{i}", "ACTIVITY") for i in range(1, 9)]
    )
    assert [classify_stage_difficulty(f"LS-{i}", stage_type="DAILY", series_nums=ser["LS"]) for i in range(1, 7)] == [
        "easy", "easy", "easy", "hard", "hard", "hard"
    ]
    assert [classify_stage_difficulty(f"SK-{i}", stage_type="DAILY", series_nums=ser["SK"]) for i in range(1, 6)] == [
        "easy", "easy", "hard", "hard", "hard"
    ]
    assert classify_stage_difficulty("PR-A-1", stage_type="DAILY", series_nums=ser["PR-A"]) == "easy"
    assert classify_stage_difficulty("PR-A-2", stage_type="DAILY", series_nums=ser["PR-A"]) == "hard"
    assert classify_stage_difficulty("OF-4", stage_type="ACTIVITY", series_nums=ser["OF"]) == "easy"
    assert classify_stage_difficulty("OF-5", stage_type="ACTIVITY", series_nums=ser["OF"]) == "hard"

    hv = set(REAL_HARD_VAL_STAGES)
    lv = set(REAL_LOWSTAR_VAL_STAGES)
    assert len(hv) == 20 and hv.isdisjoint(lv)
    for key, cnt in (
        ("real:hard-quick", 16),
        ("real:hard-train", 60),
        ("real:hard-mega", 120),
        ("real:hard-ex", 20),
        ("real:easy-ch56", 20),
    ):
        st = STAGE_PRESETS[key]
        assert len(st) == cnt and len(set(st)) == cnt, f"{key}: len={len(st)} uniq={len(set(st))}"
        assert set(st).isdisjoint(hv), f"{key} overlaps hard-val: {set(st) & hv}"
        assert set(st).isdisjoint(lv), f"{key} overlaps lowstar-val: {set(st) & lv}"
    for old_key in ("real:lowstar-train", "real:lowstar-wide", "real:lowstar-mega"):
        assert set(STAGE_PRESETS[old_key]).isdisjoint(hv), f"{old_key} overlaps hard-val: {set(STAGE_PRESETS[old_key]) & hv}"


def test_snapshot_restore_all_search_modes_and_medium_large_presets(lowstar_catalog: UnitCatalog) -> None:
    """Verify exact C++ SimSnapshot restore, all 5 search modes, and medium/large presets."""
    m_med = TacticalTransformer(TransformerConfig.from_preset("medium", ffn_type="swiglu", enemy_spatial_bias=True))
    m_lrg = TacticalTransformer(TransformerConfig.from_preset("large", ffn_type="swiglu"))
    assert 200_000 < m_med.num_parameters < 420_000
    assert 320_000 < m_lrg.num_parameters < 600_000

    prof, sched = build_synthetic_stage("synth:armor")
    ps = PreparedStage(prof, schedule=sched, dt=0.25)
    env = TacticalDeploymentEnv([ps], lowstar_catalog, pool_size=8, backend="cpp", max_steps=16, allow_empty_stop=True)
    try:
        obs0 = env.reset(0)
        pf = env.tile_pair_features(0)
        df = env.dir_features(0, 0)
        assert pf.shape[-1] == PAIR_TILE_FEAT_DIM == 12
        assert df.shape == (4, DIR_FEAT_DIM) and DIR_FEAT_DIM == 9
        assert torch.all(torch.isfinite(pf)) and torch.all(torch.isfinite(df))

        snap = env.create_snapshot()
        try:
            obs_a, _, done_a, _ = env.step(env.act_wait_id)
            assert not done_a
            env.save_snapshot(snap)
            t_saved = env.current_time
            dp_saved = env.current_dp
            # Diverge by finishing episode, then rewind cleanly to `snap`
            _, _, done_end, out1 = env.step(env.act_hold_id)
            assert done_end and out1 is not None
            obs_rest = env.restore_snapshot(snap)
            assert not env._done
            assert env.current_time == pytest.approx(t_saved, abs=1e-5)
            assert env.current_dp == pytest.approx(dp_saved, abs=1e-4)
            assert torch.allclose(obs_rest["meta"], obs_a["meta"], atol=1e-5)
            _, _, done_end2, out2 = env.step(env.act_hold_id)
            assert done_end2 and out2 is not None
            assert out2.enemies_killed == out1.enemies_killed and out2.reward == pytest.approx(out1.reward, abs=1e-5)
        finally:
            env.destroy_snapshot(snap)

        torch.manual_seed(5)
        model = TacticalTransformer(TransformerConfig.from_preset("nano", enemy_spatial_bias=True))
        for mode in ("sample", "portfolio", "repair", "beam", "hybrid"):
            ev = evaluate_policy(model, env, search_k=3, search_mode=mode, batch_size=2)
            assert len(ev.outcomes) == 1 and np.isfinite(ev.mean_reward), f"mode={mode} failed"
    finally:
        env.close()


def test_v32_regressions_split_enemy_cached_event_and_diverse_near_miss() -> None:
    """Regression checks for split-enemy Python replay, cached duplicate codes (`SV-5`), and `hybrid-v3`."""
    from types import SimpleNamespace
    from src.battle_sim import simulate_stage_battle
    from src.rl_train import _record_diverse_near_miss
    from src.stage import StageRepository

    # 1) Diverse near-miss buffer keeps distinct 2-step openings ranked by (stars, -(lk+dth), kill_frac, rew)
    store: dict[int, list] = {}
    o_bad = SimpleNamespace(stars=0, leaked_count=3, ally_deaths=0, enemies_killed=10, total_enemies=20, reward=-2.0)
    o_better_same = SimpleNamespace(stars=1, leaked_count=1, ally_deaths=0, enemies_killed=19, total_enemies=20, reward=1.5)
    o_2star = SimpleNamespace(stars=2, leaked_count=0, ally_deaths=1, enemies_killed=20, total_enemies=20, reward=2.4)
    o_third = SimpleNamespace(stars=1, leaked_count=2, ally_deaths=0, enemies_killed=18, total_enemies=20, reward=0.5)
    _record_diverse_near_miss(store, 0, o_bad, [(0, 1, 0), (1, 2, 1)], max_roots=2)  # type: ignore[arg-type]
    _record_diverse_near_miss(store, 0, o_better_same, [(0, 1, 0), (1, 2, 1), (2, 3, 0)], max_roots=2)  # type: ignore[arg-type]
    assert len(store[0]) == 1 and store[0][0][0][0] == 1
    _record_diverse_near_miss(store, 0, o_2star, [(3, 0, 2), (4, 1, 0)], max_roots=2)  # type: ignore[arg-type]
    _record_diverse_near_miss(store, 0, o_third, [(5, 0, 0), (6, 1, 0)], max_roots=2)  # type: ignore[arg-type]
    assert len(store[0]) == 2
    assert store[0][0][0][0] == 2 and store[0][1][0][0] == 1

    # 2) StageRepository prefers locally cached level JSON on duplicate event codes (e.g. SV-5 -> act18d3_05)
    repo = StageRepository()
    cached_sv5 = repo.data_dir / "kr" / "gamedata" / "levels" / "activities" / "act18d3" / "level_act18d3_05.json"
    if cached_sv5.is_file():
        meta = repo.resolve_stage_meta("SV-5")
        assert meta["stageId"] == "act18d3_05"

    # 3) Python battle_sim split/summon enemies must not raise IndexError (`scheduled_count` vs `total_enemies`)
    cached_10_8 = repo.data_dir / "kr" / "gamedata" / "levels" / "obt" / "main" / "level_main_10-07.json"
    if cached_10_8.is_file():
        prof = repo.load_stage("10-8")
        lvl = repo.load_level_json_for_stage("10-8")
        res = simulate_stage_battle(prof, [], level_json=lvl, dt=0.5)
        assert res.total_enemies >= prof.enemies.total_enemies and res.leaked_count >= 1


def test_python_top_m_candidate_reranking_and_cli_flag(lowstar_catalog: UnitCatalog, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify safety-ranked candidate ordering, timeline dedup, early-exit on Python 3★, and `--verify-top-m`."""
    from types import SimpleNamespace
    import src.rl_train as rlt
    from src.main import build_parser

    def _mk(stars: int, hp: float, rew: float, t_sec: float) -> SimpleNamespace:
        ev = SimpleNamespace(kind="DEPLOY", pool_u_idx=0, row=1, col=1, direction=0, time_sec=t_sec)
        return SimpleNamespace(
            stars=stars, min_ally_hp_ratio=hp, leaked_count=0 if stars >= 2 else 1,
            ally_deaths=0 if stars == 3 else 1, enemies_killed=10, total_enemies=10,
            reward=rew, timeline=(ev,),
        )

    c_fragile = _mk(3, 0.05, 8.5, 1.0)
    c_safe_dup = _mk(3, 0.72, 7.9, 2.0)
    c_safe = _mk(3, 0.72, 8.0, 2.0)  # identical timeline signature to c_safe_dup
    c_mid = _mk(3, 0.40, 8.1, 3.0)
    c_2star = _mk(2, 0.90, 4.0, 4.0)
    # Higher HP margin ranks ahead inside 3★, while 3★ always beats 2★
    assert rlt._safety_candidate_key(c_safe) > rlt._safety_candidate_key(c_mid) > rlt._safety_candidate_key(c_fragile) > rlt._safety_candidate_key(c_2star)  # type: ignore[arg-type]

    calls: list[float] = []

    def _fake_replay(_env, _si, _pool, cand):
        t0 = cand.timeline[0].time_sec
        calls.append(t0)
        # First checked (c_safe @ 2.0s) drops to 2★ in Python; second distinct (c_mid @ 3.0s) passes 3★!
        return _mk(3, 0.55, 8.0, t0) if t0 == 3.0 else _mk(2, 0.0, 3.5, t0)

    monkeypatch.setattr(rlt, "_replay_outcome_in_python", _fake_replay)
    best_py, used = rlt._rerank_candidates_in_python(
        None, 0, None, [c_fragile, c_safe_dup, c_safe, c_mid, c_2star], top_m=4  # type: ignore[arg-type]
    )
    assert best_py.stars == 3 and best_py.timeline[0].time_sec == 3.0
    assert calls == [2.0, 3.0] and used == 2  # skipped duplicate 2.0s and stopped early on Python 3★!

    # Restore real replay for end-to-end synthetic check across hybrid/portfolio/repair
    monkeypatch.undo()
    prof, sched = build_synthetic_stage("synth:armor")
    ps = PreparedStage(prof, schedule=sched, dt=0.25)
    env = TacticalDeploymentEnv([ps], lowstar_catalog, pool_size=8, backend="cpp", max_steps=12, allow_empty_stop=True)
    try:
        torch.manual_seed(11)
        model = TacticalTransformer(TransformerConfig.from_preset("nano", enemy_spatial_bias=True))
        for mode in ("hybrid", "portfolio", "repair"):
            ev = evaluate_policy(
                model, env, verify_backend="python", search_k=4, search_mode=mode,
                batch_size=2, verify_top_m=3,
            )
            assert len(ev.outcomes) == 1 and ev.backend == "python" and np.isfinite(ev.mean_reward)
    finally:
        env.close()

    parsed = build_parser().parse_args(["eval", "dummy.pt", "--verify-python", "--verify-top-m", "10"])
    assert parsed.verify_python is True and parsed.verify_top_m == 10


def test_v33_features_hold_guard_stage_pool_and_cpp_death_split(lowstar_catalog: UnitCatalog, tmp_path: Path) -> None:
    """Verify v3.3 Fixes #1-#4: META_DIM=30, TILE_DIM=26 compat load, HOLD guard, stage pool & C++ death-split."""
    from dataclasses import replace as dc_replace
    from src.main import build_parser
    from src.rl_model import META_DIM, TILE_DIM

    assert META_DIM == 32 and TILE_DIM == 26
    # 1) Lossless zero-padded load from legacy meta_dim=28, tile_dim=24 checkpoint
    legacy_cfg = TransformerConfig.from_preset("nano", meta_dim=28, tile_dim=24)
    m_old = TacticalTransformer(legacy_cfg)
    ck = tmp_path / "legacy_v32.pt"
    m_old.save_checkpoint(ck)
    m_new, _ = TacticalTransformer.load_checkpoint(ck)
    assert m_new.cfg.meta_dim == 32 and m_new.cfg.tile_dim == 26
    assert torch.all(m_new.meta_proj.weight[:, 28:32] == 0.0)
    assert torch.all(m_new.tile_proj.weight[:, 24:26] == 0.0)

    # 2) No-DP-regen meta[28] flag, early-arrival tile[24:26], premature HOLD guard, and core-preserving stage pool
    prof, sched = build_synthetic_stage("synth:split")
    prof_nodp = prof.model_copy(update={"cost_increase_time": 99999.0, "initial_cost": 30})
    ps_nd = PreparedStage(prof_nodp, schedule=sched, dt=0.25)
    assert ps_nd.is_no_dp_regen is True
    assert float(ps_nd.tile_early_feats[:, 0].max()) > 0.3
    env = TacticalDeploymentEnv([ps_nd], lowstar_catalog, pool_size=10, backend="cpp", guard_premature_hold=True, use_stage_pool=True)
    try:
        obs = env.reset(0)
        assert float(obs["meta"][28].item()) == 1.0
        assert obs["tiles"].shape[-1] == 26
        base_pool = lowstar_catalog.sample_pool(10, canonical=True)
        sp_pool = env.default_pool_for_stage(0)
        assert len(sp_pool) == 10 and sp_pool[:6] == base_pool[:6]  # primary 6-role core preserved!
        # Deploy 1 unit -> HOLD remains masked while slots free & interactive deploys available
        u0 = next(u for u in range(10) if bool(obs["action_mask"][u].item()))
        t0 = next(t for t in range(ps_nd.num_tiles) if bool(obs["tile_action_mask"][u0, t].item()))
        obs2, _, done, _ = env.step(u0, t0, 1)
        if not done and bool(obs2["action_mask"][:20].any().item()):
            assert not bool(obs2["action_mask"][env.act_hold_id].item())
    finally:
        env.close()

    # 3) C++ death-split enemy spawns children and increments total_enemies matching Python semantics
    sp0 = sched.spawns[0]
    split_enemy = sp0.enemy.model_copy(update={"max_hp": 120.0, "atk": 10.0, "death_spawn_count": 2, "move_speed": 0.4})
    split_sched = dc_replace(sched, spawns=[dc_replace(sp0, spawn_time=0.0, enemy=split_enemy)])
    ps_sp = PreparedStage(prof, schedule=split_sched, dt=0.25)
    dps_i = next(i for i, t in enumerate(lowstar_catalog.templates) if lowstar_catalog.is_ranged[i] and not lowstar_catalog.is_healer[i] and t.base_atk >= 250)
    tr = next(i for i, c in enumerate(ps_sp.tiles) if c.buildable_type in ("RANGED", "ALL"))
    cr = ps_sp.tiles[tr]
    all_cells = list(range(ps_sp.grid_size))
    out_sp = ps_sp.packed_sim.run_packed([(cr.row, cr.col, lowstar_catalog.templates[dps_i], all_cells, all_cells)])
    assert out_sp.total_enemies == 3 and out_sp.enemies_killed == 3 and out_sp.stars == 3

    # 4) CLI flags parse cleanly
    pa = build_parser().parse_args(["eval", "x.pt", "--guard-hold", "--stage-pool", "--verify-top-m", "8"])
    assert pa.guard_hold is True and pa.stage_pool is True and pa.verify_top_m == 8


def test_v34_wait_checkpoints_self_bleed_roadblocks_and_stage_helpers(lowstar_catalog: UnitCatalog) -> None:
    """Verify WAIT_CURRENT_WAVE_TIME, uncapped WAIT_FOR_SECONDS, enemy self-bleed, roadblocks & stage helpers."""
    from src.battle_sim import (
        SimRoute,
        SimRouteStep,
        SimSpawnEvent,
        StageBattleSchedule,
        estimate_schedule_horizon,
        extract_battle_schedule,
        extract_stage_helper_specs,
        simulate_stage_battle,
    )
    from src.fast_sim import PackedStageSim
    from src.stage import StageRepository, StageTileCell, _find_ground_path, extract_predefined_roadblock_cells

    # 1) Ground pathfinding routes around roadblocks and falls back if every lane is sealed
    grid = [
        [StageTileCell(row=r, col=c, tile_key="tile_road", buildable_type="MELEE", height_type="LOWLAND", passable_mask="ALL") for c in range(5)]
        for r in range(3)
    ]
    detour = _find_ground_path(grid, (0, 1), (4, 1), allow_diagonal=False, blocked_cells=frozenset({(1, 2)}))
    assert (2, 1) not in detour and detour[0] == (0, 1) and detour[-1] == (4, 1)
    sealed = _find_ground_path(grid, (0, 1), (4, 1), allow_diagonal=False, blocked_cells=frozenset({(0, 2), (1, 2), (2, 2)}))
    assert sealed[0] == (0, 1) and sealed[-1] == (4, 1) and len(sealed) == 5

    # 2) WAIT_CURRENT_WAVE_TIME (clock target) & uncapped WAIT_FOR_SECONDS (180s) + horizon scaling
    prof, sched0 = build_synthetic_stage("synth:armor")
    eid0 = prof.enemies.entries[0].enemy_id
    syn_lvl = {
        "routes": [
            {
                "motionMode": "WALK",
                "startPosition": {"row": 0, "col": 0},
                "endPosition": {"row": 0, "col": 2},
                "checkpoints": [{"type": "WAIT_CURRENT_WAVE_TIME", "time": 90.0}],
            },
            {
                "motionMode": "FLY",
                "startPosition": {"row": 0, "col": 0},
                "endPosition": {"row": 0, "col": 2},
                "checkpoints": [{"type": "WAIT_FOR_SECONDS", "time": 180.0}],
            },
        ],
        "waves": [
            {
                "preDelay": 0.0,
                "fragments": [
                    {
                        "preDelay": 0.0,
                        "actions": [
                            {"actionType": "SPAWN", "key": eid0, "count": 1, "preDelay": 3.0, "interval": 1.0, "routeIndex": 0},
                            {"actionType": "SPAWN", "key": eid0, "count": 1, "preDelay": 5.0, "interval": 1.0, "routeIndex": 1},
                        ],
                    }
                ],
            }
        ],
    }
    sched_w = extract_battle_schedule(prof, syn_lvl)
    assert sched_w.routes[0].steps[0].wait_sec == pytest.approx(87.0, abs=1e-4)
    assert sched_w.routes[1].steps[0].wait_sec == pytest.approx(180.0, abs=1e-4)
    assert estimate_schedule_horizon(sched_w) >= 275.0

    # 3) Negative hp_recovery_per_sec drains enemy HP to death in both Python and C++ without phantom ally deaths
    bleed_enemy = sched0.spawns[0].enemy.model_copy(
        update={"max_hp": 1000.0, "hp_recovery_per_sec": -250.0, "aura_dps": 0.0, "move_speed": 0.2, "has_phase_revive": False}
    )
    long_rt = SimRoute(motion_mode="WALK", steps=(SimRouteStep(0.0, 0.0, wait_sec=20.0), SimRouteStep(2.0, 0.0)))
    bleed_sched = StageBattleSchedule(routes={0: long_rt}, spawns=[SimSpawnEvent(spawn_time=0.0, enemy=bleed_enemy, route_index=0)])
    py_res = simulate_stage_battle(prof, [], _schedule=bleed_sched, dt=0.25, snapshot_interval=1e9)
    psim = PackedStageSim(prof, schedule=bleed_sched, dt=0.25)
    sess = psim.create_session()
    try:
        sess.reset([])
        sess.run_to_end()
        cpp_res = sess.get_result()
    finally:
        sess.close()
    assert py_res.enemies_killed == 1 and py_res.leaked_count == 0 and py_res.ally_deaths == 0
    assert cpp_res.enemies_killed == 1 and cpp_res.leaked_count == 0 and cpp_res.ally_deaths == 0

    # 4) Cached Ch.8 integration spot-checks (R8-6, R8-8, R8-11, M8-6 + env snapshot with C++ stage helpers)
    repo = StageRepository()
    main_dir = repo.data_dir / "kr" / "gamedata" / "levels" / "obt" / "main"
    if (main_dir / "level_main_08-06.json").is_file():
        p86, l86 = repo.load_stage("R8-6"), repo.load_level_json_for_stage("R8-6")
        s86 = extract_battle_schedule(p86, l86)
        sp9 = next(sp for sp in s86.spawns if sp.route_index == 9)
        assert sp9.spawn_time + s86.routes[sp9.route_index].steps[0].wait_sec == pytest.approx(90.0, abs=1e-3)
    if (main_dir / "level_main_08-08.json").is_file():
        p88, l88 = repo.load_stage("R8-8"), repo.load_level_json_for_stage("R8-8")
        s88 = extract_battle_schedule(p88, l88)
        assert s88.routes[3].steps[0].wait_sec == pytest.approx(320.0, abs=1e-3)
    if (main_dir / "level_main_08-13.json").is_file():
        p811, l811 = repo.load_stage("R8-11"), repo.load_level_json_for_stage("R8-11")
        s811 = extract_battle_schedule(p811, l811)
        rbs = extract_predefined_roadblock_cells(l811, p811.tiles.rows, p811.tiles.cols)
        assert len(rbs) == 4
        for sp in s811.spawns:
            rt = s811.routes[sp.route_index]
            if rt.motion_mode == "WALK":
                assert all((int(round(st.row)), int(round(st.col))) not in rbs for st in rt.steps[1:-1])
        assert max(sum(st.wait_sec for st in rt.steps) for rt in s811.routes.values()) >= 290.0
    if (main_dir / "level_main_08-09.json").is_file():
        pm86, lm86 = repo.load_stage("M8-6"), repo.load_level_json_for_stage("M8-6")
        rager = next(e for e in pm86.enemies.entries if e.enemy_id == "enemy_1062_rager")
        assert rager.hp_recovery_per_sec == pytest.approx(-330.0, abs=1e-3)
        assert rager.aura_dps == 0.0
        helpers = extract_stage_helper_specs(pm86, lm86)
        assert len(helpers) == 5
        ps_m86 = PreparedStage(pm86, level_json=lm86, dt=0.25)
        env = TacticalDeploymentEnv([ps_m86], lowstar_catalog, pool_size=8, backend="cpp", max_steps=6, allow_empty_stop=True)
        snap = None
        try:
            obs = env.reset(0)
            assert obs["units"].shape[0] == env.max_units
            snap = env.create_snapshot()
            env.save_snapshot(snap)
            obs2, _, _, _ = env.step(env.act_wait_id)
            assert obs2["units"].shape == obs["units"].shape
            obs_r = env.restore_snapshot(snap)
            assert torch.allclose(obs_r["meta"], obs["meta"], atol=1e-5)
        finally:
            if snap is not None:
                env.destroy_snapshot(snap)
            env.close()
