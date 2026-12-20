"""Unit tests for C++ first-failure diagnostics (`FailDiag`) and Phase 1 targeted offline search."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.level_policy import stage_recommendations
from src.p2_sampler import sample_p2_template_pool
from src.rl_env import TacticalDeploymentEnv, load_prepared_stages
from src.rl_model import TacticalTransformer, TransformerConfig
from src.rl_train import evaluate_policy
from src.targeted_search import propose_targeted_actions, route_grid_cells, search_stage_targeted


def test_fail_diag_leak_and_snapshot_restore() -> None:
    """Empty deployment must trigger `FailDiag(kind=1, route_idx>=0, fail_time>0)` and restore cleanly."""
    recs = {c: v for c, v in stage_recommendations().items() if v is not None}
    stages, cat4 = load_prepared_stages(["0-1"], min_rarity=1, max_rarity=4, dt=0.25, max_tiles=40, warm_ranges=False)
    env = TacticalDeploymentEnv(
        stages, cat4, pool_size=12, backend="cpp", max_tiles=40, allow_empty_stop=True, stage_levels=recs
    )
    try:
        env.reset(0)
        sp0 = env.create_snapshot()
        env.save_snapshot(sp0)
        d0 = env.get_fail_diag()
        assert d0.kind == 0 and d0.fail_time < 0.0

        _, _, done, out = env.step(env.act_hold_id)
        assert done and out is not None and out.leaked_count > 0
        d_leak = env.get_fail_diag()
        assert d_leak.kind == 1
        assert d_leak.route_idx >= 0
        assert d_leak.fail_time > 0.0
        assert d_leak.enemy_max_hp > 0.0
        cells = route_grid_cells(env.current_stage, d_leak.route_idx)
        assert len(cells) >= 2

        # Snapshot restore must reset `first_fail` back to kind=0!
        env.restore_snapshot(sp0)
        d_restored = env.get_fail_diag()
        assert d_restored.kind == 0
        env.destroy_snapshot(sp0)
    finally:
        env.close()


def test_targeted_search_p1_and_p2_python_verified() -> None:
    """`search_mode='targeted'` must run cleanly on P1 and P2 pools and return exact-Python outcomes."""
    torch.set_num_threads(1)
    recs = {c: v for c, v in stage_recommendations().items() if v is not None}
    stages, cat4 = load_prepared_stages(["0-5"], min_rarity=1, max_rarity=4, dt=0.25, max_tiles=40, warm_ranges=False)
    ckpt = Path("checkpoints/v4_p1_4star_s1.best.pt")
    if ckpt.exists():
        model, _ = TacticalTransformer.load_checkpoint(ckpt)
    else:
        model = TacticalTransformer(TransformerConfig.from_preset("tiny"))
    model.eval()

    # 1) P1 targeted search + Python verification via evaluate_policy
    env_p1 = TacticalDeploymentEnv(
        stages, cat4, pool_size=12, backend="cpp", max_tiles=40,
        guard_premature_hold=True, use_p1_squad=True, p1_archetype="auto", stage_levels=recs,
    )
    try:
        ev = evaluate_policy(
            model,
            env_p1,
            pool_seeds=[0],
            search_k=12,
            search_mode="targeted",
            verify_backend="python",
            verify_top_m=4,
            search_seed=0,
        )
        assert len(ev.outcomes) == 1
        o = ev.outcomes[0]
        assert o.backend == "python"
        assert o.total_enemies > 0
        assert o.stars >= 0
    finally:
        env_p1.close()

    # 2) P2 random role-template pool + direct propose_targeted_actions + search_stage_targeted
    env_p2 = TacticalDeploymentEnv(
        stages, cat4, pool_size=12, backend="cpp", max_tiles=40,
        guard_premature_hold=True, use_p2_template=True, stage_levels=recs,
    )
    try:
        pool = sample_p2_template_pool(cat4, np.random.default_rng(101), pool_size=12)
        obs = env_p2.reset(0, pool_indices=pool)
        # Synthetic leak diag on route 0 should propose valid legal counter-actions
        from src.fast_sim import FailDiag

        cands = propose_targeted_actions(
            model, env_p2, obs, FailDiag(kind=1, route_idx=0, fail_time=20.0), max_cands=4
        )
        assert len(cands) >= 1
        for a_i, t_i, d_i in cands:
            assert bool(obs["action_mask"][a_i].item())
            if a_i < env_p2.num_active_units:
                assert bool(obs["tile_action_mask"][a_i, t_i].item())
                assert 0 <= d_i < 4

        out_p2 = search_stage_targeted(model, env_p2, 0, pool, budget=10, stop_on_star3=True)
        assert out_p2.stage_code == "0-5"
        assert out_p2.total_enemies > 0
    finally:
        env_p2.close()


def test_targeted_search_python_demoted_3star_triggers_repair() -> None:
    """Verify a C++ 3★ candidate demoted by Python keeps searching & repairs instead of stopping early."""
    from dataclasses import replace
    from pathlib import Path
    from src.rl_env import TacticalDeploymentEnv, load_prepared_stages
    from src.rl_model import TacticalTransformer
    from src.targeted_search import search_stage_targeted

    stages, cat4 = load_prepared_stages(["0-1"], min_rarity=1, max_rarity=4, dt=0.25, max_tiles=40)
    model, _ = TacticalTransformer.load_checkpoint(Path("checkpoints/v6_ctrl_xfmr_small.best.pt"))
    model.eval()
    env = TacticalDeploymentEnv(
        stages,
        cat4,
        pool_size=12,
        backend="cpp",
        max_tiles=40,
        use_p1_squad=True,
        p1_archetype="auto",
        guard_premature_hold=True,
        stage_levels={"0-1": (0, 5)},
    )
    try:
        pool = env.default_pool_for_stage(0)
        verify_calls = 0
        demoted = 0

        def _fake_py_verify(cand):
            nonlocal verify_calls, demoted
            verify_calls += 1
            if demoted == 0 and cand.stars == 3:
                demoted += 1
                return replace(
                    cand,
                    backend="python",
                    cleared=False,
                    stars=1,
                    leaked_count=2,
                    life_points_left=max(0, cand.max_life_points - 2),
                    enemies_killed=max(0, cand.enemies_killed - 2),
                    reward=-2.0,
                )
            return replace(cand, backend="python")

        out = search_stage_targeted(
            model,
            env,
            0,
            pool,
            budget=8,
            stop_on_star3=True,
            python_verify_fn=_fake_py_verify,
        )
        assert demoted == 1
        assert verify_calls >= 2
        assert out.stars == 3
        assert out.backend == "python"
    finally:
        env.close()


def test_targeted_search_v2_micro_reserve_and_anti_air_arm(tmp_path: Path) -> None:
    """Verify `budget=16` reserves Phase C repair (`C5/C6/C7`) + fallback & `p1_anti_air` arm works."""
    from src.fast_sim import FailDiag
    from src.p1_portfolio import PORTFOLIO_ARMS_M5, run_p1_portfolio
    from src.targeted_search import _find_c6_drop_indices, _propose_c5_rescue_acts

    assert "p1_anti_air" in PORTFOLIO_ARMS_M5
    torch.set_num_threads(1)
    recs = {c: v for c, v in stage_recommendations().items() if v is not None}
    stages, cat4 = load_prepared_stages(
        ["0-5", "1-4"], min_rarity=1, max_rarity=4, dt=0.25, max_tiles=40, warm_ranges=False
    )
    ckpt = Path("checkpoints/v6_ctrl_xfmr_small.best.pt")
    if ckpt.exists():
        model, _ = TacticalTransformer.load_checkpoint(ckpt)
    else:
        model = TacticalTransformer(TransformerConfig.from_preset("tiny"))
    model.eval()

    env = TacticalDeploymentEnv(
        stages,
        cat4,
        pool_size=12,
        backend="cpp",
        max_tiles=40,
        guard_premature_hold=True,
        use_p1_squad=True,
        p1_archetype="anti_air",
        stage_levels=recs,
    )
    try:
        pool = env.default_pool_for_stage(0)
        obs = env.reset(0, pool_indices=pool)
        # C5 bounds check on invalid coords returns empty, valid coords returns <=2 acts
        assert _propose_c5_rescue_acts(env, obs, FailDiag(kind=2, row=-1, col=-1, fail_time=20.0)) == []
        c5_acts = _propose_c5_rescue_acts(
            env,
            obs,
            FailDiag(kind=2, row=env.current_stage.rows // 2, col=env.current_stage.cols // 2, fail_time=20.0),
        )
        assert len(c5_acts) <= 2
        # C6 helper handles empty route_idx cleanly
        assert _find_c6_drop_indices(env, [], [], FailDiag(kind=1, route_idx=-1, fail_time=25.0), 25.0) == []

        cands_out: list = []
        out = search_stage_targeted(
            model, env, 0, pool, budget=16, collect_outcomes=cands_out, stop_on_star3=False
        )
        assert out.total_enemies > 0
        assert len(cands_out) <= 16
    finally:
        env.close()

    res = run_p1_portfolio(
        stage_specs=["0-5"],
        policy_ckpt=ckpt if ckpt.exists() else Path("checkpoints/v4_p1_4star_s1.best.pt"),
        arms=("p1_anti_air",),
        search_k=4,
        search_mode="targeted",
        verify_top_m=1,
        prune_clicks=False,
        out_json=tmp_path / "pf_anti_air.json",
    )
    assert "p1_anti_air" in res["arms"]
    assert res["portfolio"]["n_maps"] == 1


