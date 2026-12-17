"""Stage 1 parity, E2->M3 skill-level policy, META_DIM=32, and cert backend-identity tests."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.click_pruner import replay_timeline_python, write_verified_certificate
from src.fast_sim import compile_fast_sim
from src.level_policy import effective_skill_level, roster_for_level, stage_recommendations
from src.rl_env import TacticalDeploymentEnv, catalog_with_levels, load_prepared_stages
from src.rl_model import META_DIM, TacticalTransformer


def test_level_policy_m3_at_e2() -> None:
    assert effective_skill_level(0) == 7
    assert effective_skill_level(1) == 7
    assert effective_skill_level(2) == 10

    r_e1 = roster_for_level(["char_150_snakek"], (1, 40))
    assert r_e1.entries["char_150_snakek"].skill_level == 7
    r_e2 = roster_for_level(["char_150_snakek"], (2, 10))
    assert r_e2.entries["char_150_snakek"].skill_level == 10


def test_meta_dim_32_compat_load_and_obs(tmp_path: Path) -> None:
    assert META_DIM == 32
    pol, _ = TacticalTransformer.load_checkpoint(Path("checkpoints/v4_p1_4star_s1.best.pt"))
    assert pol.cfg.meta_dim == 32
    assert torch.all(pol.meta_proj.weight[:, 30:32] == 0.0)

    stages, cat4 = load_prepared_stages(
        ["0-1"], min_rarity=1, max_rarity=4, dt=0.25, max_tiles=40, warm_ranges=False
    )
    recs = {"0-1": (1, 40)}
    pool = cat4.sample_pool(12, canonical=True)
    env = TacticalDeploymentEnv(
        stages,
        cat4,
        pool_size=12,
        default_pool_indices=pool,
        backend="cpp",
        max_tiles=40,
        stage_levels=recs,
    )
    try:
        obs = env.reset(0)
        assert tuple(obs["meta"].shape) == (32,)
        assert float(obs["meta"][30]) == pytest.approx(0.5, abs=1e-5)
        assert float(obs["meta"][31]) == pytest.approx(40.0 / 90.0, abs=1e-5)
    finally:
        env.close()

    cert_path = tmp_path / "dummy.cert.json"
    stages0, _ = stages, cat4
    ps0 = stages0[0]
    res_py = replay_timeline_python(ps0, catalog_with_levels(cat4, 1, 40).roster, ())
    cert = write_verified_certificate(
        cert_path,
        stage_code="0-1",
        danger_level=(1, 40),
        provenance="direct",
        policy_checkpoint="checkpoints/v4_p1_4star_s1.best.pt",
        squad_arm="test",
        squad_char_ids=[cat4.char_ids[i] for i in pool],
        timeline=(),
        py_res=res_py,
        clicks_before=0,
        clicks_after=0,
        clicks_breakdown={"initial_deploys": 0, "redeploys": 0, "skills": 0, "retreats": 0},
    )
    bid = cert["backend_identity"]
    assert len(bid["battle_sim_sha256"]) == 12
    assert len(bid["fast_sim_cpp_sha256"]) == 12
    assert len(bid["gamedata_commit"]) == 12


def test_cpp_python_wave_gating_and_ranged_parity() -> None:
    compile_fast_sim(force=True)
    stages, cat4 = load_prepared_stages(
        ["0-2", "0-8"], min_rarity=1, max_rarity=4, dt=0.25, max_tiles=40, warm_ranges=False
    )
    recs = {c: v for c, v in stage_recommendations().items() if v is not None}

    env = TacticalDeploymentEnv(
        stages,
        cat4,
        pool_size=12,
        backend="cpp",
        max_tiles=40,
        use_p1_squad=True,
        p1_archetype="auto",
        stage_levels=recs,
    )
    try:
        # Test 0-2 (wave gating) and 0-8 / 0-9 (splash + enemy targeting) under interactive C++ vs Python replay.
        for si in range(len(stages)):
            obs = env.reset(si)
            for _ in range(12):
                mask = obs["action_mask"]
                u_cands = [u for u in range(env.pool_size) if bool(mask[u])]
                if u_cands:
                    u = u_cands[0]
                    t_mask = obs["tile_action_mask"][u]
                    t_cands = [ti for ti in range(t_mask.shape[0]) if bool(t_mask[ti])]
                    if t_cands:
                        obs, _, done, _ = env.step(u, t_cands[0], 0)
                        if done:
                            break
                        continue
                obs, _, done, _ = env.step(env.act_wait_id)
                if done:
                    break
            cpp_out = env.evaluate_current("cpp")
            py_out = env.evaluate_current("python")
            print(
                f"[parity {stages[si].stage.code}] cpp=({cpp_out.stars}*, clr={cpp_out.cleared}, lk={cpp_out.leaked_count}, "
                f"d={cpp_out.ally_deaths}, dur={cpp_out.duration_sec:.2f}) vs "
                f"py=({py_out.stars}*, clr={py_out.cleared}, lk={py_out.leaked_count}, "
                f"d={py_out.ally_deaths}, dur={py_out.duration_sec:.2f})"
            )
            assert cpp_out.cleared == py_out.cleared
            assert cpp_out.stars == py_out.stars
            assert abs(cpp_out.leaked_count - py_out.leaked_count) <= 1
            assert cpp_out.ally_deaths == py_out.ally_deaths
            assert abs(cpp_out.duration_sec - py_out.duration_sec) <= 5.0
    finally:
        env.close()
