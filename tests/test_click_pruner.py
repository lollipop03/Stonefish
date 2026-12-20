"""Unit tests for exact-Python timeline replay, backward click pruning, and certificates."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from src.click_pruner import prune_timeline_clicks, replay_timeline_python, write_verified_certificate
from src.level_policy import stage_recommendations
from src.rl_env import TacticalDeploymentEnv, TimelineEvent, catalog_with_levels, load_prepared_stages
from src.rl_model import TacticalTransformer
from src.rl_train import evaluate_policy


def test_click_pruner_and_certificate_on_0_5(tmp_path: Path) -> None:
    torch.set_num_threads(1)
    stages, cat4 = load_prepared_stages(
        ["0-5"], min_rarity=1, max_rarity=4, dt=0.25, max_tiles=40, warm_ranges=False
    )
    recs = {c: v for c, v in stage_recommendations().items() if v is not None}
    rung = recs["0-5"]
    assert rung is not None
    stage_roster = catalog_with_levels(cat4, rung[0], rung[1]).roster

    pol, _ = TacticalTransformer.load_checkpoint(Path("checkpoints/v4_p1_4star_s1.best.pt"))
    pol.eval()
    env = TacticalDeploymentEnv(
        stages,
        cat4,
        pool_size=12,
        backend="cpp",
        max_tiles=40,
        guard_premature_hold=True,
        use_p1_squad=True,
        p1_archetype="auto",
        stage_levels=recs,
    )
    try:
        res = evaluate_policy(
            pol,
            env,
            pool_seeds=[0],
            search_k=8,
            search_mode="hybrid",
            verify_backend="python",
            verify_top_m=4,
            search_seed=0,
        )
        out = res.outcomes[0]
        pool_idx = env.default_pool_for_stage(0)
    finally:
        env.close()

    assert out.stars == 3 and out.cleared and out.leaked_count == 0 and out.ally_deaths == 0
    assert len(out.timeline) > 0

    replayed = replay_timeline_python(stages[0], stage_roster, out.timeline)
    assert replayed.stars == 3 and replayed.cleared and replayed.leaked_count == 0 and replayed.ally_deaths == 0

    # Inject a redundant synthetic SKILL click near the end of battle and verify it gets pruned.
    deploys = [ev for ev in out.timeline if ev.kind == "DEPLOY"]
    assert deploys
    fake_skill = TimelineEvent(
        time_sec=max(float(replayed.duration_sec) + 5.0, float(deploys[0].time_sec) + 1.0),
        kind="SKILL",
        pool_u_idx=int(deploys[0].pool_u_idx),
        label=deploys[0].label,
    )
    augmented = list(out.timeline) + [fake_skill]
    pruned = prune_timeline_clicks(stages[0], stage_roster, augmented, max_passes=2, max_sec=20.0)
    assert pruned.verified_3star is True
    assert pruned.clicks_before == sum(
        1 for ev in augmented if ev.kind in ("DEPLOY", "REDEPLOY", "SKILL", "RETREAT")
    )
    assert pruned.clicks_after < pruned.clicks_before
    assert pruned.outcome_py.stars == 3 and pruned.outcome_py.leaked_count == 0 and pruned.outcome_py.ally_deaths == 0

    cert_path = tmp_path / "0-5.cert.json"
    cert = write_verified_certificate(
        cert_path,
        stage_code="0-5",
        danger_level=rung,
        provenance="direct",
        policy_checkpoint="checkpoints/v4_p1_4star_s1.best.pt",
        squad_arm="p1_auto",
        squad_char_ids=[cat4.char_ids[ci] for ci in pool_idx],
        timeline=pruned.timeline,
        py_res=pruned.outcome_py,
        clicks_before=pruned.clicks_before,
        clicks_after=pruned.clicks_after,
        clicks_breakdown=pruned.breakdown_after,
    )
    loaded = json.loads(cert_path.read_text(encoding="utf-8"))
    assert len(loaded["cert_sha256"]) == 64
    assert loaded["outcome"]["stars"] == 3
    assert loaded["clicks_after"] == cert["clicks_after"]
    assert loaded["spec"]["skill_level"] == 7

    # E2 stage metadata must record M3 (skill_level=10) per SPEC.md
    e2_cert_path = tmp_path / "R8-4.cert.json"
    e2_cert = write_verified_certificate(
        e2_cert_path,
        stage_code="R8-4",
        danger_level=(2, 15),
        provenance="direct",
        policy_checkpoint="checkpoints/v4_p1_4star_s1.best.pt",
        squad_arm="squad_xfmr_greedy",
        squad_char_ids=[cat4.char_ids[ci] for ci in pool_idx],
        timeline=pruned.timeline,
        py_res=pruned.outcome_py,
        clicks_before=pruned.clicks_before,
        clicks_after=pruned.clicks_after,
        clicks_breakdown=pruned.breakdown_after,
    )
    assert e2_cert["spec"]["skill_level"] == 10
    assert json.loads(e2_cert_path.read_text(encoding="utf-8"))["spec"]["skill_level"] == 10


def test_p1_portfolio_multi_policy_budget_split(tmp_path: Path) -> None:
    """Verify multi-policy portfolio splits `search_k` & `verify_top_m` evenly across checkpoints."""
    from src.p1_portfolio import run_p1_portfolio

    out_json = tmp_path / "p3_split.json"
    res = run_p1_portfolio(
        stage_specs=["0-5"],
        policy_ckpts=[
            Path("checkpoints/v6_ctrl_xfmr_small.best.pt"),
            Path("checkpoints/v6_sj_small.best.pt"),
        ],
        arms=("p1_auto",),
        search_k=4,
        search_mode="targeted",
        verify_top_m=4,
        prune_clicks=False,
        out_json=out_json,
    )
    assert out_json.exists()
    assert res["meta"]["search_k"] == 4
    assert res["meta"]["per_policy_search_k"] == 2
    assert res["meta"]["per_policy_verify_top_m"] == 2
    arms = res["arms"]
    assert len(arms) == 2
    assert "p1_auto@v6_ctrl_xfmr_small.best" in arms
    assert "p1_auto@v6_sj_small.best" in arms
    assert arms["p1_auto@v6_ctrl_xfmr_small.best"]["policy_ckpt"] == "checkpoints/v6_ctrl_xfmr_small.best.pt"
    assert arms["p1_auto@v6_sj_small.best"]["policy_ckpt"] == "checkpoints/v6_sj_small.best.pt"
    assert res["portfolio"]["portfolio_s3"] == 1
    assert res["portfolio"]["best_single_arm"] in arms

