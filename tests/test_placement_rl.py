"""Placement-policy RL primitives: logprob sampler, differentiable logprobs, reward batch."""

from __future__ import annotations

from pathlib import Path

import torch

from src.core.config import ARTIFACTS_DIR
from src.ml.placement_transformer import (
    V2_HIDDEN_PARAM_PREFIXES,
    PlacementModelManager,
    load_placement_examples,
)
from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.stage import StageRepository
from tools.rl_finetune_placement import (
    _resolve_loadouts,
    evaluate_rollout_rewards,
    members_and_roster_from_example,
    validate_rollout_hints,
)

ROOT = Path(__file__).resolve().parents[1]


def _setup(stage_id: str = "tr_10"):
    eng = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    repo = StageRepository()
    by_id, by_char = _resolve_loadouts(eng)
    ex = next(e for e in load_placement_examples() if e.stage_id == stage_id)
    stage = repo.load_stage(stage_id)
    members_roster = members_and_roster_from_example(ex, by_id, by_char)
    assert members_roster is not None
    members, roster = members_roster
    return stage, members, roster, repo, ex


def test_rl_sampler_logprobs_are_consistent_and_legal() -> None:
    stage, members, roster, _, _ = _setup("tr_10")
    mgr = PlacementModelManager(ROOT / "records" / "placement_transformer.pt")
    r1 = mgr.sample_operator_placements_with_logprobs(
        stage, members, n_samples=3, temperature=1.0, seed=123
    )
    r2 = mgr.sample_operator_placements_with_logprobs(
        stage, members, n_samples=3, temperature=1.0, seed=123
    )
    assert len(r1) == len(r2) == 3
    for a, b in zip(r1, r2):
        assert len(a.hints) == len(members)
        assert a.fallback_steps == 0
        assert a.logprob_sum == b.logprob_sum
        assert [h.row for h in a.hints] == [h.row for h in b.hints]
        assert abs(a.logprob_sum - sum(a.step_logprobs)) < 1e-5
        assert a.logprob_sum <= 1e-6
        assert validate_rollout_hints(stage, a.hints, len(members))


def test_differentiable_policy_logprob_and_gradient() -> None:
    stage, members, _, _, _ = _setup("tr_10")
    mgr = PlacementModelManager(ROOT / "records" / "placement_transformer.pt")
    rollout = mgr.sample_operator_placements_with_logprobs(
        stage, members, n_samples=1, temperature=1.0, seed=7
    )[0]
    mgr.model.zero_grad(set_to_none=True)
    lp = mgr.policy_logprobs_for_layout(stage, members, rollout.hints, temperature=1.0)
    assert lp.requires_grad
    assert abs(float(lp.item()) - rollout.logprob_sum) < 1e-3
    (-lp).backward()
    hidden_grads = [
        p.grad for name, p in mgr.model.named_parameters()
        if name.startswith(V2_HIDDEN_PARAM_PREFIXES) and p.grad is not None
    ]
    assert hidden_grads
    assert any(float(g.abs().max()) > 0 for g in hidden_grads)


def test_native_batch_reward_evaluator() -> None:
    stage, members, roster, repo, _ = _setup("tr_10")
    lvl = repo.load_level_json_for_stage(stage.stage_id)
    mgr = PlacementModelManager(ROOT / "records" / "placement_transformer.pt")
    rollouts = mgr.sample_operator_placements_with_logprobs(
        stage, members, n_samples=2, temperature=1.0, seed=5
    )
    evals = evaluate_rollout_rewards(stage, lvl, roster, rollouts, dt=0.2)
    assert len(evals) == 2
    for reward, total_score, res in evals:
        assert reward == reward and total_score == total_score
        assert hasattr(res, "cleared") and hasattr(res, "stars")
