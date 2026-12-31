"""Smoke tests for verified BC replay extraction, ReST-EM, and KL-anchored PPO."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import torch

from src.ml.rcsp.bc_rest_em import (
    _collate_samples,
    replay_record_to_bc_samples,
    run_kl_ppo,
    run_rest_em,
    train_supervised,
)
from src.ml.rcsp.rl_v2 import V2Config
from src.ml.rl_model import TacticalTransformer, TransformerConfig
from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.stage import StageRepository


def test_bc_replay_rest_em_and_kl_ppo_smoke():
    pytest.importorskip("stonefish_sim")
    rec_path = Path("records/zoot_full_actions.jsonl")
    if not rec_path.exists():
        pytest.skip("local zoot_full_actions.jsonl not present")

    candidates = []
    with rec_path.open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if (
                r.get("stage_id") == "main_00-01"
                and not r.get("has_traps")
                and not r.get("has_tokens")
                and not r.get("challenge_mode")
                and 1 <= len(r.get("squad") or []) <= 4
            ):
                candidates.append(r)
                if len(candidates) >= 8:
                    break
    if not candidates:
        pytest.skip("no clean main_00-01 record found")

    repo = StageRepository()
    eng = LoadoutSimilarityEngine.from_artifacts()
    stage_cache = {}
    cfg = V2Config(
        updates=1,
        envs=1,
        steps_per_env=24,
        epochs=1,
        minibatch=16,
        lr=1e-3,
        max_units=24,
        dt=0.20,
        ticks_per_step=1,
        max_ticks=300,
        preset="nano",
        seed=7,
    )
    samples = []
    rec = None
    last_info = {}
    for cand in candidates:
        s, info = replay_record_to_bc_samples(cand, repo, eng, stage_cache=stage_cache, cfg=cfg)
        last_info = info
        if s:
            samples = s
            rec = cand
            break
    assert samples and rec is not None, f"expected verified 3* BC samples on main_00-01, last={last_info}"
    assert last_info["invalid_deploys"] == 0
    assert any(s.act_id < cfg.max_units for s in samples)

    model = TacticalTransformer(TransformerConfig.from_preset("nano"))
    batch = _collate_samples(samples[: min(4, len(samples))], torch.device("cpu"))
    with torch.inference_mode():
        lp, ent, val, s3 = model.evaluate_actions(batch, return_star3_logit=True)
    assert torch.isfinite(lp).all() and torch.isfinite(ent).all() and torch.isfinite(val).all() and torch.isfinite(s3).all()

    train_supervised(model, samples, epochs=1, lr=1e-3, minibatch=16)
    anchor = copy.deepcopy(model).eval()
    run_rest_em(
        model, anchor, [rec], samples, repo, eng,
        stage_cache=stage_cache, cfg=cfg,
        rounds=1, episodes_per_round=1, rollouts_per_ep=1, m_epochs=1, lr=5e-4,
    )
    run_kl_ppo(
        model, anchor, [rec], repo, eng,
        stage_cache=stage_cache, cfg=cfg, kl_coef=0.1,
    )
