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


def _dummy_sample(max_units: int = 24, n_tiles: int = 192) -> object:
    from src.ml.rcsp.bc_rest_em import SupervisedSample

    action_mask = torch.zeros((3 * max_units + 2,), dtype=torch.bool)
    action_mask[3 * max_units] = True
    action_mask[0] = True
    tile_valid = torch.zeros((n_tiles,), dtype=torch.bool)
    tile_valid[:4] = True
    unit_valid = torch.zeros((max_units,), dtype=torch.bool)
    unit_valid[0] = True
    tile_mask = torch.zeros((n_tiles,), dtype=torch.bool)
    tile_mask[0] = True
    dir_mask = torch.zeros((4,), dtype=torch.bool)
    dir_mask[0] = True
    return SupervisedSample(
        meta=torch.zeros((32,), dtype=torch.float32),
        tiles=torch.zeros((n_tiles, 26), dtype=torch.float32),
        tile_valid=tile_valid,
        units=torch.zeros((max_units, 44), dtype=torch.float32),
        unit_valid=unit_valid,
        enemies=torch.zeros((12, 22), dtype=torch.float32),
        enemy_valid=torch.zeros((12,), dtype=torch.bool),
        action_mask=action_mask,
        tile_action_mask=tile_mask,
        direction_action_mask=dir_mask,
        tile_pair_feats=torch.zeros((n_tiles, 12), dtype=torch.float32),
        dir_feats=torch.zeros((4, 9), dtype=torch.float32),
        act_id=3 * max_units,
        t_act=0,
        d_act=0,
        return_target=1.0,
        star3=1.0,
        weight=1.0,
        source="unit_test",
    )


def test_train_supervised_val_early_stop_restores_best():
    from src.ml.rcsp.bc_rest_em import _eval_supervised

    model = TacticalTransformer(TransformerConfig.from_preset("nano"))
    tr = [_dummy_sample() for _ in range(4)]
    va = [_dummy_sample() for _ in range(2)]
    hist = train_supervised(
        model, tr, epochs=5, lr=1e-2, minibatch=4, val_samples=va, early_stop_patience=2, seed=3
    )
    assert hist and all("val_nll" in row and "val_v_loss" in row and "best_epoch" in row for row in hist)
    best_row = hist[int(hist[-1]["best_epoch"]) - 1]
    val_nll_after, _ = _eval_supervised(model, va, minibatch=4, device=torch.device("cpu"))
    assert abs(val_nll_after - best_row["val_nll"]) < 1e-3


def test_critic_parameters_excludes_policy_weights():
    from src.ml.rcsp.bc_rest_em import _critic_parameters

    model = TacticalTransformer(TransformerConfig.from_preset("nano"))
    critic_params = _critic_parameters(model)
    critic_ids = {id(p) for p in critic_params}
    allowed_ids = {
        id(p)
        for mod in (model.val_trunk, model.value_out, model.star3_out)
        for p in mod.parameters()
    }
    assert critic_ids and critic_ids == allowed_ids

    before = {name: p.detach().clone() for name, p in model.named_parameters() if id(p) not in critic_ids}
    opt = torch.optim.AdamW(critic_params, lr=1e-2)
    batch = _collate_samples([_dummy_sample(), _dummy_sample()], torch.device("cpu"))
    _lp, _ent, value, s3 = model.evaluate_actions(batch, return_star3_logit=True)
    loss = (value - 5.0).pow(2).mean() + s3.pow(2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()

    for name, p in model.named_parameters():
        if name in before:
            assert torch.equal(p.detach(), before[name]), f"non-critic param mutated: {name}"


def test_long_ppo_and_benchmark_caching_signatures():
    import inspect

    from tools.benchmark_tile_policy import run as run_benchmark

    ppo_params = set(inspect.signature(run_kl_ppo).parameters)
    assert {
        "anchor_refresh_every",
        "eval_every",
        "eval_callback",
        "squad_diversifier",
        "diversify_prob",
        "lr_end_ratio",
        "entropy_end_coef",
        "start_update",
        "total_updates",
        "save_every",
        "save_callback",
        "log_prefix",
    } <= ppo_params
    bench_params = set(inspect.signature(run_benchmark).parameters)
    assert {"model", "repo", "eng", "stage_cache", "level_json_cache", "env_cache", "quiet"} <= bench_params
    default_cfg = V2Config()
    assert default_cfg.star3_bonus == 0.0 and default_cfg.leak_terminal_penalty == 0.0


def test_squad_diversifier_bans_overused_and_preserves_roles():
    from src.ml.rcsp.bc_rest_em import SquadDiversifier, _get_loadout

    eng = LoadoutSimilarityEngine.from_artifacts()
    records = [
        {"record_id": f"r{i}", "stage_id": "main_00-01", "squad": [{"char_id": "char_017_huang", "skill_slot": 2, "phase": 2, "level": 60}, {"char_id": "char_151_myrtle", "skill_slot": 1, "phase": 2, "level": 60}]}
        for i in range(5)
    ]
    div = SquadDiversifier(records, eng, overused_threshold=0.5, min_similarity=0.60, max_swaps=1)
    assert "char_017_huang" in div.overused_ops
    assert "char_151_myrtle" in div.overused_ops

    src_lo = _get_loadout(eng, "char_017_huang", 2)
    assert src_lo is not None
    subs = div.substitutes_for("char_017_huang", 2)
    if subs:
        for sub in subs:
            assert sub.operator.char_id not in div.overused_ops
            assert sub.operator.profession == src_lo.operator.profession
            assert (float(sub.features.get("is_ranged", 0.0)) >= 0.5) == (float(src_lo.features.get("is_ranged", 0.0)) >= 0.5)
            assert (float(sub.features.get("active_is_heal", 0.0)) >= 0.5) == (float(src_lo.features.get("active_is_heal", 0.0)) >= 0.5)
            assert (float(sub.features.get("cap_dp_gen", 0.0)) >= 0.5) == (float(src_lo.features.get("cap_dp_gen", 0.0)) >= 0.5)
        mut, n_sw = div.sample_record(records[0], __import__("random").Random(7), prob=1.0)
        assert n_sw >= 1
        assert mut["squad"] != records[0]["squad"]
