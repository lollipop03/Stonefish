"""Controlled `nano` (d=32, H=4, L=2, ff=64, ~42K) vs `micro` (d=40, ~63K) vs `tiny` (d=48, 89K) study on T4 GPU:
  1. Harvest 210 verified 3* trajectories (pure_spec + comfort_full + blind48) on train stages
     from `phase3_main_best.pt` (strictly excluding val/test stages & 69 zero-shot ops).
  2. Train `scratch_tiny`, `scratch_micro`, and `scratch_nano` (d32-L2) on the EXACT SAME dataset.
  3. Benchmark exact CPU & GPU inference latency (`bs=1` and `bs=14`) for `tiny` (d=48) vs `micro` (d=40) vs `nano` (d=32)
     to directly test SIMD/cache alignment effects!
  4. Refine `nano` with FULL-STRENGTH RL (60 KL-PPO updates + 2 Hybrid Rewind ReST-EM cycles = 72 updates,
     matching `tiny`'s 70-update Critic budget!) + L2-Platt calibration on val=70.
  5. Evaluate `nano_best` vs `tiny_phase3_main` on ALL 119 sealed unseen Test stages
     (pure_spec, comfort_full, zero_shot 69 ops, blind48, and full Blind400 Adaptive 48->80 E2E)
     with exact paired McNemar p-values!
"""

from __future__ import annotations

import copy
import gc
import json
import os
import random
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

os.chdir("/content/Stonefish")
sys.path.insert(0, "/content/Stonefish")
sys.path.insert(0, "/content")

from src.core.roster import UserRoster
from src.ml.active_learner import ActiveLearningController
from src.ml.rcsp.coevolution import (
    EvolutionarySquadArchive,
    SquadKey,
    StageT0CriticCache,
    _brier,
    _canonical_squad,
    _roc_auc,
)
from src.ml.rcsp.pool_and_eval import StageOpRetriever, paired_mcnemar
from src.ml.rcsp.rewind_prune import rewind_search_episode
from src.ml.rcsp.rewind_trainer import Track12V2Trainer, V2TrainConfig
from src.ml.rcsp.rl_v2 import Transition, _collate_tile_aware_batch, transitions_to_arrays
from src.ml.rcsp.tile_observation import GRID_H, GRID_W
from src.ml.rcsp.track1_models import (
    OpFeatureTable,
    Track1SquadCritic,
    build_stage_ctx_vec,
    select_squad_constrained_ga,
)
from src.ml.rl_model import MODEL_PRESETS, TacticalTransformer
from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.stage import StageRepository

from exp_micro import agg, benchmark_model_speed, eval_batch_det, make_preset_model, train_bc_scratch  # type: ignore


def main() -> None:
    t_all = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_gpu = torch.cuda.is_available()
    print(f"[NANO-EXP] device={device} (is_gpu={is_gpu}) | torch={torch.__version__} | nano_preset={MODEL_PRESETS['nano']}", flush=True)

    with zipfile.ZipFile("/content/data_bundle.zip") as z:
        raw_unions = json.loads(z.read("human_unions.json"))
        splits = json.loads(z.read("eval_splits.json"))
    zs_blob = json.loads(Path("/content/zero_shot_split.json").read_text())
    train_ops = frozenset(zs_blob["train_ops"])
    zero_shot_ops = frozenset(zs_blob["zero_shot_ops"])
    excluded_keys = frozenset((str(c), int(s)) for c, s in zs_blob["excluded_error_keys"])
    all_clean_ops = train_ops | zero_shot_ops

    human_unions: dict[str, list[tuple[str, int]]] = {}
    human_seeds: dict[str, list[SquadKey]] = defaultdict(list)
    for sid, blob in raw_unions.items():
        if isinstance(blob, dict):
            human_unions[sid] = [(str(c), int(s)) for c, s in blob.get("union", [])]
            for sq in blob.get("seeds", []):
                human_seeds[sid].append(_canonical_squad([(str(c), int(s)) for c, s in sq]))
        else:
            human_unions[sid] = [(str(c), int(s)) for c, s in blob]

    repo = StageRepository()
    eng = LoadoutSimilarityEngine.from_artifacts()
    roster = UserRoster()
    ctrl = ActiveLearningController(eng, repo)
    critic_cache = StageT0CriticCache(eng, max_units=24)
    retriever_all = StageOpRetriever(eng, critic_cache, allowed_ops=all_clean_ops, excluded_keys=excluded_keys)
    retriever_train = StageOpRetriever(eng, critic_cache, allowed_ops=train_ops, excluded_keys=excluded_keys)
    op_table = OpFeatureTable(retriever_all, critic_cache)

    teacher, _ = TacticalTransformer.load_checkpoint(Path("/content/phase3_main_best.pt"))
    teacher.to(device).eval()
    teacher_critic = Track1SquadCritic(d_model=64, n_heads=4, n_layers=2).to(device)
    teacher_critic.load_state_dict(torch.load("/content/phase3_main_critic.pt", map_location=device))
    teacher_critic.eval()

    tr_raw = json.loads(Path("/content/train_upstream_cache.json").read_text())
    val_raw = json.loads(Path("/content/val_upstream_cache.json").read_text())
    train_stage_objs: dict[str, tuple[Any, dict[str, Any]]] = {}
    upstream_train_squads: dict[str, dict[str, SquadKey]] = {}
    for sid in tr_raw:
        try:
            st = repo.load_stage(sid)
            lj = repo.load_level_json_for_stage(st.stage_id)
            if lj is None:
                continue
            train_stage_objs[sid] = (st, lj)
            upstream_train_squads[sid] = {k: _canonical_squad([(str(c), int(s)) for c, s in v]) for k, v in tr_raw[sid].items()}
        except Exception:
            continue

    arch_tmp = EvolutionarySquadArchive(critic_cache, squad_size=12, elite_cap=4)
    rng_v = random.Random(2027)
    zs_seen: set[str] = set()
    all_zs_keys: list[tuple[str, int]] = []
    for ent in retriever_all._entries:
        if ent["char_id"] in zero_shot_ops and ent["char_id"] not in zs_seen:
            zs_seen.add(ent["char_id"])
            all_zs_keys.append(ent["key"])

    val_items: list[dict[str, Any]] = []
    for sid in splits["val_stages"]:
        if sid not in val_raw:
            continue
        try:
            st = repo.load_stage(sid)
            lj = repo.load_level_json_for_stage(st.stage_id)
            if lj is None:
                continue
            ctx = critic_cache.get_stage_ctx(st, lj)
            p48 = retriever_all.retrieve(st, lj, k_total=48, k_budget=16)
            sq_ps = _canonical_squad([(str(c), int(s)) for c, s in val_raw[sid]["pure_spec"]])
            sq_cf = _canonical_squad([(str(c), int(s)) for c, s in val_raw[sid]["comfort_full"]])
            legal_zs = [k for k in all_zs_keys if critic_cache.is_legal_on_stage(k, ctx)]
            sq_zs = arch_tmp._role_balanced_draw(legal_zs, rng_v) if len(legal_zs) >= 12 else _canonical_squad(legal_zs)
            val_items.append({
                "stage_id": sid, "stage": st, "level_json": lj, "ctx": ctx,
                "stage_ctx_vec": build_stage_ctx_vec(ctx, retriever_all, st, lj),
                "blind_pool_48": p48, "pure_spec": sq_ps, "comfort_full": sq_cf, "zero_shot_squad": sq_zs,
                "cal_rand": _canonical_squad(rng_v.sample(p48, min(12, len(p48)))),
                "cal_neg": arch_tmp.build_negative_squad(p48, rng_v),
            })
        except Exception:
            continue
    print(f"[NANO-DATA] train={len(train_stage_objs)} val={len(val_items)}", flush=True)

    # =========================================================================
    # STEP 1: Harvest Diverse 3* Distillation Dataset (pure_spec + comfort_full + blind48)
    # =========================================================================
    t_h = time.perf_counter()
    target_eps = 210 if is_gpu else 135
    by_stage: dict[str, list[Transition]] = defaultdict(list)
    sample_tokens_for_speed: list[Any] = []
    rng_h = random.Random(202704)
    sids_h = list(train_stage_objs.keys())
    rng_h.shuffle(sids_h)
    n_eps = 0
    for sid in sids_h:
        if n_eps >= target_eps:
            break
        st, lj = train_stage_objs[sid]
        ctx = critic_cache.get_stage_ctx(st, lj)
        st_ctx_v = build_stage_ctx_vec(ctx, retriever_train, st, lj)
        p48_tr = retriever_train.retrieve(st, lj, k_total=48, k_budget=16)
        sq_b48, _ = select_squad_constrained_ga(
            teacher_critic, st_ctx_v, sid, p48_tr, critic_cache, op_table, device,
            squad_size=12, prob_threshold=0.76, rounds=2, pop_size=28, seed=400 + n_eps,
        )
        for sq in (
            upstream_train_squads.get(sid, {}).get("pure_spec"),
            upstream_train_squads.get(sid, {}).get("comfort_full"),
            sq_b48,
        ):
            if n_eps >= target_eps or not sq:
                continue
            if not all(c in train_ops and (c, s) not in excluded_keys for c, s in sq):
                continue
            rw = rewind_search_episode(
                teacher, st, lj, list(sq), repo, eng, roster,
                max_retries=4, sample_temperature=0.90, seed=7000 + n_eps, keep_transitions=True,
            )
            if rw.star3 and rw.transitions:
                live = [t for t in rw.transitions if t.action >= 0 and t.model_tokens is not None and t.deploy_valid]
                if live:
                    by_stage[sid].extend(live)
                    if len(sample_tokens_for_speed) < 32:
                        sample_tokens_for_speed.append(live[min(5, len(live) - 1)].model_tokens)
                    n_eps += 1

    harv_sids = sorted(by_stage.keys())
    rng_h.shuffle(harv_sids)
    va_set = set(harv_sids[: max(10, len(harv_sids) // 8)])
    tr_list = [t for s in harv_sids if s not in va_set for t in by_stage[s]]
    va_list = [t for s in harv_sids if s in va_set for t in by_stage[s]]
    tr_batch = _collate_tile_aware_batch(transitions_to_arrays(tr_list))
    va_batch = _collate_tile_aware_batch(transitions_to_arrays(va_list))
    print(
        f"[NANO-HARVEST] ({time.perf_counter()-t_h:.1f}s) episodes={n_eps} stages={len(harv_sids)} | "
        f"train_steps={len(tr_list)} val_steps={len(va_list)}",
        flush=True,
    )

    # =========================================================================
    # STEP 2: Controlled 3-Way Scratch BC (`tiny` vs `micro` vs `nano d32-L2`)
    # =========================================================================
    bc_epochs = 22 if is_gpu else 12
    pure_v = [(it["stage"], it["level_json"], list(it["pure_spec"])) for it in val_items]
    comf_v = [(it["stage"], it["level_json"], list(it["comfort_full"])) for it in val_items]
    zs_v = [(it["stage"], it["level_json"], list(it["zero_shot_squad"])) for it in val_items]

    bc_cmp: dict[str, Any] = {}
    bc_pass: dict[str, dict[str, list[bool]]] = {}
    scratch_models: dict[str, TacticalTransformer] = {}
    for preset in ("tiny", "micro", "nano"):
        torch.manual_seed(42)
        m = make_preset_model(preset, teacher.cfg)
        st_bc = train_bc_scratch(m, tr_batch, va_batch, device, epochs=bc_epochs, lr=1.3e-3, wait_weight=0.35)
        ckpt_p = Path(f"/content/scratch_{preset}.pt")
        m.save_checkpoint(ckpt_p, extra={"preset": preset, **st_bc})
        size_kb = round(ckpt_p.stat().st_size / 1024.0, 1)
        rp = eval_batch_det(m, pure_v, repo, eng, roster)
        rc = eval_batch_det(m, comf_v, repo, eng, roster)
        rz = eval_batch_det(m, zs_v, repo, eng, roster)
        bc_pass[preset] = {
            "pure": [r["star3"] for r in rp],
            "comf": [r["star3"] for r in rc],
            "zs": [r["star3"] for r in rz],
        }
        bc_cmp[preset] = {
            **st_bc,
            "ckpt_kb": size_kb,
            "val_pure_det": agg(rp),
            "val_comf_det": agg(rc),
            "val_zs_det": agg(rz),
        }
        scratch_models[preset] = m
        print(
            f"[SCRATCH-BC {preset:5s}] params={st_bc['n_params']:6d} ({size_kb:5.1f}KB) "
            f"trCE={st_bc['train_ce']:.3f} vaCE={st_bc['best_val_ce']:.3f} ({st_bc['train_sec']}s) | "
            f"Val Pure={bc_cmp[preset]['val_pure_det']['star3']:.3f} "
            f"Comf={bc_cmp[preset]['val_comf_det']['star3']:.3f} ZS={bc_cmp[preset]['val_zs_det']['star3']:.3f}",
            flush=True,
        )

    bc_mcnemar = {
        f"tiny_vs_nano_{k}": paired_mcnemar(bc_pass["tiny"][k], bc_pass["nano"][k]) for k in ("pure", "comf", "zs")
    }
    print(f"[SCRATCH-BC MCNEMAR tiny vs nano] {json.dumps(bc_mcnemar)}", flush=True)
    del tr_batch, va_batch, tr_list, va_list, by_stage
    gc.collect()

    # =========================================================================
    # STEP 3: Exact 3-Way CPU & GPU Inference Speed Benchmark (d=48 vs d=40 vs d=32!)
    # =========================================================================
    speed_bench: dict[str, Any] = {}
    for preset in ("tiny", "micro", "nano"):
        speed_bench[f"{preset}_cpu"] = benchmark_model_speed(
            scratch_models[preset], sample_tokens_for_speed, bench_device=torch.device("cpu"), batch_sizes=(1, 14), iters=50
        )
        if is_gpu:
            speed_bench[f"{preset}_gpu"] = benchmark_model_speed(
                scratch_models[preset], sample_tokens_for_speed, bench_device=device, batch_sizes=(1, 14), iters=80
            )
    print(f"[SPEED-BENCH 3-WAY] {json.dumps(speed_bench)}", flush=True)

    # =========================================================================
    # STEP 4: Full-Strength RL Refinement on `nano` (60 KL-PPO + 2 Rewind ReST-EM on T4!)
    # =========================================================================
    m_nano = copy.deepcopy(scratch_models["nano"]).to(device)
    m_nano_ref = copy.deepcopy(scratch_models["nano"]).to(device).eval()
    c_nano = Track1SquadCritic(d_model=64, n_heads=4, n_layers=2).to(device)
    c_nano.load_state_dict(torch.load("/content/phase3_main_critic.pt", map_location=device))

    cfg_n = V2TrainConfig(
        pool_mode="legacy",
        human_pool_cap=14,
        squad_size=12,
        min_squad_size=12,
        lr=7e-5,
        distill_lr=1.2e-4,
        distill_kl_coef=0.14,
        distill_wait_weight=0.35,
        seed=4242,
    )
    trainer = Track12V2Trainer(
        m_nano, m_nano_ref, c_nano,
        train_stage_objs=train_stage_objs,
        upstream_train_squads=upstream_train_squads,
        human_unions=human_unions,
        human_seeds=human_seeds,
        allowed_ops=train_ops,
        excluded_keys=excluded_keys,
        repo=repo, eng=eng, critic_cache=critic_cache, retriever=retriever_train, op_table=op_table,
        cfg=cfg_n, device=device,
    )

    t_rl = time.perf_counter()
    n_ppo_upds = 60 if is_gpu else 30
    print(f"\n=== Refining `nano` (d32-L2) with {n_ppo_upds} KL-PPO updates + decoupled Critic ===", flush=True)
    for u in range(1, n_ppo_upds + 1):
        row = trainer.run_ppo_update(total_updates_hint=n_ppo_upds + (12 if is_gpu else 0))
        if u == 1 or u % 10 == 0 or u == n_ppo_upds:
            dt_now = time.perf_counter() - t_rl
            print(
                f"  [nano-ppo] upd {u:2d}/{n_ppo_upds} ({dt_now/u:.2f}s/upd) | kl={row['kl_ref']:.4f} ent={row['ent']:.3f} "
                f"inv={row['invalid']} c_bce={row['critic']['bce']:.3f} c_rk={row['critic']['rank']:.3f}",
                flush=True,
            )
    if is_gpu:
        print("=== Running 2 Hybrid Rewind ReST-EM cycles on `nano` ===", flush=True)
        for cyc in range(1, 3):
            cl = trainer.run_rewind_rest_em_cycle(n_harvest_episodes=24, ppo_updates_after=6, total_ppo_hint=n_ppo_upds + 12)
            print(
                f"  [nano-rew cyc {cyc}/2] ({cl['elapsed_sec']}s) "
                f"det={cl['harvest_det_3star']:.3f}->rew={cl['harvest_rew_3star']:.3f} BC_ce={cl['bc_stats']['ce']:.3f}",
                flush=True,
            )
    rl_sec = round(time.perf_counter() - t_rl, 1)

    # Fit L2-Platt calibration on val=70 for nano's Critic
    m_nano.eval()
    c_nano.eval()
    rp_v = eval_batch_det(m_nano, pure_v, repo, eng, roster)
    rc_v = eval_batch_det(m_nano, comf_v, repo, eng, roster)
    rz_v = eval_batch_det(m_nano, zs_v, repo, eng, roster)
    rr_v = eval_batch_det(m_nano, [(it["stage"], it["level_json"], list(it["cal_rand"])) for it in val_items], repo, eng, roster)
    rn_v = eval_batch_det(m_nano, [(it["stage"], it["level_json"], list(it["cal_neg"])) for it in val_items], repo, eng, roster)
    cal_lgs, cal_ys = [], []
    for idx, it in enumerate(val_items):
        sqs = [it["pure_spec"], it["comfort_full"], it["cal_rand"], it["cal_neg"]]
        outs = [rp_v[idx], rc_v[idx], rr_v[idx], rn_v[idx]]
        _, lgs = c_nano.score_squads(it["stage_ctx_vec"], sqs, op_table, device)
        for lg, o in zip(lgs, outs):
            cal_lgs.append(lg)
            cal_ys.append(1.0 if o["star3"] else 0.0)
    ft, fb = c_nano.fit_calibration(cal_lgs, cal_ys)
    val_nano_summary = {
        "rl_sec": rl_sec,
        "pure_det": agg(rp_v),
        "comf_det": agg(rc_v),
        "zs_det": agg(rz_v),
        "critic_val_auc": round(_roc_auc(cal_ys, cal_lgs), 4),
        "cal_temp": round(ft, 3),
        "cal_bias": round(fb, 3),
    }
    print(f"[VAL nano_rl] {json.dumps(val_nano_summary)}", flush=True)

    m_nano.save_checkpoint(Path("/content/nano_best.pt"), extra={"preset": "nano", "val": val_nano_summary})
    torch.save(c_nano.state_dict(), "/content/nano_best_critic.pt")
    nano_kb = round(Path("/content/nano_best.pt").stat().st_size / 1024.0, 1)

    # =========================================================================
    # STEP 5: Sealed `test = 119` Head-to-Head (`tiny_phase3_main` vs `nano_best`)
    # =========================================================================
    t_tp = time.perf_counter()
    rng_t = random.Random(202799)
    test_items: list[dict[str, Any]] = []
    for sid in splits["test_stages"]:
        try:
            st = repo.load_stage(sid)
            rows, cols = len(st.tile_grid), len(st.tile_grid[0])
            if not (0 < rows <= GRID_H and 0 < cols <= GRID_W):
                continue
            lj = repo.load_level_json_for_stage(st.stage_id)
            if lj is None:
                continue
            ctx = critic_cache.get_stage_ctx(st, lj)
            p48 = retriever_all.retrieve(st, lj, k_total=48, k_budget=16)
            p80 = retriever_all.retrieve(st, lj, k_total=80, k_budget=24)
            rec_ps = ctrl.find_min_spec_squad(st, roster=roster, cost_mode="pure_spec", fill_deploy_limit=True, verify_with_sim=False, seed=42)
            rec_cf = ctrl.find_min_spec_squad(st, roster=roster, cost_mode="comfort_full", fill_deploy_limit=True, verify_with_sim=False, seed=42)
            if not rec_ps.members or not rec_cf.members:
                continue
            sq_ps = _canonical_squad([(str(m.loadout.operator.char_id), int(m.loadout.skill_slot)) for m in rec_ps.members])
            sq_cf = _canonical_squad([(str(m.loadout.operator.char_id), int(m.loadout.skill_slot)) for m in rec_cf.members])
            legal_zs = [k for k in all_zs_keys if critic_cache.is_legal_on_stage(k, ctx)]
            sq_zs = arch_tmp._role_balanced_draw(legal_zs, rng_t) if len(legal_zs) >= 12 else _canonical_squad(legal_zs)
            test_items.append({
                "stage_id": sid, "stage": st, "level_json": lj, "ctx": ctx,
                "stage_ctx_vec": build_stage_ctx_vec(ctx, retriever_all, st, lj),
                "p48": p48, "p80": p80, "pure_spec": sq_ps, "comfort_full": sq_cf, "zero_shot_squad": sq_zs,
                "cal_rand": _canonical_squad(rng_t.sample(p48, min(12, len(p48)))),
                "cal_neg": arch_tmp.build_negative_squad(p48, rng_t),
            })
        except Exception:
            continue
    print(f"[TEST-PREP] prepared {len(test_items)} sealed test stages ({time.perf_counter()-t_tp:.1f}s)", flush=True)

    pure_t = [(it["stage"], it["level_json"], list(it["pure_spec"])) for it in test_items]
    comf_t = [(it["stage"], it["level_json"], list(it["comfort_full"])) for it in test_items]
    zs_t = [(it["stage"], it["level_json"], list(it["zero_shot_squad"])) for it in test_items]

    test_out: dict[str, Any] = {}
    test_pass: dict[str, dict[str, list[bool]]] = {}
    for mname, mod, crit in (
        ("tiny_phase3_main", teacher, teacher_critic),
        ("nano_best", m_nano, c_nano),
    ):
        t_ev = time.perf_counter()
        mod.eval()
        crit.eval()
        rp_d = eval_batch_det(mod, pure_t, repo, eng, roster, hierarchical_argmax=False)
        rp_h = eval_batch_det(mod, pure_t, repo, eng, roster, hierarchical_argmax=True)
        rc_d = eval_batch_det(mod, comf_t, repo, eng, roster, hierarchical_argmax=False)
        rz_d = eval_batch_det(mod, zs_t, repo, eng, roster, hierarchical_argmax=False)
        rr_d = eval_batch_det(mod, [(it["stage"], it["level_json"], list(it["cal_rand"])) for it in test_items], repo, eng, roster)
        rn_d = eval_batch_det(mod, [(it["stage"], it["level_json"], list(it["cal_neg"])) for it in test_items], repo, eng, roster)

        probs_a, lgs_a, ys_a = [], [], []
        b_sqs, b_rars = [], []
        for idx, it in enumerate(test_items):
            sqs = [it["pure_spec"], it["comfort_full"], it["cal_rand"], it["cal_neg"]]
            outs = [rp_d[idx], rc_d[idx], rr_d[idx], rn_d[idx]]
            ps, lgs = crit.score_squads(it["stage_ctx_vec"], sqs, op_table, device)
            for p, lg, o in zip(ps, lgs, outs):
                probs_a.append(p)
                lgs_a.append(lg)
                ys_a.append(1.0 if o["star3"] else 0.0)
            sq_b, _ = select_squad_constrained_ga(
                crit, it["stage_ctx_vec"], it["stage_id"], it["p48"],
                critic_cache, op_table, device, squad_size=12, prob_threshold=0.76, rounds=3, pop_size=40, seed=8000 + idx,
            )
            b_sqs.append(sq_b)
            b_rars.append(critic_cache.star_sum(sq_b) / max(1, len(sq_b)))

        rb_d = eval_batch_det(mod, [(it["stage"], it["level_json"], list(sq)) for it, sq in zip(test_items, b_sqs)], repo, eng, roster)
        rb_rw4 = []
        for idx, (it, sq) in enumerate(zip(test_items, b_sqs)):
            if rb_d[idx]["star3"]:
                rb_rw4.append(rb_d[idx])
            else:
                rw = rewind_search_episode(mod, it["stage"], it["level_json"], list(sq), repo, eng, roster, max_retries=4, seed=9000 + idx, keep_transitions=False)
                rb_rw4.append({"cleared": rw.cleared, "stars": rw.stars, "star3": rw.star3, "leaks": rw.leaks})

        test_pass[mname] = {
            "pure_det": [r["star3"] for r in rp_d],
            "pure_hier": [r["star3"] for r in rp_h],
            "comf_det": [r["star3"] for r in rc_d],
            "zs_det": [r["star3"] for r in rz_d],
            "blind48_det": [r["star3"] for r in rb_d],
            "blind48_rew4": [r["star3"] for r in rb_rw4],
        }
        test_out[mname] = {
            "n_params": sum(p.numel() for p in mod.parameters()),
            "elapsed_sec": round(time.perf_counter() - t_ev, 1),
            "pure_spec_det": agg(rp_d),
            "pure_spec_hier": agg(rp_h),
            "comfort_det": agg(rc_d),
            "zero_shot_det": agg(rz_d),
            "blind48_det": {**agg(rb_d), "avg_rarity": round(float(np.mean(b_rars)), 2)},
            "blind48_rew4": {**agg(rb_rw4), "avg_rarity": round(float(np.mean(b_rars)), 2)},
            "critic": {
                "auc_star3": round(_roc_auc(ys_a, lgs_a), 4),
                "cal_brier": round(_brier(ys_a, probs_a), 4),
                "cal_bias": round(float(np.mean(probs_a)) - float(np.mean(ys_a)), 4),
            },
        }
        print(
            f"[TEST-119 {mname:16s}] ({test_out[mname]['elapsed_sec']:5.1f}s) "
            f"Pure={test_out[mname]['pure_spec_det']['star3']:.3f}(h={test_out[mname]['pure_spec_hier']['star3']:.3f}) | "
            f"Comf={test_out[mname]['comfort_det']['star3']:.3f} | ZS={test_out[mname]['zero_shot_det']['star3']:.3f} | "
            f"Blind48={test_out[mname]['blind48_det']['star3']:.3f}(rw4={test_out[mname]['blind48_rew4']['star3']:.3f},★{test_out[mname]['blind48_det']['avg_rarity']:.2f}) | "
            f"AUC={test_out[mname]['critic']['auc_star3']:.3f}",
            flush=True,
        )

    # Full Blind 400-Op Adaptive E2E (48 -> 80, top-2) for `nano_best` on all 119 sealed test stages!
    t_ad = time.perf_counter()
    ad_rows = []
    expanded = 0
    for idx, it in enumerate(test_items):
        _, top48 = select_squad_constrained_ga(
            c_nano, it["stage_ctx_vec"], it["stage_id"], it["p48"],
            critic_cache, op_table, device, squad_size=12, prob_threshold=0.76, rounds=3, pop_size=40, top_k_return=2, seed=12000 + idx,
        )
        best_rw = None
        for sq_c, _ in top48:
            rw = rewind_search_episode(m_nano, it["stage"], it["level_json"], list(sq_c), repo, eng, roster, max_retries=4, seed=13000 + idx, keep_transitions=False)
            if best_rw is None or (rw.cleared, rw.star3, -rw.leaks) > (best_rw.cleared, best_rw.star3, -best_rw.leaks):
                best_rw = rw
            if rw.star3:
                break
        if best_rw is None or not best_rw.star3:
            expanded += 1
            _, top80 = select_squad_constrained_ga(
                c_nano, it["stage_ctx_vec"], it["stage_id"], it["p80"],
                critic_cache, op_table, device, squad_size=12, prob_threshold=0.55, rounds=3, pop_size=48, top_k_return=2, seed=14000 + idx,
            )
            for sq_c, _ in top80:
                rw = rewind_search_episode(m_nano, it["stage"], it["level_json"], list(sq_c), repo, eng, roster, max_retries=4, seed=15000 + idx, keep_transitions=False)
                if best_rw is None or (rw.cleared, rw.star3, -rw.leaks) > (best_rw.cleared, best_rw.star3, -best_rw.leaks):
                    best_rw = rw
                if rw.star3:
                    break
        assert best_rw is not None
        ad_rows.append({
            "cleared": best_rw.cleared, "stars": best_rw.stars, "star3": best_rw.star3, "leaks": best_rw.leaks,
            "avg_rarity": critic_cache.star_sum(best_rw.squad) / max(1, len(best_rw.squad)),
        })
    nano_adaptive = {
        **agg(ad_rows),
        "avg_rarity": round(float(np.mean([r["avg_rarity"] for r in ad_rows])), 2),
        "expanded_to_80_count": expanded,
        "elapsed_sec": round(time.perf_counter() - t_ad, 1),
    }
    print(f"[TEST-119 nano Blind400-Adaptive] {json.dumps(nano_adaptive)}", flush=True)

    test_mcnemar = {
        k: paired_mcnemar(test_pass["tiny_phase3_main"][k], test_pass["nano_best"][k])
        for k in ("pure_det", "pure_hier", "comf_det", "zs_det", "blind48_det", "blind48_rew4")
    }
    print(f"[TEST-119 MCNEMAR tiny vs nano] {json.dumps(test_mcnemar, indent=2)}", flush=True)

    report = {
        "device": str(device),
        "nano_preset": MODEL_PRESETS["nano"],
        "harvested_episodes": n_eps,
        "scratch_bc_comparison": bc_cmp,
        "scratch_bc_mcnemar_tiny_vs_nano": bc_mcnemar,
        "speed_benchmark_3way": speed_bench,
        "nano_val_after_rl": val_nano_summary,
        "nano_ckpt_kb": nano_kb,
        "sealed_test_119": test_out,
        "sealed_test_119_nano_blind400_adaptive": nano_adaptive,
        "sealed_test_119_mcnemar_tiny_vs_nano": test_mcnemar,
        "elapsed_sec": round(time.perf_counter() - t_all, 1),
    }
    Path("/content/nano_exp_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[NANO_EXP_DONE] elapsed={report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
