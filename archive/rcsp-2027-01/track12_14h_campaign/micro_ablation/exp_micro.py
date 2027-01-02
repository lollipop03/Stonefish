"""Controlled `micro` (d=40, H=4, L=2, ff=80, ~63K) vs `tiny` (d=48, H=4, L=2, ff=96, 89K) study:
  1. Harvest ~180 verified 3* trajectories (pure_spec + comfort_full + blind48) on train stages
     from `phase3_main_best.pt` (strictly excluding val/test stages & 69 zero-shot ops).
  2. Train `scratch_tiny` and `scratch_micro` from scratch on the EXACT SAME dataset (apples-to-apples BC).
  3. Refine `micro` with KL-PPO + Hybrid Rewind ReST-EM + decoupled Track1SquadCritic (L2-Platt calibrated).
  4. Benchmark exact CPU (and GPU if available) inference latency: `tiny` vs `micro` (batch=1 & batch=14).
  5. Evaluate `micro_best` vs `phase3_main (tiny)` on ALL 119 sealed unseen Test stages
     (pure_spec, comfort_full, zero_shot 69 ops, blind48, and full Blind400 Adaptive 48->80 E2E)
     with exact paired McNemar p-values!
"""

from __future__ import annotations

import copy
import gc
import json
import math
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
import torch.nn.functional as F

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
from src.ml.rcsp.rewind_prune import build_tactical_env_and_builder, rewind_search_episode
from src.ml.rcsp.rewind_trainer import Track12V2Trainer, V2TrainConfig, collect_rollout_batched
from src.ml.rcsp.rl_v2 import Transition, V2Config, _collate_tile_aware_batch, transitions_to_arrays
from src.ml.rcsp.tile_observation import GRID_H, GRID_W, dispatch_tile_aware_action
from src.ml.rcsp.track1_models import (
    OpFeatureTable,
    Track1SquadCritic,
    build_stage_ctx_vec,
    select_squad_constrained_ga,
)
from src.ml.rl_model import MODEL_PRESETS, TacticalTransformer, TransformerConfig
from src.ml.rl_train import infer_num_allies
from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.stage import StageRepository


def agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(1, len(rows))
    return {
        "n": len(rows),
        "clear": round(sum(1 for r in rows if r["cleared"]) / n, 4),
        "star3": round(sum(1 for r in rows if r["star3"]) / n, 4),
        "leaks": round(sum(int(r["leaks"]) for r in rows) / n, 3),
    }


def eval_batch_det(
    model: TacticalTransformer,
    items: list[tuple[Any, dict[str, Any], list[tuple[str, int]]]],
    repo: StageRepository,
    eng: LoadoutSimilarityEngine,
    roster: UserRoster,
    *,
    hierarchical_argmax: bool = False,
    batch_size: int = 16,
) -> list[dict[str, Any]]:
    model.eval()
    results: list[dict[str, Any]] = []
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        envs, vmask = [], []
        for st, lj, sq in chunk:
            built = build_tactical_env_and_builder(st, lj, sq, repo, eng, roster, dt=0.20, ticks_per_step=1, max_units=24)
            if built is not None:
                envs.append(built[0])
                vmask.append(True)
            else:
                vmask.append(False)
        if envs:
            cfg = V2Config(
                updates=1, envs=len(envs), steps_per_env=200, squad_size=12, max_units=24,
                dt=0.20, ticks_per_step=1, max_ticks=300, event_mode=True, shaping=False, tile_aware=True,
            )
            collect_rollout_batched(model, envs, cfg, deterministic=True, hierarchical_argmax=hierarchical_argmax)
        ei = 0
        for ok in vmask:
            if not ok:
                results.append({"cleared": False, "stars": 0, "star3": False, "leaks": 99})
            else:
                raw = envs[ei].raw
                ei += 1
                res = raw.result()
                done = bool(raw.is_done())
                clr = bool(done and res.cleared)
                stars = int(res.stars) if done else 0
                results.append({"cleared": clr, "stars": stars, "star3": bool(clr and stars >= 3), "leaks": int(res.leaked_count)})
    return results


def train_bc_scratch(
    model: TacticalTransformer,
    tr_batch: dict[str, torch.Tensor],
    va_batch: dict[str, torch.Tensor],
    device: torch.device,
    *,
    epochs: int,
    lr: float = 1.2e-3,
    minibatch: int = 128,
    wait_weight: float = 0.35,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    model.to(device)
    n_tr = int(tr_batch["act_id"].size(0))
    n_va = int(va_batch["act_id"].size(0))
    wait_id = 3 * 24

    tr_dev = {k: v.to(device) for k, v in tr_batch.items()}
    va_dev = {k: v.to(device) for k, v in va_batch.items()}
    tr_w = torch.where(tr_dev["act_id"] == wait_id, torch.full((n_tr,), wait_weight, device=device), torch.ones((n_tr,), device=device))
    va_w = torch.where(va_dev["act_id"] == wait_id, torch.full((n_va,), wait_weight, device=device), torch.ones((n_va,), device=device))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.1)

    best_va_ce = 1e9
    best_state = copy.deepcopy(model.state_dict())
    last_tr_ce = 0.0
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        tr_sum = 0.0
        n_mb = 0
        for s in range(0, n_tr, minibatch):
            mb = perm[s : s + minibatch]
            sub = {k: v[mb] for k, v in tr_dev.items()}
            lp, _ent, _val, s3_logit = model.evaluate_actions(sub, return_star3_logit=True)
            w = tr_w[mb]
            ce = -(lp * w).sum() / w.sum().clamp_min(1.0)
            s3_aux = F.binary_cross_entropy_with_logits(s3_logit, torch.ones_like(s3_logit))
            loss = ce + 0.05 * s3_aux
            if not torch.isfinite(loss):
                continue
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_sum += float(ce.item())
            n_mb += 1
        sched.step()
        last_tr_ce = tr_sum / max(1, n_mb)

        model.eval()
        va_num = va_den = 0.0
        with torch.inference_mode():
            for s in range(0, n_va, 256):
                e = min(n_va, s + 256)
                sub = {k: v[s:e] for k, v in va_dev.items()}
                lp, _, _ = model.evaluate_actions(sub)
                w = va_w[s:e]
                va_num += float((-(lp * w)).sum().item())
                va_den += float(w.sum().item())
        va_ce = va_num / max(1e-6, va_den)
        if va_ce < best_va_ce:
            best_va_ce = va_ce
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return {
        "n_params": sum(p.numel() for p in model.parameters()),
        "train_ce": round(last_tr_ce, 4),
        "best_val_ce": round(best_va_ce, 4),
        "train_sec": round(time.perf_counter() - t0, 1),
    }


def benchmark_model_speed(
    model: TacticalTransformer,
    sample_tokens_list: list[Any],
    *,
    bench_device: torch.device,
    batch_sizes: tuple[int, ...] = (1, 14),
    iters: int = 40,
) -> dict[str, Any]:
    """Measure pure model `act_batch` forward latency on `bench_device` (excluding Python obs/Rust)."""
    m = copy.deepcopy(model).to(bench_device).eval()
    out: dict[str, Any] = {}
    for bs in batch_sizes:
        toks = [sample_tokens_list[i % len(sample_tokens_list)] for i in range(bs)]
        obs_l = [{nm: v.to(bench_device) for nm, v in t.obs_dict().items()} for t in toks]
        p_fns = [lambda u, t=t, d=bench_device: t.pair_features_for(u).to(d) for t in toks]
        d_fns = [lambda u, tl, t=t, d=bench_device: t.direction_features_for(u, tl).to(d) for t in toks]
        # Warmup
        for _ in range(5):
            m.act_batch(obs_l, p_fns, d_fns, deterministic=True)
        if bench_device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            m.act_batch(obs_l, p_fns, d_fns, deterministic=True)
        if bench_device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        ms_per_call = 1000.0 * dt / iters
        ms_per_env_step = ms_per_call / bs
        out[f"bs{bs}_ms_per_call"] = round(ms_per_call, 3)
        out[f"bs{bs}_ms_per_env_step"] = round(ms_per_env_step, 3)
    return out


def make_preset_model(preset: str, base_cfg: TransformerConfig) -> TacticalTransformer:
    p = MODEL_PRESETS[preset]
    cfg = TransformerConfig(
        d_model=p["d_model"], n_heads=p["n_heads"], n_layers=p["n_layers"], dim_ff=p["dim_ff"],
        arch=base_cfg.arch, ffn_type=base_cfg.ffn_type,
        joint_unit_tile=base_cfg.joint_unit_tile,
        use_grid_cnn=base_cfg.use_grid_cnn,
        use_lanes=base_cfg.use_lanes,
    )
    return TacticalTransformer(cfg)


def main() -> None:
    t_all = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_gpu = torch.cuda.is_available()
    print(f"[MICRO-EXP] device={device} (is_gpu={is_gpu}) | torch={torch.__version__}", flush=True)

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

    # Load cached 220 train stages & 70 val stages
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
    print(f"[MICRO-DATA] train={len(train_stage_objs)} val={len(val_items)}", flush=True)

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
        squads_to_try = [
            upstream_train_squads.get(sid, {}).get("pure_spec"),
            upstream_train_squads.get(sid, {}).get("comfort_full"),
            sq_b48,
        ]
        for sq in squads_to_try:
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
        f"[MICRO-HARVEST] ({time.perf_counter()-t_h:.1f}s) episodes={n_eps} stages={len(harv_sids)} | "
        f"train_steps={len(tr_list)} val_steps={len(va_list)}",
        flush=True,
    )

    # =========================================================================
    # STEP 2: Controlled Scratch BC Comparison (`tiny` vs `micro`) on EXACT SAME DATA
    # =========================================================================
    bc_epochs = 20 if is_gpu else 12
    pure_v = [(it["stage"], it["level_json"], list(it["pure_spec"])) for it in val_items]
    comf_v = [(it["stage"], it["level_json"], list(it["comfort_full"])) for it in val_items]
    zs_v = [(it["stage"], it["level_json"], list(it["zero_shot_squad"])) for it in val_items]

    bc_cmp: dict[str, Any] = {}
    bc_pass: dict[str, dict[str, list[bool]]] = {}
    scratch_models: dict[str, TacticalTransformer] = {}
    for preset in ("tiny", "micro"):
        torch.manual_seed(42)
        m = make_preset_model(preset, teacher.cfg)
        st_bc = train_bc_scratch(m, tr_batch, va_batch, device, epochs=bc_epochs, lr=1.2e-3, wait_weight=0.35)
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
        k: paired_mcnemar(bc_pass["tiny"][k], bc_pass["micro"][k]) for k in ("pure", "comf", "zs")
    }
    print(f"[SCRATCH-BC MCNEMAR tiny vs micro] {json.dumps(bc_mcnemar)}", flush=True)
    del tr_batch, va_batch, tr_list, va_list, by_stage
    gc.collect()

    # =========================================================================
    # STEP 3: Exact Inference Speed Benchmark (`tiny` vs `micro` on CPU & GPU)
    # =========================================================================
    speed_bench: dict[str, Any] = {}
    for preset in ("tiny", "micro"):
        speed_bench[f"{preset}_cpu"] = benchmark_model_speed(
            scratch_models[preset], sample_tokens_for_speed, bench_device=torch.device("cpu"), batch_sizes=(1, 14), iters=40
        )
        if is_gpu:
            speed_bench[f"{preset}_gpu"] = benchmark_model_speed(
                scratch_models[preset], sample_tokens_for_speed, bench_device=device, batch_sizes=(1, 14), iters=60
            )
    print(f"[SPEED-BENCH] {json.dumps(speed_bench)}", flush=True)

    # =========================================================================
    # STEP 4: Refine `micro` with KL-PPO + Rewind ReST-EM + Decoupled Track1SquadCritic
    # =========================================================================
    m_micro = copy.deepcopy(scratch_models["micro"]).to(device)
    m_micro_ref = copy.deepcopy(scratch_models["micro"]).to(device).eval()
    c_micro = Track1SquadCritic(d_model=64, n_heads=4, n_layers=2).to(device)
    # Warm-start Critic from phase3_main_critic (same Track 1 architecture) and fine-tune to micro's policy!
    c_micro.load_state_dict(torch.load("/content/phase3_main_critic.pt", map_location=device))

    cfg_m = V2TrainConfig(
        pool_mode="legacy",
        human_pool_cap=14,
        squad_size=12,
        min_squad_size=12,
        lr=6e-5,
        distill_lr=1.0e-4,
        distill_kl_coef=0.14,
        distill_wait_weight=0.35,
        seed=4242,
    )
    trainer = Track12V2Trainer(
        m_micro, m_micro_ref, c_micro,
        train_stage_objs=train_stage_objs,
        upstream_train_squads=upstream_train_squads,
        human_unions=human_unions,
        human_seeds=human_seeds,
        allowed_ops=train_ops,
        excluded_keys=excluded_keys,
        repo=repo, eng=eng, critic_cache=critic_cache, retriever=retriever_train, op_table=op_table,
        cfg=cfg_m, device=device,
    )

    t_rl = time.perf_counter()
    n_ppo_upds = 50 if is_gpu else 28
    print(f"\n=== Refining `micro` with {n_ppo_upds} KL-PPO updates + decoupled Critic ===", flush=True)
    for u in range(1, n_ppo_upds + 1):
        row = trainer.run_ppo_update(total_updates_hint=n_ppo_upds + (12 if is_gpu else 0))
        if u == 1 or u % 5 == 0 or u == n_ppo_upds:
            print(
                f"  [micro-ppo] upd {u:2d}/{n_ppo_upds} | kl={row['kl_ref']:.4f} ent={row['ent']:.3f} "
                f"inv={row['invalid']} c_bce={row['critic']['bce']:.3f} c_rk={row['critic']['rank']:.3f}",
                flush=True,
            )
    if is_gpu:
        print("=== Running 2 Hybrid Rewind ReST-EM cycles on `micro` ===", flush=True)
        for cyc in range(1, 3):
            cl = trainer.run_rewind_rest_em_cycle(n_harvest_episodes=24, ppo_updates_after=6, total_ppo_hint=n_ppo_upds + 12)
            print(f"  [micro-rew cyc {cyc}/2] ({cl['elapsed_sec']}s) det={cl['harvest_det_3star']:.3f}->rew={cl['harvest_rew_3star']:.3f} BC_ce={cl['bc_stats']['ce']:.3f}", flush=True)
    rl_sec = round(time.perf_counter() - t_rl, 1)

    # Fit L2-Platt calibration on val=70 for micro's Critic
    m_micro.eval()
    c_micro.eval()
    rp_v = eval_batch_det(m_micro, pure_v, repo, eng, roster)
    rc_v = eval_batch_det(m_micro, comf_v, repo, eng, roster)
    rz_v = eval_batch_det(m_micro, zs_v, repo, eng, roster)
    rr_v = eval_batch_det(m_micro, [(it["stage"], it["level_json"], list(it["cal_rand"])) for it in val_items], repo, eng, roster)
    rn_v = eval_batch_det(m_micro, [(it["stage"], it["level_json"], list(it["cal_neg"])) for it in val_items], repo, eng, roster)
    cal_lgs, cal_ys = [], []
    for idx, it in enumerate(val_items):
        sqs = [it["pure_spec"], it["comfort_full"], it["cal_rand"], it["cal_neg"]]
        outs = [rp_v[idx], rc_v[idx], rr_v[idx], rn_v[idx]]
        _, lgs = c_micro.score_squads(it["stage_ctx_vec"], sqs, op_table, device)
        for lg, o in zip(lgs, outs):
            cal_lgs.append(lg)
            cal_ys.append(1.0 if o["star3"] else 0.0)
    ft, fb = c_micro.fit_calibration(cal_lgs, cal_ys)
    val_micro_summary = {
        "rl_sec": rl_sec,
        "pure_det": agg(rp_v),
        "comf_det": agg(rc_v),
        "zs_det": agg(rz_v),
        "critic_val_auc": round(_roc_auc(cal_ys, cal_lgs), 4),
        "cal_temp": round(ft, 3),
        "cal_bias": round(fb, 3),
    }
    print(f"[VAL micro_rl] {json.dumps(val_micro_summary)}", flush=True)

    m_micro.save_checkpoint(Path("/content/micro_best.pt"), extra={"preset": "micro", "val": val_micro_summary})
    torch.save(c_micro.state_dict(), "/content/micro_best_critic.pt")
    micro_kb = round(Path("/content/micro_best.pt").stat().st_size / 1024.0, 1)

    # =========================================================================
    # STEP 5: Sealed `test = 119` Head-to-Head (`phase3_main (tiny)` vs `micro_best`)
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
        ("micro_best", m_micro, c_micro),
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

        # Critic AUC / Brier / Bias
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

    # Full Blind 400-Op Adaptive E2E (48 -> 80, top-2) for `micro_best` on all 119 sealed test stages!
    t_ad = time.perf_counter()
    ad_rows = []
    expanded = 0
    for idx, it in enumerate(test_items):
        _, top48 = select_squad_constrained_ga(
            c_micro, it["stage_ctx_vec"], it["stage_id"], it["p48"],
            critic_cache, op_table, device, squad_size=12, prob_threshold=0.76, rounds=3, pop_size=40, top_k_return=2, seed=12000 + idx,
        )
        best_rw = None
        for sq_c, _ in top48:
            rw = rewind_search_episode(m_micro, it["stage"], it["level_json"], list(sq_c), repo, eng, roster, max_retries=4, seed=13000 + idx, keep_transitions=False)
            if best_rw is None or (rw.cleared, rw.star3, -rw.leaks) > (best_rw.cleared, best_rw.star3, -best_rw.leaks):
                best_rw = rw
            if rw.star3:
                break
        if best_rw is None or not best_rw.star3:
            expanded += 1
            _, top80 = select_squad_constrained_ga(
                c_micro, it["stage_ctx_vec"], it["stage_id"], it["p80"],
                critic_cache, op_table, device, squad_size=12, prob_threshold=0.55, rounds=3, pop_size=48, top_k_return=2, seed=14000 + idx,
            )
            for sq_c, _ in top80:
                rw = rewind_search_episode(m_micro, it["stage"], it["level_json"], list(sq_c), repo, eng, roster, max_retries=4, seed=15000 + idx, keep_transitions=False)
                if best_rw is None or (rw.cleared, rw.star3, -rw.leaks) > (best_rw.cleared, best_rw.star3, -best_rw.leaks):
                    best_rw = rw
                if rw.star3:
                    break
        assert best_rw is not None
        ad_rows.append({
            "cleared": best_rw.cleared, "stars": best_rw.stars, "star3": best_rw.star3, "leaks": best_rw.leaks,
            "avg_rarity": critic_cache.star_sum(best_rw.squad) / max(1, len(best_rw.squad)),
        })
    micro_adaptive = {
        **agg(ad_rows),
        "avg_rarity": round(float(np.mean([r["avg_rarity"] for r in ad_rows])), 2),
        "expanded_to_80_count": expanded,
        "elapsed_sec": round(time.perf_counter() - t_ad, 1),
    }
    print(f"[TEST-119 micro Blind400-Adaptive] {json.dumps(micro_adaptive)}", flush=True)

    test_mcnemar = {
        k: paired_mcnemar(test_pass["tiny_phase3_main"][k], test_pass["micro_best"][k])
        for k in ("pure_det", "pure_hier", "comf_det", "zs_det", "blind48_det", "blind48_rew4")
    }
    print(f"[TEST-119 MCNEMAR tiny vs micro] {json.dumps(test_mcnemar, indent=2)}", flush=True)

    report = {
        "device": str(device),
        "harvested_episodes": n_eps,
        "scratch_bc_comparison": bc_cmp,
        "scratch_bc_mcnemar_tiny_vs_micro": bc_mcnemar,
        "speed_benchmark": speed_bench,
        "micro_val_after_rl": val_micro_summary,
        "micro_ckpt_kb": micro_kb,
        "sealed_test_119": test_out,
        "sealed_test_119_micro_blind400_adaptive": micro_adaptive,
        "sealed_test_119_mcnemar_tiny_vs_micro": test_mcnemar,
        "elapsed_sec": round(time.perf_counter() - t_all, 1),
    }
    Path("/content/micro_exp_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[MICRO_EXP_DONE] elapsed={report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
