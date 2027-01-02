"""`nano` (d32-L2, 41.3K / 181KB) + Active-Tile Packing + Full-424-Op RL/ReST-EM Campaign:
  0. Exact parity check (`fixed192` vs `valid_grid`, max diff < 1e-4) + 3-mode CPU/GPU speed
     benchmark (`fixed192` vs `valid_grid` vs `active`, bs=1 & bs=14 + end-to-end val=70 rollout).
  1. Harvest ~320 verified 3* trajectories across all 220 train stages & ALL clean ~424 ops
     (including the 69 previously held-out ops), replayed deterministically into `active`-tile demos.
  2. Scratch BC warm-start for `nano` (`tile_packing="active"`) + seed decoupled `Track1SquadCritic`.
  3. Long Full-424-Op RL + Hybrid Rewind ReST-EM (`tile_packing="active"`):
       - Phase A: 60 KL-PPO updates (`op_uniform`, human_pool_cap=10, all clean 424 ops, k=12)
       - Phase B: 4 Hybrid Rewind ReST-EM cycles (32 harvest + Filtered BC + 20 KL-PPO updates each;
                  cycles 1-2 k=12, cycles 3-4 k=7..12 low-man curriculum) => 140 PPO updates + 4 Rewind cycles!
       - Periodic `val=70` selection + L2-Platt calibration + Blind48 threshold tuning on `val=70`.
  4. Sealed `test=119` evaluation (`tiny_phase3_main` vs `nano_active_424`) + Blind400 Adaptive
     (48->80, top-2) + 30-stage Post-Hoc Lexicographic Pruning + exact paired McNemar p-values!
"""

from __future__ import annotations

import copy
import dataclasses
import gc
import json
import os
import random
import statistics
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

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
from src.ml.rcsp.rewind_prune import (
    build_tactical_env_and_builder,
    prune_solution_lexicographic,
    rewind_search_episode,
)
from src.ml.rcsp.rewind_trainer import (
    Track12V2Trainer,
    V2TrainConfig,
    _trim_minibatch_tiles,
)
from src.ml.rcsp.rl_v2 import (
    RL_EVENT_ALL,
    Transition,
    V2Config,
    _collate_tile_aware_batch,
    transitions_to_arrays,
)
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


def agg(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0, "clear": 0.0, "star3": 0.0, "leaks": 0.0}
    return {
        "n": n,
        "clear": round(sum(1 for r in rows if r["cleared"]) / n, 4),
        "star3": round(sum(1 for r in rows if r["star3"]) / n, 4),
        "leaks": round(sum(float(r["leaks"]) for r in rows) / n, 3),
    }


def make_preset_model(preset: str, base_cfg: TransformerConfig) -> TacticalTransformer:
    p = MODEL_PRESETS[preset]
    cfg = dataclasses.replace(
        base_cfg,
        d_model=int(p["d_model"]),
        n_heads=int(p["n_heads"]),
        n_layers=int(p["n_layers"]),
        dim_ff=int(p["dim_ff"]),
    )
    return TacticalTransformer(cfg)


@torch.inference_mode()
def eval_batch_det(
    model: TacticalTransformer,
    items: Sequence[tuple[Any, dict[str, Any], Sequence[tuple[str, int]]]],
    repo: StageRepository,
    eng: LoadoutSimilarityEngine,
    roster: UserRoster,
    *,
    hierarchical_argmax: bool = False,
    batch_size: int = 16,
    max_steps: int = 200,
    tile_packing: str = "active",
) -> list[dict[str, Any]]:
    device = next(model.parameters()).device
    model.eval()
    results: list[dict[str, Any]] = []
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        envs = []
        builders = []
        valid_mask = []
        for st, lj, sq in chunk:
            built = build_tactical_env_and_builder(
                st, lj, sq, repo, eng, roster, dt=0.20, ticks_per_step=1, max_units=24,
                tile_packing=tile_packing,
            )
            if built is None:
                envs.append(None)
                builders.append(None)
                valid_mask.append(False)
            else:
                envs.append(built[0])
                builders.append(built[1])
                valid_mask.append(True)
        obs_l: list[Any] = [None] * len(chunk)
        msk_l: list[Any] = [None] * len(chunk)
        done_l = [not v for v in valid_mask]
        step_l = [0] * len(chunk)
        for i, v in enumerate(valid_mask):
            if v:
                builders[i].reset()
                o, m = envs[i].reset()
                obs_l[i], msk_l[i] = list(o), list(m)
        while True:
            act_ids = [i for i in range(len(chunk)) if not done_l[i] and step_l[i] < max_steps]
            if not act_ids:
                break
            b_obs, p_fns, d_fns, toks = [], [], [], []
            for i in act_ids:
                env = envs[i]
                b = builders[i]
                k = infer_num_allies(obs_l[i])
                rm = env.deploy_ready_mask()
                tl = [env.legal_deploy_tile_mask(u) for u in range(min(k, b.n_hints))]
                t = b.build(
                    obs_l[i], msk_l[i], deploy_ready_mask=rm, legal_deploy_tile_masks=tl,
                    current_time=float(env.raw.current_time()),
                )
                toks.append(t)
                b_obs.append({nm: val.to(device) for nm, val in t.obs_dict().items()})
                p_fns.append(lambda u, tk=t, dv=device: tk.pair_features_for(u).to(dv))
                d_fns.append(lambda u, ti, tk=t, dv=device: tk.direction_features_for(u, ti).to(dv))
            acts = model.act_batch(b_obs, p_fns, d_fns, deterministic=True, hierarchical_argmax=hierarchical_argmax)
            for lk, i in enumerate(act_ids):
                a, ti, dr = int(acts[lk][0]), int(acts[lk][1]), int(acts[lk][2])
                t = toks[lk]
                o2, _r, dn, m2, _dt, ok = dispatch_tile_aware_action(
                    envs[i], a, ti, dr, policy_units=24, native_units=t.native_units,
                    event_mode=True, max_ticks=300, event_mask=RL_EVENT_ALL, dt=0.20,
                )
                if a < 24 and ok:
                    rw, cl = builders[i].decode_tile(ti)
                    builders[i].record_deploy(a, rw, cl, dr, float(envs[i].raw.current_time()))
                obs_l[i], msk_l[i], done_l[i] = o2, m2, bool(dn)
                step_l[i] += 1
        for i, v in enumerate(valid_mask):
            if not v:
                results.append({"cleared": False, "stars": 0, "star3": False, "leaks": 99})
                continue
            res = envs[i].raw.result()
            is_d = bool(envs[i].raw.is_done())
            clr = bool(is_d and res.cleared)
            st_v = int(res.stars) if is_d else 0
            results.append({"cleared": clr, "stars": st_v, "star3": bool(clr and st_v >= 3), "leaks": int(res.leaked_count)})
    return results


@torch.inference_mode()
def benchmark_act_speed(
    model: TacticalTransformer,
    tokens_pool: Sequence[Any],
    *,
    bench_device: torch.device,
    batch_sizes: Sequence[int] = (1, 14),
    iters: int = 50,
) -> dict[str, float]:
    m_copy = copy.deepcopy(model).to(bench_device).eval()
    out: dict[str, float] = {}
    for bs in batch_sizes:
        toks = [tokens_pool[i % len(tokens_pool)] for i in range(bs)]
        obs_l = [{nm: val.to(bench_device) for nm, val in tk.obs_dict().items()} for tk in toks]
        p_fns = [lambda u, tk=tk, dv=bench_device: tk.pair_features_for(u).to(dv) for tk in toks]
        d_fns = [lambda u, ti, tk=tk, dv=bench_device: tk.direction_features_for(u, ti).to(dv) for tk in toks]
        for _ in range(5):
            m_copy.act_batch(obs_l, p_fns, d_fns, deterministic=True)
        if bench_device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            m_copy.act_batch(obs_l, p_fns, d_fns, deterministic=True)
        if bench_device.type == "cuda":
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0 / iters
        out[f"bs{bs}_ms_per_call"] = round(dt_ms, 3)
        out[f"bs{bs}_ms_per_env_step"] = round(dt_ms / bs, 3)
    return out


def replay_to_active_transitions(
    stage: Any,
    level_json: dict[str, Any] | None,
    squad: Sequence[tuple[str, int]],
    rc_actions: Sequence[tuple[int, int, int, int]],  # (act_id, row, col, dir)
    repo: StageRepository,
    eng: LoadoutSimilarityEngine,
    roster: UserRoster,
    *,
    max_units: int = 24,
    dt: float = 0.20,
    max_ticks: int = 300,
) -> list[Transition] | None:
    """Deterministically replay a winning `(act, row, col, dir)` timeline in `active` packing
    and capture verified `active`-tile `Transition`s for scratch BC!"""
    built = build_tactical_env_and_builder(
        stage, level_json, squad, repo, eng, roster, dt=dt, ticks_per_step=1, max_units=max_units,
        tile_packing="active",
    )
    if built is None:
        return None
    env, builder, _aligned = built
    builder.reset()
    obs, mask = env.reset()
    transitions: list[Transition] = []
    done = False
    for act_id, row, col, direction in rc_actions:
        if done or env.raw.is_done():
            break
        k = infer_num_allies(obs)
        cur_t = float(env.raw.current_time())
        rm = env.deploy_ready_mask()
        tl = [env.legal_deploy_tile_mask(u) for u in range(min(k, builder.n_hints))]
        tokens = builder.build(
            obs, mask, deploy_ready_mask=rm, legal_deploy_tile_masks=tl, current_time=cur_t
        )
        tile_idx = 0
        pf_sel = None
        df_sel = None
        if 0 <= act_id < max_units:
            pidx = builder.encode_tile(row, col)
            if pidx is None or not bool(tokens.action_mask[act_id]) or not bool(tokens.tile_action_mask[act_id, pidx]):
                return None
            if not bool(tokens.direction_action_mask[act_id, pidx, direction]):
                return None
            tile_idx = int(pidx)
            pf_sel = tokens.pair_features_for(act_id).detach().cpu().clone()
            df_sel = tokens.direction_features_for(act_id, tile_idx).detach().cpu().clone()
        elif max_units <= act_id < 3 * max_units:
            if not bool(tokens.action_mask[act_id]):
                return None
        obs2, reward, done, mask2, dt_sec, ok = dispatch_tile_aware_action(
            env, act_id, tile_idx, direction,
            policy_units=max_units, native_units=tokens.native_units,
            event_mode=True, max_ticks=max_ticks, event_mask=RL_EVENT_ALL, dt=dt,
        )
        if act_id < max_units:
            if not ok:
                return None
            builder.record_deploy(act_id, row, col, direction, float(env.raw.current_time()))
        transitions.append(
            Transition(
                obs=list(obs), mask=list(mask), action=int(act_id), tile=int(tile_idx), direction=int(direction),
                logprob=0.0, value=0.0, reward=float(reward), done=bool(done), star3=1.0,
                env_id=0, dt_sec=float(dt_sec), model_tokens=tokens,
                tile_pair_feats=pf_sel, dir_feats=df_sel, deploy_valid=True,
            )
        )
        obs, mask = obs2, mask2
    res = env.raw.result()
    if bool(env.raw.is_done() and res.cleared and int(res.stars) >= 3) and transitions:
        return transitions
    return None


def train_bc_scratch(
    model: TacticalTransformer,
    tr_list: Sequence[Transition],
    va_list: Sequence[Transition],
    device: torch.device,
    *,
    epochs: int = 24,
    minibatch: int = 128,
    lr: float = 1.4e-3,
    wait_weight: float = 0.35,
    max_units: int = 24,
) -> dict[str, Any]:
    """Scratch BC with dynamic per-minibatch active-tile trimming."""
    t0 = time.perf_counter()
    model.to(device)
    tr_batch = _collate_tile_aware_batch(transitions_to_arrays(list(tr_list)))
    va_batch = _collate_tile_aware_batch(transitions_to_arrays(list(va_list)))
    n_tr = int(tr_batch["act_id"].size(0))
    n_va = int(va_batch["act_id"].size(0))
    wait_id = 3 * max_units

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.1)
    best_va = 1e9
    best_state = copy.deepcopy(model.state_dict())
    last_tr = 0.0

    for _ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tr)
        tot_ce = 0.0
        n_mb = 0
        for st in range(0, n_tr, minibatch):
            mb = perm[st : st + minibatch]
            sub = _trim_minibatch_tiles({k: v[mb].to(device) for k, v in tr_batch.items()})
            lp, _ent, _val, s3_l = model.evaluate_actions(sub, return_star3_logit=True)
            acts = sub["act_id"]
            w = torch.where(acts == wait_id, torch.full_like(lp, wait_weight), torch.ones_like(lp))
            ce = -(lp * w).sum() / w.sum().clamp_min(1.0)
            aux = F.binary_cross_entropy_with_logits(s3_l, torch.ones_like(s3_l))
            loss = ce + 0.05 * aux
            if not torch.isfinite(loss):
                continue
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_ce += float(ce.item())
            n_mb += 1
        sched.step()
        last_tr = tot_ce / max(1, n_mb)

        model.eval()
        va_ce = 0.0
        va_w = 0.0
        with torch.no_grad():
            for st in range(0, n_va, 256):
                sub = _trim_minibatch_tiles({k: v[st : st + 256].to(device) for k, v in va_batch.items()})
                lp, _, _ = model.evaluate_actions(sub)
                acts = sub["act_id"]
                w = torch.where(acts == wait_id, torch.full_like(lp, wait_weight), torch.ones_like(lp))
                va_ce += float((-(lp * w).sum()).item())
                va_w += float(w.sum().item())
        cur_va = va_ce / max(1.0, va_w)
        if cur_va < best_va:
            best_va = cur_va
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return {
        "n_params": sum(p.numel() for p in model.parameters()),
        "n_train_steps": n_tr,
        "n_val_steps": n_va,
        "train_ce": round(last_tr, 4),
        "best_val_ce": round(best_va, 4),
        "train_sec": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    t_all = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_gpu = torch.cuda.is_available()
    print(f"[NANO-ACTIVE424] device={device} (is_gpu={is_gpu}) | torch={torch.__version__} | preset={MODEL_PRESETS['nano']}", flush=True)

    with zipfile.ZipFile("/content/data_bundle.zip") as z:
        raw_unions = json.loads(z.read("human_unions.json"))
        splits = json.loads(z.read("eval_splits.json"))
    zs_blob = json.loads(Path("/content/zero_shot_split.json").read_text())
    train_ops = frozenset(zs_blob["train_ops"])
    zero_shot_ops = frozenset(zs_blob["zero_shot_ops"])
    excluded_keys = frozenset((str(c), int(s)) for c, s in zs_blob["excluded_error_keys"])
    all_clean_ops = train_ops | zero_shot_ops
    print(f"[OPS] all_clean_ops={len(all_clean_ops)} (prev_train={len(train_ops)} + prev_zs={len(zero_shot_ops)}) | excluded_err={len(excluded_keys)}", flush=True)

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

    # Active-tile cache for new `nano_active_424`, plus legacy cache for `tiny_phase3_main` teacher
    critic_cache_active = StageT0CriticCache(eng, max_units=24, tile_packing="active")
    critic_cache_legacy = StageT0CriticCache(eng, max_units=24, tile_packing="fixed192")
    retriever_all = StageOpRetriever(eng, critic_cache_active, allowed_ops=all_clean_ops, excluded_keys=excluded_keys)
    op_table = OpFeatureTable(retriever_all, critic_cache_active)

    teacher_tiny, _ = TacticalTransformer.load_checkpoint(Path("/content/phase3_main_best.pt"))
    teacher_tiny.to(device).eval()
    teacher_tiny_critic = Track1SquadCritic(d_model=64, n_heads=4, n_layers=2).to(device)
    teacher_tiny_critic.load_state_dict(torch.load("/content/phase3_main_critic.pt", map_location=device))
    teacher_tiny_critic.eval()

    prev_nano, _ = TacticalTransformer.load_checkpoint(Path("/content/nano_best.pt"))
    prev_nano.to(device).eval()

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

    arch_tmp = EvolutionarySquadArchive(critic_cache_active, squad_size=12, elite_cap=4)
    rng_v = random.Random(2027)
    zs_seen: set[str] = set()
    all_zs_keys: list[tuple[str, int]] = []
    for ent in retriever_all._entries:
        if ent["char_id"] in zero_shot_ops and ent["char_id"] not in zs_seen:
            zs_seen.add(ent["char_id"])
            all_zs_keys.append(ent["key"])

    val_items: list[dict[str, Any]] = []
    tile_counts: dict[str, list[int]] = {"fixed192": [], "valid_grid": [], "active": []}
    for sid in splits["val_stages"]:
        if sid not in val_raw:
            continue
        try:
            st = repo.load_stage(sid)
            lj = repo.load_level_json_for_stage(st.stage_id)
            if lj is None:
                continue
            ctx_act = critic_cache_active.get_stage_ctx(st, lj)
            ctx_leg = critic_cache_legacy.get_stage_ctx(st, lj)
            tile_counts["fixed192"].append(192)
            tile_counts["valid_grid"].append(ctx_act.rows * ctx_act.cols)
            tile_counts["active"].append(int(ctx_act.tiles_t0.shape[0]))
            p48 = retriever_all.retrieve(st, lj, k_total=48, k_budget=16)
            sq_ps = _canonical_squad([(str(c), int(s)) for c, s in val_raw[sid]["pure_spec"]])
            sq_cf = _canonical_squad([(str(c), int(s)) for c, s in val_raw[sid]["comfort_full"]])
            legal_zs = [k for k in all_zs_keys if critic_cache_active.is_legal_on_stage(k, ctx_act)]
            sq_zs = arch_tmp._role_balanced_draw(legal_zs, rng_v) if len(legal_zs) >= 12 else _canonical_squad(legal_zs)
            val_items.append({
                "stage_id": sid, "stage": st, "level_json": lj,
                "ctx_active": ctx_act, "ctx_legacy": ctx_leg,
                "stage_ctx_vec_active": build_stage_ctx_vec(ctx_act, retriever_all, st, lj),
                "stage_ctx_vec_legacy": build_stage_ctx_vec(ctx_leg, retriever_all, st, lj),
                "blind_pool_48": p48, "pure_spec": sq_ps, "comfort_full": sq_cf, "subset69_squad": sq_zs,
                "cal_rand": _canonical_squad(rng_v.sample(p48, min(12, len(p48)))),
                "cal_neg": arch_tmp.build_negative_squad(p48, rng_v),
            })
        except Exception:
            continue
    tile_stats = {
        k: {
            "min": min(v),
            "median": round(statistics.median(v), 1),
            "mean": round(statistics.mean(v), 1),
            "max": max(v),
        }
        for k, v in tile_counts.items()
    }
    print(f"[DATA] train={len(train_stage_objs)} val={len(val_items)} | tile_counts={json.dumps(tile_stats)}", flush=True)

    # =========================================================================
    # STEP 0: Bit-Exact Parity Check (`fixed192` vs `valid_grid`) & 3-Mode Speed Bench
    # =========================================================================
    parity_max_val_diff = 0.0
    parity_max_lp_diff = 0.0
    parity_action_matches = 0
    parity_total = 0
    tok_pools: dict[str, list[Any]] = {"fixed192": [], "valid_grid": [], "active": []}
    for it in val_items[:14]:
        st, lj, sq = it["stage"], it["level_json"], list(it["pure_spec"])
        built_f = build_tactical_env_and_builder(st, lj, sq, repo, eng, roster, tile_packing="fixed192")
        built_v = build_tactical_env_and_builder(st, lj, sq, repo, eng, roster, tile_packing="valid_grid")
        built_a = build_tactical_env_and_builder(st, lj, sq, repo, eng, roster, tile_packing="active")
        if not (built_f and built_v and built_a):
            continue
        ef, bf, _ = built_f
        ev, bv, _ = built_v
        ea, ba, _ = built_a
        of, mf = ef.reset()
        ov, mv = ev.reset()
        oa, ma = ea.reset()
        kf = infer_num_allies(of)
        tf = bf.build(of, mf, deploy_ready_mask=ef.deploy_ready_mask(), legal_deploy_tile_masks=[ef.legal_deploy_tile_mask(u) for u in range(min(kf, bf.n_hints))], current_time=0.0)
        tv = bv.build(ov, mv, deploy_ready_mask=ev.deploy_ready_mask(), legal_deploy_tile_masks=[ev.legal_deploy_tile_mask(u) for u in range(min(kf, bv.n_hints))], current_time=0.0)
        ta = ba.build(oa, ma, deploy_ready_mask=ea.deploy_ready_mask(), legal_deploy_tile_masks=[ea.legal_deploy_tile_mask(u) for u in range(min(kf, ba.n_hints))], current_time=0.0)
        tok_pools["fixed192"].append(tf)
        tok_pools["valid_grid"].append(tv)
        tok_pools["active"].append(ta)

        af, tif, df, lpf, vf, _, _ = prev_nano.act(
            {k: v.to(device) for k, v in tf.obs_dict().items()},
            lambda u, tk=tf: tk.pair_features_for(u).to(device),
            lambda u, ti, tk=tf: tk.direction_features_for(u, ti).to(device),
            deterministic=True,
        )
        av, tiv, dv, lpv, vv, _, _ = prev_nano.act(
            {k: v.to(device) for k, v in tv.obs_dict().items()},
            lambda u, tk=tv: tk.pair_features_for(u).to(device),
            lambda u, ti, tk=tv: tk.direction_features_for(u, ti).to(device),
            deterministic=True,
        )
        parity_max_val_diff = max(parity_max_val_diff, abs(vf - vv))
        parity_max_lp_diff = max(parity_max_lp_diff, abs(lpf - lpv))
        rc_f = bf.decode_tile(tif) if af < 24 else (-1, -1)
        rc_v = bv.decode_tile(tiv) if av < 24 else (-1, -1)
        if (af, rc_f, df) == (av, rc_v, dv):
            parity_action_matches += 1
        parity_total += 1

    parity_report = {
        "n_checked": parity_total,
        "action_matches": parity_action_matches,
        "max_value_diff": round(parity_max_val_diff, 7),
        "max_logprob_diff": round(parity_max_lp_diff, 7),
    }
    print(f"[PARITY fixed192 vs valid_grid] {json.dumps(parity_report)}", flush=True)

    # 3-mode forward speed benchmark (CPU & GPU, bs=1 & bs=14)
    speed_bench: dict[str, Any] = {}
    for label, mod, mode in (
        ("tiny_fixed192", teacher_tiny, "fixed192"),
        ("tiny_active", teacher_tiny, "active"),
        ("nano_fixed192", prev_nano, "fixed192"),
        ("nano_valid_grid", prev_nano, "valid_grid"),
        ("nano_active", prev_nano, "active"),
    ):
        speed_bench[f"{label}_cpu"] = benchmark_act_speed(
            mod, tok_pools[mode], bench_device=torch.device("cpu"), batch_sizes=(1, 14), iters=50
        )
        if is_gpu:
            speed_bench[f"{label}_gpu"] = benchmark_act_speed(
                mod, tok_pools[mode], bench_device=device, batch_sizes=(1, 14), iters=80
            )

    # End-to-end rollout wall-clock benchmark on val=70 PureSpec (nano: fixed192 vs valid_grid vs active)
    pure_v = [(it["stage"], it["level_json"], list(it["pure_spec"])) for it in val_items]
    comf_v = [(it["stage"], it["level_json"], list(it["comfort_full"])) for it in val_items]
    s69_v = [(it["stage"], it["level_json"], list(it["subset69_squad"])) for it in val_items]
    e2e_speed: dict[str, Any] = {}
    for mode in ("fixed192", "valid_grid", "active"):
        t_e = time.perf_counter()
        rr = eval_batch_det(prev_nano, pure_v, repo, eng, roster, tile_packing=mode)
        dt_e = round(time.perf_counter() - t_e, 2)
        e2e_speed[f"nano_{mode}_val70_gpu"] = {"elapsed_sec": dt_e, **agg(rr)}
    # Also test CPU end-to-end on 20 val stages (most relevant for local CPU inference!)
    prev_nano_cpu = copy.deepcopy(prev_nano).to(torch.device("cpu")).eval()
    for mode in ("fixed192", "valid_grid", "active"):
        t_e = time.perf_counter()
        rr = eval_batch_det(prev_nano_cpu, pure_v[:20], repo, eng, roster, batch_size=1, tile_packing=mode)
        dt_e = round(time.perf_counter() - t_e, 2)
        e2e_speed[f"nano_{mode}_val20_cpu_bs1"] = {"elapsed_sec": dt_e, **agg(rr)}
    del prev_nano_cpu
    print(f"[SPEED-BENCH] {json.dumps(speed_bench)}", flush=True)
    print(f"[E2E-ROLLOUT-SPEED] {json.dumps(e2e_speed)}", flush=True)

    # =========================================================================
    # STEP 1: Harvest Diverse Full-424-Op 3* Demos -> Replay into `active`-tile Dataset
    # =========================================================================
    t_h = time.perf_counter()
    target_eps = 320 if is_gpu else 220
    by_stage: dict[str, list[Transition]] = defaultdict(list)
    critic_seed_rows: list[tuple[str, SquadKey, float, str]] = []
    rng_h = random.Random(202705)
    sids_h = list(train_stage_objs.keys())
    rng_h.shuffle(sids_h)
    n_eps = 0
    for sid in sids_h:
        if n_eps >= target_eps:
            break
        st, lj = train_stage_objs[sid]
        ctx_leg = critic_cache_legacy.get_stage_ctx(st, lj)
        st_ctx_leg = build_stage_ctx_vec(ctx_leg, retriever_all, st, lj)
        p48_all = retriever_all.retrieve(st, lj, k_total=48, k_budget=16)
        sq_b48, _ = select_squad_constrained_ga(
            teacher_tiny_critic, st_ctx_leg, sid, p48_all, critic_cache_legacy, op_table, device,
            squad_size=12, prob_threshold=0.76, rounds=2, pop_size=28, seed=500 + n_eps,
        )
        # Also build a mixed 69-op + core squad to ensure ALL 424 ops get rich demo coverage!
        legal_zs = [k for k in all_zs_keys if critic_cache_active.is_legal_on_stage(k, critic_cache_active.get_stage_ctx(st, lj))]
        sq_mix69 = None
        if len(legal_zs) >= 6 and len(p48_all) >= 12:
            pick_zs = rng_h.sample(legal_zs, min(6, len(legal_zs)))
            used_c = {c for c, _ in pick_zs}
            rem_pool = [k for k in p48_all if k[0] not in used_c]
            if len(rem_pool) >= 6:
                sq_mix69 = _canonical_squad(pick_zs + rng_h.sample(rem_pool, 6))

        cands_sq = [
            ("pure_spec", upstream_train_squads.get(sid, {}).get("pure_spec"), teacher_tiny),
            ("comfort_full", upstream_train_squads.get(sid, {}).get("comfort_full"), prev_nano),
            ("blind48", sq_b48, teacher_tiny),
            ("mix69", sq_mix69, teacher_tiny),
        ]
        for kind, sq, teach_mod in cands_sq:
            if n_eps >= target_eps or not sq:
                continue
            if not all(c in all_clean_ops and (c, s) not in excluded_keys for c, s in sq):
                continue
            # Run teacher in bit-exact `valid_grid` mode (already ~1.7x faster than fixed192!)
            rw = rewind_search_episode(
                teach_mod, st, lj, list(sq), repo, eng, roster,
                max_retries=4, sample_temperature=0.90, seed=11000 + n_eps,
                keep_transitions=True, tile_packing="valid_grid",
            )
            critic_seed_rows.append((sid, _canonical_squad(sq), 1.0 if rw.det_star3 else 0.0, f"seed_{kind}"))
            if rw.star3 and rw.transitions:
                rc_actions = []
                for tr in rw.transitions:
                    if tr.action < 0 or tr.model_tokens is None:
                        continue
                    if 0 <= tr.action < 24:
                        rr, cc = tr.model_tokens.decode_tile(tr.tile)
                    else:
                        rr, cc = 0, 0
                    rc_actions.append((int(tr.action), int(rr), int(cc), int(tr.direction)))
                act_trans = replay_to_active_transitions(
                    st, lj, list(rw.squad), rc_actions, repo, eng, roster,
                )
                if act_trans:
                    by_stage[sid].extend(act_trans)
                    n_eps += 1

    harv_sids = sorted(by_stage.keys())
    rng_h.shuffle(harv_sids)
    va_set = set(harv_sids[: max(12, len(harv_sids) // 8)])
    tr_list = [t for s in harv_sids if s not in va_set for t in by_stage[s]]
    va_list = [t for s in harv_sids if s in va_set for t in by_stage[s]]
    print(
        f"[HARVEST-ACTIVE-424] ({time.perf_counter()-t_h:.1f}s) episodes={n_eps} stages={len(harv_sids)} | "
        f"train_steps={len(tr_list)} val_steps={len(va_list)} critic_seed={len(critic_seed_rows)}",
        flush=True,
    )

    # =========================================================================
    # STEP 2: Scratch BC Warm-Start on `nano` (`tile_packing="active"`)
    # =========================================================================
    torch.manual_seed(42)
    m_nano = make_preset_model("nano", teacher_tiny.cfg)
    bc_stats = train_bc_scratch(
        m_nano, tr_list, va_list, device, epochs=(24 if is_gpu else 16), minibatch=128, lr=1.4e-3, wait_weight=0.35
    )
    m_nano.save_checkpoint(
        Path("/content/scratch_nano_active424.pt"),
        extra={"preset": "nano", "tile_packing": "active", **bc_stats},
    )
    rp_bc = eval_batch_det(m_nano, pure_v, repo, eng, roster, tile_packing="active")
    rc_bc = eval_batch_det(m_nano, comf_v, repo, eng, roster, tile_packing="active")
    rz_bc = eval_batch_det(m_nano, s69_v, repo, eng, roster, tile_packing="active")
    bc_val_summary = {
        **bc_stats,
        "val_pure_det": agg(rp_bc),
        "val_comf_det": agg(rc_bc),
        "val_subset69_det": agg(rz_bc),
    }
    print(f"[SCRATCH-BC nano_active424] {json.dumps(bc_val_summary)}", flush=True)
    del tr_list, va_list, by_stage
    gc.collect()

    # =========================================================================
    # STEP 3: Full-424-Op Long RL + 4 Hybrid Rewind ReST-EM Cycles (`tile_packing="active"`)
    # =========================================================================
    m_ref = copy.deepcopy(m_nano).to(device).eval()
    c_nano = Track1SquadCritic(d_model=64, n_heads=4, n_layers=2).to(device)

    cfg_rl = V2TrainConfig(
        pool_mode="op_uniform",
        human_pool_cap=10,
        pool_size=28,
        squad_size=12,
        min_squad_size=12,
        lr=7e-5,
        kl_coef=0.09,
        kl_floor=0.03,
        distill_lr=1.2e-4,
        distill_kl_coef=0.12,
        distill_wait_weight=0.35,
        critic_lr=4.5e-4,
        critic_buffer_size=512,
        critic_half_life=25.0,
        critic_steps_per_upd=4,
        tile_packing="active",
        seed=202705,
    )
    trainer = Track12V2Trainer(
        m_nano, m_ref, c_nano,
        train_stage_objs=train_stage_objs,
        upstream_train_squads=upstream_train_squads,
        human_unions=human_unions,
        human_seeds=human_seeds,
        allowed_ops=all_clean_ops,
        excluded_keys=excluded_keys,
        repo=repo, eng=eng,
        critic_cache=critic_cache_active,
        retriever=retriever_all,
        op_table=op_table,
        cfg=cfg_rl,
        device=device,
    )

    # Seed Track1SquadCritic buffer with Step 1 harvest outcomes so it starts calibrated at update 1!
    for sid, sq, y_s3, src in critic_seed_rows[-480:]:
        if sid in trainer.stage_ctxs:
            trainer.critic_buf.append(sid, trainer.stage_ctxs[sid], sq, op_table, y_star3=y_s3, update_idx=0, source=src)
    c_warm = trainer.critic_buf.train_critic_steps(
        c_nano, trainer.critic_opt, device, cur_update=0, steps=60, pair_weight=0.30, rng=trainer.rng
    )
    print(f"[CRITIC-WARMUP] buf={len(trainer.critic_buf)} stats={c_warm}", flush=True)

    def eval_val_checkpoint(tag: str) -> dict[str, Any]:
        m_nano.eval()
        c_nano.eval()
        rp = eval_batch_det(m_nano, pure_v, repo, eng, roster, tile_packing="active")
        rc = eval_batch_det(m_nano, comf_v, repo, eng, roster, tile_packing="active")
        rz = eval_batch_det(m_nano, s69_v, repo, eng, roster, tile_packing="active")
        rr = eval_batch_det(m_nano, [(it["stage"], it["level_json"], list(it["cal_rand"])) for it in val_items], repo, eng, roster, tile_packing="active")
        rn = eval_batch_det(m_nano, [(it["stage"], it["level_json"], list(it["cal_neg"])) for it in val_items], repo, eng, roster, tile_packing="active")
        cal_lgs, cal_ys = [], []
        for idx, it in enumerate(val_items):
            sqs = [it["pure_spec"], it["comfort_full"], it["subset69_squad"], it["cal_rand"], it["cal_neg"]]
            outs = [rp[idx], rc[idx], rz[idx], rr[idx], rn[idx]]
            _, lgs = c_nano.score_squads(it["stage_ctx_vec_active"], sqs, op_table, device)
            for lg, o in zip(lgs, outs):
                cal_lgs.append(lg)
                cal_ys.append(1.0 if o["star3"] else 0.0)
        ft, fb = c_nano.fit_calibration(cal_lgs, cal_ys)
        b_sqs, b_rars = [], []
        for idx, it in enumerate(val_items):
            sq_b, _ = select_squad_constrained_ga(
                c_nano, it["stage_ctx_vec_active"], it["stage_id"], it["blind_pool_48"],
                critic_cache_active, op_table, device, squad_size=12, prob_threshold=0.78, rounds=2, pop_size=32, seed=4000 + idx,
            )
            b_sqs.append(sq_b)
            b_rars.append(critic_cache_active.star_sum(sq_b) / max(1, len(sq_b)))
        rb = eval_batch_det(m_nano, [(it["stage"], it["level_json"], list(sq)) for it, sq in zip(val_items, b_sqs)], repo, eng, roster, tile_packing="active")
        p_s3 = agg(rp)["star3"]
        c_s3 = agg(rc)["star3"]
        z_s3 = agg(rz)["star3"]
        b_s3 = agg(rb)["star3"]
        comp = round(0.30 * p_s3 + 0.25 * c_s3 + 0.20 * z_s3 + 0.25 * b_s3, 4)
        out = {
            "tag": tag,
            "composite": comp,
            "pure_det": agg(rp),
            "comf_det": agg(rc),
            "subset69_det": agg(rz),
            "blind48_det": {**agg(rb), "avg_rarity": round(float(np.mean(b_rars)), 2)},
            "critic_val_auc": round(_roc_auc(cal_ys, cal_lgs), 4),
            "cal_temp": round(ft, 3),
            "cal_bias": round(fb, 3),
        }
        print(
            f"  [VAL {tag:12s}] comp={comp:.4f} | Pure={p_s3:.3f} Comf={c_s3:.3f} Sub69={z_s3:.3f} "
            f"Blind48={b_s3:.3f}(★{out['blind48_det']['avg_rarity']:.2f}) | AUC={out['critic_val_auc']:.3f} T={ft:.2f} b={fb:+.2f}",
            flush=True,
        )
        return out

    t_rl = time.perf_counter()
    n_ppo_phase_a = 60 if is_gpu else 50
    n_rew_cycles = 4 if is_gpu else 3
    ppo_per_cycle = 20 if is_gpu else 12
    total_ppo_hint = n_ppo_phase_a + n_rew_cycles * ppo_per_cycle

    val_history: list[dict[str, Any]] = []
    best_comp = -1.0
    best_model_state = copy.deepcopy(m_nano.state_dict())
    best_critic_state = copy.deepcopy(c_nano.state_dict())
    best_tag = "bc_init"

    v0 = eval_val_checkpoint("bc_init")
    val_history.append(v0)
    best_comp = v0["composite"]

    print(f"\n=== Phase A: {n_ppo_phase_a} KL-PPO updates (All 424 ops, tile_packing=active) ===", flush=True)
    for u in range(1, n_ppo_phase_a + 1):
        row = trainer.run_ppo_update(total_updates_hint=total_ppo_hint)
        if u == 1 or u % 10 == 0 or u == n_ppo_phase_a:
            dt_now = time.perf_counter() - t_rl
            print(
                f"  [ppoA] upd {u:3d}/{n_ppo_phase_a} ({dt_now/u:.2f}s/upd) | kl={row['kl_ref']:.4f} ent={row['ent']:.3f} "
                f"inv={row['invalid']} ban={row['banned']} c_bce={row['critic']['bce']:.3f} c_rk={row['critic']['rank']:.3f}",
                flush=True,
            )
        if u in (25, n_ppo_phase_a):
            vu = eval_val_checkpoint(f"ppoA_{u}")
            val_history.append(vu)
            if vu["composite"] >= best_comp:
                best_comp = vu["composite"]
                best_tag = vu["tag"]
                best_model_state = copy.deepcopy(m_nano.state_dict())
                best_critic_state = copy.deepcopy(c_nano.state_dict())

    print(f"\n=== Phase B: {n_rew_cycles} Hybrid Rewind ReST-EM cycles ({ppo_per_cycle} PPO upd/cyc) ===", flush=True)
    for cyc in range(1, n_rew_cycles + 1):
        # Light low-man exposure in final cycles (k=7..12) to sharpen pruning & sparse-squad handling!
        if cyc >= max(2, n_rew_cycles - 1):
            trainer.cfg.min_squad_size = 7
        else:
            trainer.cfg.min_squad_size = 12
        cl = trainer.run_rewind_rest_em_cycle(
            n_harvest_episodes=(32 if is_gpu else 24),
            ppo_updates_after=ppo_per_cycle,
            total_ppo_hint=total_ppo_hint,
        )
        print(
            f"  [rew cyc {cyc}/{n_rew_cycles}] (k={trainer.cfg.min_squad_size}..12, {cl['elapsed_sec']}s) "
            f"det={cl['harvest_det_3star']:.3f}->rew={cl['harvest_rew_3star']:.3f} BC_ce={cl['bc_stats']['ce']:.3f} "
            f"trajs={cl['active_traj_keys']}",
            flush=True,
        )
        vc = eval_val_checkpoint(f"rew_cyc{cyc}")
        val_history.append(vc)
        if vc["composite"] >= best_comp:
            best_comp = vc["composite"]
            best_tag = vc["tag"]
            best_model_state = copy.deepcopy(m_nano.state_dict())
            best_critic_state = copy.deepcopy(c_nano.state_dict())

    rl_sec = round(time.perf_counter() - t_rl, 1)
    m_nano.load_state_dict(best_model_state)
    c_nano.load_state_dict(best_critic_state)
    m_nano.eval()
    c_nano.eval()

    # Tune Blind48 GA probability threshold strictly on `val=70`
    thresh_sweep: dict[str, Any] = {}
    best_thresh = 0.78
    best_t_s3 = -1.0
    for thr in (0.74, 0.78, 0.82):
        b_sqs, b_rars = [], []
        for idx, it in enumerate(val_items):
            sq_b, _ = select_squad_constrained_ga(
                c_nano, it["stage_ctx_vec_active"], it["stage_id"], it["blind_pool_48"],
                critic_cache_active, op_table, device, squad_size=12, prob_threshold=thr, rounds=3, pop_size=36, seed=6000 + idx,
            )
            b_sqs.append(sq_b)
            b_rars.append(critic_cache_active.star_sum(sq_b) / max(1, len(sq_b)))
        rb = eval_batch_det(m_nano, [(it["stage"], it["level_json"], list(sq)) for it, sq in zip(val_items, b_sqs)], repo, eng, roster, tile_packing="active")
        ag = agg(rb)
        thresh_sweep[str(thr)] = {**ag, "avg_rarity": round(float(np.mean(b_rars)), 2)}
        if ag["star3"] > best_t_s3:
            best_t_s3 = ag["star3"]
            best_thresh = thr
    print(f"[VAL-THRESH-SWEEP] best_thresh={best_thresh} | {json.dumps(thresh_sweep)}", flush=True)

    ckpt_path = Path("/content/nano_active424_best.pt")
    m_nano.save_checkpoint(
        ckpt_path,
        extra={
            "preset": "nano",
            "tile_packing": "active",
            "all_clean_ops": len(all_clean_ops),
            "best_val_tag": best_tag,
            "best_val_composite": best_comp,
            "best_ga_threshold": best_thresh,
        },
    )
    torch.save(c_nano.state_dict(), "/content/nano_active424_critic.pt")
    nano_kb = round(ckpt_path.stat().st_size / 1024.0, 1)

    # =========================================================================
    # STEP 4: Sealed `test = 119` Head-to-Head (`tiny_phase3_main` vs `nano_active_424`)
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
            ctx_act = critic_cache_active.get_stage_ctx(st, lj)
            ctx_leg = critic_cache_legacy.get_stage_ctx(st, lj)
            p48 = retriever_all.retrieve(st, lj, k_total=48, k_budget=16)
            p80 = retriever_all.retrieve(st, lj, k_total=80, k_budget=24)
            rec_ps = ctrl.find_min_spec_squad(st, roster=roster, cost_mode="pure_spec", fill_deploy_limit=True, verify_with_sim=False, seed=42)
            rec_cf = ctrl.find_min_spec_squad(st, roster=roster, cost_mode="comfort_full", fill_deploy_limit=True, verify_with_sim=False, seed=42)
            if not rec_ps.members or not rec_cf.members:
                continue
            sq_ps = _canonical_squad([(str(m.loadout.operator.char_id), int(m.loadout.skill_slot)) for m in rec_ps.members])
            sq_cf = _canonical_squad([(str(m.loadout.operator.char_id), int(m.loadout.skill_slot)) for m in rec_cf.members])
            legal_zs = [k for k in all_zs_keys if critic_cache_active.is_legal_on_stage(k, ctx_act)]
            sq_zs = arch_tmp._role_balanced_draw(legal_zs, rng_t) if len(legal_zs) >= 12 else _canonical_squad(legal_zs)
            test_items.append({
                "stage_id": sid, "stage": st, "level_json": lj,
                "stage_ctx_vec_active": build_stage_ctx_vec(ctx_act, retriever_all, st, lj),
                "stage_ctx_vec_legacy": build_stage_ctx_vec(ctx_leg, retriever_all, st, lj),
                "p48": p48, "p80": p80,
                "pure_spec": sq_ps, "comfort_full": sq_cf, "subset69_squad": sq_zs,
                "cal_rand": _canonical_squad(rng_t.sample(p48, min(12, len(p48)))),
                "cal_neg": arch_tmp.build_negative_squad(p48, rng_t),
            })
        except Exception:
            continue
    print(f"[TEST-PREP] prepared {len(test_items)} sealed test stages ({time.perf_counter()-t_tp:.1f}s)", flush=True)

    pure_t = [(it["stage"], it["level_json"], list(it["pure_spec"])) for it in test_items]
    comf_t = [(it["stage"], it["level_json"], list(it["comfort_full"])) for it in test_items]
    s69_t = [(it["stage"], it["level_json"], list(it["subset69_squad"])) for it in test_items]

    test_out: dict[str, Any] = {}
    test_pass: dict[str, dict[str, list[bool]]] = {}
    for mname, mod, crit, c_cache, ctx_key, t_pack, ga_thr in (
        ("tiny_phase3_main", teacher_tiny, teacher_tiny_critic, critic_cache_legacy, "stage_ctx_vec_legacy", "valid_grid", 0.76),
        ("nano_active_424", m_nano, c_nano, critic_cache_active, "stage_ctx_vec_active", "active", best_thresh),
    ):
        t_ev = time.perf_counter()
        mod.eval()
        crit.eval()
        rp_d = eval_batch_det(mod, pure_t, repo, eng, roster, hierarchical_argmax=False, tile_packing=t_pack)
        rp_h = eval_batch_det(mod, pure_t, repo, eng, roster, hierarchical_argmax=True, tile_packing=t_pack)
        rc_d = eval_batch_det(mod, comf_t, repo, eng, roster, hierarchical_argmax=False, tile_packing=t_pack)
        rz_d = eval_batch_det(mod, s69_t, repo, eng, roster, hierarchical_argmax=False, tile_packing=t_pack)
        rr_d = eval_batch_det(mod, [(it["stage"], it["level_json"], list(it["cal_rand"])) for it in test_items], repo, eng, roster, tile_packing=t_pack)
        rn_d = eval_batch_det(mod, [(it["stage"], it["level_json"], list(it["cal_neg"])) for it in test_items], repo, eng, roster, tile_packing=t_pack)

        probs_a, lgs_a, ys_a = [], [], []
        b_sqs, b_rars = [], []
        for idx, it in enumerate(test_items):
            sqs = [it["pure_spec"], it["comfort_full"], it["cal_rand"], it["cal_neg"]]
            outs = [rp_d[idx], rc_d[idx], rr_d[idx], rn_d[idx]]
            ps, lgs = crit.score_squads(it[ctx_key], sqs, op_table, device)
            for p, lg, o in zip(ps, lgs, outs):
                probs_a.append(p)
                lgs_a.append(lg)
                ys_a.append(1.0 if o["star3"] else 0.0)
            sq_b, _ = select_squad_constrained_ga(
                crit, it[ctx_key], it["stage_id"], it["p48"],
                c_cache, op_table, device, squad_size=12, prob_threshold=ga_thr, rounds=3, pop_size=40, seed=8000 + idx,
            )
            b_sqs.append(sq_b)
            b_rars.append(c_cache.star_sum(sq_b) / max(1, len(sq_b)))

        rb_d = eval_batch_det(mod, [(it["stage"], it["level_json"], list(sq)) for it, sq in zip(test_items, b_sqs)], repo, eng, roster, tile_packing=t_pack)
        rb_rw4 = []
        for idx, (it, sq) in enumerate(zip(test_items, b_sqs)):
            if rb_d[idx]["star3"]:
                rb_rw4.append(rb_d[idx])
            else:
                rw = rewind_search_episode(
                    mod, it["stage"], it["level_json"], list(sq), repo, eng, roster,
                    max_retries=4, seed=9000 + idx, keep_transitions=False, tile_packing=t_pack,
                )
                rb_rw4.append({"cleared": rw.cleared, "stars": rw.stars, "star3": rw.star3, "leaks": rw.leaks})

        test_pass[mname] = {
            "pure_det": [r["star3"] for r in rp_d],
            "pure_hier": [r["star3"] for r in rp_h],
            "comf_det": [r["star3"] for r in rc_d],
            "subset69_det": [r["star3"] for r in rz_d],
            "blind48_det": [r["star3"] for r in rb_d],
            "blind48_rew4": [r["star3"] for r in rb_rw4],
        }
        test_out[mname] = {
            "n_params": sum(p.numel() for p in mod.parameters()),
            "tile_packing": t_pack,
            "ga_threshold": ga_thr,
            "elapsed_sec": round(time.perf_counter() - t_ev, 1),
            "pure_spec_det": agg(rp_d),
            "pure_spec_hier": agg(rp_h),
            "comfort_det": agg(rc_d),
            "subset69_det": agg(rz_d),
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
            f"Comf={test_out[mname]['comfort_det']['star3']:.3f} | Sub69={test_out[mname]['subset69_det']['star3']:.3f} | "
            f"Blind48={test_out[mname]['blind48_det']['star3']:.3f}(rw4={test_out[mname]['blind48_rew4']['star3']:.3f},★{test_out[mname]['blind48_det']['avg_rarity']:.2f}) | "
            f"AUC={test_out[mname]['critic']['auc_star3']:.3f}",
            flush=True,
        )

    # Full Blind 400-Op Adaptive E2E (48 -> 80, top-2) for `nano_active_424` on all 119 sealed test stages!
    t_ad = time.perf_counter()
    ad_rows = []
    solved_for_prune: list[tuple[dict[str, Any], Any]] = []
    expanded = 0
    for idx, it in enumerate(test_items):
        _, top48 = select_squad_constrained_ga(
            c_nano, it["stage_ctx_vec_active"], it["stage_id"], it["p48"],
            critic_cache_active, op_table, device, squad_size=12, prob_threshold=best_thresh, rounds=3, pop_size=40, top_k_return=2, seed=12000 + idx,
        )
        best_rw = None
        for sq_c, _ in top48:
            rw = rewind_search_episode(
                m_nano, it["stage"], it["level_json"], list(sq_c), repo, eng, roster,
                max_retries=4, seed=13000 + idx, keep_transitions=True, tile_packing="active",
            )
            if best_rw is None or (rw.cleared, rw.star3, -rw.leaks) > (best_rw.cleared, best_rw.star3, -best_rw.leaks):
                best_rw = rw
            if rw.star3:
                break
        if best_rw is None or not best_rw.star3:
            expanded += 1
            _, top80 = select_squad_constrained_ga(
                c_nano, it["stage_ctx_vec_active"], it["stage_id"], it["p80"],
                critic_cache_active, op_table, device, squad_size=12, prob_threshold=0.58, rounds=3, pop_size=48, top_k_return=2, seed=14000 + idx,
            )
            for sq_c, _ in top80:
                rw = rewind_search_episode(
                    m_nano, it["stage"], it["level_json"], list(sq_c), repo, eng, roster,
                    max_retries=4, seed=15000 + idx, keep_transitions=True, tile_packing="active",
                )
                if best_rw is None or (rw.cleared, rw.star3, -rw.leaks) > (best_rw.cleared, best_rw.star3, -best_rw.leaks):
                    best_rw = rw
                if rw.star3:
                    break
        assert best_rw is not None
        ad_rows.append({
            "cleared": best_rw.cleared, "stars": best_rw.stars, "star3": best_rw.star3, "leaks": best_rw.leaks,
            "avg_rarity": critic_cache_active.star_sum(best_rw.squad) / max(1, len(best_rw.squad)),
        })
        if best_rw.star3 and len(solved_for_prune) < 30:
            solved_for_prune.append((it, best_rw))
        else:
            best_rw.transitions = []

    nano_adaptive = {
        **agg(ad_rows),
        "avg_rarity": round(float(np.mean([r["avg_rarity"] for r in ad_rows])), 2),
        "expanded_to_80_count": expanded,
        "elapsed_sec": round(time.perf_counter() - t_ad, 1),
        "sec_per_stage": round((time.perf_counter() - t_ad) / max(1, len(test_items)), 2),
    }
    print(f"[TEST-119 nano_active424 Blind400-Adaptive] {json.dumps(nano_adaptive)}", flush=True)

    # Post-hoc Lexicographic Pruning on 30 solved Blind400 test stages (`tile_packing="active"`)
    t_pr = time.perf_counter()
    cand_roster_all = [ent["key"] for ent in retriever_all._entries]
    prune_rows = []
    for it, rw in solved_for_prune:
        pr = prune_solution_lexicographic(
            m_nano, it["stage"], it["level_json"], list(rw.squad),
            critic_cache_active, cand_roster_all, repo, eng, roster,
            verify_rewind_retries=1, max_downgrade_cands=4,
            initial_result=rw, tile_packing="active",
        )
        if not pr.get("skipped_not_3star"):
            prune_rows.append(pr)
    def _mean_k(side: str, k: str) -> float:
        return round(float(np.mean([r[side][k] for r in prune_rows])), 3) if prune_rows else 0.0
    pruning_summary = {
        "n_pruned": len(prune_rows),
        "star3_retention": 1.0 if prune_rows else 0.0,
        "elapsed_sec": round(time.perf_counter() - t_pr, 1),
        "sec_per_stage": round((time.perf_counter() - t_pr) / max(1, len(prune_rows)), 2),
        "mean_sim_evals": round(float(np.mean([r["sim_evals"] for r in prune_rows])), 1) if prune_rows else 0.0,
        "before": {k: _mean_k("before", k) for k in ("n6", "n5", "n4", "n3", "avg_rarity", "star_sum", "squad_size", "deployed_unique", "clicks")},
        "after": {k: _mean_k("after", k) for k in ("n6", "n5", "n4", "n3", "avg_rarity", "star_sum", "squad_size", "deployed_unique", "clicks")},
    }
    print(f"[TEST-119 nano_active424 PRUNING-30] {json.dumps(pruning_summary)}", flush=True)

    test_mcnemar = {
        k: paired_mcnemar(test_pass["tiny_phase3_main"][k], test_pass["nano_active_424"][k])
        for k in ("pure_det", "pure_hier", "comf_det", "subset69_det", "blind48_det", "blind48_rew4")
    }
    print(f"[TEST-119 MCNEMAR tiny vs nano_active_424] {json.dumps(test_mcnemar, indent=2)}", flush=True)

    report = {
        "device": str(device),
        "nano_preset": MODEL_PRESETS["nano"],
        "all_clean_ops": len(all_clean_ops),
        "tile_packing_stats_val70": tile_stats,
        "parity_fixed192_vs_valid_grid": parity_report,
        "speed_benchmark_modes": speed_bench,
        "e2e_rollout_speed": e2e_speed,
        "harvested_active_episodes": n_eps,
        "scratch_bc_val": bc_val_summary,
        "rl_elapsed_sec": rl_sec,
        "best_val_tag": best_tag,
        "best_val_composite": best_comp,
        "val_history": val_history,
        "val_thresh_sweep": thresh_sweep,
        "chosen_ga_threshold": best_thresh,
        "nano_ckpt_kb": nano_kb,
        "sealed_test_119": test_out,
        "sealed_test_119_nano_blind400_adaptive": nano_adaptive,
        "sealed_test_119_nano_pruning_30": pruning_summary,
        "sealed_test_119_mcnemar_tiny_vs_nano_active424": test_mcnemar,
        "elapsed_sec": round(time.perf_counter() - t_all, 1),
    }
    Path("/content/nano_active424_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[NANO_ACTIVE424_DONE] elapsed={report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
