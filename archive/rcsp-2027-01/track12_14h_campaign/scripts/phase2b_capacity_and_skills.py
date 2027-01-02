"""Phase 2B Controlled Ablation 3: Model Capacity (tiny d=48 vs small d=64 vs large d=96)
& Enriched Skill Features (duration, burst_ratio, max_targets, cc/arts/sp_type).

Protocol (Claude's Experiment #6):
  1. Harvest ~160 verified 3* trajectories on training stages (strictly excluding val/test & zero_shot_ops)
     across pure_spec, comfort_full, and co-evolution squads using the best Phase 2A teacher + hybrid rewind.
  2. Deterministically replay EVERY harvested 3* action timeline TWICE to build two 100%-action-identical
     supervision datasets:
       - `ds_std` (standard 24+20 features)
       - `ds_enrich` (populating unused dyn cols 4, 8, 10, 11 with duration, burst_ratio, max_targets, cc/arts/sp_type)
  3. Split datasets 90% train / 10% held-out-stage val CE, and train 5 models from scratch + 2 warm-starts:
       - `scratch_tiny_std`    (d=48, L=2, ~85K,  std)
       - `scratch_small_std`   (d=64, L=2, ~150K, std)
       - `scratch_large_std`   (d=96, L=3, ~430K, std)
       - `scratch_tiny_enrich` (d=48, L=2, ~85K,  enriched)
       - `scratch_small_enrich`(d=64, L=2, ~150K, enriched)
       - `warm_tiny_std`       (from ppo@425, std + KL anchor)
       - `warm_tiny_enrich`    (from ppo@425, enriched + KL anchor)
  4. Evaluate ALL models on leak-free val=70 (`pure_spec` 74% manual skills, `comfort_full`, `zero_shot_ops`)
     with paired McNemar exact p-values!
"""

from __future__ import annotations

import copy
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

import importlib

os.chdir("/content/Stonefish")
sys.path.insert(0, "/content/Stonefish")
for _mod in [k for k in list(sys.modules.keys()) if k == "src" or k.startswith("src.")]:
    del sys.modules[_mod]
importlib.invalidate_caches()

from src.core.roster import UserRoster
from src.ml.active_learner import ActiveLearningController
from src.ml.rcsp.bc_rest_em import _k3_kl
from src.ml.rcsp.coevolution import EvolutionarySquadArchive, SquadKey, StageT0CriticCache, _canonical_squad
from src.ml.rcsp.pool_and_eval import StageOpRetriever, paired_mcnemar
from src.ml.rcsp.rewind_prune import build_tactical_env_and_builder, rewind_search_episode
from src.ml.rcsp.rewind_trainer import chunked_ref_logprobs, collect_rollout_batched
from src.ml.rcsp.rl_v2 import Transition, V2Config, _collate_tile_aware_batch, transitions_to_arrays
from src.ml.rcsp.tile_observation import GRID_H, GRID_W, dispatch_tile_aware_action
from src.ml.rl_model import MODEL_PRESETS, TacticalTransformer, TransformerConfig
from src.ml.rl_train import infer_num_allies
from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.stage import StageRepository


def _replay_collect_tokens(
    stage: Any,
    level_json: dict[str, Any],
    squad: list[tuple[str, int]],
    actions: list[tuple[int, int, int]],
    repo: StageRepository,
    eng: LoadoutSimilarityEngine,
    roster: UserRoster,
    *,
    enrich_skill_features: bool,
    max_units: int = 24,
    dt: float = 0.20,
) -> list[Transition] | None:
    """Deterministically replay a verified 3* action timeline and capture exact TileAwareTokens."""
    built = build_tactical_env_and_builder(
        stage, level_json, squad, repo, eng, roster, dt=dt, ticks_per_step=1,
        max_units=max_units, enrich_skill_features=enrich_skill_features,
    )
    if built is None:
        return None
    env, builder, aligned = built
    builder.reset()
    obs, mask = env.reset()
    cfg = V2Config(
        updates=1, envs=1, steps_per_env=len(actions) + 5, squad_size=len(aligned),
        max_units=max_units, dt=dt, ticks_per_step=1, max_ticks=300,
        event_mode=True, shaping=False, tile_aware=True,
    )
    trans: list[Transition] = []
    done = False
    for act, tile_idx, direction in actions:
        if done or env.raw.is_done():
            break
        k = infer_num_allies(obs)
        cur_t = float(env.raw.current_time())
        ready = env.deploy_ready_mask()
        tleg = [env.legal_deploy_tile_mask(u) for u in range(min(k, builder.n_hints))]
        tokens = builder.build(
            obs, mask, deploy_ready_mask=ready, legal_deploy_tile_masks=tleg, current_time=cur_t
        )
        # Validate action legality
        if not bool(tokens.action_mask[act]):
            return None
        if act < max_units:
            if not bool(tokens.tile_action_mask[act, tile_idx]) or not bool(tokens.direction_action_mask[act, tile_idx, direction]):
                return None
            pf = tokens.pair_features_for(act).clone()
            df = tokens.direction_features_for(act, tile_idx).clone()
        else:
            pf = torch.zeros((tokens.pair_feats.size(1), tokens.pair_feats.size(2)), dtype=torch.float32)
            df = torch.zeros((4, tokens.dir_feats.size(3)), dtype=torch.float32)

        obs2, _r, done, mask2, dt_sec, ok = dispatch_tile_aware_action(
            env, act, tile_idx, direction, policy_units=max_units, native_units=tokens.native_units,
            event_mode=True, max_ticks=300, event_mask=cfg.event_mask, dt=dt,
        )
        if act < max_units:
            if not ok:
                return None
            rw, cl = divmod(tile_idx, GRID_W)
            builder.record_deploy(act, rw, cl, direction, float(env.raw.current_time()))
        trans.append(
            Transition(
                obs=list(obs), mask=list(mask), action=act, tile=tile_idx, direction=direction,
                logprob=0.0, value=0.0, reward=0.0, done=bool(done), star3=1.0, env_id=0,
                dt_sec=float(dt_sec), model_tokens=tokens, tile_pair_feats=pf, dir_feats=df,
                deploy_valid=True,
            )
        )
        obs, mask = obs2, mask2
    res = env.raw.result()
    if not (env.raw.is_done() and res.cleared and int(res.stars) >= 3):
        return None
    return trans


def _eval_batch_det(
    model: TacticalTransformer,
    items: list[tuple[Any, dict[str, Any], list[tuple[str, int]]]],
    repo: StageRepository,
    eng: LoadoutSimilarityEngine,
    roster: UserRoster,
    *,
    enrich_skill_features: bool,
    batch_size: int = 14,
) -> list[dict[str, Any]]:
    model.eval()
    out: list[dict[str, Any]] = []
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        envs, vmask = [], []
        for st, lj, sq in chunk:
            built = build_tactical_env_and_builder(
                st, lj, sq, repo, eng, roster, dt=0.20, ticks_per_step=1, max_units=24,
                enrich_skill_features=enrich_skill_features,
            )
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
            collect_rollout_batched(model, envs, cfg, deterministic=True)
        ei = 0
        for ok in vmask:
            if not ok:
                out.append({"cleared": False, "stars": 0, "star3": False, "leaks": 99})
            else:
                raw = envs[ei].raw
                ei += 1
                res = raw.result()
                done = bool(raw.is_done())
                clr = bool(done and res.cleared)
                stars = int(res.stars) if done else 0
                out.append({"cleared": clr, "stars": stars, "star3": bool(clr and stars >= 3), "leaks": int(res.leaked_count)})
    return out


def _train_bc_model(
    model: TacticalTransformer,
    tr_batch: dict[str, torch.Tensor],
    va_batch: dict[str, torch.Tensor],
    device: torch.device,
    *,
    epochs: int,
    lr: float,
    minibatch: int = 128,
    wait_weight: float = 0.40,
    ref_model: TacticalTransformer | None = None,
    kl_coef: float = 0.0,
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
    ref_lp = chunked_ref_logprobs(ref_model.to(device).eval(), tr_dev, chunk_size=256) if (ref_model is not None and kl_coef > 0.0) else None

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.1)

    best_va_ce = 1e9
    best_state = copy.deepcopy(model.state_dict())
    last_tr_ce = 0.0
    for _ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        tr_loss_sum = 0.0
        n_mb = 0
        for s in range(0, n_tr, minibatch):
            mb = perm[s : s + minibatch]
            sub = {k: v[mb] for k, v in tr_dev.items()}
            lp, _ent, _val = model.evaluate_actions(sub)
            w = tr_w[mb]
            ce = -(lp * w).sum() / w.sum().clamp_min(1.0)
            loss = ce
            if ref_lp is not None:
                loss = loss + kl_coef * _k3_kl(ref_lp[mb], lp)
            if not torch.isfinite(loss):
                continue
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss_sum += float(ce.item())
            n_mb += 1
        sched.step()
        last_tr_ce = tr_loss_sum / max(1, n_mb)

        # Eval val CE
        model.eval()
        va_ce_num = 0.0
        va_w_den = 0.0
        with torch.inference_mode():
            for s in range(0, n_va, 256):
                e = min(n_va, s + 256)
                sub = {k: v[s:e] for k, v in va_dev.items()}
                lp, _, _ = model.evaluate_actions(sub)
                w = va_w[s:e]
                va_ce_num += float((-(lp * w)).sum().item())
                va_w_den += float(w.sum().item())
        va_ce = va_ce_num / max(1e-6, va_w_den)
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


def main() -> None:
    t_all = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[PHASE2B] device={device}", flush=True)

    with zipfile.ZipFile("/content/data_bundle.zip") as z:
        splits = json.loads(z.read("eval_splits.json"))
    zs_blob = json.loads(Path("/content/zero_shot_split.json").read_text(encoding="utf-8"))
    train_ops = frozenset(zs_blob["train_ops"])
    zero_shot_ops = frozenset(zs_blob["zero_shot_ops"])
    excluded_keys = frozenset((str(c), int(s)) for c, s in zs_blob["excluded_error_keys"])
    all_clean_ops = train_ops | zero_shot_ops

    repo = StageRepository()
    eng = LoadoutSimilarityEngine.from_artifacts()
    roster = UserRoster()
    ctrl = ActiveLearningController(eng, repo)
    critic_cache = StageT0CriticCache(eng, max_units=24)
    retriever_all = StageOpRetriever(eng, critic_cache, allowed_ops=all_clean_ops, excluded_keys=excluded_keys)

    # Pick strongest available teacher from Phase 2 Ablation 2 (or ppo@425 fallback)
    teacher_path = Path("records/tactical_transformer.pt")
    if Path("/content/phase2_abl2_report.json").exists():
        p2 = json.loads(Path("/content/phase2_abl2_report.json").read_text())
        s_rew = p2["exp2a_rewind_rest_em"]["composite_score"]
        s_ppo = p2["exp2b_pure_ppo_matched"]["composite_score"]
        if s_rew >= s_ppo and Path("/content/exp2a_rewind_best.pt").exists():
            teacher_path = Path("/content/exp2a_rewind_best.pt")
        elif Path("/content/exp2b_pure_ppo.pt").exists():
            teacher_path = Path("/content/exp2b_pure_ppo.pt")
    teacher, _ = TacticalTransformer.load_checkpoint(teacher_path)
    teacher.to(device).eval()
    base_model, base_extra = TacticalTransformer.load_checkpoint(Path("records/tactical_transformer.pt"))
    print(f"[PHASE2B] teacher={teacher_path}", flush=True)

    # 1) Harvest verified 3* trajectories on training stages across pure_spec & comfort_full (zero val/test/zero-shot ops!)
    is_gpu = torch.cuda.is_available()
    target_harv = 160 if is_gpu else 110
    scratch_epochs = 18 if is_gpu else 10
    warm_epochs = 8 if is_gpu else 5
    cached_up = json.loads(Path("/content/train_upstream_cache.json").read_text())
    t0 = time.perf_counter()
    std_by_stage: dict[str, list[Transition]] = defaultdict(list)
    enr_by_stage: dict[str, list[Transition]] = defaultdict(list)
    n_harvested_ep = 0
    rng = random.Random(2027)
    train_sids = list(cached_up.keys())
    rng.shuffle(train_sids)

    for sid in train_sids:
        if n_harvested_ep >= target_harv:
            break
        try:
            st = repo.load_stage(sid)
            lj = repo.load_level_json_for_stage(st.stage_id)
            if lj is None:
                continue
        except Exception:
            continue
        for mode in ("pure_spec", "comfort_full"):
            if n_harvested_ep >= target_harv:
                break
            sq_raw = cached_up[sid].get(mode)
            if not sq_raw:
                continue
            sq = [(str(c), int(s)) for c, s in sq_raw]
            if not all(c in train_ops and (c, s) not in excluded_keys for c, s in sq):
                continue
            rw = rewind_search_episode(
                teacher, st, lj, sq, repo, eng, roster,
                max_retries=4, sample_temperature=0.90, seed=5000 + n_harvested_ep,
                keep_transitions=True,
            )
            if not rw.star3 or not rw.transitions:
                continue
            actions = [(int(t.action), int(t.tile), int(t.direction)) for t in rw.transitions if t.action >= 0]
            tr_std = _replay_collect_tokens(st, lj, list(rw.squad), actions, repo, eng, roster, enrich_skill_features=False)
            tr_enr = _replay_collect_tokens(st, lj, list(rw.squad), actions, repo, eng, roster, enrich_skill_features=True)
            if tr_std and tr_enr and len(tr_std) == len(tr_enr):
                std_by_stage[sid].extend(tr_std)
                enr_by_stage[sid].extend(tr_enr)
                n_harvested_ep += 1

    harv_sids = sorted(std_by_stage.keys())
    rng.shuffle(harv_sids)
    n_va_st = max(8, len(harv_sids) // 8)
    va_sids = set(harv_sids[:n_va_st])
    tr_std_list = [t for s in harv_sids if s not in va_sids for t in std_by_stage[s]]
    va_std_list = [t for s in harv_sids if s in va_sids for t in std_by_stage[s]]
    tr_enr_list = [t for s in harv_sids if s not in va_sids for t in enr_by_stage[s]]
    va_enr_list = [t for s in harv_sids if s in va_sids for t in enr_by_stage[s]]

    tr_std_b = _collate_tile_aware_batch(transitions_to_arrays(tr_std_list))
    va_std_b = _collate_tile_aware_batch(transitions_to_arrays(va_std_list))
    tr_enr_b = _collate_tile_aware_batch(transitions_to_arrays(tr_enr_list))
    va_enr_b = _collate_tile_aware_batch(transitions_to_arrays(va_enr_list))
    print(
        f"[PHASE2B-HARVEST] ({time.perf_counter()-t0:.1f}s) episodes={n_harvested_ep} stages={len(harv_sids)} | "
        f"train_steps={len(tr_std_list)} val_steps={len(va_std_list)}",
        flush=True,
    )

    # 2) Prepare leak-free val=70 benchmark (pure_spec, comfort_full, zero_shot_ops)
    arch_tmp = EvolutionarySquadArchive(critic_cache, squad_size=12, elite_cap=4)
    rng_v = random.Random(2027)
    zs_keys = []
    zs_seen = set()
    for ent in retriever_all._entries:
        if ent["char_id"] in zero_shot_ops and ent["char_id"] not in zs_seen:
            zs_seen.add(ent["char_id"])
            zs_keys.append(ent["key"])

    val_pure, val_comf, val_zs = [], [], []
    val_up_raw = json.loads(Path("/content/val_upstream_cache.json").read_text()) if Path("/content/val_upstream_cache.json").exists() else {}
    for sid in splits["val_stages"]:
        try:
            st = repo.load_stage(sid)
            rows, cols = len(st.tile_grid), len(st.tile_grid[0])
            if not (0 < rows <= GRID_H and 0 < cols <= GRID_W):
                continue
            lj = repo.load_level_json_for_stage(st.stage_id)
            if lj is None:
                continue
            ctx = critic_cache.get_stage_ctx(st, lj)
            if sid in val_up_raw and "pure_spec" in val_up_raw[sid] and "comfort_full" in val_up_raw[sid]:
                sq_ps = [(str(c), int(s)) for c, s in val_up_raw[sid]["pure_spec"]]
                sq_cf = [(str(c), int(s)) for c, s in val_up_raw[sid]["comfort_full"]]
            else:
                rec_ps = ctrl.find_min_spec_squad(st, roster=roster, cost_mode="pure_spec", fill_deploy_limit=True, verify_with_sim=False, seed=42)
                rec_cf = ctrl.find_min_spec_squad(st, roster=roster, cost_mode="comfort_full", fill_deploy_limit=True, verify_with_sim=False, seed=42)
                if not rec_ps.members or not rec_cf.members:
                    continue
                sq_ps = list(_canonical_squad([(str(m.loadout.operator.char_id), int(m.loadout.skill_slot)) for m in rec_ps.members]))
                sq_cf = list(_canonical_squad([(str(m.loadout.operator.char_id), int(m.loadout.skill_slot)) for m in rec_cf.members]))
            legal_zs = [k for k in zs_keys if critic_cache.is_legal_on_stage(k, ctx)]
            sq_zs = list(arch_tmp._role_balanced_draw(legal_zs, rng_v) if len(legal_zs) >= 12 else _canonical_squad(legal_zs))
            val_pure.append((st, lj, sq_ps))
            val_comf.append((st, lj, sq_cf))
            val_zs.append((st, lj, sq_zs))
        except Exception:
            continue
    print(f"[PHASE2B-VAL] prepared {len(val_pure)} val stages", flush=True)

    # 3) Run the 7 controlled capacity & skill-feature models!
    def _make_model(preset: str) -> TacticalTransformer:
        p = MODEL_PRESETS[preset]
        cfg_m = TransformerConfig(
            d_model=p["d_model"], n_heads=p["n_heads"], n_layers=p["n_layers"], dim_ff=p["dim_ff"],
            arch=base_model.cfg.arch, ffn_type=base_model.cfg.ffn_type,
            joint_unit_tile=base_model.cfg.joint_unit_tile,
            use_grid_cnn=base_model.cfg.use_grid_cnn,
            use_lanes=base_model.cfg.use_lanes,
        )
        return TacticalTransformer(cfg_m)

    runs = [
        ("scratch_tiny_std", "tiny", False, False),
        ("scratch_small_std", "small", False, False),
        ("scratch_large_std", "large", False, False),
        ("scratch_tiny_enrich", "tiny", True, False),
        ("scratch_small_enrich", "small", True, False),
        ("warm_tiny_std", "tiny", False, True),
        ("warm_tiny_enrich", "tiny", True, True),
    ]
    results: dict[str, Any] = {}
    pass_map: dict[str, dict[str, list[bool]]] = {}

    for rname, preset, enrich, is_warm in runs:
        torch.manual_seed(42)
        if is_warm:
            m = copy.deepcopy(base_model)
            tr_stats = _train_bc_model(
                m, tr_enr_b if enrich else tr_std_b, va_enr_b if enrich else va_std_b, device,
                epochs=warm_epochs, lr=1.5e-4, ref_model=base_model, kl_coef=0.10,
            )
        else:
            m = _make_model(preset)
            tr_stats = _train_bc_model(
                m, tr_enr_b if enrich else tr_std_b, va_enr_b if enrich else va_std_b, device,
                epochs=scratch_epochs, lr=1.0e-3,
            )
        rp = _eval_batch_det(m, val_pure, repo, eng, roster, enrich_skill_features=enrich)
        rc = _eval_batch_det(m, val_comf, repo, eng, roster, enrich_skill_features=enrich)
        rz = _eval_batch_det(m, val_zs, repo, eng, roster, enrich_skill_features=enrich)
        p_s3 = round(float(np.mean([x["star3"] for x in rp])), 4)
        c_s3 = round(float(np.mean([x["star3"] for x in rc])), 4)
        z_s3 = round(float(np.mean([x["star3"] for x in rz])), 4)
        pass_map[rname] = {
            "pure": [x["star3"] for x in rp],
            "comf": [x["star3"] for x in rc],
            "zs": [x["star3"] for x in rz],
        }
        results[rname] = {
            "preset": preset,
            "enrich_skill_features": enrich,
            "warm_start": is_warm,
            **tr_stats,
            "pure_spec_star3": p_s3,
            "comfort_star3": c_s3,
            "zero_shot_star3": z_s3,
            "mean_star3": round((p_s3 + c_s3 + z_s3) / 3.0, 4),
        }
        print(
            f"[PHASE2B {rname:20s}] params={tr_stats['n_params']:6d} trCE={tr_stats['train_ce']:.3f} vaCE={tr_stats['best_val_ce']:.3f} | "
            f"Pure={p_s3:.3f} Comf={c_s3:.3f} ZS={z_s3:.3f} ({tr_stats['train_sec']}s)",
            flush=True,
        )
        if rname in ("scratch_small_enrich", "scratch_large_std", "warm_tiny_enrich"):
            m.save_checkpoint(Path(f"/content/phase2b_{rname}.pt"), extra=results[rname])

    mcn = {
        "scratch_tiny_vs_large_pure": paired_mcnemar(pass_map["scratch_tiny_std"]["pure"], pass_map["scratch_large_std"]["pure"]),
        "scratch_tiny_vs_small_pure": paired_mcnemar(pass_map["scratch_tiny_std"]["pure"], pass_map["scratch_small_std"]["pure"]),
        "scratch_tiny_std_vs_enrich_pure": paired_mcnemar(pass_map["scratch_tiny_std"]["pure"], pass_map["scratch_tiny_enrich"]["pure"]),
        "scratch_tiny_std_vs_enrich_zs": paired_mcnemar(pass_map["scratch_tiny_std"]["zs"], pass_map["scratch_tiny_enrich"]["zs"]),
        "warm_std_vs_enrich_pure": paired_mcnemar(pass_map["warm_tiny_std"]["pure"], pass_map["warm_tiny_enrich"]["pure"]),
        "warm_std_vs_enrich_zs": paired_mcnemar(pass_map["warm_tiny_std"]["zs"], pass_map["warm_tiny_enrich"]["zs"]),
    }
    report = {
        "teacher": str(teacher_path),
        "harvested_episodes": n_harvested_ep,
        "train_steps": len(tr_std_list),
        "val_steps": len(va_std_list),
        "n_val_stages": len(val_pure),
        "models": results,
        "mcnemar": mcn,
        "elapsed_sec": round(time.perf_counter() - t_all, 1),
    }
    Path("/content/phase2b_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[PHASE2B_DONE] elapsed={report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
