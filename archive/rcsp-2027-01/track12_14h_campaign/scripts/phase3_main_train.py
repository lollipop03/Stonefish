"""Phase 3 Main Training, Skill-Feature Warm A/B, 400->48 Learned StageOpScorer,
Low-Squad (K=5..12) Adaptation, and Autoregressive Pointer Draft.

Integrates every verified discovery from Phase 0 & Phase 2:
  - Phase 0: Hybrid Rewind + Opening Reset, Post-Hoc Lexicographic Pruning, fixed Retriever keys.
  - Ablation 1: Decoupled Track1SquadCritic (FIFO-512 + pairwise ranking + L2-regularized Platt) + 4-source mix.
  - Ablation 2: Combined strength of `exp2b_pure_ppo` (71.4% Blind48) + Hybrid Rewind ReST-EM (87.1% Comfort, 0.806 Critic AUC).
  - Phase 2B: `tiny (d=48, 89K)` beat `small (d=64, 154K)` (+10%p PureSpec, +5.7%p Comfort) AND Filtered BC on
    hybrid-rewind 3* trajectories lifted PureSpec det to 54.3%!

Stages:
  1. Train Learned `StageOpScorer` (400 -> 48) strictly on training-stage verified 3* squads + clean train human seeds.
  2. Harvest ~75 verified 3* trajectories (pure_spec + comfort_full + coev) via hybrid rewind from `exp2b_pure_ppo`,
     run fast 1-to-1 Warm-Start Skill-Feature A/B (`warm_std` vs `warm_enrich`) on val=70, and keep the winner!
  3. Run Phase 3.1 (K=12 KL-PPO + Critic refinement) & Phase 3.2 (K=5..12 Low-Squad Adaptation + Critic refinement).
  4. Fit L2-regularized Platt calibration on `Track1SquadCritic` using val=70 (test=119 stays 100% sealed!).
  5. Distill `AutoregressiveDraftPolicy` (48 -> 12) from all training verified 3* squads & compare R1/R2/R3 on val=70!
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
from src.ml.rcsp.coevolution import (
    EvolutionarySquadArchive,
    SquadKey,
    StageT0CriticCache,
    _canonical_squad,
)
from src.ml.rcsp.pool_and_eval import StageOpRetriever, candidate_recall_at_k, paired_mcnemar
from src.ml.rcsp.rewind_prune import build_tactical_env_and_builder, rewind_search_episode
from src.ml.rcsp.rewind_trainer import (
    Track12V2Trainer,
    V2TrainConfig,
    distill_filtered_bc_step,
)
from src.ml.rcsp.rl_v2 import Transition, V2Config
from src.ml.rcsp.tile_observation import GRID_W, dispatch_tile_aware_action
from src.ml.rcsp.track1_models import (
    AutoregressiveDraftPolicy,
    OpFeatureTable,
    StageOpScorer,
    Track1SquadCritic,
    build_stage_ctx_vec,
    select_squad_constrained_ga,
)
from src.ml.rl_model import TacticalTransformer
from src.ml.rl_train import infer_num_allies
from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.stage import StageRepository

from phase2_abl1 import agg, composite_score, eval_batch_det, evaluate_val  # type: ignore
from phase3_track1_scorer_draft import train_autoregressive_draft, train_stage_op_scorer  # type: ignore


def _replay_tokens(
    stage: Any,
    level_json: dict[str, Any],
    squad: list[tuple[str, int]],
    actions: list[tuple[int, int, int]],
    repo: StageRepository,
    eng: LoadoutSimilarityEngine,
    roster: UserRoster,
    *,
    enrich_skill_features: bool,
) -> list[Transition] | None:
    built = build_tactical_env_and_builder(
        stage, level_json, squad, repo, eng, roster, dt=0.20, ticks_per_step=1,
        max_units=24, enrich_skill_features=enrich_skill_features,
    )
    if built is None:
        return None
    env, builder, aligned = built
    builder.reset()
    obs, mask = env.reset()
    cfg = V2Config(
        updates=1, envs=1, steps_per_env=len(actions) + 5, squad_size=len(aligned),
        max_units=24, dt=0.20, ticks_per_step=1, max_ticks=300,
        event_mode=True, shaping=False, tile_aware=True,
    )
    trans: list[Transition] = []
    done = False
    for act, tile_idx, direction in actions:
        if done or env.raw.is_done():
            break
        k = infer_num_allies(obs)
        ready = env.deploy_ready_mask()
        tleg = [env.legal_deploy_tile_mask(u) for u in range(min(k, builder.n_hints))]
        tokens = builder.build(
            obs, mask, deploy_ready_mask=ready, legal_deploy_tile_masks=tleg, current_time=float(env.raw.current_time())
        )
        if not bool(tokens.action_mask[act]):
            return None
        if act < 24:
            if not bool(tokens.tile_action_mask[act, tile_idx]) or not bool(tokens.direction_action_mask[act, tile_idx, direction]):
                return None
            pf = tokens.pair_features_for(act).clone()
            df = tokens.direction_features_for(act, tile_idx).clone()
        else:
            pf = torch.zeros((tokens.pair_feats.size(1), tokens.pair_feats.size(2)), dtype=torch.float32)
            df = torch.zeros((4, tokens.dir_feats.size(3)), dtype=torch.float32)
        obs2, _r, done, mask2, dt_sec, ok = dispatch_tile_aware_action(
            env, act, tile_idx, direction, policy_units=24, native_units=tokens.native_units,
            event_mode=True, max_ticks=300, event_mask=cfg.event_mask, dt=0.20,
        )
        if act < 24:
            if not ok:
                return None
            rw, cl = divmod(tile_idx, GRID_W)
            builder.record_deploy(act, rw, cl, direction, float(env.raw.current_time()))
        trans.append(
            Transition(
                obs=list(obs), mask=list(mask), action=act, tile=tile_idx, direction=direction,
                logprob=0.0, value=0.0, reward=0.0, done=bool(done), star3=1.0, env_id=0,
                dt_sec=float(dt_sec), model_tokens=tokens, tile_pair_feats=pf, dir_feats=df, deploy_valid=True,
            )
        )
        obs, mask = obs2, mask2
    res = env.raw.result()
    return trans if (env.raw.is_done() and res.cleared and int(res.stars) >= 3) else None


def main() -> None:
    t_all = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_gpu = torch.cuda.is_available()
    print(f"[PHASE3] device={device} (is_gpu={is_gpu})", flush=True)

    abl1 = json.loads(Path("/content/phase2_abl1_report.json").read_text())
    abl2 = json.loads(Path("/content/phase2_abl2_report.json").read_text())
    win_pool_mode = abl1.get("winner_pool_mode", "legacy")
    win_hcap = int(abl1.get("winner_human_pool_cap", 14))

    init_name = "exp2b_pure_ppo"
    init_score = float(abl2["exp2b_pure_ppo_matched"]["composite_score"])
    init_ckpt = Path("/content/exp2b_pure_ppo.pt")
    init_critic_ckpt = Path("/content/exp2b_pure_ppo_critic.pt")
    print(f"[PHASE3-INIT] {init_name} (val_score={init_score:.4f}) | pool={win_pool_mode}(hu={win_hcap})", flush=True)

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
    critic_cache = StageT0CriticCache(eng, max_units=24)
    retriever_all = StageOpRetriever(eng, critic_cache, allowed_ops=all_clean_ops, excluded_keys=excluded_keys)
    retriever_train = StageOpRetriever(eng, critic_cache, allowed_ops=train_ops, excluded_keys=excluded_keys)
    op_table = OpFeatureTable(retriever_all, critic_cache)

    val_raw = json.loads(Path("/content/val_upstream_cache.json").read_text())
    tr_raw = json.loads(Path("/content/train_upstream_cache.json").read_text())

    # Load 220 training stages
    train_stage_objs: dict[str, tuple[Any, dict[str, Any]]] = {}
    upstream_train_squads: dict[str, dict[str, SquadKey]] = {}
    train_stage_profs: dict[str, torch.Tensor] = {}
    train_stage_ctxs: dict[str, Any] = {}
    train_stage_ctx_vecs: dict[str, torch.Tensor] = {}
    for sid in tr_raw:
        try:
            st = repo.load_stage(sid)
            lj = repo.load_level_json_for_stage(st.stage_id)
            if lj is None:
                continue
            train_stage_objs[sid] = (st, lj)
            upstream_train_squads[sid] = {
                k: _canonical_squad([(str(c), int(s)) for c, s in v]) for k, v in tr_raw[sid].items()
            }
            ctx = critic_cache.get_stage_ctx(st, lj)
            train_stage_ctxs[sid] = ctx
            train_stage_profs[sid] = retriever_train.stage_feature_vec(retriever_train.get_stage_profile(st, lj))
            train_stage_ctx_vecs[sid] = build_stage_ctx_vec(ctx, retriever_train, st, lj)
        except Exception:
            continue

    # Load val=70 items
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
    print(f"[PHASE3-DATA] val={len(val_items)} train={len(train_stage_objs)}", flush=True)

    # =========================================================================
    # STAGE 1: Train Learned 400 -> 48 StageOpScorer (STRICTLY on train stages & train_ops!)
    # =========================================================================
    stage_pos: dict[str, list[SquadKey]] = defaultdict(list)
    verified_pairs: list[tuple[str, SquadKey]] = []
    for p_v in (Path("/content/abl1_verified_squads.json"), Path("/content/abl2_verified_squads.json")):
        if p_v.exists():
            for rec in json.loads(p_v.read_text()):
                sid = str(rec["stage_id"])
                if sid not in train_stage_objs:
                    continue
                sq = _canonical_squad([(str(c), int(s)) for c, s in rec["squad"]])
                if len(sq) >= 4 and all(c in train_ops and (c, s) not in excluded_keys for c, s in sq):
                    stage_pos[sid].append(sq)
                    verified_pairs.append((sid, sq))
    for sid in train_stage_objs:
        for sq in human_seeds.get(sid, []):
            if len(sq) >= 4 and all(c in train_ops and (c, s) not in excluded_keys for c, s in sq):
                stage_pos[sid].append(sq)

    scorer = StageOpScorer(d_hidden=64).to(device)
    sc_train_stats = train_stage_op_scorer(
        scorer, stage_pos, train_stage_profs, retriever_train, critic_cache, train_stage_ctxs, op_table, device,
        epochs=35, lr=1.5e-3, seed=42,
    )
    torch.save(scorer.state_dict(), "/content/phase3_op_scorer.pt")
    scorer_fn = scorer.make_scorer_fn(op_table, device)

    r_phys48, r_lrn48, r_phys64, r_lrn64 = [], [], [], []
    for it in val_items:
        p48_l = retriever_all.retrieve(it["stage"], it["level_json"], k_total=48, k_budget=16, scorer_fn=scorer_fn)
        p64_l = retriever_all.retrieve(it["stage"], it["level_json"], k_total=64, k_budget=20, scorer_fn=scorer_fn)
        p64_p = retriever_all.retrieve(it["stage"], it["level_json"], k_total=64, k_budget=20)
        it["blind_pool_48_lrn"] = p48_l
        refs = human_seeds.get(it["stage_id"], [])
        if refs:
            r_phys48.append(candidate_recall_at_k(it["blind_pool_48"], refs))
            r_lrn48.append(candidate_recall_at_k(p48_l, refs))
            r_phys64.append(candidate_recall_at_k(p64_p, refs))
            r_lrn64.append(candidate_recall_at_k(p64_l, refs))
    scorer_recall = {
        "train_stats": sc_train_stats,
        "phys_r48": {"mean": round(float(np.mean([x["mean_recall"] for x in r_phys48])), 4), "best": round(float(np.mean([x["best_squad_recall"] for x in r_phys48])), 4)},
        "lrn_r48": {"mean": round(float(np.mean([x["mean_recall"] for x in r_lrn48])), 4), "best": round(float(np.mean([x["best_squad_recall"] for x in r_lrn48])), 4)},
        "phys_r64": {"mean": round(float(np.mean([x["mean_recall"] for x in r_phys64])), 4), "best": round(float(np.mean([x["best_squad_recall"] for x in r_phys64])), 4)},
        "lrn_r64": {"mean": round(float(np.mean([x["mean_recall"] for x in r_lrn64])), 4), "best": round(float(np.mean([x["best_squad_recall"] for x in r_lrn64])), 4)},
    }
    print(f"[PHASE3-SCORER] {json.dumps(scorer_recall)}", flush=True)

    # =========================================================================
    # STAGE 2A: Hybrid-Rewind 3* Distillation Harvest + Warm Skill-Feature A/B (std vs enrich)
    # =========================================================================
    base_ref, _ = TacticalTransformer.load_checkpoint(Path("records/tactical_transformer.pt"))
    base_ref.to(device).eval()
    teacher, _ = TacticalTransformer.load_checkpoint(init_ckpt)
    teacher.to(device).eval()
    critic = Track1SquadCritic(d_model=64, n_heads=4, n_layers=2).to(device)
    if init_critic_ckpt.exists():
        critic.load_state_dict(torch.load(init_critic_ckpt, map_location=device))

    # Save baseline best
    best_score = init_score
    teacher.save_checkpoint(Path("/content/phase3_main_best.pt"), extra={"stage": "init_exp2b", "score": init_score})
    torch.save(critic.state_dict(), "/content/phase3_main_critic.pt")

    t_h = time.perf_counter()
    target_harv = 110 if is_gpu else 75
    tr_std_all: list[Transition] = []
    tr_enr_all: list[Transition] = []
    rng_h = random.Random(20273)
    sids_h = list(train_stage_objs.keys())
    rng_h.shuffle(sids_h)
    n_harv = 0
    for sid in sids_h:
        if n_harv >= target_harv:
            break
        st, lj = train_stage_objs[sid]
        for mode in ("pure_spec", "comfort_full"):
            if n_harv >= target_harv:
                break
            sq = upstream_train_squads.get(sid, {}).get(mode)
            if not sq or not all(c in train_ops and (c, s) not in excluded_keys for c, s in sq):
                continue
            rw = rewind_search_episode(
                teacher, st, lj, list(sq), repo, eng, roster,
                max_retries=5, sample_temperature=0.90, seed=6000 + n_harv, keep_transitions=True,
            )
            if not rw.star3 or not rw.transitions:
                continue
            acts = [(int(t.action), int(t.tile), int(t.direction)) for t in rw.transitions if t.action >= 0]
            t_s = _replay_tokens(st, lj, list(rw.squad), acts, repo, eng, roster, enrich_skill_features=False)
            t_e = _replay_tokens(st, lj, list(rw.squad), acts, repo, eng, roster, enrich_skill_features=True)
            if t_s and t_e and len(t_s) == len(t_e):
                tr_std_all.extend(t_s)
                tr_enr_all.extend(t_e)
                n_harv += 1
                verified_pairs.append((sid, _canonical_squad(rw.squad)))
                stage_pos[sid].append(_canonical_squad(rw.squad))
    print(f"[PHASE3-HARVEST] ({time.perf_counter()-t_h:.1f}s) episodes={n_harv} steps={len(tr_std_all)}", flush=True)

    # 1-to-1 Warm-Start Filtered BC A/B: std vs enriched skill features!
    m_std = copy.deepcopy(teacher).to(device)
    bc_std = distill_filtered_bc_step(
        m_std, teacher, tr_std_all, lr=1.0e-4, kl_coef=0.12, wait_weight=0.35, epochs=4, minibatch=128, max_units=24, device=device
    )
    m_enr = copy.deepcopy(teacher).to(device)
    bc_enr = distill_filtered_bc_step(
        m_enr, teacher, tr_enr_all, lr=1.0e-4, kl_coef=0.12, wait_weight=0.35, epochs=4, minibatch=128, max_units=24, device=device
    )
    # Fast val check on pure_spec + comfort + zero_shot for std vs enrich
    pure_in = [(it["stage"], it["level_json"], list(it["pure_spec"])) for it in val_items]
    comf_in = [(it["stage"], it["level_json"], list(it["comfort_full"])) for it in val_items]
    zs_in = [(it["stage"], it["level_json"], list(it["zero_shot_squad"])) for it in val_items]

    p_std = eval_batch_det(m_std, pure_in, repo, eng, roster)
    c_std = eval_batch_det(m_std, comf_in, repo, eng, roster)
    z_std = eval_batch_det(m_std, zs_in, repo, eng, roster)

    # Enriched eval helper
    def _eval_enr(m_x, items_x):
        m_x.eval()
        out_x = []
        for s_i in range(0, len(items_x), 14):
            ch = items_x[s_i : s_i + 14]
            envs_x, vm_x = [], []
            for st_x, lj_x, sq_x in ch:
                b = build_tactical_env_and_builder(st_x, lj_x, sq_x, repo, eng, roster, dt=0.20, ticks_per_step=1, max_units=24, enrich_skill_features=True)
                if b is not None:
                    envs_x.append(b[0])
                    vm_x.append(True)
                else:
                    vm_x.append(False)
            if envs_x:
                from src.ml.rcsp.rewind_trainer import collect_rollout_batched
                cfg_x = V2Config(updates=1, envs=len(envs_x), steps_per_env=200, squad_size=12, max_units=24, dt=0.20, ticks_per_step=1, max_ticks=300, event_mode=True, shaping=False, tile_aware=True)
                collect_rollout_batched(m_x, envs_x, cfg_x, deterministic=True)
            ei = 0
            for ok in vm_x:
                if not ok:
                    out_x.append({"cleared": False, "stars": 0, "star3": False, "leaks": 99})
                else:
                    rw = envs_x[ei].raw
                    ei += 1
                    rs = rw.result()
                    dn = bool(rw.is_done())
                    out_x.append({"cleared": bool(dn and rs.cleared), "stars": int(rs.stars) if dn else 0, "star3": bool(dn and rs.cleared and rs.stars >= 3), "leaks": int(rs.leaked_count)})
        return out_x

    p_enr = _eval_enr(m_enr, pure_in)
    c_enr = _eval_enr(m_enr, comf_in)
    z_enr = _eval_enr(m_enr, zs_in)

    s_std = (agg(p_std)["star3"] + agg(c_std)["star3"] + agg(z_std)["star3"]) / 3.0
    s_enr = (agg(p_enr)["star3"] + agg(c_enr)["star3"] + agg(z_enr)["star3"]) / 3.0
    skill_ab = {
        "warm_std": {"bc": bc_std, "pure": agg(p_std)["star3"], "comf": agg(c_std)["star3"], "zs": agg(z_std)["star3"], "mean": round(s_std, 4)},
        "warm_enrich": {"bc": bc_enr, "pure": agg(p_enr)["star3"], "comf": agg(c_enr)["star3"], "zs": agg(z_enr)["star3"], "mean": round(s_enr, 4)},
        "mcnemar_pure": paired_mcnemar([r["star3"] for r in p_std], [r["star3"] for r in p_enr]),
        "mcnemar_zs": paired_mcnemar([r["star3"] for r in z_std], [r["star3"] for r in z_enr]),
    }
    enrich_skills = bool(s_enr > s_std + 0.015)
    model = m_enr if enrich_skills else m_std
    print(f"[PHASE3-SKILL-AB] {json.dumps(skill_ab)} -> enrich_skills={enrich_skills}", flush=True)
    del tr_std_all, tr_enr_all
    gc.collect()

    # Evaluate distilled checkpoint on full val=70!
    ev_dist = evaluate_val("phase3_distill", model, critic, val_items, critic_cache, op_table, repo, eng, roster, device)
    sc_dist = round(composite_score(ev_dist), 4)
    if sc_dist > best_score:
        best_score = sc_dist
        model.save_checkpoint(Path("/content/phase3_main_best.pt"), extra={"stage": "distill", "score": sc_dist})
        torch.save(critic.state_dict(), "/content/phase3_main_critic.pt")

    # =========================================================================
    # STAGE 2B: Short KL-PPO Refinement (K=12) + Low-Squad Adaptation (K=5..12)
    # =========================================================================
    cfg_p3 = V2TrainConfig(
        pool_mode=win_pool_mode,
        human_pool_cap=win_hcap,
        min_squad_size=12,
        squad_size=12,
        lr=3.5e-5,
        enrich_skill_features=enrich_skills,
        seed=303,
    )
    trainer = Track12V2Trainer(
        model, base_ref, critic,
        train_stage_objs=train_stage_objs,
        upstream_train_squads=upstream_train_squads,
        human_unions=human_unions,
        human_seeds=human_seeds,
        allowed_ops=train_ops,
        excluded_keys=excluded_keys,
        repo=repo, eng=eng, critic_cache=critic_cache, retriever=retriever_train, op_table=op_table,
        cfg=cfg_p3, device=device,
    )

    n_u_k12 = 30 if is_gpu else 12
    n_u_low = 25 if is_gpu else 12
    print(f"\n=== Phase 3.1 (K=12 KL-PPO + Critic: {n_u_k12} upd) ===", flush=True)
    for u in range(1, n_u_k12 + 1):
        row = trainer.run_ppo_update(total_updates_hint=n_u_k12 + n_u_low)
        if u == 1 or u % 4 == 0 or u == n_u_k12:
            print(f"  [P3.1 upd {u}/{n_u_k12}] kl={row['kl_ref']:.4f} ent={row['ent']:.3f} inv={row['invalid']} c_bce={row['critic']['bce']:.3f} c_rk={row['critic']['rank']:.3f}", flush=True)

    ev_p31 = evaluate_val("phase3_1_k12", model, critic, val_items, critic_cache, op_table, repo, eng, roster, device)
    sc_p31 = round(composite_score(ev_p31), 4)
    if sc_p31 > best_score:
        best_score = sc_p31
        model.save_checkpoint(Path("/content/phase3_main_best.pt"), extra={"stage": "p3.1_k12", "score": sc_p31})
        torch.save(critic.state_dict(), "/content/phase3_main_critic.pt")

    trainer.cfg.min_squad_size = 5
    print(f"\n=== Phase 3.2 (Low-Squad K=5..12 Adaptation: {n_u_low} upd) ===", flush=True)
    for u in range(1, n_u_low + 1):
        row = trainer.run_ppo_update(total_updates_hint=n_u_k12 + n_u_low)
        if u == 1 or u % 4 == 0 or u == n_u_low:
            print(f"  [P3.2 upd {u}/{n_u_low}] kl={row['kl_ref']:.4f} ent={row['ent']:.3f} inv={row['invalid']} c_bce={row['critic']['bce']:.3f} c_rk={row['critic']['rank']:.3f}", flush=True)

    ev_p32 = evaluate_val("phase3_2_k5_12", model, critic, val_items, critic_cache, op_table, repo, eng, roster, device)
    sc_p32 = round(composite_score(ev_p32), 4)
    if sc_p32 > best_score:
        best_score = sc_p32
        model.save_checkpoint(Path("/content/phase3_main_best.pt"), extra={"stage": "p3.2_k5_12", "score": sc_p32})
        torch.save(critic.state_dict(), "/content/phase3_main_critic.pt")

    # Reload best main model & critic
    best_model, _ = TacticalTransformer.load_checkpoint(Path("/content/phase3_main_best.pt"))
    best_model.to(device).eval()
    best_critic = Track1SquadCritic(d_model=64, n_heads=4, n_layers=2).to(device)
    best_critic.load_state_dict(torch.load("/content/phase3_main_critic.pt", map_location=device))
    best_critic.eval()

    # Refit final L2-regularized Platt calibration on full val=70 calibration pairs (test=119 stays 100% sealed!)
    rand_in = [(it["stage"], it["level_json"], list(it["cal_rand"])) for it in val_items]
    neg_in = [(it["stage"], it["level_json"], list(it["cal_neg"])) for it in val_items]
    rp_f = eval_batch_det(best_model, pure_in, repo, eng, roster)
    rc_f = eval_batch_det(best_model, comf_in, repo, eng, roster)
    rr_f = eval_batch_det(best_model, rand_in, repo, eng, roster)
    rn_f = eval_batch_det(best_model, neg_in, repo, eng, roster)
    cal_lgs, cal_ys = [], []
    for idx, it in enumerate(val_items):
        sqs = [it["pure_spec"], it["comfort_full"], it["cal_rand"], it["cal_neg"]]
        outs = [rp_f[idx], rc_f[idx], rr_f[idx], rn_f[idx]]
        _, lgs = best_critic.score_squads(it["stage_ctx_vec"], sqs, op_table, device)
        for lg, o in zip(lgs, outs):
            cal_lgs.append(lg)
            cal_ys.append(1.0 if o["star3"] else 0.0)
    ft, fb = best_critic.fit_calibration(cal_lgs, cal_ys)
    torch.save(best_critic.state_dict(), "/content/phase3_main_critic.pt")
    print(f"[PHASE3-FINAL-CAL] fitted L2-Platt on val=70: temp={ft:.3f} bias={fb:+.3f}", flush=True)

    # =========================================================================
    # STAGE 3: Train AutoregressiveDraftPolicy (48 -> 12) & Compare R1/R2/R3 on val=70
    # =========================================================================
    for rec in trainer.verified_3star_records:
        sid = str(rec["stage_id"])
        if sid not in train_stage_objs:
            continue
        sq = _canonical_squad([(str(c), int(s)) for c, s in rec["squad"]])
        if len(sq) >= 4 and all(c in train_ops and (c, s) not in excluded_keys for c, s in sq):
            verified_pairs.append((sid, sq))

    train_pools = {
        sid: retriever_train.retrieve(st, lj, k_total=48, k_budget=16, scorer_fn=scorer_fn)
        for sid, (st, lj) in train_stage_objs.items()
    }
    draft = AutoregressiveDraftPolicy(d_model=64, n_heads=4).to(device)
    draft_stats = train_autoregressive_draft(
        draft, verified_pairs, train_stage_ctx_vecs, train_pools, op_table, device,
        epochs=20 if not is_gpu else 25, lr=1.2e-3, allow_stop=False, seed=42,
    )
    torch.save(draft.state_dict(), "/content/phase3_draft_policy.pt")
    print(f"[PHASE3-DRAFT] {json.dumps(draft_stats)}", flush=True)

    sq_r1, sq_r2, sq_r3 = [], [], []
    for idx, it in enumerate(val_items):
        s1, _ = select_squad_constrained_ga(best_critic, it["stage_ctx_vec"], it["stage_id"], it["blind_pool_48"], critic_cache, op_table, device, squad_size=12, prob_threshold=0.76, rounds=3, pop_size=40, seed=900 + idx)
        s2, _ = select_squad_constrained_ga(best_critic, it["stage_ctx_vec"], it["stage_id"], it["blind_pool_48_lrn"], critic_cache, op_table, device, squad_size=12, prob_threshold=0.76, rounds=3, pop_size=40, seed=900 + idx)
        s3 = draft.draft_squad(it["stage_ctx_vec"], it["blind_pool_48_lrn"], op_table, device, max_k=12, deterministic=True)
        sq_r1.append(s1)
        sq_r2.append(s2)
        sq_r3.append(s3)
    res_r1 = eval_batch_det(best_model, [(it["stage"], it["level_json"], list(s)) for it, s in zip(val_items, sq_r1)], repo, eng, roster)
    res_r2 = eval_batch_det(best_model, [(it["stage"], it["level_json"], list(s)) for it, s in zip(val_items, sq_r2)], repo, eng, roster)
    res_r3 = eval_batch_det(best_model, [(it["stage"], it["level_json"], list(s)) for it, s in zip(val_items, sq_r3)], repo, eng, roster)

    t1_cmp = {
        "R1_phys48_GA": {**agg(res_r1), "avg_rarity": round(float(np.mean([critic_cache.star_sum(s) / max(1, len(s)) for s in sq_r1])), 2)},
        "R2_learned48_GA": {**agg(res_r2), "avg_rarity": round(float(np.mean([critic_cache.star_sum(s) / max(1, len(s)) for s in sq_r2])), 2)},
        "R3_learned48_PointerDraft": {**agg(res_r3), "avg_rarity": round(float(np.mean([critic_cache.star_sum(s) / max(1, len(s)) for s in sq_r3])), 2)},
        "mcnemar_R1_vs_R2": paired_mcnemar([r["star3"] for r in res_r1], [r["star3"] for r in res_r2]),
        "mcnemar_R2_vs_R3": paired_mcnemar([r["star3"] for r in res_r2], [r["star3"] for r in res_r3]),
    }
    print(f"[PHASE3-TRACK1-CMP] {json.dumps(t1_cmp, indent=2)}", flush=True)

    meta_out = {
        "init_from": init_name,
        "pool_mode": win_pool_mode,
        "human_pool_cap": win_hcap,
        "enrich_skill_features": enrich_skills,
        "best_val_score": best_score,
        "final_cal_temp": round(ft, 3),
        "final_cal_bias": round(fb, 3),
    }
    Path("/content/phase3_main_meta.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")

    report = {
        "meta": meta_out,
        "scorer_recall_val": scorer_recall,
        "skill_feature_ab": skill_ab,
        "eval_distill": {k: v for k, v in ev_dist.items() if not k.startswith("pass_")},
        "eval_p31_k12": {k: v for k, v in ev_p31.items() if not k.startswith("pass_")},
        "eval_p32_k5_12": {k: v for k, v in ev_p32.items() if not k.startswith("pass_")},
        "draft_train_stats": draft_stats,
        "track1_val_comparison": t1_cmp,
        "n_verified_pairs_used": len(verified_pairs),
        "elapsed_sec": round(time.perf_counter() - t_all, 1),
    }
    Path("/content/phase3_main_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[PHASE3_MAIN_DONE] best_val_score={best_score:.4f} | elapsed={report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
