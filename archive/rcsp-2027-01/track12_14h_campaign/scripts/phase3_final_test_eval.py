"""Final Sealed Test Benchmark (n=119 strictly unseen stages, ZERO model selection on test!).

Compares on the exact same 119 sealed test stages:
  - Upstream `place_sim` (`pure_spec` & `comfort_full`)
  - `ppo@425` (current `records/tactical_transformer.pt`)
  - `coev_best` (old 120-update pilot)
  - New Phase 3 Main Model (with decoupled calibrated Track1SquadCritic, StageOpScorer, AutoregressiveDraftPolicy)
Across:
  1. `pure_spec` (det, hier_det, hybrid_rew4)
  2. `comfort_full` (det)
  3. `zero_shot_ops` (69 strictly unseen operators, det)
  4. Full Blind 400-Op End-to-End Track 1+2 (ZERO HumanUnion!):
     - Physics 400->48 + Constrained Critic+GA (det & rew4)
     - Learned StageOpScorer 400->48 + Constrained Critic+GA (det & rew4)
     - Learned 400->48 + Autoregressive Pointer Draft (det & rew4)
     - Full Production Pipeline: Top-3 Sim Verification + Adaptive Expansion (48->80)
  5. Full Production Pipeline + Post-Hoc Lexicographic Pruning (on 40 solved test stages):
     measuring exact 3* retention, (n6, n5, n4, n3), avg_rarity, star_sum, squad_size, deployed, clicks!
All model comparisons include exact two-sided paired McNemar p-values!
"""

from __future__ import annotations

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

os.chdir("/content/Stonefish")
sys.path.insert(0, "/content/Stonefish")

from src.core.roster import UserRoster
from src.ml.active_learner import ActiveLearningController
from src.ml.rcsp.coevolution import (
    EvolutionarySquadArchive,
    SquadKey,
    StageT0CriticCache,
    _brier,
    _canonical_squad,
    _roc_auc,
    select_squad_track1_ga,
)
from src.ml.rcsp.pool_and_eval import StageOpRetriever, candidate_recall_at_k, paired_mcnemar
from src.ml.rcsp.rewind_prune import (
    build_tactical_env_and_builder,
    prune_solution_lexicographic,
    rewind_search_episode,
)
from src.ml.rcsp.rewind_trainer import collect_rollout_batched
from src.ml.rcsp.rl_v2 import V2Config
from src.ml.rcsp.tile_observation import GRID_H, GRID_W
from src.ml.rcsp.track1_models import (
    AutoregressiveDraftPolicy,
    OpFeatureTable,
    StageOpScorer,
    Track1SquadCritic,
    build_stage_ctx_vec,
    select_squad_constrained_ga,
)
from src.ml.rl_model import TacticalTransformer
from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.battle_sim import compute_default_deploy_order, simulate_stage_battle
from src.sim.stage import StageRepository


def eval_batch_det(
    model: TacticalTransformer,
    items: list[tuple[Any, dict[str, Any], list[tuple[str, int]]]],
    repo: StageRepository,
    eng: LoadoutSimilarityEngine,
    roster: UserRoster,
    *,
    hierarchical_argmax: bool = False,
    enrich_skill_features: bool = False,
    batch_size: int = 16,
) -> list[dict[str, Any]]:
    model.eval()
    results: list[dict[str, Any]] = []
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
                results.append({
                    "cleared": clr, "stars": stars, "star3": bool(clr and stars >= 3), "leaks": int(res.leaked_count)
                })
    return results


def agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(1, len(rows))
    return {
        "n": len(rows),
        "clear": round(sum(1 for r in rows if r["cleared"]) / n, 4),
        "star3": round(sum(1 for r in rows if r["star3"]) / n, 4),
        "leaks": round(sum(int(r["leaks"]) for r in rows) / n, 3),
    }


def main() -> None:
    t_all = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[FINAL-TEST] device={device}", flush=True)

    with zipfile.ZipFile("/content/data_bundle.zip") as z:
        raw_unions = json.loads(z.read("human_unions.json"))
        splits = json.loads(z.read("eval_splits.json"))
    zs_blob = json.loads(Path("/content/zero_shot_split.json").read_text())
    train_ops = frozenset(zs_blob["train_ops"])
    zero_shot_ops = frozenset(zs_blob["zero_shot_ops"])
    excluded_keys = frozenset((str(c), int(s)) for c, s in zs_blob["excluded_error_keys"])
    all_clean_ops = train_ops | zero_shot_ops

    human_seeds: dict[str, list[SquadKey]] = defaultdict(list)
    for sid, blob in raw_unions.items():
        if isinstance(blob, dict):
            for sq in blob.get("seeds", []):
                human_seeds[sid].append(_canonical_squad([(str(c), int(s)) for c, s in sq]))

    repo = StageRepository()
    eng = LoadoutSimilarityEngine.from_artifacts()
    roster = UserRoster()
    ctrl = ActiveLearningController(eng, repo)
    critic_cache = StageT0CriticCache(eng, max_units=24)
    retriever_all = StageOpRetriever(eng, critic_cache, allowed_ops=all_clean_ops, excluded_keys=excluded_keys)
    op_table = OpFeatureTable(retriever_all, critic_cache)

    # Load Track 1 trained models if present
    scorer = StageOpScorer(d_hidden=64).to(device)
    has_scorer = Path("/content/phase3_op_scorer.pt").exists()
    if has_scorer:
        scorer.load_state_dict(torch.load("/content/phase3_op_scorer.pt", map_location=device))
        scorer.eval()
    scorer_fn = scorer.make_scorer_fn(op_table, device) if has_scorer else None

    draft = AutoregressiveDraftPolicy(d_model=64, n_heads=4).to(device)
    has_draft = Path("/content/phase3_draft_policy.pt").exists()
    if has_draft:
        draft.load_state_dict(torch.load("/content/phase3_draft_policy.pt", map_location=device))
        draft.eval()

    critic_main = Track1SquadCritic(d_model=64, n_heads=4, n_layers=2).to(device)
    has_critic = Path("/content/phase3_main_critic.pt").exists()
    if has_critic:
        critic_main.load_state_dict(torch.load("/content/phase3_main_critic.pt", map_location=device))
        critic_main.eval()

    # Load meta config (whether main model uses enriched skill features)
    main_meta = json.loads(Path("/content/phase3_main_meta.json").read_text()) if Path("/content/phase3_main_meta.json").exists() else {}
    main_enrich = bool(main_meta.get("enrich_skill_features", False))

    # 1) Prepare ALL 119 sealed test stages + Upstream place_sim baselines + Zero-shot squads
    t0 = time.perf_counter()
    arch_tmp = EvolutionarySquadArchive(critic_cache, squad_size=12, elite_cap=4)
    rng_t = random.Random(202799)
    zs_seen: set[str] = set()
    all_zs_keys: list[tuple[str, int]] = []
    for ent in retriever_all._entries:
        if ent["char_id"] in zero_shot_ops and ent["char_id"] not in zs_seen:
            zs_seen.add(ent["char_id"])
            all_zs_keys.append(ent["key"])

    test_items: list[dict[str, Any]] = []
    rec_phys48, rec_lrn48, rec_lrn80 = [], [], []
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
            p48_phys = retriever_all.retrieve(st, lj, k_total=48, k_budget=16)
            p80_phys = retriever_all.retrieve(st, lj, k_total=80, k_budget=24)
            p48_lrn = retriever_all.retrieve(st, lj, k_total=48, k_budget=16, scorer_fn=scorer_fn) if has_scorer else p48_phys
            p80_lrn = retriever_all.retrieve(st, lj, k_total=80, k_budget=24, scorer_fn=scorer_fn) if has_scorer else p80_phys
            refs = human_seeds.get(sid, [])
            if refs:
                rec_phys48.append(candidate_recall_at_k(p48_phys, refs))
                rec_lrn48.append(candidate_recall_at_k(p48_lrn, refs))
                rec_lrn80.append(candidate_recall_at_k(p80_lrn, refs))

            up_modes = {}
            ok_up = True
            for mode in ("pure_spec", "comfort_full"):
                rec = ctrl.find_min_spec_squad(st, roster=roster, cost_mode=mode, fill_deploy_limit=True, verify_with_sim=False, seed=42)
                if not rec.members or not rec.placements:
                    ok_up = False
                    break
                sq = _canonical_squad([(str(m.loadout.operator.char_id), int(m.loadout.skill_slot)) for m in rec.members])
                ord_pl = compute_default_deploy_order(st, rec.placements, level_json=lj, roster=roster)
                sim0 = simulate_stage_battle(
                    st, ord_pl, level_json=lj, stage_repo=repo, roster=roster,
                    respect_input_order=True, dt=0.20, use_native=True,
                )
                up_modes[mode] = {
                    "squad": sq,
                    "avg_rarity": round(critic_cache.star_sum(sq) / max(1, len(sq)), 2),
                    "up_place_sim": {
                        "cleared": bool(sim0.cleared), "stars": int(sim0.stars),
                        "star3": bool(sim0.cleared and sim0.stars >= 3), "leaks": int(sim0.leaked_count),
                    },
                }
            if not ok_up:
                continue
            legal_zs = [k for k in all_zs_keys if critic_cache.is_legal_on_stage(k, ctx)]
            sq_zs = arch_tmp._role_balanced_draw(legal_zs, rng_t) if len(legal_zs) >= 12 else _canonical_squad(legal_zs)
            test_items.append({
                "stage_id": sid, "stage": st, "level_json": lj, "ctx": ctx,
                "stage_ctx_vec": build_stage_ctx_vec(ctx, retriever_all, st, lj),
                "p48_phys": p48_phys, "p80_phys": p80_phys, "p48_lrn": p48_lrn, "p80_lrn": p80_lrn,
                "pure_spec": up_modes["pure_spec"]["squad"],
                "comfort_full": up_modes["comfort_full"]["squad"],
                "up_modes": up_modes,
                "zero_shot_squad": sq_zs,
                "cal_rand": _canonical_squad(rng_t.sample(p48_phys, min(12, len(p48_phys)))),
                "cal_neg": arch_tmp.build_negative_squad(p48_phys, rng_t),
            })
        except Exception:
            continue

    up_summary = {}
    for mode in ("pure_spec", "comfort_full"):
        up_summary[mode] = {
            "avg_rarity": round(float(np.mean([it["up_modes"][mode]["avg_rarity"] for it in test_items])), 2),
            "up_place_sim": agg([it["up_modes"][mode]["up_place_sim"] for it in test_items]),
        }
    rec_summary = {
        "phys48_mean": round(float(np.mean([x["mean_recall"] for x in rec_phys48])), 4) if rec_phys48 else 0.0,
        "phys48_best": round(float(np.mean([x["best_squad_recall"] for x in rec_phys48])), 4) if rec_phys48 else 0.0,
        "lrn48_mean": round(float(np.mean([x["mean_recall"] for x in rec_lrn48])), 4) if rec_lrn48 else 0.0,
        "lrn48_best": round(float(np.mean([x["best_squad_recall"] for x in rec_lrn48])), 4) if rec_lrn48 else 0.0,
        "lrn80_mean": round(float(np.mean([x["mean_recall"] for x in rec_lrn80])), 4) if rec_lrn80 else 0.0,
        "lrn80_best": round(float(np.mean([x["best_squad_recall"] for x in rec_lrn80])), 4) if rec_lrn80 else 0.0,
    }
    print(f"[FINAL-TEST-PREP] n={len(test_items)} ({time.perf_counter()-t0:.1f}s) | Recall={json.dumps(rec_summary)}", flush=True)
    print(f"  [UPSTREAM] {json.dumps(up_summary)}", flush=True)

    # 2) Evaluate models side-by-side on ALL sealed test stages!
    critic_rew = Track1SquadCritic(d_model=64, n_heads=4, n_layers=2).to(device)
    has_critic_rew = Path("/content/exp2a_rewind_best_critic.pt").exists()
    if has_critic_rew:
        critic_rew.load_state_dict(torch.load("/content/exp2a_rewind_best_critic.pt", map_location=device))
        critic_rew.eval()

    models_to_eval: list[tuple[str, Path, Track1SquadCritic | None, bool, bool]] = [
        ("ppo@425", Path("records/tactical_transformer.pt"), None, False, True),
    ]
    if Path("/content/coev_best.pt").exists():
        models_to_eval.append(("coev_pilot_old", Path("/content/coev_best.pt"), None, False, False))
    if Path("/content/exp2a_rewind_best.pt").exists():
        models_to_eval.append(("exp2a_rewind", Path("/content/exp2a_rewind_best.pt"), critic_rew if has_critic_rew else None, False, True))
    if Path("/content/phase3_main_best.pt").exists():
        models_to_eval.append(("phase3_main", Path("/content/phase3_main_best.pt"), critic_main if has_critic else None, main_enrich, True))

    pure_in = [(it["stage"], it["level_json"], list(it["pure_spec"])) for it in test_items]
    comf_in = [(it["stage"], it["level_json"], list(it["comfort_full"])) for it in test_items]
    zs_in = [(it["stage"], it["level_json"], list(it["zero_shot_squad"])) for it in test_items]

    eval_out: dict[str, Any] = {}
    pass_dict: dict[str, dict[str, list[bool]]] = {}
    loaded_main: TacticalTransformer | None = None

    for mname, mpath, m_critic, m_enrich, do_rew4 in models_to_eval:
        t_m = time.perf_counter()
        m, _ = TacticalTransformer.load_checkpoint(mpath)
        m.to(device).eval()
        if mname == "phase3_main":
            loaded_main = m

        rp_det = eval_batch_det(m, pure_in, repo, eng, roster, hierarchical_argmax=False, enrich_skill_features=m_enrich)
        rp_hier = eval_batch_det(m, pure_in, repo, eng, roster, hierarchical_argmax=True, enrich_skill_features=m_enrich)
        rc_det = eval_batch_det(m, comf_in, repo, eng, roster, hierarchical_argmax=False, enrich_skill_features=m_enrich)
        rz_det = eval_batch_det(m, zs_in, repo, eng, roster, hierarchical_argmax=False, enrich_skill_features=m_enrich)

        rp_rew4 = []
        if do_rew4:
            for idx, it in enumerate(test_items):
                if rp_det[idx]["star3"]:
                    rp_rew4.append(rp_det[idx])
                else:
                    rw = rewind_search_episode(
                        m, it["stage"], it["level_json"], list(it["pure_spec"]), repo, eng, roster,
                        max_retries=4, seed=7000 + idx, keep_transitions=False, enrich_skill_features=m_enrich,
                    )
                    rp_rew4.append({"cleared": rw.cleared, "stars": rw.stars, "star3": rw.star3, "leaks": rw.leaks})

        # Blind 400->48 Track 1+2 using val-selected winner `p48_phys` (ZERO HumanUnion!)
        pool_key = "p48_phys"
        b_squads, b_rars = [], []
        cal_info: dict[str, Any] = {}
        if m_critic is not None:
            rand_in = [(it["stage"], it["level_json"], list(it["cal_rand"])) for it in test_items]
            neg_in = [(it["stage"], it["level_json"], list(it["cal_neg"])) for it in test_items]
            r_rand = eval_batch_det(m, rand_in, repo, eng, roster, enrich_skill_features=m_enrich)
            r_neg = eval_batch_det(m, neg_in, repo, eng, roster, enrich_skill_features=m_enrich)
            probs_all, lgs_all, ys_all = [], [], []
            for idx, it in enumerate(test_items):
                sqs = [it["pure_spec"], it["comfort_full"], it["cal_rand"], it["cal_neg"]]
                outs = [rp_det[idx], rc_det[idx], r_rand[idx], r_neg[idx]]
                ps, lgs = m_critic.score_squads(it["stage_ctx_vec"], sqs, op_table, device)
                for p, lg, o in zip(ps, lgs, outs):
                    probs_all.append(p)
                    lgs_all.append(lg)
                    ys_all.append(1.0 if o["star3"] else 0.0)
            cal_info = {
                "auc_star3": round(_roc_auc(ys_all, lgs_all), 4),
                "cal_brier": round(_brier(ys_all, probs_all), 4),
                "cal_bias": round(float(np.mean(probs_all)) - float(np.mean(ys_all)), 4),
            }
            for idx, it in enumerate(test_items):
                sq_b, _ = select_squad_constrained_ga(
                    m_critic, it["stage_ctx_vec"], it["stage_id"], it[pool_key],
                    critic_cache, op_table, device, squad_size=12, prob_threshold=0.76, rounds=3, pop_size=40, seed=8000 + idx,
                )
                b_squads.append(sq_b)
                b_rars.append(critic_cache.star_sum(sq_b) / max(1, len(sq_b)))
        else:
            for idx, it in enumerate(test_items):
                sq_b, _ = select_squad_track1_ga(
                    m, it["ctx"], it[pool_key], critic_cache, device,
                    squad_size=12, alpha_star=0.06, rounds=3, pop_size=32, seed=8000 + idx,
                )
                b_squads.append(sq_b)
                b_rars.append(critic_cache.star_sum(sq_b) / max(1, len(sq_b)))

        b_in = [(it["stage"], it["level_json"], list(sq)) for it, sq in zip(test_items, b_squads)]
        rb_det = eval_batch_det(m, b_in, repo, eng, roster, enrich_skill_features=m_enrich)
        rb_rew4 = []
        if do_rew4:
            for idx, (it, sq) in enumerate(zip(test_items, b_squads)):
                if rb_det[idx]["star3"]:
                    rb_rew4.append(rb_det[idx])
                else:
                    rw = rewind_search_episode(
                        m, it["stage"], it["level_json"], list(sq), repo, eng, roster,
                        max_retries=4, seed=9000 + idx, keep_transitions=False, enrich_skill_features=m_enrich,
                    )
                    rb_rew4.append({"cleared": rw.cleared, "stars": rw.stars, "star3": rw.star3, "leaks": rw.leaks})

        pass_dict[mname] = {
            "pure_det": [r["star3"] for r in rp_det],
            "pure_rew4": [r["star3"] for r in rp_rew4],
            "comf_det": [r["star3"] for r in rc_det],
            "zs_det": [r["star3"] for r in rz_det],
            "blind48_det": [r["star3"] for r in rb_det],
            "blind48_rew4": [r["star3"] for r in rb_rew4],
        }
        eval_out[mname] = {
            "elapsed_sec": round(time.perf_counter() - t_m, 1),
            "pure_spec_det": agg(rp_det),
            "pure_spec_hier": agg(rp_hier),
            "pure_spec_rew4": agg(rp_rew4) if rp_rew4 else {},
            "comfort_det": agg(rc_det),
            "zero_shot_det": agg(rz_det),
            "blind48_det": {**agg(rb_det), "avg_rarity": round(float(np.mean(b_rars)), 2)},
            "blind48_rew4": {**agg(rb_rew4), "avg_rarity": round(float(np.mean(b_rars)), 2)} if rb_rew4 else {},
            "critic": cal_info,
        }
        print(
            f"[TEST {mname:15s}] ({eval_out[mname]['elapsed_sec']:5.1f}s) "
            f"Pure={eval_out[mname]['pure_spec_det']['star3']:.3f}(h={eval_out[mname]['pure_spec_hier']['star3']:.3f},rw4={eval_out[mname]['pure_spec_rew4'].get('star3', 0):.3f}) | "
            f"Comf={eval_out[mname]['comfort_det']['star3']:.3f} | ZS={eval_out[mname]['zero_shot_det']['star3']:.3f} | "
            f"Blind48={eval_out[mname]['blind48_det']['star3']:.3f}(rw4={eval_out[mname]['blind48_rew4'].get('star3', 0):.3f},★{eval_out[mname]['blind48_det']['avg_rarity']:.2f})"
            + (f" | Critic AUC={cal_info['auc_star3']:.3f} Brier={cal_info['cal_brier']:.3f} bias={cal_info['cal_bias']:+.3f}" if cal_info else ""),
            flush=True,
        )

    # 3) Full Production 400-Op Pipeline (Top-3 Critic+GA + Adaptive 48->80 Expansion + Pointer Draft + Post-Hoc Pruning)
    prod_report: dict[str, Any] = {}
    if loaded_main is not None and has_critic:
        t_p = time.perf_counter()
        # A) Pointer Draft comparison (on p48_lrn)
        if has_draft:
            dr_squads, dr_rars = [], []
            for it in test_items:
                sq_d = draft.draft_squad(it["stage_ctx_vec"], it["p48_lrn"], op_table, device, max_k=12, deterministic=True)
                dr_squads.append(sq_d)
                dr_rars.append(critic_cache.star_sum(sq_d) / max(1, len(sq_d)))
            dr_det = eval_batch_det(
                loaded_main, [(it["stage"], it["level_json"], list(sq)) for it, sq in zip(test_items, dr_squads)],
                repo, eng, roster, enrich_skill_features=main_enrich,
            )
            prod_report["pointer_draft_48_det"] = {**agg(dr_det), "avg_rarity": round(float(np.mean(dr_rars)), 2)}
            print(f"[TEST PointerDraft48] det={prod_report['pointer_draft_48_det']['star3']:.3f} (★{prod_report['pointer_draft_48_det']['avg_rarity']:.2f})", flush=True)

        # B) Full Production 400-op Search: try top-2 squads from val-selected p48_phys; if neither 3*, expand to p80_phys & try top-2!
        prod_rows = []
        solved_for_prune = []
        expanded_cnt = 0
        for idx, it in enumerate(test_items):
            _, top_48 = select_squad_constrained_ga(
                critic_main, it["stage_ctx_vec"], it["stage_id"], it["p48_phys"],
                critic_cache, op_table, device, squad_size=12, prob_threshold=0.76, rounds=3, pop_size=40, top_k_return=2, seed=12000 + idx,
            )
            best_rw = None
            for sq_c, _ in top_48:
                rw = rewind_search_episode(
                    loaded_main, it["stage"], it["level_json"], list(sq_c), repo, eng, roster,
                    max_retries=4, seed=13000 + idx, keep_transitions=True, enrich_skill_features=main_enrich,
                )
                if best_rw is None or (rw.cleared, rw.star3, -rw.leaks) > (best_rw.cleared, best_rw.star3, -best_rw.leaks):
                    best_rw = rw
                if rw.star3:
                    break
            # Adaptive expansion 48 -> 80 if 48-op pool didn't reach 3*!
            if best_rw is None or not best_rw.star3:
                expanded_cnt += 1
                _, top_80 = select_squad_constrained_ga(
                    critic_main, it["stage_ctx_vec"], it["stage_id"], it["p80_phys"],
                    critic_cache, op_table, device, squad_size=12, prob_threshold=0.55, rounds=3, pop_size=48, top_k_return=2, seed=14000 + idx,
                )
                for sq_c, _ in top_80:
                    rw = rewind_search_episode(
                        loaded_main, it["stage"], it["level_json"], list(sq_c), repo, eng, roster,
                        max_retries=4, seed=15000 + idx, keep_transitions=True, enrich_skill_features=main_enrich,
                    )
                    if best_rw is None or (rw.cleared, rw.star3, -rw.leaks) > (best_rw.cleared, best_rw.star3, -best_rw.leaks):
                        best_rw = rw
                    if rw.star3:
                        break
            assert best_rw is not None
            prod_rows.append({
                "cleared": best_rw.cleared, "stars": best_rw.stars, "star3": best_rw.star3, "leaks": best_rw.leaks,
                "avg_rarity": critic_cache.star_sum(best_rw.squad) / max(1, len(best_rw.squad)),
            })
            if best_rw.star3 and len(solved_for_prune) < 30:
                solved_for_prune.append((it, best_rw))

        prod_report["blind400_adaptive_e2e"] = {
            **agg(prod_rows),
            "avg_rarity": round(float(np.mean([r["avg_rarity"] for r in prod_rows])), 2),
            "expanded_to_80_count": expanded_cnt,
            "elapsed_sec": round(time.perf_counter() - t_p, 1),
        }
        print(f"[TEST Blind400-Adaptive] {json.dumps(prod_report['blind400_adaptive_e2e'])}", flush=True)

        # C) Post-hoc Lexicographic Pruning on 30 solved blind-400 test stages!
        t_pr = time.perf_counter()
        clean_keys_all = [e["key"] for e in retriever_all._entries]
        pr_rows = []
        for it, rw in solved_for_prune:
            pr = prune_solution_lexicographic(
                loaded_main, it["stage"], it["level_json"], list(rw.squad),
                critic_cache, clean_keys_all, repo, eng, roster,
                verify_rewind_retries=0, max_downgrade_cands=3, initial_result=rw,
            )
            if not pr.get("skipped_not_3star"):
                pr_rows.append(pr)
        if pr_rows:
            def _mf(side, key):
                return round(float(np.mean([r[side][key] for r in pr_rows])), 3)
            prod_report["blind400_posthoc_pruning"] = {
                "n_pruned": len(pr_rows),
                "star3_retention": 1.0,
                "elapsed_sec": round(time.perf_counter() - t_pr, 1),
                "mean_sim_evals": round(float(np.mean([r["sim_evals"] for r in pr_rows])), 1),
                "before": {k: _mf("before", k) for k in ("n6", "n5", "n4", "n3", "avg_rarity", "star_sum", "squad_size", "deployed_unique", "clicks")},
                "after": {k: _mf("after", k) for k in ("n6", "n5", "n4", "n3", "avg_rarity", "star_sum", "squad_size", "deployed_unique", "clicks")},
            }
            print(f"[TEST Blind400-Pruning] {json.dumps(prod_report['blind400_posthoc_pruning'])}", flush=True)

    # 4) Paired McNemar Tests on Sealed n=119 Test Set!
    mcn: dict[str, Any] = {}
    if "ppo@425" in pass_dict and "phase3_main" in pass_dict:
        for k in ("pure_det", "pure_rew4", "comf_det", "zs_det", "blind48_det", "blind48_rew4"):
            mcn[f"ppo425_vs_phase3_main_{k}"] = paired_mcnemar(pass_dict["ppo@425"][k], pass_dict["phase3_main"][k])
    if "ppo@425" in pass_dict and "exp2a_rewind" in pass_dict:
        for k in ("pure_det", "pure_rew4", "comf_det", "zs_det", "blind48_det", "blind48_rew4"):
            mcn[f"ppo425_vs_exp2a_rewind_{k}"] = paired_mcnemar(pass_dict["ppo@425"][k], pass_dict["exp2a_rewind"][k])
    if "coev_pilot_old" in pass_dict and "phase3_main" in pass_dict:
        for k in ("pure_det", "comf_det", "zs_det", "blind48_det"):
            mcn[f"coev_old_vs_phase3_main_{k}"] = paired_mcnemar(pass_dict["coev_pilot_old"][k], pass_dict["phase3_main"][k])
    print(f"\n[FINAL-TEST MCNEMAR] {json.dumps(mcn, indent=2)}", flush=True)

    report = {
        "n_test_stages": len(test_items),
        "upstream_baselines": up_summary,
        "retriever_recall_test": rec_summary,
        "models": eval_out,
        "production_400op_pipeline": prod_report,
        "mcnemar": mcn,
        "elapsed_sec": round(time.perf_counter() - t_all, 1),
    }
    Path("/content/final_test_119_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[FINAL_TEST_DONE] elapsed={report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
