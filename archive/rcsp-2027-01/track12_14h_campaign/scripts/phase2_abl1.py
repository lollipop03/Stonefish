"""Phase 2 Ablation 1: Controlled Pool Sampler Comparison (A: legacy vs B: op_uniform vs C: role_cluster).
Runs cleanly as a standalone Python subprocess on Colab T4 (zero stale sys.modules / zero RAM bloat).
All 3 runs share identical init (`ppo@425`), seed=42, 50 batched PPO updates, and all 4 bug fixes:
  - Zero Track-2 star bonus
  - Decoupled Track1SquadCritic (FIFO-512, recency half-life 20, pairwise ranking, OOS Platt calibration)
  - 4-source fixed training mix (50% coev / 20% comfort_full / 15% pure_spec / 15% human)
  - Auto-ban only on coev slice, exempting <=4* budget ops
  - Strict exclusion of 69 held-out zero-shot operators from training & human seeds
Evaluated on leak-free val=70 (ZERO HumanUnion in blind 48-op pool) + 69 zero-shot operators!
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
from src.ml.rcsp.rewind_prune import build_tactical_env_and_builder, rewind_search_episode
from src.ml.rcsp.rewind_trainer import Track12V2Trainer, V2TrainConfig, collect_rollout_batched
from src.ml.rcsp.rl_v2 import V2Config
from src.ml.rcsp.tile_observation import GRID_H, GRID_W
from src.ml.rcsp.track1_models import (
    OpFeatureTable,
    Track1SquadCritic,
    build_stage_ctx_vec,
    select_squad_constrained_ga,
)
from src.ml.rl_model import TacticalTransformer
from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.stage import StageRepository


def eval_batch_det(
    model: TacticalTransformer,
    items: list[tuple[Any, dict[str, Any], list[tuple[str, int]]]],
    repo: StageRepository,
    eng: LoadoutSimilarityEngine,
    roster: UserRoster,
    *,
    hierarchical_argmax: bool = False,
    batch_size: int = 14,
) -> list[dict[str, Any]]:
    model.eval()
    results: list[dict[str, Any]] = []
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        envs, valid_mask = [], []
        for st, lj, sq in chunk:
            built = build_tactical_env_and_builder(
                st, lj, sq, repo, eng, roster, dt=0.20, ticks_per_step=1, max_units=24
            )
            if built is not None:
                envs.append(built[0])
                valid_mask.append(True)
            else:
                valid_mask.append(False)
        if envs:
            cfg = V2Config(
                updates=1, envs=len(envs), steps_per_env=200, squad_size=12, max_units=24,
                dt=0.20, ticks_per_step=1, max_ticks=300, event_mode=True, shaping=False, tile_aware=True,
            )
            collect_rollout_batched(model, envs, cfg, deterministic=True, hierarchical_argmax=hierarchical_argmax)
        ei = 0
        for ok in valid_mask:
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


def evaluate_val(
    name: str,
    model: TacticalTransformer,
    critic: Track1SquadCritic | None,
    val_items: list[dict[str, Any]],
    critic_cache: StageT0CriticCache,
    op_table: OpFeatureTable,
    repo: StageRepository,
    eng: LoadoutSimilarityEngine,
    roster: UserRoster,
    device: torch.device,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    model.eval()
    pure_in = [(it["stage"], it["level_json"], list(it["pure_spec"])) for it in val_items]
    comf_in = [(it["stage"], it["level_json"], list(it["comfort_full"])) for it in val_items]
    zs_in = [(it["stage"], it["level_json"], list(it["zero_shot_squad"])) for it in val_items]

    r_pure_det = eval_batch_det(model, pure_in, repo, eng, roster, hierarchical_argmax=False)
    r_pure_hier = eval_batch_det(model, pure_in, repo, eng, roster, hierarchical_argmax=True)
    r_comf_det = eval_batch_det(model, comf_in, repo, eng, roster, hierarchical_argmax=False)
    r_zs_det = eval_batch_det(model, zs_in, repo, eng, roster, hierarchical_argmax=False)

    # Pure_spec hybrid rewind N=4
    r_pure_rew4 = []
    for idx, it in enumerate(val_items):
        if r_pure_det[idx]["star3"]:
            r_pure_rew4.append(r_pure_det[idx])
        else:
            rw = rewind_search_episode(
                model, it["stage"], it["level_json"], list(it["pure_spec"]), repo, eng, roster,
                max_retries=4, seed=700 + idx, keep_transitions=False,
            )
            r_pure_rew4.append({"cleared": rw.cleared, "stars": rw.stars, "star3": rw.star3, "leaks": rw.leaks})

    # Decoupled Track 1 Critic calibration + Blind 48-op selection
    cal_info: dict[str, Any] = {}
    blind_squads: list[SquadKey] = []
    blind_rars: list[float] = []
    if critic is not None:
        critic.eval()
        rand_in = [(it["stage"], it["level_json"], list(it["cal_rand"])) for it in val_items]
        neg_in = [(it["stage"], it["level_json"], list(it["cal_neg"])) for it in val_items]
        r_rand = eval_batch_det(model, rand_in, repo, eng, roster)
        r_neg = eval_batch_det(model, neg_in, repo, eng, roster)

        raw_logits, ys = [], []
        fit_logits, fit_ys, test_logits, test_ys = [], [], [], []
        for idx, it in enumerate(val_items):
            sqs = [it["pure_spec"], it["comfort_full"], it["cal_rand"], it["cal_neg"]]
            outs = [r_pure_det[idx], r_comf_det[idx], r_rand[idx], r_neg[idx]]
            _ps, lgs = critic.score_squads(it["stage_ctx_vec"], sqs, op_table, device)
            for lg, o in zip(lgs, outs):
                y = 1.0 if o["star3"] else 0.0
                raw_logits.append(lg)
                ys.append(y)
                if idx % 2 == 0:
                    fit_logits.append(lg)
                    fit_ys.append(y)
                else:
                    test_logits.append(lg)
                    test_ys.append(y)
        cal_t, cal_b = critic.fit_calibration(fit_logits, fit_ys)
        raw_p = [1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, lg)))) for lg in raw_logits]
        cal_p = [1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, lg / cal_t + cal_b)))) for lg in test_logits]
        cal_info = {
            "auc_star3": round(_roc_auc(ys, raw_logits), 4),
            "raw_brier": round(_brier(ys, raw_p), 4),
            "raw_bias": round(float(np.mean(raw_p)) - float(np.mean(ys)), 4),
            "cal_temp": round(cal_t, 3),
            "cal_bias": round(cal_b, 3),
            "cal_oos_brier": round(_brier(test_ys, cal_p), 4),
            "cal_oos_bias": round(float(np.mean(cal_p)) - float(np.mean(test_ys)), 4),
        }
        for idx, it in enumerate(val_items):
            sq_b, _top4 = select_squad_constrained_ga(
                critic, it["stage_ctx_vec"], it["stage_id"], it["blind_pool_48"],
                critic_cache, op_table, device, squad_size=12, prob_threshold=0.72, rounds=3, pop_size=40, seed=900 + idx,
            )
            blind_squads.append(sq_b)
            blind_rars.append(critic_cache.star_sum(sq_b) / max(1, len(sq_b)))
    else:
        for idx, it in enumerate(val_items):
            sq_b, _ = select_squad_track1_ga(
                model, it["ctx"], it["blind_pool_48"], critic_cache, device,
                squad_size=12, alpha_star=0.06, rounds=3, pop_size=32, seed=900 + idx,
            )
            blind_squads.append(sq_b)
            blind_rars.append(critic_cache.star_sum(sq_b) / max(1, len(sq_b)))

    blind_in = [(it["stage"], it["level_json"], list(sq)) for it, sq in zip(val_items, blind_squads)]
    r_blind_det = eval_batch_det(model, blind_in, repo, eng, roster)
    r_blind_rew4 = []
    for idx, (it, sq) in enumerate(zip(val_items, blind_squads)):
        if r_blind_det[idx]["star3"]:
            r_blind_rew4.append(r_blind_det[idx])
        else:
            rw = rewind_search_episode(
                model, it["stage"], it["level_json"], list(sq), repo, eng, roster,
                max_retries=4, seed=1100 + idx, keep_transitions=False,
            )
            r_blind_rew4.append({"cleared": rw.cleared, "stars": rw.stars, "star3": rw.star3, "leaks": rw.leaks})

    out = {
        "name": name,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "pure_spec_det": agg(r_pure_det),
        "pure_spec_hier": agg(r_pure_hier),
        "pure_spec_rew4": agg(r_pure_rew4),
        "comfort_det": agg(r_comf_det),
        "zero_shot_det": agg(r_zs_det),
        "blind48_det": {**agg(r_blind_det), "avg_rarity": round(float(np.mean(blind_rars)), 2)},
        "blind48_rew4": {**agg(r_blind_rew4), "avg_rarity": round(float(np.mean(blind_rars)), 2)},
        "critic": cal_info,
        "pass_pure_det": [r["star3"] for r in r_pure_det],
        "pass_comf_det": [r["star3"] for r in r_comf_det],
        "pass_zs_det": [r["star3"] for r in r_zs_det],
        "pass_blind_det": [r["star3"] for r in r_blind_det],
        "pass_blind_rew4": [r["star3"] for r in r_blind_rew4],
    }
    print(
        f"[VAL {name:18s}] ({out['elapsed_sec']:5.1f}s) "
        f"Pure={out['pure_spec_det']['star3']:.3f}(h={out['pure_spec_hier']['star3']:.3f},rw4={out['pure_spec_rew4']['star3']:.3f}) | "
        f"Comf={out['comfort_det']['star3']:.3f} | ZS={out['zero_shot_det']['star3']:.3f} | "
        f"Blind48={out['blind48_det']['star3']:.3f}(rw4={out['blind48_rew4']['star3']:.3f},★{out['blind48_det']['avg_rarity']:.2f})"
        + (f" | Critic AUC={cal_info['auc_star3']:.3f} oosBrier={cal_info['cal_oos_brier']:.3f} bias={cal_info['cal_oos_bias']:+.3f}" if cal_info else ""),
        flush=True,
    )
    return out


def composite_score(ev: dict[str, Any]) -> float:
    return (
        0.30 * ev["pure_spec_det"]["star3"]
        + 0.25 * ev["comfort_det"]["star3"]
        + 0.20 * ev["zero_shot_det"]["star3"]
        + 0.25 * ev["blind48_det"]["star3"]
    )


def main() -> None:
    t_all = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[ABL1] device={device} | torch={torch.__version__}", flush=True)

    with zipfile.ZipFile("/content/data_bundle.zip") as z:
        raw_unions = json.loads(z.read("human_unions.json"))
        splits = json.loads(z.read("eval_splits.json"))
    zs_blob = json.loads(Path("/content/zero_shot_split.json").read_text(encoding="utf-8"))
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

    # 1) Prepare val=70 benchmark + cache val upstream squads
    t0 = time.perf_counter()
    arch_tmp = EvolutionarySquadArchive(critic_cache, squad_size=12, elite_cap=4)
    rng_val = random.Random(2027)
    zs_seen: set[str] = set()
    all_zs_keys: list[tuple[str, int]] = []
    for ent in retriever_all._entries:
        if ent["char_id"] in zero_shot_ops and ent["char_id"] not in zs_seen:
            zs_seen.add(ent["char_id"])
            all_zs_keys.append(ent["key"])

    val_cache_p = Path("/content/val_upstream_cache.json")
    val_raw = json.loads(val_cache_p.read_text()) if val_cache_p.exists() else {}
    val_items: list[dict[str, Any]] = []
    rec48_list, rec64_list = [], []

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
            p48 = retriever_all.retrieve(st, lj, k_total=48, k_budget=16)
            p64 = retriever_all.retrieve(st, lj, k_total=64, k_budget=20)
            refs = human_seeds.get(sid, [])
            if refs:
                rec48_list.append(candidate_recall_at_k(p48, refs))
                rec64_list.append(candidate_recall_at_k(p64, refs))

            if sid in val_raw and "pure_spec" in val_raw[sid] and "comfort_full" in val_raw[sid]:
                sq_ps = _canonical_squad([(str(c), int(s)) for c, s in val_raw[sid]["pure_spec"]])
                sq_cf = _canonical_squad([(str(c), int(s)) for c, s in val_raw[sid]["comfort_full"]])
            else:
                rec_ps = ctrl.find_min_spec_squad(st, roster=roster, cost_mode="pure_spec", fill_deploy_limit=True, verify_with_sim=False, seed=42)
                rec_cf = ctrl.find_min_spec_squad(st, roster=roster, cost_mode="comfort_full", fill_deploy_limit=True, verify_with_sim=False, seed=42)
                if not rec_ps.members or not rec_cf.members:
                    continue
                sq_ps = _canonical_squad([(str(m.loadout.operator.char_id), int(m.loadout.skill_slot)) for m in rec_ps.members])
                sq_cf = _canonical_squad([(str(m.loadout.operator.char_id), int(m.loadout.skill_slot)) for m in rec_cf.members])
                val_raw[sid] = {"pure_spec": [[c, s] for c, s in sq_ps], "comfort_full": [[c, s] for c, s in sq_cf]}

            legal_zs = [k for k in all_zs_keys if critic_cache.is_legal_on_stage(k, ctx)]
            sq_zs = arch_tmp._role_balanced_draw(legal_zs, rng_val) if len(legal_zs) >= 12 else _canonical_squad(legal_zs)
            val_items.append({
                "stage_id": sid, "stage": st, "level_json": lj, "ctx": ctx,
                "stage_ctx_vec": build_stage_ctx_vec(ctx, retriever_all, st, lj),
                "blind_pool_48": p48, "pure_spec": sq_ps, "comfort_full": sq_cf, "zero_shot_squad": sq_zs,
                "cal_rand": _canonical_squad(rng_val.sample(p48, min(12, len(p48)))),
                "cal_neg": arch_tmp.build_negative_squad(p48, rng_val),
            })
        except Exception:
            continue
    val_cache_p.write_text(json.dumps(val_raw), encoding="utf-8")
    print(
        f"[ABL1-VAL] n={len(val_items)} ({time.perf_counter()-t0:.1f}s) | "
        f"Retriever R@48={np.mean([x['mean_recall'] for x in rec48_list]):.4f}/{np.mean([x['best_squad_recall'] for x in rec48_list]):.4f}",
        flush=True,
    )

    # 2) Prepare 220 strictly stage-disjoint train stages + cache upstream squads
    t0 = time.perf_counter()
    tr_cache_p = Path("/content/train_upstream_cache.json")
    tr_raw = json.loads(tr_cache_p.read_text()) if tr_cache_p.exists() else {}
    train_stage_objs: dict[str, tuple[Any, dict[str, Any]]] = {}
    upstream_train_squads: dict[str, dict[str, SquadKey]] = {}
    for sid in splits["train_candidates"]:
        if len(train_stage_objs) >= 220:
            break
        try:
            st = repo.load_stage(sid)
            rows, cols = len(st.tile_grid), len(st.tile_grid[0])
            if not (0 < rows <= GRID_H and 0 < cols <= GRID_W):
                continue
            lj = repo.load_level_json_for_stage(st.stage_id)
            if lj is None:
                continue
            train_stage_objs[sid] = (st, lj)
            if sid in tr_raw:
                upstream_train_squads[sid] = {
                    k: _canonical_squad([(str(c), int(s)) for c, s in v]) for k, v in tr_raw[sid].items()
                }
            else:
                up_d: dict[str, SquadKey] = {}
                for mode in ("comfort_full", "pure_spec"):
                    try:
                        rec = ctrl.find_min_spec_squad(st, roster=roster, cost_mode=mode, fill_deploy_limit=True, verify_with_sim=False, seed=42)
                        if rec.members:
                            up_d[mode] = _canonical_squad([(str(m.loadout.operator.char_id), int(m.loadout.skill_slot)) for m in rec.members])
                    except Exception:
                        pass
                upstream_train_squads[sid] = up_d
                tr_raw[sid] = {k: [[c, s] for c, s in v] for k, v in up_d.items()}
        except Exception:
            continue
    tr_cache_p.write_text(json.dumps(tr_raw), encoding="utf-8")
    print(f"[ABL1-TRAIN] prepared {len(train_stage_objs)} stages ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 3) Baseline ppo@425 eval (saved for reuse in Ablation 2!)
    base_model, _ = TacticalTransformer.load_checkpoint(Path("records/tactical_transformer.pt"))
    base_model.to(device).eval()
    base_eval_p = Path("/content/val70_base_ppo425.json")
    if base_eval_p.exists():
        ev_base = json.loads(base_eval_p.read_text())
        print(f"[ABL1] Loaded cached ppo@425 baseline (score={composite_score(ev_base):.4f})", flush=True)
    else:
        ev_base = evaluate_val("ppo@425_base", base_model, None, val_items, critic_cache, op_table, repo, eng, roster, device)
        base_eval_p.write_text(json.dumps(ev_base, indent=2), encoding="utf-8")

    # 4) Run Pool Sampler Ablation A / B / C (50 batched PPO updates each)
    specs = [
        ("exp1a_legacy", "legacy", 14),
        ("exp1b_op_uniform", "op_uniform", 8),
        ("exp1c_role_cluster", "role_cluster", 8),
    ]
    n_upds = 50
    results: dict[str, Any] = {}
    all_verified: list[dict[str, Any]] = []

    for exp_name, pmode, hcap in specs:
        print(f"\n================ {exp_name} (mode={pmode}, hu_cap={hcap}, {n_upds} PPO upd) ================", flush=True)
        t_run = time.perf_counter()
        m_cur = copy.deepcopy(base_model).to(device)
        m_ref = copy.deepcopy(base_model).to(device).eval()
        c_cur = Track1SquadCritic(d_model=64, n_heads=4, n_layers=2).to(device)
        cfg = V2TrainConfig(pool_mode=pmode, human_pool_cap=hcap, seed=42)
        trainer = Track12V2Trainer(
            m_cur, m_ref, c_cur,
            train_stage_objs=train_stage_objs,
            upstream_train_squads=upstream_train_squads,
            human_unions=human_unions,
            human_seeds=human_seeds,
            allowed_ops=train_ops,
            excluded_keys=excluded_keys,
            repo=repo, eng=eng, critic_cache=critic_cache, retriever=retriever_train, op_table=op_table,
            cfg=cfg, device=device,
        )
        last_row: dict[str, Any] = {}
        for u in range(1, n_upds + 1):
            last_row = trainer.run_ppo_update(total_updates_hint=n_upds)
            if u == 1 or u % 5 == 0 or u == n_upds:
                dt_now = time.perf_counter() - t_run
                print(
                    f"  [{exp_name}] upd {u:2d}/{n_upds} ({dt_now/u:.2f}s/upd) | tr={last_row['transitions']} "
                    f"kl={last_row['kl_ref']:.4f} ent={last_row['ent']:.3f} inv={last_row['invalid']} ban={last_row['banned']} | "
                    f"c_bce={last_row['critic']['bce']:.3f} c_rk={last_row['critic']['rank']:.3f}",
                    flush=True,
                )
        train_sec = round(time.perf_counter() - t_run, 1)
        ev = evaluate_val(exp_name, m_cur, c_cur, val_items, critic_cache, op_table, repo, eng, roster, device)
        sc = round(composite_score(ev), 4)
        m_cur.save_checkpoint(Path(f"/content/{exp_name}.pt"), extra={"exp": exp_name, "pool_mode": pmode, "score": sc})
        torch.save(c_cur.state_dict(), f"/content/{exp_name}_critic.pt")
        all_verified.extend(trainer.verified_3star_records)
        results[exp_name] = {
            "pool_mode": pmode,
            "human_pool_cap": hcap,
            "updates": n_upds,
            "train_sec": train_sec,
            "sec_per_update": round(train_sec / n_upds, 2),
            "composite_score": sc,
            "eval": {k: v for k, v in ev.items() if not k.startswith("pass_")},
            "mcnemar_vs_base": {
                "pure_det": paired_mcnemar(ev_base["pass_pure_det"], ev["pass_pure_det"]),
                "comf_det": paired_mcnemar(ev_base["pass_comf_det"], ev["pass_comf_det"]),
                "zs_det": paired_mcnemar(ev_base["pass_zs_det"], ev["pass_zs_det"]),
                "blind_det": paired_mcnemar(ev_base["pass_blind_det"], ev["pass_blind_det"]),
            },
            "last_log": last_row,
            "_ev_full": ev,
        }
        del trainer, m_cur, m_ref, c_cur
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    winner = max(results.keys(), key=lambda k: results[k]["composite_score"])
    # Pairwise McNemar across A/B/C
    pw = {
        "legacy_vs_op_uniform_pure": paired_mcnemar(results["exp1a_legacy"]["_ev_full"]["pass_pure_det"], results["exp1b_op_uniform"]["_ev_full"]["pass_pure_det"]),
        "legacy_vs_role_cluster_pure": paired_mcnemar(results["exp1a_legacy"]["_ev_full"]["pass_pure_det"], results["exp1c_role_cluster"]["_ev_full"]["pass_pure_det"]),
        "legacy_vs_role_cluster_zs": paired_mcnemar(results["exp1a_legacy"]["_ev_full"]["pass_zs_det"], results["exp1c_role_cluster"]["_ev_full"]["pass_zs_det"]),
        "op_uniform_vs_role_cluster_pure": paired_mcnemar(results["exp1b_op_uniform"]["_ev_full"]["pass_pure_det"], results["exp1c_role_cluster"]["_ev_full"]["pass_pure_det"]),
        "op_uniform_vs_role_cluster_zs": paired_mcnemar(results["exp1b_op_uniform"]["_ev_full"]["pass_zs_det"], results["exp1c_role_cluster"]["_ev_full"]["pass_zs_det"]),
    }
    for v in results.values():
        v.pop("_ev_full", None)

    report = {
        "n_val_stages": len(val_items),
        "n_train_stages": len(train_stage_objs),
        "fixed_retriever_recall": {
            "r48_mean": round(float(np.mean([x["mean_recall"] for x in rec48_list])), 4),
            "r48_best": round(float(np.mean([x["best_squad_recall"] for x in rec48_list])), 4),
            "r64_mean": round(float(np.mean([x["mean_recall"] for x in rec64_list])), 4),
            "r64_best": round(float(np.mean([x["best_squad_recall"] for x in rec64_list])), 4),
        },
        "baseline_ppo425": {k: v for k, v in ev_base.items() if not k.startswith("pass_")},
        "ablation1": results,
        "pairwise_mcnemar": pw,
        "winner": winner,
        "winner_pool_mode": results[winner]["pool_mode"],
        "winner_human_pool_cap": results[winner]["human_pool_cap"],
        "n_verified_3star": len(all_verified),
        "elapsed_sec": round(time.perf_counter() - t_all, 1),
    }
    Path("/content/phase2_abl1_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    Path("/content/abl1_verified_squads.json").write_text(json.dumps(all_verified), encoding="utf-8")
    print(f"\n[ABL1_DONE] winner={winner} (score={results[winner]['composite_score']:.4f}) | elapsed={report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
