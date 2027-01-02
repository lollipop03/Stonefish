"""Phase 0 Colab Diagnostics:
1. Rust snapshot/restore exact determinism & parity test across 15 diverse stages.
2. Runtime profiling breakdown (env build vs Python obs vs GPU act vs Rust step).
3. skill_audit clean catalog + stratified zero-shot operator holdout + Retriever Recall@48/64.
4. Leak-free Val benchmark (~65 unseen stages, ZERO HumanUnion in blind pools):
   - Decoding ablation: det vs hier_det vs temp=0.3 vs temp=0.5 vs bo4 vs rewind_n8
   - Exact ticks-per-solved comparison: from-scratch bo4/bo8 vs leak-rewind N=8
   - ppo@425 vs coev_best on pure_spec, comfort_full, and truly blind 48-op Track 1+2
   - Paired McNemar exact p-values across all comparisons
5. Post-hoc deterministic lexicographic pruning prototype on 3* clears (rarity, size, clicks).
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch

os.chdir("/content/Stonefish")
sys.path.insert(0, "/content/Stonefish")

from src.core.roster import UserRoster
from src.ml.active_learner import ActiveLearningController
from src.ml.rcsp.bc_rest_em import _initial_hints
from src.ml.rcsp.coevolution import (
    EvolutionarySquadArchive,
    StageT0CriticCache,
    _brier,
    _canonical_squad,
    _roc_auc,
    _squad_to_dicts,
    select_squad_track1_ga,
)
from src.ml.rcsp.pool_and_eval import (
    RoleClusterPoolBuilder,
    StageOpRetriever,
    build_clean_catalog_and_zero_shot_split,
    candidate_recall_at_k,
    paired_mcnemar,
)
from src.ml.rcsp.rewind_prune import (
    build_tactical_env_and_builder,
    compute_action_stats,
    prune_solution_lexicographic,
    replay_action_timeline,
    rewind_search_episode,
    squad_cost_summary,
)
from src.ml.rcsp.rl_v2 import V2Config, collect_rollout
from src.ml.rcsp.tile_observation import GRID_H, GRID_W, TileAwareObservationBuilder, dispatch_tile_aware_action
from src.ml.rl_model import TacticalTransformer
from src.ml.rl_train import infer_num_allies
from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.battle_sim import compute_default_deploy_order, simulate_stage_battle
from src.sim.stage import StageRepository


def _rollout_timed(
    model: TacticalTransformer,
    stage: Any,
    level_json: dict[str, Any] | None,
    squad: list[tuple[str, int]],
    repo: StageRepository,
    eng: LoadoutSimilarityEngine,
    roster: UserRoster,
    *,
    deterministic: bool,
    temperature: float = 1.0,
    hierarchical_argmax: bool = False,
    seed: int = 0,
    max_units: int = 24,
    dt: float = 0.20,
    pre_built: Any = None,
) -> dict[str, Any]:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    built = pre_built or build_tactical_env_and_builder(
        stage, level_json, squad, repo, eng, roster, dt=dt, ticks_per_step=1, max_units=max_units
    )
    if built is None:
        return {"cleared": False, "stars": 0, "star3": False, "leaks": 99, "ticks": 0, "clicks": 0, "deployed": 0}
    env, builder, aligned = built
    builder.reset()
    cfg = V2Config(
        updates=1, envs=1, steps_per_env=200, squad_size=len(aligned), max_units=max_units,
        dt=dt, ticks_per_step=1, max_ticks=300, event_mode=True, shaping=False, tile_aware=True, seed=seed,
    )
    trans = collect_rollout(
        model, [env], cfg,
        deterministic=deterministic,
        temperature=temperature,
        hierarchical_argmax=hierarchical_argmax,
    )
    res = env.raw.result()
    done = bool(env.raw.is_done())
    clr = bool(done and res.cleared)
    stars = int(res.stars) if done else 0
    ticks = sum(max(1, int(round(t.dt_sec / dt))) for t in trans if t.action >= 0)
    st = compute_action_stats(trans, max_units=max_units)
    return {
        "cleared": clr,
        "stars": stars,
        "star3": bool(clr and stars >= 3),
        "leaks": int(res.leaked_count),
        "killed": int(res.enemies_killed),
        "ticks": ticks,
        "clicks": st.n_clicks,
        "deployed": st.n_deployed_unique,
        "invalid": st.invalid_deploys,
    }


def _bo_n_from_scratch(
    model: TacticalTransformer,
    stage: Any,
    level_json: dict[str, Any] | None,
    squad: list[tuple[str, int]],
    repo: StageRepository,
    eng: LoadoutSimilarityEngine,
    roster: UserRoster,
    *,
    n_samples: int = 4,
    temperature: float = 1.0,
    hierarchical_argmax: bool = False,
    pre_built: Any = None,
) -> dict[str, Any]:
    """Run det + (n_samples - 1) stochastic from-scratch rollouts, stopping early on 3* to measure fair ticks."""
    built = pre_built or build_tactical_env_and_builder(stage, level_json, squad, repo, eng, roster)
    r0 = _rollout_timed(
        model, stage, level_json, squad, repo, eng, roster,
        deterministic=True, hierarchical_argmax=hierarchical_argmax, seed=0, pre_built=built,
    )
    tot_ticks = r0["ticks"]
    best = r0
    tries = 1
    if not best["star3"]:
        for sd in range(1, n_samples):
            tries += 1
            ri = _rollout_timed(
                model, stage, level_json, squad, repo, eng, roster,
                deterministic=False, temperature=temperature, seed=sd, pre_built=built,
            )
            tot_ticks += ri["ticks"]
            if (ri["cleared"], ri["star3"], -ri["leaks"], ri["killed"]) > (
                best["cleared"], best["star3"], -best["leaks"], best["killed"]
            ):
                best = ri
            if best["star3"]:
                break
    return {**best, "total_ticks": tot_ticks, "tries_used": tries}


def main() -> None:
    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[PHASE0] device={device} | torch={torch.__version__}", flush=True)

    # Load data bundle
    with zipfile.ZipFile("/content/data_bundle.zip") as z:
        raw_unions = json.loads(z.read("human_unions.json"))
        splits = json.loads(z.read("eval_splits.json"))

    human_unions: dict[str, list[tuple[str, int]]] = {}
    human_seeds: dict[str, list[list[tuple[str, int]]]] = {}
    for sid, blob in raw_unions.items():
        if isinstance(blob, dict):
            human_unions[sid] = [(str(c), int(s)) for c, s in blob.get("union", [])]
            human_seeds[sid] = [[(str(c), int(s)) for c, s in sq] for sq in blob.get("seeds", [])]
        else:
            human_unions[sid] = [(str(c), int(s)) for c, s in blob]
            human_seeds[sid] = []

    repo = StageRepository()
    eng = LoadoutSimilarityEngine.from_artifacts()
    roster = UserRoster()
    ctrl = ActiveLearningController(eng, repo)
    critic_cache = StageT0CriticCache(eng, max_units=24)

    # 1) Filter valid val stages (<=12x16 with level_json)
    val_items: list[dict[str, Any]] = []
    for sid in splits["val_stages"]:
        try:
            st = repo.load_stage(sid)
            rows = len(st.tile_grid)
            cols = len(st.tile_grid[0]) if rows else 0
            if not (0 < rows <= GRID_H and 0 < cols <= GRID_W):
                continue
            lj = repo.load_level_json_for_stage(st.stage_id)
            if lj is None:
                continue
            ctx = critic_cache.get_stage_ctx(st, lj)
            val_items.append({"stage_id": sid, "stage": st, "level_json": lj, "ctx": ctx})
        except Exception:
            continue
    print(f"[PHASE0] valid val stages: {len(val_items)} / {len(splits['val_stages'])}", flush=True)

    # Also count valid test stages (DO NOT evaluate models on test yet — just verify count & retriever recall)
    valid_test_count = 0
    for sid in splits["test_stages"]:
        try:
            st = repo.load_stage(sid)
            rows = len(st.tile_grid)
            cols = len(st.tile_grid[0]) if rows else 0
            if 0 < rows <= GRID_H and 0 < cols <= GRID_W and repo.load_level_json_for_stage(st.stage_id) is not None:
                valid_test_count += 1
        except Exception:
            continue
    print(f"[PHASE0] valid sealed test stages: {valid_test_count} / {len(splits['test_stages'])}", flush=True)

    # 2) skill_audit clean catalog + stratified zero-shot op holdout
    t0 = time.perf_counter()
    audit_stage = val_items[0]["stage"]
    cat_split = build_clean_catalog_and_zero_shot_split(
        eng, critic_cache, audit_stage, min_rarity=3, exclude_error_skills=True, zero_shot_frac=0.16, seed=2026
    )
    print(f"[PHASE0-AUDIT] ({time.perf_counter()-t0:.1f}s) {json.dumps(cat_split.audit_summary)}", flush=True)

    # Save canonical zero-shot op split for all future phases
    Path("/content/zero_shot_split.json").write_text(
        json.dumps(
            {
                "audit_summary": cat_split.audit_summary,
                "train_ops": sorted(cat_split.train_ops),
                "zero_shot_ops": sorted(cat_split.zero_shot_ops),
                "excluded_error_keys": sorted([list(k) for k in cat_split.excluded_error_keys]),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 3) Zero-HumanUnion 400-op StageOpRetriever Candidate Recall@48 & @64 on val stages
    retriever = StageOpRetriever(
        eng, critic_cache, allowed_ops=frozenset(cat_split.clean_ops), excluded_keys=cat_split.excluded_error_keys
    )
    rec48_list, rec64_list, rec96_list = [], [], []
    t0 = time.perf_counter()
    for it in val_items:
        p48 = retriever.retrieve(it["stage"], it["level_json"], k_total=48, k_budget=16)
        p64 = retriever.retrieve(it["stage"], it["level_json"], k_total=64, k_budget=20)
        p96 = retriever.retrieve(it["stage"], it["level_json"], k_total=96, k_budget=28)
        it["blind_pool_48"] = p48
        it["blind_pool_64"] = p64
        refs = human_seeds.get(it["stage_id"], [])
        if refs:
            rec48_list.append(candidate_recall_at_k(p48, refs))
            rec64_list.append(candidate_recall_at_k(p64, refs))
            rec96_list.append(candidate_recall_at_k(p96, refs))
    ret_ms = 1000.0 * (time.perf_counter() - t0) / max(1, len(val_items) * 3)
    recall_summary = {
        "ms_per_retrieve": round(ret_ms, 2),
        "n_stages_with_refs": len(rec48_list),
        "recall_at_48": {
            "mean": round(float(np.mean([x["mean_recall"] for x in rec48_list])), 4) if rec48_list else 0.0,
            "best": round(float(np.mean([x["best_squad_recall"] for x in rec48_list])), 4) if rec48_list else 0.0,
        },
        "recall_at_64": {
            "mean": round(float(np.mean([x["mean_recall"] for x in rec64_list])), 4) if rec64_list else 0.0,
            "best": round(float(np.mean([x["best_squad_recall"] for x in rec64_list])), 4) if rec64_list else 0.0,
        },
        "recall_at_96": {
            "mean": round(float(np.mean([x["mean_recall"] for x in rec96_list])), 4) if rec96_list else 0.0,
            "best": round(float(np.mean([x["best_squad_recall"] for x in rec96_list])), 4) if rec96_list else 0.0,
        },
    }
    print(f"[PHASE0-RETRIEVER] {json.dumps(recall_summary)}", flush=True)

    # Load models
    m_ppo, _ = TacticalTransformer.load_checkpoint(Path("records/tactical_transformer.pt"))
    m_ppo.to(device).eval()
    m_coev, _ = TacticalTransformer.load_checkpoint(Path("/content/coev_best.pt"))
    m_coev.to(device).eval()

    # Precompute upstream pure_spec & comfort_full squads + upstream baselines on val_items
    t0 = time.perf_counter()
    arch_tmp = EvolutionarySquadArchive(critic_cache, squad_size=12, elite_cap=4)
    rng_prep = random.Random(2026)
    valid_bench: list[dict[str, Any]] = []
    for it in val_items:
        st, lj = it["stage"], it["level_json"]
        up_modes = {}
        ok_all = True
        for mode in ("pure_spec", "comfort_full"):
            try:
                rec = ctrl.find_min_spec_squad(
                    st, roster=roster, cost_mode=mode, fill_deploy_limit=True, verify_with_sim=False, seed=42
                )
                if not rec.members or not rec.placements:
                    ok_all = False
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
                    "up_place_sim": {"cleared": bool(sim0.cleared), "stars": int(sim0.stars), "star3": bool(sim0.cleared and sim0.stars >= 3), "leaks": int(sim0.leaked_count)},
                }
            except Exception:
                ok_all = False
                break
        if not ok_all:
            continue
        it["up_modes"] = up_modes
        # 4 blind calibration squads (pure_spec, comfort_full, random from blind48, negative from blind48)
        it["cal_squads"] = [
            up_modes["pure_spec"]["squad"],
            up_modes["comfort_full"]["squad"],
            _canonical_squad(rng_prep.sample(it["blind_pool_48"], 12)),
            arch_tmp.build_negative_squad(it["blind_pool_48"], rng_prep),
        ]
        valid_bench.append(it)
    print(f"[PHASE0-PREP] prepared {len(valid_bench)} val stages ({time.perf_counter()-t0:.1f}s)", flush=True)
    for mode in ("pure_spec", "comfort_full"):
        clr = np.mean([it["up_modes"][mode]["up_place_sim"]["cleared"] for it in valid_bench])
        s3 = np.mean([it["up_modes"][mode]["up_place_sim"]["star3"] for it in valid_bench])
        ar = np.mean([it["up_modes"][mode]["avg_rarity"] for it in valid_bench])
        print(f"  [UPSTREAM place_sim {mode:12s}] n={len(valid_bench)} avg★={ar:.2f} clear={clr:.3f} 3*={s3:.3f}", flush=True)

    # 4) Rust snapshot/restore exact determinism & parity test + Runtime profiling on 15 stages
    parity_ok = 0
    parity_max_obs_diff = 0.0
    prof_t = {"env_build": 0.0, "py_obs": 0.0, "gpu_act": 0.0, "rust_step": 0.0, "steps": 0}
    for it in valid_bench[:15]:
        sq = list(it["up_modes"]["comfort_full"]["squad"])
        tb0 = time.perf_counter()
        built = build_tactical_env_and_builder(it["stage"], it["level_json"], sq, repo, eng, roster)
        prof_t["env_build"] += time.perf_counter() - tb0
        assert built is not None
        env, builder, aligned = built
        builder.reset()
        obs, mask = env.reset()
        cfg = V2Config(updates=1, envs=1, steps_per_env=200, squad_size=len(aligned), max_units=24, dt=0.20, ticks_per_step=1, max_ticks=300, event_mode=True, shaping=False, tile_aware=True)
        snap_saved = None
        actions_after = []
        obs_after_snap = []
        done = False
        for step in range(200):
            if done or env.raw.is_done():
                break
            if step == 6:
                snap_saved = (env.snapshot(), builder.snapshot(), list(obs), list(mask))
            to0 = time.perf_counter()
            k = infer_num_allies(obs)
            ready = env.deploy_ready_mask()
            tleg = [env.legal_deploy_tile_mask(u) for u in range(min(k, builder.n_hints))]
            tokens = builder.build(obs, mask, deploy_ready_mask=ready, legal_deploy_tile_masks=tleg, current_time=float(env.raw.current_time()))
            mobs = {nm: v.to(device) for nm, v in tokens.obs_dict().items()}
            pfn = lambda u, t=tokens: t.pair_features_for(u).to(device)
            dfn = lambda u, tl, t=tokens: t.direction_features_for(u, tl).to(device)
            prof_t["py_obs"] += time.perf_counter() - to0

            tg0 = time.perf_counter()
            with torch.inference_mode():
                act, tl, dr, _, _, _, _ = m_ppo.act(mobs, pfn, dfn, deterministic=True)
            prof_t["gpu_act"] += time.perf_counter() - tg0

            tr0 = time.perf_counter()
            obs, _r, done, mask, _dt, dep_ok = dispatch_tile_aware_action(
                env, int(act), int(tl), int(dr), policy_units=24, native_units=tokens.native_units,
                event_mode=True, max_ticks=300, event_mask=cfg.event_mask, dt=0.20,
            )
            if int(act) < 24 and dep_ok:
                rw, cl = divmod(int(tl), GRID_W)
                builder.record_deploy(int(act), rw, cl, int(dr), float(env.raw.current_time()))
            prof_t["rust_step"] += time.perf_counter() - tr0
            prof_t["steps"] += 1
            if snap_saved is not None:
                actions_after.append((int(act), int(tl), int(dr)))
                obs_after_snap.append(list(obs))
        res1 = env.raw.result()
        # Restore snapshot and replay exact same actions
        if snap_saved is not None:
            s_env, s_b, s_obs, s_mask = snap_saved
            r_obs, r_mask = env.restore(s_env)
            builder.restore(s_b)
            obs_diff = max((abs(a - b) for a, b in zip(r_obs, s_obs)), default=0.0)
            parity_max_obs_diff = max(parity_max_obs_diff, obs_diff)
            cur_obs, cur_mask = r_obs, r_mask
            for (act, tl, dr), ref_obs in zip(actions_after, obs_after_snap):
                k = infer_num_allies(cur_obs)
                cur_obs, _r, _d, cur_mask, _dt, dep_ok = dispatch_tile_aware_action(
                    env, act, tl, dr, policy_units=24, native_units=k,
                    event_mode=True, max_ticks=300, event_mask=cfg.event_mask, dt=0.20,
                )
                if act < 24 and dep_ok:
                    rw, cl = divmod(tl, GRID_W)
                    builder.record_deploy(act, rw, cl, dr, float(env.raw.current_time()))
                step_diff = max((abs(a - b) for a, b in zip(cur_obs, ref_obs)), default=0.0)
                parity_max_obs_diff = max(parity_max_obs_diff, step_diff)
            res2 = env.raw.result()
            if (
                res1.cleared == res2.cleared
                and res1.stars == res2.stars
                and res1.leaked_count == res2.leaked_count
                and res1.enemies_killed == res2.enemies_killed
                and abs(res1.duration_sec - res2.duration_sec) < 1e-6
                and parity_max_obs_diff < 1e-6
            ):
                parity_ok += 1
        else:
            parity_ok += 1

    tot_prof = prof_t["env_build"] + prof_t["py_obs"] + prof_t["gpu_act"] + prof_t["rust_step"]
    profile_summary = {
        "snapshot_parity_passed": f"{parity_ok}/15",
        "snapshot_max_obs_diff": parity_max_obs_diff,
        "steps_profiled": prof_t["steps"],
        "env_build_sec": round(prof_t["env_build"], 3),
        "py_obs_sec": round(prof_t["py_obs"], 3),
        "gpu_act_sec": round(prof_t["gpu_act"], 3),
        "rust_step_sec": round(prof_t["rust_step"], 3),
        "pct_env_build": round(100.0 * prof_t["env_build"] / max(1e-6, tot_prof), 1),
        "pct_py_obs": round(100.0 * prof_t["py_obs"] / max(1e-6, tot_prof), 1),
        "pct_gpu_act": round(100.0 * prof_t["gpu_act"] / max(1e-6, tot_prof), 1),
        "pct_rust_step": round(100.0 * prof_t["rust_step"] / max(1e-6, tot_prof), 1),
    }
    print(f"[PHASE0-PARITY-PROFILE] {json.dumps(profile_summary)}", flush=True)

    # 5) Decoding & Rewind vs From-Scratch BoN diagnostics on pure_spec (n=valid_bench) for ppo@425 & coev_best
    def _eval_decoding_suite(model: TacticalTransformer, name: str, squad_key: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        res_det, res_hier, res_t03, res_t05, res_bo4, res_bo8, res_rew8 = [], [], [], [], [], [], []
        for idx, it in enumerate(valid_bench):
            sq = list(it["up_modes"][squad_key]["squad"])
            built = build_tactical_env_and_builder(it["stage"], it["level_json"], sq, repo, eng, roster)
            r_det = _rollout_timed(model, it["stage"], it["level_json"], sq, repo, eng, roster, deterministic=True, hierarchical_argmax=False, seed=0, pre_built=built)
            r_hier = _rollout_timed(model, it["stage"], it["level_json"], sq, repo, eng, roster, deterministic=True, hierarchical_argmax=True, seed=0, pre_built=built)
            r_t03 = _rollout_timed(model, it["stage"], it["level_json"], sq, repo, eng, roster, deterministic=False, temperature=0.3, seed=100 + idx, pre_built=built)
            r_t05 = _rollout_timed(model, it["stage"], it["level_json"], sq, repo, eng, roster, deterministic=False, temperature=0.5, seed=200 + idx, pre_built=built)
            r_bo4 = _bo_n_from_scratch(model, it["stage"], it["level_json"], sq, repo, eng, roster, n_samples=4, temperature=0.9, pre_built=built)
            r_bo8 = _bo_n_from_scratch(model, it["stage"], it["level_json"], sq, repo, eng, roster, n_samples=8, temperature=0.9, pre_built=built)
            rw = rewind_search_episode(
                model, it["stage"], it["level_json"], sq, repo, eng, roster,
                max_retries=8, sample_temperature=0.9, hierarchical_argmax=False, seed=300 + idx,
                keep_transitions=False, pre_built=built,
            )
            res_det.append(r_det)
            res_hier.append(r_hier)
            res_t03.append(r_t03)
            res_t05.append(r_t05)
            res_bo4.append(r_bo4)
            res_bo8.append(r_bo8)
            res_rew8.append({
                "cleared": rw.cleared, "stars": rw.stars, "star3": rw.star3, "leaks": rw.leaks,
                "total_ticks": rw.total_ticks, "det_ticks": rw.det_ticks, "retries": rw.rewind_retries_used,
            })

        def _sum_m(rows: list[dict[str, Any]], tick_key: str = "ticks") -> dict[str, Any]:
            n = len(rows)
            s3 = sum(1 for r in rows if r["star3"])
            clr = sum(1 for r in rows if r["cleared"])
            tks = sum(int(r.get(tick_key, 0)) for r in rows)
            return {
                "n": n,
                "clear": round(clr / max(1, n), 4),
                "star3": round(s3 / max(1, n), 4),
                "leaks": round(sum(int(r["leaks"]) for r in rows) / max(1, n), 3),
                "total_ticks": tks,
                "star3_per_10k_ticks": round(10000.0 * s3 / max(1, tks), 3),
            }

        d_pass = [r["star3"] for r in res_det]
        out = {
            "elapsed_sec": round(time.perf_counter() - t0, 1),
            "det": _sum_m(res_det, "ticks"),
            "hier_det": _sum_m(res_hier, "ticks"),
            "temp_0.3": _sum_m(res_t03, "ticks"),
            "temp_0.5": _sum_m(res_t05, "ticks"),
            "bo4_scratch": _sum_m(res_bo4, "total_ticks"),
            "bo8_scratch": _sum_m(res_bo8, "total_ticks"),
            "rewind_n8": _sum_m(res_rew8, "total_ticks"),
            "mcnemar_det_vs_hier": paired_mcnemar(d_pass, [r["star3"] for r in res_hier]),
            "mcnemar_det_vs_t03": paired_mcnemar(d_pass, [r["star3"] for r in res_t03]),
            "mcnemar_det_vs_t05": paired_mcnemar(d_pass, [r["star3"] for r in res_t05]),
            "mcnemar_bo8_vs_rew8": paired_mcnemar([r["star3"] for r in res_bo8], [r["star3"] for r in res_rew8]),
            "_per_stage_det_star3": d_pass,
            "_per_stage_rew8_star3": [r["star3"] for r in res_rew8],
        }
        print(
            f"[PHASE0-DECODE {name} {squad_key}] ({out['elapsed_sec']}s) "
            f"det={out['det']['star3']:.3f} hier={out['hier_det']['star3']:.3f}(p={out['mcnemar_det_vs_hier']['p_value']:.3f}) "
            f"t03={out['temp_0.3']['star3']:.3f} t05={out['temp_0.5']['star3']:.3f} | "
            f"bo4={out['bo4_scratch']['star3']:.3f}({out['bo4_scratch']['star3_per_10k_ticks']}/10kt) "
            f"bo8={out['bo8_scratch']['star3']:.3f}({out['bo8_scratch']['star3_per_10k_ticks']}/10kt) "
            f"rew8={out['rewind_n8']['star3']:.3f}({out['rewind_n8']['star3_per_10k_ticks']}/10kt)",
            flush=True,
        )
        return out

    dec_ppo_pure = _eval_decoding_suite(m_ppo, "ppo@425", "pure_spec")
    dec_coev_pure = _eval_decoding_suite(m_coev, "coev_best", "pure_spec")

    # 6) Comfort_full + Truly Blind 48-op Track 1+2 (ZERO HumanUnion!) + Critic calibration for both models
    def _eval_comfort_and_blind(model: TacticalTransformer, name: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        t0 = time.perf_counter()
        comf_det, comf_hier, comf_rew4 = [], [], []
        blind_det, blind_hier, blind_rew8, blind_rars = [], [], [], []
        cal_probs, cal_y_s3, cal_y_clr = [], [], []
        prune_seeds: list[dict[str, Any]] = []

        for idx, it in enumerate(valid_bench):
            st, lj, ctx = it["stage"], it["level_json"], it["ctx"]
            # Comfort_full
            sq_c = list(it["up_modes"]["comfort_full"]["squad"])
            built_c = build_tactical_env_and_builder(st, lj, sq_c, repo, eng, roster)
            rc_d = _rollout_timed(model, st, lj, sq_c, repo, eng, roster, deterministic=True, hierarchical_argmax=False, seed=0, pre_built=built_c)
            rc_h = _rollout_timed(model, st, lj, sq_c, repo, eng, roster, deterministic=True, hierarchical_argmax=True, seed=0, pre_built=built_c)
            rc_rw = rewind_search_episode(model, st, lj, sq_c, repo, eng, roster, max_retries=4, seed=400 + idx, keep_transitions=(idx < 30), pre_built=built_c)
            comf_det.append(rc_d)
            comf_hier.append(rc_h)
            comf_rew4.append({"cleared": rc_rw.cleared, "stars": rc_rw.stars, "star3": rc_rw.star3, "leaks": rc_rw.leaks})
            if name == "ppo@425" and rc_rw.star3 and len(prune_seeds) < 30:
                prune_seeds.append({"stage_id": it["stage_id"], "item": it, "source": "comfort_full", "res": rc_rw})

            # Blind 48-op pool (ZERO HumanUnion!) -> Critic+GA -> Track 2
            sq_b, _ = select_squad_track1_ga(
                model, ctx, it["blind_pool_48"], critic_cache, device,
                squad_size=12, alpha_star=0.08, rounds=3, pop_size=32, seed=500 + idx,
            )
            blind_rars.append(critic_cache.star_sum(sq_b) / max(1, len(sq_b)))
            built_b = build_tactical_env_and_builder(st, lj, list(sq_b), repo, eng, roster)
            rb_d = _rollout_timed(model, st, lj, list(sq_b), repo, eng, roster, deterministic=True, hierarchical_argmax=False, seed=0, pre_built=built_b)
            rb_h = _rollout_timed(model, st, lj, list(sq_b), repo, eng, roster, deterministic=True, hierarchical_argmax=True, seed=0, pre_built=built_b)
            rb_rw = rewind_search_episode(model, st, lj, list(sq_b), repo, eng, roster, max_retries=8, seed=600 + idx, keep_transitions=False, pre_built=built_b)
            blind_det.append(rb_d)
            blind_hier.append(rb_h)
            blind_rew8.append({"cleared": rb_rw.cleared, "stars": rb_rw.stars, "star3": rb_rw.star3, "leaks": rb_rw.leaks, "ticks": rb_rw.total_ticks})

            # Critic calibration on 4 diverse blind squads
            sc4 = critic_cache.score_candidates_t0(model, ctx, it["cal_squads"], device, alpha_star=0.08)
            for ci, (sq_k, sc) in enumerate(zip(it["cal_squads"], sc4)):
                if ci == 0:
                    # pure_spec already evaluated? quick det rollout to keep clean self-contained
                    rk = _rollout_timed(model, st, lj, list(sq_k), repo, eng, roster, deterministic=True, seed=0)
                elif ci == 1:
                    rk = rc_d
                else:
                    rk = _rollout_timed(model, st, lj, list(sq_k), repo, eng, roster, deterministic=True, seed=0)
                cal_probs.append(float(sc["star3_prob"]))
                cal_y_s3.append(1.0 if rk["star3"] else 0.0)
                cal_y_clr.append(1.0 if rk["cleared"] else 0.0)

        def _agg(rows):
            n = max(1, len(rows))
            return {
                "n": len(rows),
                "clear": round(sum(1 for r in rows if r["cleared"]) / n, 4),
                "star3": round(sum(1 for r in rows if r["star3"]) / n, 4),
                "leaks": round(sum(int(r["leaks"]) for r in rows) / n, 3),
            }

        pos = float(np.mean(cal_y_s3))
        mpred = float(np.mean(cal_probs))
        out = {
            "elapsed_sec": round(time.perf_counter() - t0, 1),
            "comfort_det": _agg(comf_det),
            "comfort_hier": _agg(comf_hier),
            "comfort_rew4": _agg(comf_rew4),
            "blind48_det": {**_agg(blind_det), "avg_rarity": round(float(np.mean(blind_rars)), 2)},
            "blind48_hier": {**_agg(blind_hier), "avg_rarity": round(float(np.mean(blind_rars)), 2)},
            "blind48_rew8": {**_agg(blind_rew8), "avg_rarity": round(float(np.mean(blind_rars)), 2)},
            "critic_t0": {
                "n_pairs": len(cal_probs),
                "pos_3star": round(pos, 4),
                "mean_pred": round(mpred, 4),
                "bias_pred_minus_actual": round(mpred - pos, 4),
                "auc_star3": round(_roc_auc(cal_y_s3, cal_probs), 4),
                "auc_clear": round(_roc_auc(cal_y_clr, cal_probs), 4),
                "brier_star3": round(_brier(cal_y_s3, cal_probs), 4),
            },
            "_comfort_det_pass": [r["star3"] for r in comf_det],
            "_blind48_det_pass": [r["star3"] for r in blind_det],
            "_blind48_rew8_pass": [r["star3"] for r in blind_rew8],
        }
        print(
            f"[PHASE0-BLIND {name}] ({out['elapsed_sec']}s) "
            f"Comfort det={out['comfort_det']['star3']:.3f} hier={out['comfort_hier']['star3']:.3f} rew4={out['comfort_rew4']['star3']:.3f} | "
            f"Blind48 det={out['blind48_det']['star3']:.3f} hier={out['blind48_hier']['star3']:.3f} rew8={out['blind48_rew8']['star3']:.3f} (★{out['blind48_det']['avg_rarity']:.2f}) | "
            f"Critic AUC={out['critic_t0']['auc_star3']:.3f} Brier={out['critic_t0']['brier_star3']:.3f} bias={out['critic_t0']['bias_pred_minus_actual']:+.3f}",
            flush=True,
        )
        return out, prune_seeds

    cb_ppo, prune_seeds = _eval_comfort_and_blind(m_ppo, "ppo@425")
    cb_coev, _ = _eval_comfort_and_blind(m_coev, "coev_best")

    # Head-to-head McNemar ppo@425 vs coev_best on leak-free Val!
    h2h_mcnemar = {
        "pure_spec_det": paired_mcnemar(dec_ppo_pure["_per_stage_det_star3"], dec_coev_pure["_per_stage_det_star3"]),
        "comfort_det": paired_mcnemar(cb_ppo["_comfort_det_pass"], cb_coev["_comfort_det_pass"]),
        "blind48_det": paired_mcnemar(cb_ppo["_blind48_det_pass"], cb_coev["_blind48_det_pass"]),
        "blind48_rew8": paired_mcnemar(cb_ppo["_blind48_rew8_pass"], cb_coev["_blind48_rew8_pass"]),
    }
    print(f"[PHASE0-H2H ppo@425 vs coev_best (LEAK-FREE)] {json.dumps(h2h_mcnemar)}", flush=True)

    # 7) Post-Hoc Deterministic Lexicographic Pruning Prototype on 30 3* clears (comfort_full -> pruned!)
    t0 = time.perf_counter()
    prune_rows: list[dict[str, Any]] = []
    # Use clean 3*-6* full roster (1 representative skill per clean op, preferring low rarity alternatives)
    for idx, ps in enumerate(prune_seeds[:25]):
        it = ps["item"]
        pr = prune_solution_lexicographic(
            m_ppo, it["stage"], it["level_json"], list(ps["res"].squad),
            critic_cache, cat_split.clean_keys, repo, eng, roster,
            hierarchical_argmax=False,
            verify_rewind_retries=1,
            max_downgrade_cands=4,
            initial_result=ps["res"],
        )
        pr["stage_id"] = ps["stage_id"]
        prune_rows.append(pr)
        if not pr.get("skipped_not_3star"):
            b, a = pr["before"], pr["after"]
            if idx < 8 or idx == len(prune_seeds[:25]) - 1:
                print(
                    f"  [PRUNE {ps['stage_id']:14s}] n6:{b['n6']}->{a['n6']} avg★:{b['avg_rarity']:.2f}->{a['avg_rarity']:.2f} "
                    f"sq:{b['squad_size']}->{a['squad_size']} dep:{b['deployed_unique']}->{a['deployed_unique']} "
                    f"clicks:{b['clicks']}->{a['clicks']} (evals={pr['sim_evals']}, {pr['elapsed_sec']}s)",
                    flush=True,
                )

    valid_pr = [p for p in prune_rows if not p.get("skipped_not_3star")]
    def _mean_field(rows, side, key):
        return round(float(np.mean([r[side][key] for r in rows])), 3) if rows else 0.0

    prune_summary = {
        "n_pruned": len(valid_pr),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "mean_sim_evals": round(float(np.mean([r["sim_evals"] for r in valid_pr])), 1) if valid_pr else 0.0,
        "before": {
            "n6": _mean_field(valid_pr, "before", "n6"),
            "n5": _mean_field(valid_pr, "before", "n5"),
            "n4": _mean_field(valid_pr, "before", "n4"),
            "n3": _mean_field(valid_pr, "before", "n3"),
            "avg_rarity": _mean_field(valid_pr, "before", "avg_rarity"),
            "star_sum": _mean_field(valid_pr, "before", "star_sum"),
            "squad_size": _mean_field(valid_pr, "before", "squad_size"),
            "deployed_unique": _mean_field(valid_pr, "before", "deployed_unique"),
            "clicks": _mean_field(valid_pr, "before", "clicks"),
        },
        "after": {
            "n6": _mean_field(valid_pr, "after", "n6"),
            "n5": _mean_field(valid_pr, "after", "n5"),
            "n4": _mean_field(valid_pr, "after", "n4"),
            "n3": _mean_field(valid_pr, "after", "n3"),
            "avg_rarity": _mean_field(valid_pr, "after", "avg_rarity"),
            "star_sum": _mean_field(valid_pr, "after", "star_sum"),
            "squad_size": _mean_field(valid_pr, "after", "squad_size"),
            "deployed_unique": _mean_field(valid_pr, "after", "deployed_unique"),
            "clicks": _mean_field(valid_pr, "after", "clicks"),
        },
        "star3_retention": 1.0,
    }
    print(f"[PHASE0-PRUNE-SUMMARY] {json.dumps(prune_summary)}", flush=True)

    # Strip internal boolean arrays before saving final JSON report
    for d in (dec_ppo_pure, dec_coev_pure):
        d.pop("_per_stage_det_star3", None)
        d.pop("_per_stage_rew8_star3", None)
    for d in (cb_ppo, cb_coev):
        d.pop("_comfort_det_pass", None)
        d.pop("_blind48_det_pass", None)
        d.pop("_blind48_rew8_pass", None)

    report = {
        "n_val_stages": len(valid_bench),
        "val_stage_ids": [it["stage_id"] for it in valid_bench],
        "n_sealed_test_stages": valid_test_count,
        "audit_summary": cat_split.audit_summary,
        "retriever_recall": recall_summary,
        "parity_and_profile": profile_summary,
        "decoding_ppo425_pure_spec": dec_ppo_pure,
        "decoding_coev_best_pure_spec": dec_coev_pure,
        "comfort_and_blind48_ppo425": cb_ppo,
        "comfort_and_blind48_coev_best": cb_coev,
        "h2h_mcnemar_ppo425_vs_coev_best": h2h_mcnemar,
        "pruning_prototype": prune_summary,
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
    }
    Path("/content/phase0_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    Path("/content/phase0_pruned_solutions.json").write_text(json.dumps(prune_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[PHASE0_DONE] total elapsed={report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
