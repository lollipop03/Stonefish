"""CLI for Track 1+2 K=12 Co-Evolution pilot training & held-out evaluation.

Evaluates on strictly unseen stages (zero overlap with training stages):
  1. Track 1 Critic calibration (ROC-AUC, Brier score) across diverse K=12 squads.
  2. Self-contained Track 1+2 (GA+Critic selection on 30-op restricted pool -> Track 2 rollout).
  3. Track 2 parity on Upstream Track 1 squads (`pure_spec` & `comfort_full`) vs `up_place_sim` / `up_full_opt`.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import torch

from src.core.roster import UserRoster
from src.ml.active_learner import ActiveLearningController
from src.ml.rcsp.bc_rest_em import _initial_hints
from src.ml.rcsp.coevolution import (
    CoevolutionConfig,
    EvolutionarySquadArchive,
    SquadKey,
    StagePoolBuilder,
    StageT0CriticCache,
    _brier,
    _canonical_squad,
    _roc_auc,
    _squad_to_dicts,
    run_coevolution_train,
    select_squad_track1_ga,
)
from src.ml.rcsp.rl_v2 import V2Config, collect_rollout
from src.ml.rcsp.tile_observation import GRID_H, GRID_W, TileAwareObservationBuilder
from src.ml.rl_model import TacticalTransformer
from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.battle_sim import (
    compute_default_deploy_order,
    optimize_placements_with_simulator,
    simulate_stage_battle,
)
from src.sim.native_rl_env import NativeTacticalEnv
from src.sim.stage import StageRepository


def _rollout_k12(
    model: TacticalTransformer,
    stage: Any,
    level_json: dict[str, Any] | None,
    squad: Sequence[tuple[str, int]],
    repo: StageRepository,
    eng: LoadoutSimilarityEngine,
    roster: UserRoster,
    *,
    deterministic: bool,
    seed: int,
    max_units: int = 24,
) -> dict[str, Any]:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    sq_dicts = _squad_to_dicts(squad, eng)
    hints = _initial_hints(stage, sq_dicts, eng, roster)
    if not (1 <= len(hints) <= max_units):
        return {"cleared": False, "stars": 0, "leaks": 99, "invalid_deploys": 0}
    env = NativeTacticalEnv(
        stage,
        hints,
        roster=roster,
        level_json=level_json,
        stage_repo=repo,
        challenge_mode=False,
        dt=0.20,
        ticks_per_step=1,
    )
    builder = TileAwareObservationBuilder(stage, hints, max_units=max_units, level_json=level_json)
    env.tile_observation_builder = builder
    cfg = V2Config(
        updates=1, envs=1, steps_per_env=200, squad_size=12, max_units=max_units,
        dt=0.20, ticks_per_step=1, max_ticks=300,
        event_mode=True, shaping=False, tile_aware=True, seed=seed,
    )
    trans = collect_rollout(model, [env], cfg, deterministic=deterministic)
    res = env.raw.result()
    live = [t for t in trans if t.action >= 0]
    return {
        "cleared": bool(res.cleared),
        "stars": int(res.stars),
        "leaks": int(res.leaked_count),
        "invalid_deploys": sum(1 for t in live if t.action < max_units and not t.deploy_valid),
    }


def _agg_outcomes(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if not n:
        return {"n": 0, "clear": 0.0, "star3": 0.0, "leaks": 0.0, "invalid": 0}
    return {
        "n": n,
        "clear": round(sum(1 for r in rows if r["cleared"]) / n, 4),
        "star3": round(sum(1 for r in rows if r["cleared"] and int(r["stars"]) >= 3) / n, 4),
        "leaks": round(sum(int(r["leaks"]) for r in rows) / n, 3),
        "invalid": sum(int(r.get("invalid_deploys", 0)) for r in rows),
    }


def _prepare_heldout_benchmark(
    eval_stage_ids: Sequence[str],
    human_unions: dict[str, list[tuple[str, int]]],
    repo: StageRepository,
    eng: LoadoutSimilarityEngine,
    critic_cache: StageT0CriticCache,
    roster: UserRoster,
    *,
    pool_size: int = 30,
) -> list[dict[str, Any]]:
    """Precompute upstream Track-1 squads + upstream Track-2 baselines + fixed 30-op restricted pools."""
    ctrl = ActiveLearningController(eng, repo)
    pool_builder = StagePoolBuilder(
        critic_cache, human_unions, human_pool_cap=14, pool_size=pool_size, min_unbanned_pool=18
    )
    arch_tmp = EvolutionarySquadArchive(critic_cache, squad_size=12, elite_cap=4)
    rng = random.Random(2026)

    items: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for sid in eval_stage_ids:
        try:
            st = repo.load_stage(sid)
            rows_g = len(st.tile_grid)
            cols_g = len(st.tile_grid[0]) if rows_g else 0
            if not (0 < rows_g <= GRID_H and 0 < cols_g <= GRID_W):
                continue
            lj = repo.load_level_json_for_stage(st.stage_id)
            if lj is None:
                continue
            ctx = critic_cache.get_stage_ctx(st, lj)
            restricted_pool = pool_builder.sample_restricted_pool(ctx, frozenset(), rng, pool_size=pool_size)
            if len(restricted_pool) < 12:
                continue

            # Upstream Track 1 + Track 2 baselines (pure_spec & comfort_full)
            up_modes: dict[str, dict[str, Any]] = {}
            for mode in ("pure_spec", "comfort_full"):
                rec = ctrl.find_min_spec_squad(
                    st, roster=roster, cost_mode=mode, fill_deploy_limit=True, verify_with_sim=False, seed=42
                )
                if not rec.members or not rec.placements:
                    continue
                sq: SquadKey = _canonical_squad(
                    [(str(m.loadout.operator.char_id), int(m.loadout.skill_slot)) for m in rec.members]
                )
                ord_pl = compute_default_deploy_order(st, rec.placements, level_json=lj, roster=roster)
                sim0 = simulate_stage_battle(
                    st, ord_pl, level_json=lj, stage_repo=repo, roster=roster,
                    respect_input_order=True, dt=0.20, use_native=True,
                )
                r_sim0 = {"cleared": bool(sim0.cleared), "stars": int(sim0.stars), "leaks": int(sim0.leaked_count)}
                if int(sim0.stars) >= 3:
                    r_opt = dict(r_sim0)
                else:
                    opt = optimize_placements_with_simulator(
                        st, ord_pl, level_json=lj, roster=roster, max_evals=24,
                        placement_model=ctrl.placement_model_manager,
                    )
                    sr = opt.sim_result
                    r_opt = {"cleared": bool(sr.cleared), "stars": int(sr.stars), "leaks": int(sr.leaked_count)}
                up_modes[mode] = {
                    "squad": sq,
                    "avg_rarity": round(critic_cache.star_sum(sq) / max(1, len(sq)), 2),
                    "up_place_sim": r_sim0,
                    "up_full_opt": r_opt,
                }
            if "pure_spec" not in up_modes or "comfort_full" not in up_modes:
                continue

            # Fixed 4 calibration squads for Critic AUC (pure_spec, comfort_full, random, negative)
            cal_squads = [
                up_modes["pure_spec"]["squad"],
                up_modes["comfort_full"]["squad"],
                _canonical_squad(rng.sample(restricted_pool, 12)),
                arch_tmp.build_negative_squad(restricted_pool, rng),
            ]
            items.append(
                {
                    "stage_id": sid,
                    "stage": st,
                    "level_json": lj,
                    "ctx": ctx,
                    "restricted_pool": restricted_pool,
                    "up_modes": up_modes,
                    "cal_squads": cal_squads,
                }
            )
        except Exception as exc:
            print(f"  [EVAL-PREP] skip {sid}: {type(exc).__name__}: {exc}", flush=True)

    print(f"[EVAL-PREP] prepared {len(items)} unseen stages ({time.perf_counter() - t0:.1f}s)", flush=True)
    for mode in ("pure_spec", "comfort_full"):
        s0 = _agg_outcomes([it["up_modes"][mode]["up_place_sim"] for it in items])
        so = _agg_outcomes([it["up_modes"][mode]["up_full_opt"] for it in items])
        ar = sum(it["up_modes"][mode]["avg_rarity"] for it in items) / max(1, len(items))
        print(
            f"  [UPSTREAM {mode:12s}] avg★={ar:.2f} | place_sim={s0['clear']:.3f}/{s0['star3']:.3f} | "
            f"full_opt={so['clear']:.3f}/{so['star3']:.3f} (lk={so['leaks']:.2f})",
            flush=True,
        )
    return items


def _evaluate_model(
    model: TacticalTransformer,
    eval_items: Sequence[dict[str, Any]],
    critic_cache: StageT0CriticCache,
    repo: StageRepository,
    eng: LoadoutSimilarityEngine,
    roster: UserRoster,
    device: torch.device,
    *,
    alpha_star: float,
    bo_seeds: Sequence[int] = (0, 1, 2),
) -> dict[str, Any]:
    t0 = time.perf_counter()
    was_train = model.training
    model.eval()
    try:
        self_det: list[dict[str, Any]] = []
        self_bo: list[dict[str, Any]] = []
        self_rarities: list[float] = []
        pure_det: list[dict[str, Any]] = []
        comf_det: list[dict[str, Any]] = []
        cal_probs: list[float] = []
        cal_y_s3: list[float] = []
        cal_y_clr: list[float] = []

        for idx, it in enumerate(eval_items):
            st = it["stage"]
            lj = it["level_json"]
            ctx = it["ctx"]

            # 1) Self-contained Track 1 (GA+Critic on 30-op pool) -> Track 2 (det + bo3)
            sq_t1, _info = select_squad_track1_ga(
                model, ctx, it["restricted_pool"], critic_cache, device,
                squad_size=12, alpha_star=alpha_star, rounds=3, pop_size=32, seed=100 + idx,
            )
            self_rarities.append(critic_cache.star_sum(sq_t1) / max(1, len(sq_t1)))
            r_det = _rollout_k12(model, st, lj, sq_t1, repo, eng, roster, deterministic=True, seed=0)
            self_det.append(r_det)
            bo_cands = [r_det]
            for sd in bo_seeds:
                bo_cands.append(_rollout_k12(model, st, lj, sq_t1, repo, eng, roster, deterministic=False, seed=sd))
            best_bo = max(bo_cands, key=lambda x: (x["cleared"], x["cleared"] and x["stars"] >= 3, -x["leaks"]))
            self_bo.append(best_bo)

            # 2) Track 2 on upstream pure_spec & comfort_full + Critic calibration across 4 diverse squads
            scores4 = critic_cache.score_candidates_t0(model, ctx, it["cal_squads"], device, alpha_star=alpha_star)
            for ci, (sq_c, sc_c) in enumerate(zip(it["cal_squads"], scores4)):
                rc = _rollout_k12(model, st, lj, sq_c, repo, eng, roster, deterministic=True, seed=0)
                if ci == 0:
                    pure_det.append(rc)
                elif ci == 1:
                    comf_det.append(rc)
                cal_probs.append(float(sc_c["star3_prob"]))
                cal_y_s3.append(1.0 if (rc["cleared"] and rc["stars"] >= 3) else 0.0)
                cal_y_clr.append(1.0 if rc["cleared"] else 0.0)
    finally:
        if was_train:
            model.train()

    auc_s3 = round(_roc_auc(cal_y_s3, cal_probs), 4)
    auc_clr = round(_roc_auc(cal_y_clr, cal_probs), 4)
    brier_s3 = round(_brier(cal_y_s3, cal_probs), 4)
    pos_rate = round(sum(cal_y_s3) / max(1, len(cal_y_s3)), 4)

    res = {
        "n_stages": len(eval_items),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "critic_t0": {
            "n_pairs": len(cal_probs),
            "pos_3star_rate": pos_rate,
            "auc_star3": auc_s3,
            "auc_clear": auc_clr,
            "brier_star3": brier_s3,
            "mean_pred_prob": round(sum(cal_probs) / max(1, len(cal_probs)), 4),
        },
        "self_t1_t2_det": {
            **_agg_outcomes(self_det),
            "avg_rarity": round(sum(self_rarities) / max(1, len(self_rarities)), 2),
        },
        "self_t1_t2_bo": {
            **_agg_outcomes(self_bo),
            "avg_rarity": round(sum(self_rarities) / max(1, len(self_rarities)), 2),
        },
        "on_upstream_pure_spec_det": _agg_outcomes(pure_det),
        "on_upstream_comfort_full_det": _agg_outcomes(comf_det),
    }
    return res


def _composite_coev_rank(ev: dict[str, Any]) -> float:
    return (
        0.35 * float(ev["self_t1_t2_det"]["star3"])
        + 0.20 * float(ev["on_upstream_pure_spec_det"]["star3"])
        + 0.15 * float(ev["on_upstream_comfort_full_det"]["star3"])
        + 0.20 * float(ev["critic_t0"]["auc_star3"])
        + 0.10 * float(ev["self_t1_t2_det"]["clear"])
        - 0.02 * float(ev["self_t1_t2_det"]["leaks"])
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--init-ckpt", default="records/tactical_transformer.pt")
    p.add_argument("--human-unions", required=True, help="JSON mapping stage_id -> {union: [[cid,slot],...], seeds: [...]}")
    p.add_argument("--eval-stages", required=True, help="Comma-separated or JSON file of held-out eval stage_ids")
    p.add_argument("--max-train-stages", type=int, default=180)
    p.add_argument("--updates", type=int, default=120)
    p.add_argument("--envs", type=int, default=16)
    p.add_argument("--steps-per-env", type=int, default=160)
    p.add_argument("--eval-every", type=int, default=30)
    p.add_argument("--lr", type=float, default=6e-5)
    p.add_argument("--critic-t0-lr", type=float, default=1e-4)
    p.add_argument("--alpha-star", type=float, default=0.08)
    p.add_argument("--star-budget-bonus", type=float, default=0.20)
    p.add_argument("--ban-threshold", type=float, default=0.14)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-best", required=True)
    p.add_argument("--out-final", required=True)
    p.add_argument("--report", required=True)
    args = p.parse_args()

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    t_all = time.perf_counter()

    raw_unions = json.loads(Path(args.human_unions).read_text(encoding="utf-8"))
    human_unions: dict[str, list[tuple[str, int]]] = {}
    seed_squads: dict[str, list[SquadKey]] = defaultdict(list)
    for sid, blob in raw_unions.items():
        if isinstance(blob, dict):
            human_unions[sid] = [(str(c), int(s)) for c, s in blob.get("union", [])]
            for sq in blob.get("seeds", []):
                seed_squads[sid].append(_canonical_squad([(str(c), int(s)) for c, s in sq]))
        else:
            human_unions[sid] = [(str(c), int(s)) for c, s in blob]

    # Also ingest K=12 seeds from records/placement_dataset.jsonl if present
    pds = Path("records/placement_dataset.jsonl")
    if pds.exists():
        pds_added = 0
        for line in pds.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            sid = str(r.get("stage_id") or "")
            units = r.get("units") or []
            if sid and len(units) >= 6:
                sq = _canonical_squad([(str(u.get("char_id") or ""), int(u.get("skill_slot") or 1)) for u in units if u.get("char_id")])
                if sq:
                    seed_squads[sid].append(sq)
                    human_unions.setdefault(sid, [])
                    existing = set(human_unions[sid])
                    for item in sq:
                        if item not in existing:
                            human_unions[sid].append(item)
                            existing.add(item)
                    pds_added += 1
        print(f"[DATA] Ingested {pds_added} placement_dataset.jsonl seed squads", flush=True)

    eval_p = Path(args.eval_stages)
    if eval_p.exists():
        eval_sids = list(json.loads(eval_p.read_text(encoding="utf-8")))
    else:
        eval_sids = [s.strip() for s in args.eval_stages.split(",") if s.strip()]
    eval_set = set(eval_sids) | {"main_00-01", "main_00-07"}

    # Balance training stages across main/hard/sub/wk/act excluding all eval stages
    fams: dict[str, list[str]] = defaultdict(list)
    for sid in sorted(human_unions):
        if sid in eval_set or sid.startswith("camp_"):
            continue
        pref = sid.split("_")[0]
        fam = pref if pref in ("main", "hard", "sub", "wk") else "act"
        fams[fam].append(sid)

    rng_sel = random.Random(args.seed)
    for lst in fams.values():
        rng_sel.shuffle(lst)
    train_sids: list[str] = []
    # Take balanced mix across families up to max_train_stages
    order = ["main", "sub", "wk", "hard", "act"]
    idx_map = {f: 0 for f in order}
    while len(train_sids) < args.max_train_stages:
        progressed = False
        for f in order:
            if idx_map[f] < len(fams[f]) and len(train_sids) < args.max_train_stages:
                train_sids.append(fams[f][idx_map[f]])
                idx_map[f] += 1
                progressed = True
        if not progressed:
            break
    print(f"[DATA] selected {len(train_sids)} train stages (excluded {len(eval_set)} eval stages)", flush=True)

    repo = StageRepository()
    eng = LoadoutSimilarityEngine.from_artifacts()
    roster = UserRoster()

    model, init_extra = TacticalTransformer.load_checkpoint(Path(args.init_ckpt))
    ref_model = copy.deepcopy(model)
    model.to(device)
    ref_model.to(device).eval()
    print(f"[INIT] loaded {args.init_ckpt} on {device} (extra_upd={init_extra.get('best_update') or init_extra.get('update')})", flush=True)

    cfg = CoevolutionConfig(
        updates=args.updates,
        envs=args.envs,
        steps_per_env=args.steps_per_env,
        lr=args.lr,
        critic_t0_lr=args.critic_t0_lr,
        alpha_star=args.alpha_star,
        star_budget_bonus=args.star_budget_bonus,
        ban_threshold=args.ban_threshold,
        seed=args.seed,
    )

    eval_cache = StageT0CriticCache(eng, max_units=cfg.max_units)
    eval_items = _prepare_heldout_benchmark(eval_sids, human_unions, repo, eng, eval_cache, roster, pool_size=30)

    # Baseline eval at upd=0 (before co-evolution)
    ev0 = _evaluate_model(model, eval_items, eval_cache, repo, eng, roster, device, alpha_star=cfg.alpha_star)
    best_rank = _composite_coev_rank(ev0)
    best_upd = 0
    best_eval = ev0
    model.save_checkpoint(Path(args.out_best), extra={"coev_update": 0, "rank": best_rank, "eval": ev0})
    print(
        f"[EVAL@  0 *] rank={best_rank:.4f} | AUC_3*={ev0['critic_t0']['auc_star3']:.3f} Brier={ev0['critic_t0']['brier_star3']:.3f} | "
        f"Self(det)={ev0['self_t1_t2_det']['clear']:.3f}/{ev0['self_t1_t2_det']['star3']:.3f} (★{ev0['self_t1_t2_det']['avg_rarity']:.2f}) "
        f"bo={ev0['self_t1_t2_bo']['clear']:.3f}/{ev0['self_t1_t2_bo']['star3']:.3f} | "
        f"PureSpec={ev0['on_upstream_pure_spec_det']['clear']:.3f}/{ev0['on_upstream_pure_spec_det']['star3']:.3f} | "
        f"Comfort={ev0['on_upstream_comfort_full_det']['clear']:.3f}/{ev0['on_upstream_comfort_full_det']['star3']:.3f}",
        flush=True,
    )

    def _on_eval(upd: int, cur_model: TacticalTransformer, _cc: StageT0CriticCache) -> dict[str, Any]:
        nonlocal best_rank, best_upd, best_eval
        ev = _evaluate_model(cur_model, eval_items, eval_cache, repo, eng, roster, device, alpha_star=cfg.alpha_star)
        rk = _composite_coev_rank(ev)
        star = ""
        if rk > best_rank:
            best_rank = rk
            best_upd = upd
            best_eval = ev
            cur_model.save_checkpoint(Path(args.out_best), extra={"coev_update": upd, "rank": rk, "eval": ev})
            star = " *"
        print(
            f"[EVAL@{upd:3d}{star}] rank={rk:.4f} | AUC_3*={ev['critic_t0']['auc_star3']:.3f} Brier={ev['critic_t0']['brier_star3']:.3f} | "
            f"Self(det)={ev['self_t1_t2_det']['clear']:.3f}/{ev['self_t1_t2_det']['star3']:.3f} (★{ev['self_t1_t2_det']['avg_rarity']:.2f}) "
            f"bo={ev['self_t1_t2_bo']['clear']:.3f}/{ev['self_t1_t2_bo']['star3']:.3f} | "
            f"PureSpec={ev['on_upstream_pure_spec_det']['clear']:.3f}/{ev['on_upstream_pure_spec_det']['star3']:.3f} | "
            f"Comfort={ev['on_upstream_comfort_full_det']['clear']:.3f}/{ev['on_upstream_comfort_full_det']['star3']:.3f}",
            flush=True,
        )
        return ev

    history, ban_tracker, _cc = run_coevolution_train(
        model,
        ref_model,
        train_stage_ids=train_sids,
        human_unions=human_unions,
        seed_squads_by_stage=seed_squads,
        repo=repo,
        eng=eng,
        cfg=cfg,
        device=device,
        eval_every=args.eval_every,
        eval_callback=_on_eval,
    )

    model.save_checkpoint(Path(args.out_final), extra={"coev_update": args.updates, "best_update": best_upd, "best_rank": best_rank})

    up_baselines = {}
    for mode in ("pure_spec", "comfort_full"):
        up_baselines[mode] = {
            "avg_rarity": round(sum(it["up_modes"][mode]["avg_rarity"] for it in eval_items) / max(1, len(eval_items)), 2),
            "up_place_sim": _agg_outcomes([it["up_modes"][mode]["up_place_sim"] for it in eval_items]),
            "up_full_opt": _agg_outcomes([it["up_modes"][mode]["up_full_opt"] for it in eval_items]),
        }

    report = {
        "config": vars(args),
        "n_train_stages_requested": len(train_sids),
        "n_eval_stages": len(eval_items),
        "eval_stage_ids": [it["stage_id"] for it in eval_items],
        "upstream_baselines": up_baselines,
        "eval_init": ev0,
        "best_update": best_upd,
        "best_rank": round(best_rank, 4),
        "best_eval": best_eval,
        "final_eval": history[-1].get("eval") if history else ev0,
        "final_banned_ops": sorted(ban_tracker.banned_ops),
        "top_used_ops": ban_tracker.top_ops(15),
        "history": history,
        "elapsed_sec": round(time.perf_counter() - t_all, 1),
    }
    rep_p = Path(args.report)
    rep_p.parent.mkdir(parents=True, exist_ok=True)
    rep_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[COEV_DONE] elapsed={report['elapsed_sec']}s | best_upd={best_upd} (rank={best_rank:.4f}) -> {rep_p}", flush=True)


if __name__ == "__main__":
    main()
