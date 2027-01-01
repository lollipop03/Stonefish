"""Fair head-to-head comparison: upstream/main placement+default sim vs RCSP checkpoints.

Compares:
  - upstream_b1 / upstream_b4: `PlacementModelManager` (`records/placement_transformer.pt` +
    K>=10 routing to `records/placement_transformer_large.pt`) with beam=1 / best-of-4 simulated
    by `simulate_stage_battle(..., level_json=..., stage_repo=..., use_native=True)`.
  - bc_det, ppo425_det, ppo550_det: greedy (`deterministic=True`) RCSP rollouts on the exact
    same stage, squad, roster, `level_*.json`, and Rust engine (`dt=0.20`).
  - ppo425_stoch / ppo550_stoch: stochastic rollouts across `--stoch-seeds` (default 0,1,2,3,4),
    reporting per-seed metrics, 5-seed mean±std, and best-of-5 (`bo5`) per record.

Outputs full per-record results, aggregate tables, exact two-sided McNemar paired tests, and
subgroup breakdowns (Eval C per-stage, Eval D per-family, strictly unseen by both, K<10 vs K>=10).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import torch

from src.ml.active_learner import RecommendedSquadMember, _classify_unit_role
from src.ml.placement_transformer import get_default_placement_manager
from src.ml.rcsp.bc_rest_em import _initial_hints
from src.ml.rcsp.rl_v2 import V2Config, collect_rollout
from src.ml.rcsp.stats import paired_binary
from src.ml.rcsp.tile_observation import GRID_H, GRID_W, TileAwareObservationBuilder
from src.ml.rl_model import TacticalTransformer
from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.battle_sim import simulate_stage_battle
from src.sim.native_rl_env import NativeTacticalEnv
from src.sim.sim_to_real_audit import _build_roster_from_squad, _resolve_loadout
from src.sim.stage import StageRepository


def _clean_static(row: dict[str, Any]) -> bool:
    return bool(
        row.get("is_clean_stage")
        and not row.get("is_annihilation")
        and not row.get("has_redeploy_dup")
        and not row.get("has_invalid_tile")
        and row.get("engine") == "rust"
    )


def _family_of(stage_id: str) -> str:
    pref = str(stage_id).split("_")[0]
    return pref if pref in ("main", "hard", "sub", "wk") else "act"


def _build_members(
    eng: LoadoutSimilarityEngine, squad: Sequence[dict[str, Any]]
) -> tuple[list[RecommendedSquadMember], list[str]]:
    members: list[RecommendedSquadMember] = []
    missing: list[str] = []
    for m in squad:
        cid = str(m.get("char_id") or "")
        if not cid:
            continue
        lo = _resolve_loadout(eng, cid, int(m.get("skill_slot", 1)))
        if lo is None:
            missing.append(cid)
            continue
        members.append(
            RecommendedSquadMember(
                loadout=lo,
                phase=max(0, min(2, int(m.get("phase", 2)))),
                level=max(1, min(90, int(m.get("level", 90)))),
                spec_cost=0.0,
                primary_gate_idx=0,
                primary_gate_name="",
                synergy_scale=1.0,
                role_tag=_classify_unit_role(lo),
            )
        )
    return members, missing


def _load_eligible_episodes(
    records_path: Path,
    ledger_path: Path,
    *,
    repo: StageRepository,
    eng: LoadoutSimilarityEngine,
    stage_cache: dict[str, Any],
    level_json_cache: dict[str, dict[str, Any] | None],
    upstream_trained_sids: set[str],
    max_units: int,
    dt: float,
    ticks_per_step: int,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    ledger = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    eligible = [r for r in ledger if _clean_static(r)]
    wanted = {str(r.get("record_id") or "") for r in eligible}
    raw_records: dict[str, dict[str, Any]] = {}
    with records_path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            rid = str(rec.get("record_id") or "")
            if rid in wanted:
                raw_records[rid] = rec
                if len(raw_records) == len(wanted):
                    break
    eligible = [r for r in eligible if str(r.get("record_id") or "") in raw_records]
    eligible.sort(key=lambda r: (str(r.get("stage_id") or ""), str(r.get("record_id") or "")))

    episodes: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    for audit in eligible:
        rid = str(audit["record_id"])
        rec = raw_records[rid]
        sid = str(rec["stage_id"])
        if sid not in stage_cache:
            stage_cache[sid] = repo.load_stage(sid)
        stage = stage_cache[sid]
        if sid not in level_json_cache:
            level_json_cache[sid] = repo.load_level_json_for_stage(stage.stage_id)
        level_json = level_json_cache[sid]
        rows = len(stage.tile_grid)
        cols = len(stage.tile_grid[0]) if rows else 0
        if not (0 < rows <= GRID_H and 0 < cols <= GRID_W):
            skipped.append({"record_id": rid, "stage_id": sid, "reason": "grid exceeds 12x16"})
            continue
        squad = rec.get("squad") or []
        roster = _build_roster_from_squad(squad, eng=eng)
        hints = _initial_hints(stage, squad, eng, roster)
        if not hints:
            skipped.append({"record_id": rid, "stage_id": sid, "reason": "no legal template placement"})
            continue
        if len(hints) > max_units:
            skipped.append({"record_id": rid, "stage_id": sid, "reason": "squad exceeds max_units"})
            continue
        members, missing = _build_members(eng, squad)
        if missing or not members:
            skipped.append({"record_id": rid, "stage_id": sid, "reason": f"missing members: {missing[:3]}"})
            continue
        cm = bool(rec.get("challenge_mode", False))
        env = NativeTacticalEnv(
            stage,
            hints,
            roster=roster,
            level_json=level_json,
            stage_repo=repo,
            challenge_mode=cm,
            dt=dt,
            ticks_per_step=ticks_per_step,
        )
        builder = TileAwareObservationBuilder(stage, hints, max_units=max_units, level_json=level_json)
        env.tile_observation_builder = builder
        episodes.append(
            {
                "record_id": rid,
                "stage_id": sid,
                "family": _family_of(sid),
                "squad_size": len(members),
                "upstream_seen": bool(sid in upstream_trained_sids or stage.stage_id in upstream_trained_sids),
                "challenge_mode": cm,
                "stage": stage,
                "level_json": level_json,
                "roster": roster,
                "hints": hints,
                "members": members,
                "env": env,
                "builder": builder,
            }
        )
    return episodes, skipped


def _aggregate_rows(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {
            "n": 0,
            "clear_recall": 0.0,
            "star3_recall": 0.0,
            "avg_leaks": 0.0,
            "invalid_deploys_total": 0,
        }
    return {
        "n": n,
        "clear_recall": round(sum(1 for r in rows if r["cleared"]) / n, 4),
        "star3_recall": round(sum(1 for r in rows if r["cleared"] and int(r["stars"]) >= 3) / n, 4),
        "avg_leaks": round(sum(int(r["leaks"]) for r in rows) / n, 3),
        "invalid_deploys_total": sum(int(r.get("invalid_deploys", 0)) for r in rows),
    }


def _aggregate_multi_seed(per_seed_aggs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not per_seed_aggs:
        return {}
    def ms(key: str) -> dict[str, float]:
        vals = [float(a[key]) for a in per_seed_aggs]
        std = statistics.pstdev(vals) if len(vals) > 1 else 0.0
        return {"mean": round(sum(vals) / len(vals), 4), "std": round(std, 4)}
    return {
        "n": int(per_seed_aggs[0]["n"]),
        "num_seeds": len(per_seed_aggs),
        "clear_recall": ms("clear_recall"),
        "star3_recall": ms("star3_recall"),
        "avg_leaks": ms("avg_leaks"),
        "invalid_deploys_total": sum(int(a["invalid_deploys_total"]) for a in per_seed_aggs),
    }


def _best_of_k(seed_row_lists: Sequence[Sequence[dict[str, Any]]]) -> list[dict[str, Any]]:
    by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rows in seed_row_lists:
        for r in rows:
            by_id[str(r["record_id"])].append(r)
    out: list[dict[str, Any]] = []
    for rid in sorted(by_id):
        best = max(
            by_id[rid],
            key=lambda x: (
                bool(x["cleared"]),
                bool(x["cleared"] and int(x["stars"]) >= 3),
                -int(x["leaks"]),
            ),
        )
        out.append(dict(best))
    return out


def _paired_contrast(
    rows_a: Sequence[dict[str, Any]],
    rows_b: Sequence[dict[str, Any]],
    label_a: str,
    label_b: str,
) -> dict[str, Any]:
    a_clr = {str(r["record_id"]): bool(r["cleared"]) for r in rows_a}
    b_clr = {str(r["record_id"]): bool(r["cleared"]) for r in rows_b}
    a_s3 = {str(r["record_id"]): bool(r["cleared"] and int(r["stars"]) >= 3) for r in rows_a}
    b_s3 = {str(r["record_id"]): bool(r["cleared"] and int(r["stars"]) >= 3) for r in rows_b}
    return {
        "clear": paired_binary(a_clr, b_clr, label_a=label_a, label_b=label_b, metric="cleared").__dict__,
        "star3": paired_binary(a_s3, b_s3, label_a=label_a, label_b=label_b, metric="star3").__dict__,
    }


def _run_upstream_arm(
    episodes: Sequence[dict[str, Any]],
    manager: Any,
    repo: StageRepository,
    *,
    beams: int,
    dt: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    b1_rows: list[dict[str, Any]] = []
    b4_rows: list[dict[str, Any]] = []
    empty_beams = 0
    errors: list[dict[str, str]] = []
    t0 = time.perf_counter()

    for i, ep in enumerate(episodes, 1):
        rid = ep["record_id"]
        sid = ep["stage_id"]
        base_meta = {
            "record_id": rid,
            "stage_id": sid,
            "family": ep["family"],
            "squad_size": ep["squad_size"],
            "upstream_seen": ep["upstream_seen"],
        }
        try:
            scored = manager.generate_beam_operator_placements(
                ep["stage"], list(ep["members"]), beam_width=max(1, int(beams))
            )
        except Exception as exc:
            errors.append({"record_id": rid, "stage_id": sid, "error": f"beam:{type(exc).__name__}: {exc}"})
            scored = []

        beam_results: list[dict[str, Any]] = []
        for bi, beam in enumerate(scored):
            if not getattr(beam, "hints", None):
                continue
            try:
                res = simulate_stage_battle(
                    ep["stage"],
                    list(beam.hints),
                    level_json=ep["level_json"],
                    stage_repo=repo,
                    roster=ep["roster"],
                    challenge_mode=ep["challenge_mode"],
                    dt=dt,
                    use_native=True,
                )
                beam_results.append(
                    {
                        **base_meta,
                        "beam_idx": bi,
                        "cleared": bool(res.cleared),
                        "stars": int(res.stars),
                        "leaks": int(res.leaked_count),
                        "enemies_killed": int(res.enemies_killed),
                        "invalid_deploys": 0,
                        "terminal": True,
                        "empty_beam": False,
                    }
                )
            except Exception as exc:
                errors.append({"record_id": rid, "stage_id": sid, "error": f"sim_b{bi}:{type(exc).__name__}: {exc}"})

        if not beam_results:
            empty_beams += 1
            fail_row = {
                **base_meta,
                "beam_idx": -1,
                "cleared": False,
                "stars": 0,
                "leaks": 999,
                "enemies_killed": 0,
                "invalid_deploys": 0,
                "terminal": False,
                "empty_beam": True,
            }
            b1_rows.append(dict(fail_row))
            b4_rows.append(dict(fail_row))
        else:
            b1_rows.append(dict(beam_results[0]))
            best = max(
                beam_results,
                key=lambda x: (
                    bool(x["cleared"]),
                    bool(x["cleared"] and int(x["stars"]) >= 3),
                    -int(x["leaks"]),
                    int(x["enemies_killed"]),
                ),
            )
            b4_rows.append(dict(best))
        if i % 25 == 0 or i == len(episodes):
            print(f"  [upstream] {i}/{len(episodes)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    meta = {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "empty_beams": empty_beams,
        "errors_count": len(errors),
        "errors_sample": errors[:10],
    }
    return b1_rows, b4_rows, meta


def _run_rcsp_arm(
    episodes: Sequence[dict[str, Any]],
    model: TacticalTransformer,
    *,
    label: str,
    deterministic: bool,
    seed: int,
    max_units: int,
    max_steps: int,
    max_ticks: int,
    ticks_per_step: int,
    dt: float,
) -> tuple[list[dict[str, Any]], float]:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    cfg = V2Config(
        updates=1,
        envs=1,
        steps_per_env=max_steps,
        squad_size=12,
        max_units=max_units,
        dt=dt,
        ticks_per_step=ticks_per_step,
        max_ticks=max_ticks,
        event_mode=True,
        shaping=False,
        tile_aware=True,
        seed=seed,
    )
    rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for ep in episodes:
        env = ep["env"]
        builder = ep["builder"]
        builder.reset()
        env.tile_observation_builder = builder
        transitions = collect_rollout(model, [env], cfg, deterministic=deterministic)
        sim = env.raw.result()
        live = [t for t in transitions if t.action >= 0]
        rows.append(
            {
                "record_id": ep["record_id"],
                "stage_id": ep["stage_id"],
                "family": ep["family"],
                "squad_size": ep["squad_size"],
                "upstream_seen": ep["upstream_seen"],
                "cleared": bool(sim.cleared),
                "stars": int(sim.stars),
                "leaks": int(sim.leaked_count),
                "invalid_deploys": sum(1 for t in live if t.action < max_units and not t.deploy_valid),
                "terminal": bool(env.is_done()),
            }
        )
    elapsed = round(time.perf_counter() - t0, 1)
    agg = _aggregate_rows(rows)
    print(
        f"  [{label}] n={agg['n']} clr={agg['clear_recall']:.4f} 3*={agg['star3_recall']:.4f} "
        f"lk={agg['avg_leaks']:.3f} inv={agg['invalid_deploys_total']} ({elapsed:.1f}s)",
        flush=True,
    )
    return rows, elapsed


def _subgroup_table(arm_rows: dict[str, list[dict[str, Any]]], key_fn) -> dict[str, dict[str, Any]]:
    groups: set[str] = set()
    for rows in arm_rows.values():
        for r in rows:
            groups.add(str(key_fn(r)))
    out: dict[str, dict[str, Any]] = {}
    for g in sorted(groups):
        out[g] = {}
        for arm, rows in arm_rows.items():
            sub = [r for r in rows if str(key_fn(r)) == g]
            out[g][arm] = _aggregate_rows(sub)
    return out


def _subgroup_multi_seed(
    stoch_rows_by_seed: dict[str, list[list[dict[str, Any]]]], key_fn
) -> dict[str, dict[str, Any]]:
    groups: set[str] = set()
    for seed_lists in stoch_rows_by_seed.values():
        for rows in seed_lists:
            for r in rows:
                groups.add(str(key_fn(r)))
    out: dict[str, dict[str, Any]] = {}
    for g in sorted(groups):
        out[g] = {}
        for arm, seed_lists in stoch_rows_by_seed.items():
            per_seed = [_aggregate_rows([r for r in rows if str(key_fn(r)) == g]) for rows in seed_lists]
            out[g][arm] = _aggregate_multi_seed(per_seed)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--bc-ckpt", required=True)
    p.add_argument("--ppo425-ckpt", required=True)
    p.add_argument("--ppo550-ckpt", required=True)
    p.add_argument("--eval-a-records", required=True)
    p.add_argument("--eval-a-ledger", required=True)
    p.add_argument("--eval-b-records", required=True)
    p.add_argument("--eval-b-ledger", required=True)
    p.add_argument("--eval-c-records", required=True)
    p.add_argument("--eval-c-ledger", required=True)
    p.add_argument("--eval-d-records", default="")
    p.add_argument("--eval-d-ledger", default="")
    p.add_argument("--stoch-seeds", default="0,1,2,3,4")
    p.add_argument("--beams", type=int, default=4)
    p.add_argument("--dt", type=float, default=0.20)
    p.add_argument("--ticks-per-step", type=int, default=1)
    p.add_argument("--max-ticks", type=int, default=300)
    p.add_argument("--max-steps", type=int, default=200)
    p.add_argument("--max-units", type=int, default=24)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    stoch_seeds = [int(x.strip()) for x in args.stoch_seeds.split(",") if x.strip()]
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    print(f"[CMP] device={device} | stoch_seeds={stoch_seeds} | beams={args.beams}", flush=True)

    t_all = time.perf_counter()
    repo = StageRepository()
    eng = LoadoutSimilarityEngine.from_artifacts()
    manager = get_default_placement_manager()
    upstream_trained_sids = set(getattr(manager, "trained_stage_ids", set()) or set())
    print(
        f"[UPSTREAM] trained_examples={manager.trained_examples} | trained_stages={len(upstream_trained_sids)} | "
        f"has_large={manager.large_model is not None} | model_path={manager.model_path}",
        flush=True,
    )

    bc_model, bc_extra = TacticalTransformer.load_checkpoint(Path(args.bc_ckpt))
    ppo425_model, ppo425_extra = TacticalTransformer.load_checkpoint(Path(args.ppo425_ckpt))
    ppo550_model, ppo550_extra = TacticalTransformer.load_checkpoint(Path(args.ppo550_ckpt))
    for m in (bc_model, ppo425_model, ppo550_model):
        m.to(device).eval()
    print(
        f"[CKPTS] bc_best_ep={bc_extra.get('best_epoch')} | "
        f"ppo425_upd={ppo425_extra.get('best_update') or ppo425_extra.get('update')} | "
        f"ppo550_upd={ppo550_extra.get('last_update') or ppo550_extra.get('update')}",
        flush=True,
    )

    splits: list[tuple[str, Path, Path]] = [
        ("eval_a_main00_01_07", Path(args.eval_a_records), Path(args.eval_a_ledger)),
        ("eval_b_unseen_prologue", Path(args.eval_b_records), Path(args.eval_b_ledger)),
        ("eval_c_unseen_midgame", Path(args.eval_c_records), Path(args.eval_c_ledger)),
    ]
    if args.eval_d_records and args.eval_d_ledger:
        splits.append(("eval_d_unseen_200", Path(args.eval_d_records), Path(args.eval_d_ledger)))

    stage_cache: dict[str, Any] = {}
    level_json_cache: dict[str, dict[str, Any] | None] = {}

    report_splits: dict[str, Any] = {}
    combined_cd_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    combined_cd_stoch: dict[str, list[list[dict[str, Any]]]] = {
        "ppo425_stoch": [[] for _ in stoch_seeds],
        "ppo550_stoch": [[] for _ in stoch_seeds],
    }

    for split_name, rec_p, led_p in splits:
        print(f"\n================ {split_name} ================", flush=True)
        episodes, skipped = _load_eligible_episodes(
            rec_p,
            led_p,
            repo=repo,
            eng=eng,
            stage_cache=stage_cache,
            level_json_cache=level_json_cache,
            upstream_trained_sids=upstream_trained_sids,
            max_units=args.max_units,
            dt=args.dt,
            ticks_per_step=args.ticks_per_step,
        )
        seen_cnt = sum(1 for e in episodes if e["upstream_seen"])
        k_ge10 = sum(1 for e in episodes if e["squad_size"] >= 10)
        fam_cnt = dict(Counter(e["family"] for e in episodes))
        print(
            f"  eligible={len(episodes)} skipped={len(skipped)} | upstream_seen={seen_cnt}/{len(episodes)} | "
            f"K>=10={k_ge10}/{len(episodes)} | families={fam_cnt}",
            flush=True,
        )

        up_b1, up_b4, up_meta = _run_upstream_arm(episodes, manager, repo, beams=args.beams, dt=args.dt)
        print(
            f"  [upstream_b1] {_aggregate_rows(up_b1)} | [upstream_b4] {_aggregate_rows(up_b4)} | "
            f"empty={up_meta['empty_beams']} errs={up_meta['errors_count']}",
            flush=True,
        )

        bc_det, bc_s = _run_rcsp_arm(
            episodes, bc_model, label="bc_det", deterministic=True, seed=0,
            max_units=args.max_units, max_steps=args.max_steps, max_ticks=args.max_ticks,
            ticks_per_step=args.ticks_per_step, dt=args.dt,
        )
        p425_det, p425_s = _run_rcsp_arm(
            episodes, ppo425_model, label="ppo425_det", deterministic=True, seed=0,
            max_units=args.max_units, max_steps=args.max_steps, max_ticks=args.max_ticks,
            ticks_per_step=args.ticks_per_step, dt=args.dt,
        )
        p550_det, p550_s = _run_rcsp_arm(
            episodes, ppo550_model, label="ppo550_det", deterministic=True, seed=0,
            max_units=args.max_units, max_steps=args.max_steps, max_ticks=args.max_ticks,
            ticks_per_step=args.ticks_per_step, dt=args.dt,
        )

        p425_seed_rows: list[list[dict[str, Any]]] = []
        p550_seed_rows: list[list[dict[str, Any]]] = []
        for s in stoch_seeds:
            r425, _ = _run_rcsp_arm(
                episodes, ppo425_model, label=f"ppo425_s{s}", deterministic=False, seed=s,
                max_units=args.max_units, max_steps=args.max_steps, max_ticks=args.max_ticks,
                ticks_per_step=args.ticks_per_step, dt=args.dt,
            )
            r550, _ = _run_rcsp_arm(
                episodes, ppo550_model, label=f"ppo550_s{s}", deterministic=False, seed=s,
                max_units=args.max_units, max_steps=args.max_steps, max_ticks=args.max_ticks,
                ticks_per_step=args.ticks_per_step, dt=args.dt,
            )
            p425_seed_rows.append(r425)
            p550_seed_rows.append(r550)

        p425_bo5 = _best_of_k(p425_seed_rows)
        p550_bo5 = _best_of_k(p550_seed_rows)
        print(f"  [ppo425_bo{len(stoch_seeds)}] {_aggregate_rows(p425_bo5)}", flush=True)
        print(f"  [ppo550_bo{len(stoch_seeds)}] {_aggregate_rows(p550_bo5)}", flush=True)

        arm_rows = {
            "upstream_b1": up_b1,
            "upstream_b4": up_b4,
            "bc_det": bc_det,
            "ppo425_det": p425_det,
            "ppo550_det": p550_det,
            "ppo425_bo5": p425_bo5,
            "ppo550_bo5": p550_bo5,
        }
        stoch_dict = {"ppo425_stoch": p425_seed_rows, "ppo550_stoch": p550_seed_rows}

        if split_name in ("eval_c_unseen_midgame", "eval_d_unseen_200"):
            for k, v in arm_rows.items():
                combined_cd_rows[k].extend(v)
            for idx_s in range(len(stoch_seeds)):
                combined_cd_stoch["ppo425_stoch"][idx_s].extend(p425_seed_rows[idx_s])
                combined_cd_stoch["ppo550_stoch"][idx_s].extend(p550_seed_rows[idx_s])

        paired = {
            "upstream_b1_vs_ppo425_det": _paired_contrast(up_b1, p425_det, "upstream_b1", "ppo425_det"),
            "upstream_b1_vs_ppo550_det": _paired_contrast(up_b1, p550_det, "upstream_b1", "ppo550_det"),
            "upstream_b4_vs_ppo425_det": _paired_contrast(up_b4, p425_det, "upstream_b4", "ppo425_det"),
            "upstream_b4_vs_ppo550_det": _paired_contrast(up_b4, p550_det, "upstream_b4", "ppo550_det"),
            "upstream_b4_vs_ppo425_bo5": _paired_contrast(up_b4, p425_bo5, "upstream_b4", "ppo425_bo5"),
            "upstream_b4_vs_ppo550_bo5": _paired_contrast(up_b4, p550_bo5, "upstream_b4", "ppo550_bo5"),
            "ppo425_det_vs_ppo550_det": _paired_contrast(p425_det, p550_det, "ppo425_det", "ppo550_det"),
            "bc_det_vs_ppo425_det": _paired_contrast(bc_det, p425_det, "bc_det", "ppo425_det"),
            "bc_det_vs_ppo550_det": _paired_contrast(bc_det, p550_det, "bc_det", "ppo550_det"),
        }

        subgroups: dict[str, Any] = {}
        if split_name == "eval_c_unseen_midgame":
            subgroups["by_stage"] = _subgroup_table(arm_rows, lambda r: r["stage_id"])
            subgroups["by_stage_stoch"] = _subgroup_multi_seed(stoch_dict, lambda r: r["stage_id"])
        if split_name == "eval_d_unseen_200":
            subgroups["by_family"] = _subgroup_table(arm_rows, lambda r: r["family"])
            subgroups["by_family_stoch"] = _subgroup_multi_seed(stoch_dict, lambda r: r["family"])
        if split_name in ("eval_c_unseen_midgame", "eval_d_unseen_200"):
            subgroups["by_upstream_seen"] = _subgroup_table(
                arm_rows, lambda r: "seen" if r["upstream_seen"] else "unseen"
            )
            subgroups["by_upstream_seen_stoch"] = _subgroup_multi_seed(
                stoch_dict, lambda r: "seen" if r["upstream_seen"] else "unseen"
            )

        report_splits[split_name] = {
            "n_eligible": len(episodes),
            "skipped": skipped,
            "upstream_seen_count": seen_cnt,
            "squad_ge10_count": k_ge10,
            "families": fam_cnt,
            "upstream_meta": up_meta,
            "timing_sec": {"bc_det": bc_s, "ppo425_det": p425_s, "ppo550_det": p550_s},
            "summary": {
                **{k: _aggregate_rows(v) for k, v in arm_rows.items()},
                "ppo425_stoch": _aggregate_multi_seed([_aggregate_rows(r) for r in p425_seed_rows]),
                "ppo550_stoch": _aggregate_multi_seed([_aggregate_rows(r) for r in p550_seed_rows]),
                "ppo425_stoch_per_seed": {str(s): _aggregate_rows(r) for s, r in zip(stoch_seeds, p425_seed_rows)},
                "ppo550_stoch_per_seed": {str(s): _aggregate_rows(r) for s, r in zip(stoch_seeds, p550_seed_rows)},
            },
            "paired_mcnemar": paired,
            "subgroups": subgroups,
            "records": {
                **arm_rows,
                "ppo425_stoch_per_seed": {str(s): r for s, r in zip(stoch_seeds, p425_seed_rows)},
                "ppo550_stoch_per_seed": {str(s): r for s, r in zip(stoch_seeds, p550_seed_rows)},
            },
        }

    cd_squad_breakdown = {}
    if combined_cd_rows:
        cd_squad_breakdown = {
            "by_squad_size": _subgroup_table(
                dict(combined_cd_rows), lambda r: "K>=10" if int(r["squad_size"]) >= 10 else "K<10"
            ),
            "by_squad_size_stoch": _subgroup_multi_seed(
                combined_cd_stoch, lambda r: "K>=10" if int(r["squad_size"]) >= 10 else "K<10"
            ),
            "by_upstream_seen": _subgroup_table(
                dict(combined_cd_rows), lambda r: "seen" if r["upstream_seen"] else "unseen"
            ),
            "by_upstream_seen_stoch": _subgroup_multi_seed(
                combined_cd_stoch, lambda r: "seen" if r["upstream_seen"] else "unseen"
            ),
        }

    out_report = {
        "protocol": {
            "device": str(device),
            "stoch_seeds": stoch_seeds,
            "beams": args.beams,
            "dt": args.dt,
            "ticks_per_step": args.ticks_per_step,
            "max_ticks": args.max_ticks,
            "max_steps": args.max_steps,
            "max_units": args.max_units,
            "upstream_model_path": str(manager.model_path),
            "upstream_large_loaded": manager.large_model is not None,
            "upstream_trained_examples": manager.trained_examples,
            "upstream_trained_stages_count": len(upstream_trained_sids),
            "upstream_trained_stage_ids": sorted(upstream_trained_sids),
            "bc_ckpt": args.bc_ckpt,
            "ppo425_ckpt": args.ppo425_ckpt,
            "ppo550_ckpt": args.ppo550_ckpt,
        },
        "splits": report_splits,
        "combined_cd_subgroups": cd_squad_breakdown,
        "elapsed_sec": round(time.perf_counter() - t_all, 1),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[CMP_DONE] elapsed={out_report['elapsed_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
