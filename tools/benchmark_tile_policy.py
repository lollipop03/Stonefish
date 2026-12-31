"""First P3-aligned benchmark for a tile-aware policy on upstream Clean Static Core records.

Upstream `todo.md` P3 asks for a high-confidence curriculum (`Clean Static Core` + implemented
mechanics) and a negative/precision gate. This benchmark uses the **record-level audit ledger**
from `sim_to_real_audit --outcomes` to select the same clean-static subset, then runs the agent on
the same stage/squad episodes. It deliberately reports whether the policy is trained or a
seeded random initialization; it is not a claim that an untrained checkpoint is competitive.

Example (local full-action corpus stays local / gitignored):

    python -m src.sim.sim_to_real_audit \
      --records records/zoot_full_actions.jsonl --max-records 100 \
      --out /tmp/clean-report.json --outcomes /tmp/clean-ledger.jsonl --no-camp
    python -m tools.benchmark_tile_policy \
      --records records/zoot_full_actions.jsonl --ledger /tmp/clean-ledger.jsonl \
      --limit 21 --out /tmp/tile-policy-clean-core.json
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any, Sequence

import torch

from src.ml.rcsp.bc_rest_em import _initial_hints
from src.ml.rcsp.rl_v2 import V2Config, collect_rollout
from src.ml.rcsp.stats import paired_binary
from src.ml.rcsp.tile_observation import GRID_H, GRID_W, TileAwareObservationBuilder
from src.ml.rl_model import TacticalTransformer, TransformerConfig
from src.sim.sim_to_real_audit import _build_roster_from_squad
from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.native_rl_env import NativeTacticalEnv
from src.sim.stage import StageRepository


def _clean_static(row: dict[str, Any]) -> bool:
    return bool(
        row.get("is_clean_stage")
        and not row.get("is_annihilation")
        and not row.get("has_redeploy_dup")
        and not row.get("has_invalid_tile")
        and row.get("engine") == "rust"
    )


def run(
    *,
    records_path: Path,
    ledger_path: Path,
    limit: int,
    seed: int,
    checkpoint: Path | None,
    exclude_stages: Sequence[str],
    min_squad_size: int,
    max_squad_size: int,
    dt: float,
    ticks_per_step: int,
    max_ticks: int,
    max_steps: int,
    max_units: int,
    preset: str,
    out_path: Path | None = None,
    model: TacticalTransformer | None = None,
    repo: StageRepository | None = None,
    eng: LoadoutSimilarityEngine | None = None,
    stage_cache: dict[str, Any] | None = None,
    level_json_cache: dict[str, dict[str, Any] | None] | None = None,
    env_cache: dict[tuple[str, str], tuple[NativeTacticalEnv, TileAwareObservationBuilder]] | None = None,
    quiet: bool = False,
) -> dict[str, Any]:
    ledger = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines()]
    excluded = {s.strip() for s in exclude_stages if s.strip()}
    eligible = [
        r for r in ledger
        if _clean_static(r) and str(r.get("stage_id", "")) not in excluded
    ]
    wanted = {str(r.get("record_id") or "") for r in eligible}
    raw_records: dict[str, dict[str, Any]] = {}
    # Stream records instead of materializing the entire multi-GB local corpus in memory.
    with records_path.open(encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)
            record_id = str(record.get("record_id") or "")
            if record_id in wanted:
                raw_records[record_id] = record
                if len(raw_records) == len(wanted):
                    break
    eligible = [r for r in eligible if str(r.get("record_id") or "") in raw_records]
    eligible = [
        r for r in eligible
        if min_squad_size <= len(raw_records[str(r.get("record_id") or "")].get("squad") or []) <= max_squad_size
    ]
    eligible.sort(key=lambda r: (r.get("stage_id", ""), r.get("record_id", "")))
    if limit > 0 and len(eligible) > limit:
        # Deterministic stage-stratified sampling so a small first benchmark is not just one map.
        buckets: dict[str, list[dict[str, Any]]] = {}
        for row in eligible:
            buckets.setdefault(str(row.get("stage_id", "")), []).append(row)
        sampled: list[dict[str, Any]] = []
        stage_ids = sorted(buckets)
        while len(sampled) < limit:
            made_progress = False
            for sid in stage_ids:
                if buckets[sid] and len(sampled) < limit:
                    sampled.append(buckets[sid].pop(0))
                    made_progress = True
            if not made_progress:
                break
        eligible = sampled
    if not eligible:
        raise RuntimeError("ledger contains no eligible Clean Static Core rows")

    torch.manual_seed(seed)
    random.seed(seed)
    was_training = False
    model_status = "seeded random initialization (integration baseline, not trained)"
    if model is not None:
        was_training = bool(model.training)
        model_status = "in-memory model"
    else:
        model = TacticalTransformer(TransformerConfig.from_preset(preset))
        if checkpoint is not None:
            loaded, _extra = TacticalTransformer.load_checkpoint(checkpoint)
            model = loaded
            model_status = "checkpoint"
    model.eval()

    repo = repo if repo is not None else StageRepository()
    eng = eng if eng is not None else LoadoutSimilarityEngine.from_artifacts()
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

    results: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    stage_cache = stage_cache if stage_cache is not None else {}
    level_json_cache = level_json_cache if level_json_cache is not None else {}
    started = time.perf_counter()
    try:
        for i, audit in enumerate(eligible, 1):
            record = raw_records[audit["record_id"]]
            sid = str(record["stage_id"])
            rid = str(audit["record_id"])
            cache_key = (rid, sid)
            if env_cache is not None and cache_key in env_cache:
                env, builder = env_cache[cache_key]
                builder.reset()
                env.tile_observation_builder = builder
            else:
                if sid not in stage_cache:
                    stage_cache[sid] = repo.load_stage(sid)
                stage = stage_cache[sid]
                if sid not in level_json_cache:
                    level_json_cache[sid] = repo.load_level_json_for_stage(stage.stage_id)
                level_json = level_json_cache[sid]
                rows = len(stage.tile_grid)
                cols = len(stage.tile_grid[0]) if rows else 0
                if rows > GRID_H or cols > GRID_W:
                    skipped.append({"stage_id": sid, "reason": "grid exceeds 12x16"})
                    continue
                squad = record.get("squad") or []
                roster = _build_roster_from_squad(squad, eng=eng)
                hints = _initial_hints(stage, squad, eng, roster)
                if not hints:
                    skipped.append({"stage_id": sid, "reason": "no legal template placement"})
                    continue
                if len(hints) > max_units:
                    skipped.append({"stage_id": sid, "reason": "squad exceeds max_units"})
                    continue
                env = NativeTacticalEnv(
                    stage,
                    hints,
                    roster=roster,
                    level_json=level_json,
                    stage_repo=repo,
                    challenge_mode=bool(record.get("challenge_mode", False)),
                    dt=dt,
                    ticks_per_step=ticks_per_step,
                )
                builder = TileAwareObservationBuilder(
                    stage, hints, max_units=max_units, level_json=level_json
                )
                env.tile_observation_builder = builder
                if env_cache is not None:
                    env_cache[cache_key] = (env, builder)
            transitions = collect_rollout(model, [env], cfg, deterministic=True)
            raw_env = env.raw
            sim = raw_env.result()
            live = [t for t in transitions if t.action >= 0]
            results.append(
                {
                    "record_id": rid,
                    "stage_id": sid,
                    "human_clear": bool(audit["cleared"]),
                    "human_stars": int(audit["stars"]),
                    "policy_clear": bool(sim.cleared),
                    "policy_stars": int(sim.stars),
                    "policy_leaks": int(sim.leaked_count),
                    "policy_lp": int(sim.life_points_left),
                    "policy_terminal": bool(env.is_done()),
                    "decisions": len(live),
                    "mean_dt_sec": round(sum(t.dt_sec for t in live) / max(1, len(live)), 3),
                    "deploys": sum(1 for t in live if t.action < max_units),
                    "invalid_deploys": sum(1 for t in live if t.action < max_units and not t.deploy_valid),
                }
            )
            if (not quiet) and (i % 10 == 0 or i == len(eligible)):
                print(f"evaluated {i}/{len(eligible)} clean-static records", flush=True)
    finally:
        if was_training:
            model.train()

    n = len(results)
    if not n:
        raise RuntimeError("no Clean Static Core records could be evaluated")
    completed = [r for r in results if r["policy_terminal"]]
    policy_clears = sum(r["policy_clear"] for r in completed)
    policy_star3 = sum(r["policy_stars"] >= 3 for r in completed)
    human_clears = sum(r["human_clear"] for r in completed)
    human_star3 = sum(r["human_stars"] >= 3 for r in completed)
    policy_clear_by_id = {r["record_id"]: bool(r["policy_clear"]) for r in completed}
    human_clear_by_id = {r["record_id"]: bool(r["human_clear"]) for r in completed}
    policy_star3_by_id = {r["record_id"]: bool(r["policy_stars"] >= 3) for r in completed}
    human_star3_by_id = {r["record_id"]: bool(r["human_stars"] >= 3) for r in completed}
    paired = {}
    if completed:
        for name, a, b, metric in (
            ("clear", policy_clear_by_id, human_clear_by_id, "cleared"),
            ("star3", policy_star3_by_id, human_star3_by_id, "star3"),
        ):
            paired[name] = paired_binary(a, b, label_a="tile_policy", label_b="audit_human", metric=metric).__dict__

    report = {
        "standard": "upstream todo.md P3: Clean Static Core, implemented mechanics, Rust legality",
        "model_status": model_status,
        "checkpoint": str(checkpoint) if checkpoint else None,
        "records_path": str(records_path),
        "ledger_path": str(ledger_path),
        "dt": dt,
        "ticks_per_step": ticks_per_step,
        "limit": limit,
        "excluded_stages": sorted(excluded),
        "squad_size_filter": [min_squad_size, max_squad_size],
        "records_selected": len(eligible),
        "records_evaluated": n,
        "skipped_count": len(skipped),
        "skipped": skipped,
        "completed_episodes": len(completed),
        "incomplete_episodes": n - len(completed),
        "human_audit": {
            "count": len(completed),
            "clear_recall": round(human_clears / n, 4),
            "star3_recall": round(human_star3 / n, 4),
        },
        "paired_vs_human_audit": paired,
        "policy": {
            "count": len(completed),
            "clear_recall": round(policy_clears / max(1, len(completed)), 4),
            "star3_recall": round(policy_star3 / max(1, len(completed)), 4),
            "avg_leaks": round(sum(r["policy_leaks"] for r in completed) / max(1, len(completed)), 3),
            "avg_remaining_life": round(sum(r["policy_lp"] for r in completed) / max(1, len(completed)), 3),
            "avg_decisions": round(sum(r["decisions"] for r in completed) / max(1, len(completed)), 2),
            "avg_dt_sec": round(sum(r["mean_dt_sec"] for r in completed) / max(1, len(completed)), 3),
            "invalid_deploys": sum(r["invalid_deploys"] for r in results),
        },
        "by_stage": {
            sid: {
                "count": sum(1 for r in completed if r["stage_id"] == sid),
                "clear_recall": round(sum(r["policy_clear"] for r in completed if r["stage_id"] == sid) / max(1, sum(1 for r in completed if r["stage_id"] == sid)), 4),
                "star3_recall": round(sum(r["policy_stars"] >= 3 for r in completed if r["stage_id"] == sid) / max(1, sum(1 for r in completed if r["stage_id"] == sid)), 4),
            }
            for sid in sorted({r["stage_id"] for r in completed})
        },
        "elapsed_sec": round(time.perf_counter() - started, 1),
        # Keep source record ids local to the pairing calculation, not in the exported report.
        "episodes": [{k: v for k, v in r.items() if k != "record_id"} for r in results],
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the initial upstream Clean Static Core tile-policy benchmark.")
    parser.add_argument("--records", default="records/zoot_full_actions.jsonl")
    parser.add_argument("--ledger", required=True, help="record-level sim_to_real_audit --outcomes ledger")
    parser.add_argument("--limit", type=int, default=0, help="0 evaluates all eligible records")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--exclude-stages", default="", help="comma-separated training/previously-seen stage ids")
    parser.add_argument("--min-squad-size", type=int, default=1)
    parser.add_argument("--max-squad-size", type=int, default=24)
    parser.add_argument("--dt", type=float, default=0.20, help="match upstream audit default")
    parser.add_argument("--ticks-per-step", type=int, default=1)
    parser.add_argument("--max-ticks", type=int, default=300)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--max-units", type=int, default=24)
    parser.add_argument("--preset", choices=("nano", "micro", "tiny", "small"), default="tiny")
    parser.add_argument("--out", default="artifacts/tile_policy_clean_static_core.json")
    args = parser.parse_args(argv)

    report = run(
        records_path=Path(args.records),
        ledger_path=Path(args.ledger),
        limit=args.limit,
        seed=args.seed,
        checkpoint=Path(args.checkpoint) if args.checkpoint else None,
        exclude_stages=[s.strip() for s in args.exclude_stages.split(",") if s.strip()],
        min_squad_size=args.min_squad_size,
        max_squad_size=args.max_squad_size,
        dt=args.dt,
        ticks_per_step=args.ticks_per_step,
        max_ticks=args.max_ticks,
        max_steps=args.max_steps,
        max_units=args.max_units,
        preset=args.preset,
        out_path=Path(args.out),
    )
    print(json.dumps({k: report[k] for k in ("standard", "model_status", "records_evaluated", "completed_episodes", "incomplete_episodes", "human_audit", "policy", "elapsed_sec")}, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
