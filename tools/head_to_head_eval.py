"""Head-to-head placement x timing grid on upstream's *recorded real clears*.

Every episode is a real human/MAA clear record (`records/contributors/zoot_plus.jsonl`):
same stage, same squad, same roster. Only the two decisions under test are swapped:

  placement arms   recorded | upstream_model (main's checkpoint) | v2_routed (PR #15, auto K>=10)
  timing arms      upstream_default (`simulate_stage_battle`) | rl_policy (`records/rl_policy.pt`)

Scoring uses upstream's own criterion fields (`clear_recall`, `star3_recall`, `avg_kill_ratio`)
so the numbers line up with `artifacts/sim_to_real_report.json`.

    python -m tools.head_to_head_eval --max-per-stage 6 --beams 1,4 \
        --out artifacts/head_to_head_report.json

Beam arms evaluate every generated beam and report both the first beam and best-of-B, matching
the protocol used in `docs/placement-transformer-v2.md`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

from src.ml.active_learner import (
    RecommendedSquadMember,
    _classify_unit_role,
    can_place_loadout_on_cell,
    create_manual_placement_hint,
)
from src.ml.placement_transformer import PlacementModelManager, get_default_placement_manager
from src.ml.rl_eval import DEFAULT_DT, DEFAULT_TICKS_PER_STEP, MAX_STEPS_PER_EPISODE, Rollout, aggregate
from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.sim_to_real_audit import _build_roster_from_squad, _resolve_loadout
from src.sim.stage import StageRepository

RECORDED = "recorded"


def _default_sim(stage: Any, hints: Sequence[Any], *, roster: Any, challenge_mode: bool, seed: int, dt: float) -> Rollout:
    """Upstream timing: `simulate_stage_battle` with the record's own build."""
    from src.sim.battle_sim import simulate_stage_battle

    result = simulate_stage_battle(stage, hints, roster=roster, challenge_mode=challenge_mode, dt=dt)
    return Rollout(
        stage_code=str(stage.code),
        seed=seed,
        engineered="upstream_default",
        cleared=bool(result.cleared),
        stars=int(result.stars),
        enemies_killed=int(result.enemies_killed),
        total_enemies=int(result.total_enemies),
        leaked_count=int(result.leaked_count),
        ally_deaths=int(result.ally_deaths),
        duration_sec=float(getattr(result, "duration_sec", 0.0) or 0.0),
        steps=int(getattr(result, "steps", 0) or 0),
    )


def _rl_sim(
    model: Any,
    stage: Any,
    hints: Sequence[Any],
    *,
    roster: Any,
    challenge_mode: bool,
    seed: int,
    dt: float,
    ticks_per_step: int,
) -> Rollout:
    """RL policy timing on the native env, same build as the record."""
    import torch

    from src.ml.rl_train import flat_obs_to_tokens, infer_num_allies, model_action_to_env, tokens_to_obs_dict
    from src.sim.native_bridge import make_native_rl_env

    env = make_native_rl_env(
        stage,
        list(hints),
        roster=roster,
        challenge_mode=challenge_mode,
        dt=dt,
        ticks_per_step=ticks_per_step,
    )
    obs, mask = env.reset()
    steps = 0
    while not env.is_done() and steps < MAX_STEPS_PER_EPISODE:
        k = infer_num_allies(obs)
        tokens = flat_obs_to_tokens(obs, mask, k)
        with torch.inference_mode():
            action = model.act(
                tokens_to_obs_dict(tokens),
                lambda _u, _t=tokens: _t.pair_feats,
                lambda _u, _c, _t=tokens: _t.dir_feats,
                deterministic=True,
            )[0]
        obs, _reward, done, mask = env.step(model_action_to_env(action, k))
        steps += 1
        if done:
            break
    result = env.result()
    return Rollout(
        stage_code=str(stage.code),
        seed=seed,
        engineered="rl_policy",
        cleared=bool(result.cleared),
        stars=int(result.stars),
        enemies_killed=int(result.enemies_killed),
        total_enemies=int(result.total_enemies),
        leaked_count=int(result.leaked_count),
        ally_deaths=int(result.ally_deaths),
        duration_sec=float(result.duration_sec),
        steps=steps,
    )


def _load_records(
    records_path: Path,
    repo: StageRepository,
    known_chars: set[str],
    *,
    max_per_stage: int,
    limit_records: int,
    stage_prefixes: Sequence[str] | None,
    fetch_levels: bool = True,
    sample_seed: int | None = None,
    scan_limit: int = 0,
) -> list[dict[str, Any]]:
    """Records eligible for the audit path, capped per stage like `sim_to_real_audit`."""
    grouped: dict[tuple[str, bool], int] = {}
    out: list[dict[str, Any]] = []
    prefix_filter = set(stage_prefixes) if stage_prefixes else None
    cached: dict[str, bool] = {}
    for line in records_path.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        # full-action records come from clear copilots, so absence of `cleared` means cleared
        if rec.get("cleared") is False:
            continue
        if not rec.get("placements") and not rec.get("actions"):
            continue
        sid = str(rec.get("stage_id") or "")
        if not sid:
            continue
        pref = sid.split("_")[0] if "_" in sid else sid
        if prefix_filter is not None and pref not in prefix_filter:
            continue
        squad = rec.get("squad") or []
        if any(str(m.get("char_id") or "") not in known_chars for m in squad):
            continue
        if sid not in cached:
            try:
                cached[sid] = bool(repo.is_stage_cached(sid))
                if not cached[sid] and fetch_levels:
                    cached[sid] = repo.load_level_json_for_stage(sid) is not None
            except Exception:
                cached[sid] = False
        if not cached[sid]:
            continue
        key = (sid, bool(rec.get("challenge_mode", False)))
        if max_per_stage > 0 and grouped.get(key, 0) >= max_per_stage:
            continue
        grouped[key] = grouped.get(key, 0) + 1
        out.append(rec)
        if scan_limit and len(out) >= scan_limit:
            break
        if not sample_seed and limit_records and len(out) >= limit_records:
            break
    if sample_seed is not None and limit_records:
        # Uniform draw over the whole eligible corpus (stratification by stage stays in the caller).
        import random

        rng = random.Random(sample_seed)
        rng.shuffle(out)
        out = out[:limit_records]
    return out


def _members(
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


def _recorded_placements(rec: dict[str, Any]) -> list[dict[str, Any]]:
    """Recorded tile set: `placements` when present, else the first deploy of each unit."""
    pls = rec.get("placements") or []
    if pls:
        return sorted(pls, key=lambda x: int(x.get("order", 0)))
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for act in rec.get("actions") or []:
        if act.get("kind") != "deploy" or act.get("is_token") or act.get("is_trap"):
            continue
        cid = str(act.get("unit_id") or "")
        if not cid or cid in seen:
            continue
        seen.add(cid)
        out.append(
            {
                "char_id": cid,
                "row": act.get("row", -1),
                "col": act.get("col", -1),
                "direction": act.get("direction", 0),
            }
        )
    return out


def _recorded_hints(stage: Any, rec: dict[str, Any], eng: LoadoutSimilarityEngine) -> list[Any]:
    slot_by_cid = {str(m.get("char_id") or ""): int(m.get("skill_slot", 1)) for m in rec.get("squad") or []}
    rows = len(stage.tile_grid)
    cols = len(stage.tile_grid[0]) if rows else 0
    hints: list[Any] = []
    seen: set[str] = set()
    for pl in _recorded_placements(rec):
        cid = str(pl.get("char_id") or "")
        if cid in seen:
            continue
        row = int(pl.get("row", -1))
        col = int(pl.get("col", -1))
        if not (0 <= row < rows and 0 <= col < cols):
            continue
        lo = _resolve_loadout(eng, cid, slot_by_cid.get(cid, 1))
        if lo is None:
            continue
        if not can_place_loadout_on_cell(lo, stage.tile_grid[row][col])[0]:
            continue
        seen.add(cid)
        hints.append(create_manual_placement_hint(stage, lo, row, col, int(pl.get("direction", 0)) % 4))
    return hints


def _placement_arms(
    manager: PlacementModelManager | None,
    stage: Any,
    members: Sequence[RecommendedSquadMember],
    beams: Sequence[int],
    name: str,
    recorded: Sequence[Any],
) -> dict[str, list[list[Any]]]:
    """arm name -> list of candidate hint-sets (one entry per beam index)."""
    arms: dict[str, list[list[Any]]] = {}
    if recorded:
        arms[RECORDED] = [list(recorded)]
    if manager is None or not members:
        return arms
    # One search at the widest beam; beam 1 is the greedy head of that list, so a single call
    # yields every beam index the best-of-B aggregation needs.
    width = max(beams) if beams else 1
    try:
        scored = manager.generate_beam_operator_placements(stage, list(members), beam_width=width)
    except Exception as exc:  # keep the grid running if one stage/model combination fails
        print(f"  ! {name} beam{width} {stage.stage_id}: {type(exc).__name__}: {exc}", flush=True)
        return arms
    for beam in scored:
        if beam.hints:
            arms.setdefault(name, []).append(list(beam.hints))
    return arms


def _binomial_two_sided(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value for discordant counts b, c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def _paired_summary(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Contrasts that answer the branch questions, at beam 1."""
    pairs = [
        (f"{RECORDED}::b1 x upstream_default", "upstream_model::b1 x upstream_default"),  # model vs human
        ("upstream_model::b1 x upstream_default", "v2_routed::b1 x upstream_default"),  # PR #15 question
        (f"{RECORDED}::b1 x upstream_default", f"{RECORDED}::b1 x rl_policy"),  # timing question
        ("v2_routed::b1 x upstream_default", "v2_routed::b1 x rl_policy"),
        (f"{RECORDED}::b1 x rl_policy", "v2_routed::b1 x rl_policy"),
    ]
    out = []
    for a, b in pairs:
        for metric in ("cleared", "star3"):
            stat = _paired(rows, a, b, metric)
            if stat["n_paired"]:
                out.append(stat)
    return out


def _paired(rows: Sequence[dict[str, Any]], cell_a: str, cell_b: str, metric: str = "cleared") -> dict[str, Any]:
    """McNemar over records scored by both cells (`metric` in {cleared, star3})."""

    def hit(row: dict[str, Any]) -> bool:
        return bool(row["cleared"]) if metric == "cleared" else int(row["stars"]) >= 3

    by_key: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        if row["cell"] not in (cell_a, cell_b) or row["beam"] != 1:
            continue
        by_key.setdefault(f"{row['record_id']}|{row['stage']}", {})[row["cell"]] = row
    a_only = b_only = both = neither = 0
    for pair in by_key.values():
        if cell_a not in pair or cell_b not in pair:
            continue
        ha, hb = hit(pair[cell_a]), hit(pair[cell_b])
        if ha and hb:
            both += 1
        elif ha:
            a_only += 1
        elif hb:
            b_only += 1
        else:
            neither += 1
    return {
        "metric": metric,
        "a": cell_a,
        "b": cell_b,
        "n_paired": a_only + b_only + both + neither,
        "a_only": a_only,
        "b_only": b_only,
        "both": both,
        "neither": neither,
        "p_value": round(_binomial_two_sided(a_only, b_only), 4),
    }


def run(
    *,
    records_path: Path,
    out_path: Path,
    max_per_stage: int = 6,
    limit_records: int = 0,
    beams: Sequence[int] = (1,),
    stage_prefixes: Sequence[str] | None = None,
    dt: float = DEFAULT_DT,
    ticks_per_step: int = DEFAULT_TICKS_PER_STEP,
    rl_checkpoint: Path = Path("records/rl_policy.pt"),
    upstream_checkpoint: Path | None = None,
    skip_rl: bool = False,
    skip_models: bool = False,
    fetch_levels: bool = True,
    sample_seed: int | None = None,
    scan_limit: int = 0,
    seed: int = 0,
) -> dict[str, Any]:
    repo = StageRepository()
    eng = LoadoutSimilarityEngine.from_artifacts()
    known_chars = set(getattr(eng, "_char_to_loadouts", {}))

    records = _load_records(
        records_path,
        repo,
        known_chars,
        max_per_stage=max_per_stage,
        limit_records=limit_records,
        stage_prefixes=stage_prefixes,
        fetch_levels=fetch_levels,
        sample_seed=sample_seed,
        scan_limit=scan_limit,
    )
    print(f"records: {len(records)}", flush=True)

    rl_model = None
    if not skip_rl:
        from src.ml.rl_eval import _load_checkpoint

        rl_model = _load_checkpoint(rl_checkpoint)

    v2_manager = None if skip_models else get_default_placement_manager()
    up_manager = None
    if not skip_models and upstream_checkpoint is not None and Path(upstream_checkpoint).exists():
        up_manager = PlacementModelManager(Path(upstream_checkpoint))

    cells: dict[str, list[Rollout]] = {}
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()

    for idx, rec in enumerate(records, 1):
        sid = str(rec.get("stage_id") or "")
        try:
            stage = repo.load_stage(sid)
        except Exception as exc:
            print(f"  ! stage {sid}: {type(exc).__name__}: {exc}", flush=True)
            continue
        members, missing = _members(eng, rec.get("squad") or [])
        if missing or not members:
            continue
        roster = _build_roster_from_squad(rec.get("squad") or [], eng=eng)
        cm = bool(rec.get("challenge_mode", False))
        recorded = _recorded_hints(stage, rec, eng)

        # arm -> list of candidate hint-sets (one per beam index)
        arms: dict[str, list[list[Any]]] = {}
        if recorded:
            arms[RECORDED] = [recorded]
        if not skip_models:
            arms.update(_placement_arms(up_manager, stage, members, beams, "upstream_model", recorded=[]))
            arms.update(_placement_arms(v2_manager, stage, members, beams, "v2_routed", recorded=[]))

        timing_names = ["upstream_default"] + ([] if rl_model is None else ["rl_policy"])
        for arm, hint_sets in arms.items():
            for bi, hs in enumerate(hint_sets, 1):
                if not hs:
                    continue
                beam_arm = f"{arm}::b{bi}"
                for timing in timing_names:
                    cell = f"{beam_arm} x {timing}"
                    try:
                        if timing == "upstream_default":
                            r = _default_sim(
                                stage, hs, roster=roster, challenge_mode=cm, seed=seed, dt=dt
                            )
                        else:
                            r = _rl_sim(
                                rl_model,
                                stage,
                                hs,
                                roster=roster,
                                challenge_mode=cm,
                                seed=seed,
                                dt=dt,
                                ticks_per_step=ticks_per_step,
                            )
                    except Exception as exc:
                        print(f"  ! {cell} {sid}: {type(exc).__name__}: {exc}", flush=True)
                        continue
                    cells.setdefault(cell, []).append(r)
                    rows.append(
                        {
                            "record_id": str(rec.get("record_id") or "")[:40],
                            "stage": sid,
                            "cell": cell,
                            "placement": beam_arm.split("::")[0],
                            "beam": bi,
                            "timing": timing,
                            "cleared": r.cleared,
                            "stars": r.stars,
                            "kill_ratio": round(r.kill_ratio, 4),
                            "squad_size": len(members),
                        }
                    )
        if idx % 10 == 0:
            print(f"  {idx}/{len(records)} records, {sum(len(v) for v in cells.values())} sims", flush=True)

    # best-of-B per (placement, timing): the same recorded layout scored with every generated beam
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for row in rows:
        key = f"{row['placement']} x {row['timing']}"
        layout = f"{row['record_id']}|{row['stage']}"
        grouped.setdefault(key, {}).setdefault(layout, []).append(row)
    best_of_b = {}
    for key, layouts in grouped.items():
        n = len(layouts)
        best_of_b[key] = {
            "count": n,
            "clear_recall": round(sum(1 for rs in layouts.values() if any(r["cleared"] for r in rs)) / n, 4),
            "star3_recall": round(sum(1 for rs in layouts.values() if any(int(r["stars"]) >= 3 for r in rs)) / n, 4),
            "avg_kill_ratio": round(sum(max(r["kill_ratio"] for r in rs) for rs in layouts.values()) / n, 4),
        }

    report = {
        "engine": "rust_stonefish_sim",
        "dt": dt,
        "ticks_per_step": ticks_per_step,
        "records_path": str(records_path),
        "records_used": len({(r['stage'], r['record_id']) for r in rows}) if rows else 0,
        "beams": list(beams),
        "criteria": "upstream sim_to_real_report fields: clear_recall, star3_recall, avg_kill_ratio",
        "elapsed_sec": round(time.perf_counter() - started, 1),
        "cells": {name: aggregate(values) for name, values in sorted(cells.items())},
        "best_of_beam": dict(sorted(best_of_b.items())),
        "paired": _paired_summary(rows),
        "episodes": rows,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Placement x timing head-to-head on recorded real clears.")
    parser.add_argument("--records", default="records/contributors/zoot_plus.jsonl")
    parser.add_argument("--out", default="artifacts/head_to_head_report.json")
    parser.add_argument("--max-per-stage", type=int, default=6)
    parser.add_argument("--limit-records", type=int, default=0)
    parser.add_argument("--beams", default="1")
    parser.add_argument("--stages", default="")
    parser.add_argument("--dt", type=float, default=DEFAULT_DT)
    parser.add_argument("--ticks-per-step", type=int, default=DEFAULT_TICKS_PER_STEP)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rl-checkpoint", default="records/rl_policy.pt")
    parser.add_argument("--upstream-checkpoint", default="")
    parser.add_argument("--skip-rl", action="store_true")
    parser.add_argument("--skip-models", action="store_true")
    parser.add_argument("--no-fetch-levels", action="store_true")
    parser.add_argument("--sample-seed", type=int, default=None, help="draw the record subset at random instead of file order")
    parser.add_argument("--scan-limit", type=int, default=0, help="eligible records to scan before sampling (0 = limit-records)")
    args = parser.parse_args(argv)

    report = run(
        records_path=Path(args.records),
        out_path=Path(args.out),
        max_per_stage=args.max_per_stage,
        limit_records=args.limit_records,
        beams=[int(b) for b in args.beams.split(",") if b.strip()],
        stage_prefixes=[s.strip() for s in args.stages.split(",") if s.strip()] or None,
        dt=args.dt,
        ticks_per_step=args.ticks_per_step,
        rl_checkpoint=Path(args.rl_checkpoint),
        upstream_checkpoint=Path(args.upstream_checkpoint) if args.upstream_checkpoint else None,
        skip_rl=args.skip_rl,
        skip_models=args.skip_models,
        fetch_levels=not args.no_fetch_levels,
        sample_seed=args.sample_seed,
        scan_limit=args.scan_limit,
        seed=args.seed,
    )
    print(json.dumps({"cells": report["cells"], "best_of_beam": report["best_of_beam"]}, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
