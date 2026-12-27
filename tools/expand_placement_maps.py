"""Expand placement training maps with diverse, simulator-compatible main stages.

Subcommands:
  select   Audit local main_* stages, deduplicate by tile-grid hash (including
           existing dataset/holdout grids), and pick a diverse stage set.
  generate Run simulator-guided distillation (and legality checks) for selected stages.
  audit    Check placement legality of a JSONL dataset file, grid-hash split leakage,
           and optional dt sensitivity for a sampled subset.
  merge    Append generated rows into a dataset JSONL without duplicating exact examples.

This tool is conservative: it reuses the simulator-compatibility screen from
placement_transformer's predefined audit (unsupported runes, global buffs, token
devices, tiles, enemy gimmicks) for normal main stages too.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.config import ARTIFACTS_DIR
from src.ml.active_learner import can_place_loadout_on_cell, create_manual_placement_hint
from src.ml.placement_transformer import (
    _SUPPORTED_SIM_TILES,
    _UNSUPPORTED_ENEMY_GIMMICKS,
    _UNSUPPORTED_RUNE_KEYS,
    PlacementExample,
    distill_placement_examples_from_simulator,
    load_placement_examples,
    save_placement_examples,
)
from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.stage import StageProfile, StageRepository

DEFAULT_DATASET = ROOT / "records" / "placement_dataset.jsonl"
DEFAULT_OUTDIR = Path("/tmp/stonefish_map_expansion")
DEFAULT_HOLDOUT_STAGE_IDS = {
    # tutorial test + val
    "tr_14", "tr_s_1", "tr_12", "tr_10", "tr_11", "tr_05", "tr_13",
    # real test + val
    "main_07-16", "main_07-16#f#", "main_08-16", "main_08-17", "main_14-18",
    "main_16-17", "main_02-07", "main_04-04", "main_05-10", "main_06-15",
}


def stage_grid_hash(stage: StageProfile) -> str:
    """Stable hash of the full tile grid (layout + buildable/height/passability fields)."""
    grid = [[cell.model_dump() for cell in row] for row in stage.tile_grid]
    blob = json.dumps(grid, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def count_buildable_tiles(stage: StageProfile) -> int:
    n = 0
    for row in stage.tile_grid:
        for cell in row:
            if str(getattr(cell, "buildable_type", "NONE") or "NONE").upper() != "NONE":
                n += 1
    return n


def audit_sim_compatibility(stage: StageProfile, level_json: dict[str, Any] | None) -> list[str]:
    """Conservative list of unimplemented simulator features for a normal stage."""
    reasons: list[str] = []
    if level_json is None:
        return ["로컬 level JSON 없음"]
    pd = level_json.get("predefines") or {}
    tok_cards = sorted({(x.get("inst") or {}).get("characterKey", "") for x in (pd.get("tokenCards") or []) if (x.get("inst") or {}).get("characterKey")})
    tok_insts = sorted({(x.get("inst") or {}).get("characterKey", "") for x in (pd.get("tokenInsts") or []) if (x.get("inst") or {}).get("characterKey")})
    if tok_cards:
        reasons.append(f"배치형 특수 장치 카드 미구현: {tok_cards}")
    if tok_insts:
        reasons.append(f"맵 특수 장치 기믹 제외: {tok_insts}")
    gbuffs = sorted({str(b.get("prefabKey") or "") for b in (level_json.get("globalBuffs") or []) if b.get("prefabKey")})
    if gbuffs:
        reasons.append(f"전역 특수 버프 미구현: {gbuffs}")
    bad_runes = sorted({str(r.get("key") or "") for r in (level_json.get("runes") or []) if str(r.get("key") or "") in _UNSUPPORTED_RUNE_KEYS})
    if bad_runes:
        reasons.append(f"특수 환경 룬 미구현: {bad_runes}")
    bad_tiles = sorted({c.tile_key for row in stage.tile_grid for c in row if c.tile_key and c.tile_key not in _SUPPORTED_SIM_TILES})
    if bad_tiles:
        reasons.append(f"미구현 특수 타일: {bad_tiles}")
    for en in stage.enemies.entries:
        if en.enemy_id in _UNSUPPORTED_ENEMY_GIMMICKS:
            reasons.append(_UNSUPPORTED_ENEMY_GIMMICKS[en.enemy_id])
    return list(dict.fromkeys(reasons))


def _stage_feature(stage: StageProfile, routes: int) -> np.ndarray:
    rows, cols = int(stage.tiles.rows), int(stage.tiles.cols)
    buildable = count_buildable_tiles(stage)
    # tile composition (road/start/end/portal/hazard) to reward structural diversity
    keys = collections.Counter(c.tile_key for row in stage.tile_grid for c in row)
    total = max(1, rows * cols)
    hazards = sum(keys.get(k, 0) for k in ("tile_hole", "tile_telin", "tile_telout", "tile_volcano", "tile_volspread", "tile_corrosion", "tile_corrosion_2", "tile_defbreak", "tile_icestr", "tile_mire", "tile_quicksand", "tile_toxic", "tile_toxichill", "tile_toxicroad", "tile_toxicwall", "tile_smog", "tile_infection"))
    return np.asarray(
        [
            rows / 10.0,
            cols / 18.0,
            math.log1p(routes) / 3.0,
            math.log1p(buildable) / 4.0,
            routes / total * 10.0,
            hazards / total * 5.0,
        ],
        dtype=np.float64,
    )


def select_diverse_stages(
    repo: StageRepository,
    dataset_stage_ids: set[str],
    holdout_stage_ids: set[str],
    *,
    target: int,
    outdir: Path,
    max_cells: int = 220,
    min_cells: int = 35,
    max_routes: int = 40,
) -> dict[str, Any]:
    entries = [
        e for e in repo.list_playable_stages()
        if e.stage_id.startswith("main_") and not e.stage_id.endswith("#f#") and not e.stage_id.endswith("#s")
    ]
    # Hash existing dataset + holdout maps so new picks cannot leak/duplicate their grid.
    existing_hashes: set[str] = set()
    existing_features: list[np.ndarray] = []
    existing_profiles: dict[str, StageProfile] = {}
    for sid in sorted(dataset_stage_ids | holdout_stage_ids):
        try:
            st = repo.load_stage(sid)
        except Exception:
            continue
        existing_profiles[sid] = st
        existing_hashes.add(stage_grid_hash(st))
        existing_features.append(_stage_feature(st, len(st.routes_preview)))

    candidates: list[dict[str, Any]] = []
    candidate_hashes: set[str] = set()
    skipped_reasons = collections.Counter()
    t0 = time.perf_counter()
    for i, entry in enumerate(entries):
        sid = entry.stage_id
        if sid in dataset_stage_ids or sid in holdout_stage_ids:
            skipped_reasons["already_in_dataset_or_holdout"] += 1
            continue
        try:
            st = repo.load_stage(sid)
            lvl = repo.load_level_json_for_stage(st.stage_id)
        except Exception as exc:
            skipped_reasons[f"load_error:{type(exc).__name__}"] += 1
            continue
        gh = stage_grid_hash(st)
        if gh in existing_hashes:
            skipped_reasons["duplicate_existing_or_holdout_grid"] += 1
            continue
        if gh in candidate_hashes:
            skipped_reasons["duplicate_candidate_grid"] += 1
            continue
        if st.is_predefined or getattr(st, "predefined_units", None):
            skipped_reasons["predefined"] += 1
            continue
        reasons = audit_sim_compatibility(st, lvl)
        if reasons:
            skipped_reasons["unsupported_sim_feature"] += 1
            continue
        cells = int(st.tiles.rows) * int(st.tiles.cols)
        buildable = count_buildable_tiles(st)
        routes = len(st.routes_preview)
        if cells < min_cells or cells > max_cells:
            skipped_reasons["arena_size_out_of_range"] += 1
            continue
        if routes < 1 or routes > max_routes:
            skipped_reasons["route_count_out_of_range"] += 1
            continue
        if buildable < 6:
            skipped_reasons["too_few_buildable_tiles"] += 1
            continue
        candidate_hashes.add(gh)
        candidates.append(
            {
                "stage_id": sid,
                "code": entry.code,
                "name": entry.name,
                "zone_id": entry.zone_id,
                "rows": int(st.tiles.rows),
                "cols": int(st.tiles.cols),
                "cells": cells,
                "routes": routes,
                "buildable": buildable,
                "grid_hash": gh,
                "feature": _stage_feature(st, routes),
            }
        )
        if (i + 1) % 50 == 0:
            print(f"[select] scanned {i+1}/{len(entries)} candidates={len(candidates)} elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    if not candidates:
        raise RuntimeError("No candidate stages passed filters")
    # Standardize features using candidate + existing map pool.
    all_feat = np.stack([c["feature"] for c in candidates] + existing_features, axis=0)
    mu = all_feat.mean(axis=0)
    sd = all_feat.std(axis=0)
    sd[sd < 1e-6] = 1.0
    def norm(x: np.ndarray) -> np.ndarray:
        return (x - mu) / sd
    existing_n = np.stack([norm(f) for f in existing_features], axis=0) if existing_features else np.zeros((0, 6), dtype=np.float64)
    for c in candidates:
        c["_nf"] = norm(c["feature"])
    # Greedy farthest-point selection from the existing dataset/holdout feature cloud.
    selected: list[dict[str, Any]] = []
    reference = existing_n.copy()
    while len(selected) < target and candidates:
        best_idx = -1
        best_dist = -1.0
        for idx, c in enumerate(candidates):
            if reference.shape[0] == 0:
                d = 0.0
            else:
                d = float(np.min(np.linalg.norm(reference - c["_nf"], axis=1)))
            if d > best_dist:
                best_dist = d
                best_idx = idx
        if best_idx < 0:
            break
        chosen = candidates.pop(best_idx)
        chosen["novelty_distance"] = round(float(best_dist), 4)
        selected.append(chosen)
        reference = np.vstack([reference, chosen["_nf"][None, :]]) if reference.shape[0] else chosen["_nf"][None, :]

    outdir.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "target": target,
        "scanned_entries": len(entries),
        "candidate_count": len(candidates) + len(selected),
        "skipped_reasons": dict(skipped_reasons),
        "selection_method": "unique-grid main_* filters + conservative sim audit + greedy farthest-point feature diversity vs existing/holdout maps",
        "existing_hashes": len(existing_hashes),
        "selected": [
            {k: v for k, v in c.items() if k not in ("feature", "_nf")}
            for c in selected
        ],
    }
    (outdir / "selection.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def generate_rows(
    selection_path: Path,
    out_path: Path,
    *,
    max_evals_per_stage: int = 10,
    cost_modes: Sequence[str] = ("comfort_full", "pure_spec", "accessibility"),
    batch_report: Path | None = None,
    max_stages: int | None = None,
) -> None:
    sel = json.loads(selection_path.read_text(encoding="utf-8"))
    selected_ids = [s["stage_id"] for s in sel.get("selected", [])]
    existing_rows: list[PlacementExample] = []
    done_ids: set[str] = set()
    if out_path.exists():
        existing_rows = load_placement_examples(out_path)
        done_ids = {e.stage_id for e in existing_rows}
        print(f"[generate] resuming: {len(existing_rows)} rows across {len(done_ids)} stages", flush=True)
    todo = [sid for sid in selected_ids if sid not in done_ids]
    if max_stages is not None:
        todo = todo[: max(0, int(max_stages))]
    eng = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    repo = StageRepository()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    n_new = 0
    for i, sid in enumerate(todo):
        ts = time.perf_counter()
        try:
            exs = distill_placement_examples_from_simulator(
                [sid], eng, repo,
                max_evals_per_stage=int(max_evals_per_stage),
                cost_modes=tuple(cost_modes),
            )
        except Exception as exc:
            print(f"[generate] {i+1}/{len(todo)} {sid} ERROR {type(exc).__name__}: {exc}", flush=True)
            continue
        if exs:
            save_placement_examples(exs, out_path, append=True)
            n_new += len(exs)
        print(
            f"[generate] {i+1}/{len(todo)} {sid} rows={len(exs)} stars={dict(collections.Counter(e.stars for e in exs))} "
            f"sec={time.perf_counter()-ts:.1f} total={time.perf_counter()-t0:.1f}",
            flush=True,
        )
    print(f"[generate] done new_rows={n_new} total_rows={len(load_placement_examples(out_path))} sec={time.perf_counter()-t0:.1f}", flush=True)
    if batch_report is not None:
        batch_report.parent.mkdir(parents=True, exist_ok=True)
        batch_report.write_text(json.dumps({"todo": todo, "new_rows": n_new, "out_path": str(out_path)}, indent=2) + "\n", encoding="utf-8")


def filter_valid_rows(
    rows: Sequence[PlacementExample],
    repo: StageRepository,
    eng: LoadoutSimilarityEngine,
    *,
    min_units: int = 0,
    max_units: int = 0,
) -> tuple[list[PlacementExample], dict[str, int], list[dict[str, Any]]]:
    """Drop rows that would violate the placement dataset contract."""
    by_char: dict[str, Any] = {}
    by_id: dict[str, Any] = {}
    for lo in eng.bundle.loadouts:
        by_char.setdefault(lo.operator.char_id, lo)
        by_id[f"{lo.operator.char_id}#S{lo.skill_slot}"] = lo
    stage_cache: dict[str, StageProfile | None] = {}
    valid: list[PlacementExample] = []
    dropped: collections.Counter[str] = collections.Counter()
    details: list[dict[str, Any]] = []
    for ex in rows:
        if ex.stage_id not in stage_cache:
            try:
                stage_cache[ex.stage_id] = repo.load_stage(ex.stage_id)
            except Exception:
                stage_cache[ex.stage_id] = None
        st = stage_cache[ex.stage_id]
        if st is None:
            dropped["stage_load_failed"] += 1
            continue
        reasons: list[str] = []
        if getattr(st, "predefined_units", None) or st.is_predefined:
            reasons.append("predefined_stage")
        n_cards = sum(1 for u in ex.units if not getattr(u, "pre_deployed", False))
        if min_units > 0 and n_cards < min_units:
            reasons.append("too_few_units")
        if max_units > 0 and n_cards > max_units:
            reasons.append("too_many_units")
        coords: set[tuple[int, int]] = set()
        chars: set[str] = set()
        rows_n = len(st.tile_grid)
        cols_n = len(st.tile_grid[0]) if st.tile_grid else 0
        for u in ex.units:
            if getattr(u, "pre_deployed", False):
                continue
            cid = str(u.char_id)
            if cid in chars:
                reasons.append("duplicate_char")
            chars.add(cid)
            r, c = int(u.row), int(u.col)
            if (r, c) in coords:
                reasons.append("duplicate_cell")
            coords.add((r, c))
            if not (0 <= r < rows_n and 0 <= c < cols_n):
                reasons.append("illegal_oob")
                continue
            key = f"{cid}#S{int(u.skill_slot)}"
            lo = by_id.get(key) or by_char.get(cid)
            if lo is None:
                reasons.append("unresolved_loadout")
                continue
            ok, _ = can_place_loadout_on_cell(lo, st.tile_grid[r][c])
            if not ok:
                reasons.append("illegal_tile")
        if reasons:
            for x in dict.fromkeys(reasons):
                dropped[x] += 1
            if len(details) < 20:
                details.append({"stage_id": ex.stage_id, "source": ex.source, "reasons": sorted(set(reasons))})
        else:
            valid.append(ex)
    return valid, dict(dropped), details


def _resolve_loadout(eng: LoadoutSimilarityEngine, char_id: str, skill_slot: int, by_char: dict[str, Any]) -> Any:
    by_id = {f"{lo.operator.char_id}#S{lo.skill_slot}": lo for lo in eng.bundle.loadouts}
    return by_id.get(f"{char_id}#S{int(skill_slot)}") or by_char.get(char_id)


def audit_legality(rows: Sequence[PlacementExample], repo: StageRepository, eng: LoadoutSimilarityEngine) -> dict[str, Any]:
    by_char: dict[str, Any] = {}
    by_id: dict[str, Any] = {}
    for lo in eng.bundle.loadouts:
        by_char.setdefault(lo.operator.char_id, lo)
        by_id[f"{lo.operator.char_id}#S{lo.skill_slot}"] = lo
    stage_cache: dict[str, StageProfile] = {}
    n_rows = 0
    n_units = 0
    illegal_count = 0
    duplicate_placements = 0
    duplicate_chars = 0
    predeployed_skipped = 0
    unresolved = 0
    exact_unresolved = 0
    unresolved_loadouts: set[str] = set()
    bad_examples: list[dict[str, Any]] = []
    for ex in rows:
        n_rows += 1
        st = stage_cache.get(ex.stage_id)
        if st is None:
            try:
                st = repo.load_stage(ex.stage_id)
                stage_cache[ex.stage_id] = st
            except Exception:
                unresolved += 1
                unresolved_loadouts.add(ex.stage_id)
                continue
        rows_n, cols_n = len(st.tile_grid), len(st.tile_grid[0]) if st.tile_grid else 0
        occupied: set[tuple[int, int]] = set()
        seen_chars: set[str] = set()
        for u in ex.units:
            if bool(getattr(u, "pre_deployed", False)):
                predeployed_skipped += 1
                continue
            n_units += 1
            if str(u.char_id) in seen_chars:
                duplicate_chars += 1
                bad_examples.append({"stage_id": ex.stage_id, "char_id": u.char_id, "row": int(u.row), "col": int(u.col), "reason": "duplicate_char"})
            seen_chars.add(str(u.char_id))
            key = f"{u.char_id}#S{u.skill_slot}"
            lo = by_id.get(key)
            if lo is None:
                exact_unresolved += 1
            if lo is None:
                lo = by_char.get(str(u.char_id))
            if lo is None:
                unresolved += 1
                unresolved_loadouts.add(key)
                continue
            r, c = int(u.row), int(u.col)
            if (r, c) in occupied:
                duplicate_placements += 1
                bad_examples.append({"stage_id": ex.stage_id, "char_id": u.char_id, "row": r, "col": c, "reason": "duplicate_cell"})
            occupied.add((r, c))
            if not (0 <= r < rows_n and 0 <= c < cols_n):
                illegal_count += 1
                bad_examples.append({"stage_id": ex.stage_id, "char_id": u.char_id, "row": r, "col": c, "reason": "oob"})
                continue
            ok, reason = can_place_loadout_on_cell(lo, st.tile_grid[r][c])
            if not ok:
                illegal_count += 1
                bad_examples.append({"stage_id": ex.stage_id, "char_id": u.char_id, "row": r, "col": c, "reason": reason})
    return {
        "rows": n_rows,
        "rows_with_units": sum(1 for e in rows if e.units),
        "units_checked": n_units,
        "illegal_placements": illegal_count,
        "duplicate_placements": duplicate_placements,
        "duplicate_chars": duplicate_chars,
        "predeployed_skipped": predeployed_skipped,
        "unresolved_units_or_stages": unresolved,
        "unresolved_exact_slot_loadouts": exact_unresolved,
        "unresolved_ids_sample": sorted(unresolved_loadouts)[:20],
        "bad_examples_sample": bad_examples[:10],
    }


def audit_grid_leakage(rows: Sequence[PlacementExample], repo: StageRepository, *, holdout_map: dict[str, str] | None = None) -> dict[str, Any]:
    by_stage: dict[str, PlacementExample] = {}
    for ex in rows:
        by_stage.setdefault(ex.stage_id, ex)
    hashes: dict[str, str] = {}
    stage_to_hash: dict[str, str] = {}
    load_errors: list[str] = []
    for sid in sorted(by_stage):
        try:
            st = repo.load_stage(sid)
        except Exception as exc:
            load_errors.append(f"{sid}:{type(exc).__name__}")
            continue
        h = stage_grid_hash(st)
        stage_to_hash[sid] = h
        hashes.setdefault(h, [])
        # collect duplicate stage ids below
    groups: dict[str, list[str]] = collections.defaultdict(list)
    for sid, h in stage_to_hash.items():
        groups[h].append(sid)
    duplicates = {h: sorted(sids) for h, sids in groups.items() if len(sids) > 1}
    return {
        "stages": len(by_stage),
        "loaded": len(stage_to_hash),
        "unique_grids": len(groups),
        "duplicate_grid_groups": duplicates,
        "load_errors": load_errors[:20],
    }


def _example_to_hints(st: StageProfile, ex: PlacementExample, eng: LoadoutSimilarityEngine, by_char: dict[str, Any], roster: Any = None) -> list[Any]:
    hints = []
    for u in ex.units:
        if bool(getattr(u, "pre_deployed", False)):
            continue
        lo = _resolve_loadout(eng, str(u.char_id), int(u.skill_slot), by_char)
        if lo is None:
            continue
        try:
            h = create_manual_placement_hint(st, lo, int(u.row), int(u.col), int(u.direction), roster=roster)
        except Exception:
            continue
        hints.append(h)
    return hints


def audit_dt_sensitivity(
    rows: Sequence[PlacementExample],
    repo: StageRepository,
    eng: LoadoutSimilarityEngine,
    *,
    sample: int = 48,
    dt_alt: float = 1.0 / 30.0,
    seed: int = 42,
) -> dict[str, Any]:
    from src.core.roster import RosterEntry, UserRoster
    from src.sim.battle_sim import compute_default_deploy_order, extract_battle_schedule, simulate_stage_battle

    rng = np.random.default_rng(seed)
    sample_rows = list(rows)
    if len(sample_rows) > sample:
        idxs = sorted(int(i) for i in rng.choice(len(sample_rows), size=sample, replace=False))
        sample_rows = [sample_rows[i] for i in idxs]
    by_char: dict[str, Any] = {}
    for lo in eng.bundle.loadouts:
        by_char.setdefault(lo.operator.char_id, lo)
    stage_cache: dict[str, Any] = {}
    n = 0
    star_flips = 0
    clear_flips = 0
    score_diffs: list[float] = []
    examples: list[dict[str, Any]] = []
    for ex in sample_rows:
        if ex.stage_id not in stage_cache:
            try:
                st = repo.load_stage(ex.stage_id)
                lvl = repo.load_level_json_for_stage(st.stage_id)
                stage_cache[ex.stage_id] = (st, lvl)
            except Exception:
                stage_cache[ex.stage_id] = None
        cached = stage_cache[ex.stage_id]
        if not cached or cached[1] is None:
            continue
        st, lvl = cached
        entries = {u.char_id: RosterEntry(char_id=u.char_id, phase=int(u.phase), level=int(u.level)) for u in ex.units}
        roster = UserRoster(entries=entries)
        hints = _example_to_hints(st, ex, eng, by_char, roster)
        if not hints:
            continue
        try:
            full = compute_default_deploy_order(st, hints, level_json=lvl, roster=roster)
            sched = extract_battle_schedule(st, lvl)
            res0 = simulate_stage_battle(st, full, level_json=lvl, roster=roster, respect_input_order=True, dt=0.2, snapshot_interval=999.0, _schedule=sched)
            res1 = simulate_stage_battle(st, full, level_json=lvl, roster=roster, respect_input_order=True, dt=dt_alt, snapshot_interval=999.0, _schedule=sched)
        except Exception:
            continue
        n += 1
        if int(res0.stars) != int(res1.stars):
            star_flips += 1
        if bool(res0.cleared) != bool(res1.cleared):
            clear_flips += 1
        score_diffs.append(abs(float(getattr(res0, "total_score", 0.0)) - float(getattr(res1, "total_score", 0.0))))
        if int(res0.stars) != int(res1.stars) and len(examples) < 10:
            examples.append({"stage_id": ex.stage_id, "source": ex.source, "stars_dt02": int(res0.stars), "stars_dtalt": int(res1.stars)})
    return {
        "sampled_rows": len(sample_rows),
        "simulated_rows": n,
        "dt_base": 0.2,
        "dt_alt": round(float(dt_alt), 6),
        "star_flip_count": star_flips,
        "star_flip_rate": round(star_flips / max(1, n), 4),
        "clear_flip_count": clear_flips,
        "sample_flips": examples,
        "caveat": "Audits dt sensitivity of replayed layouts; does not fix upstream dt issue #13, and this sample is not a statistical significance test.",
    }


def filter_dt_stable_rows(
    rows: Sequence[PlacementExample],
    repo: StageRepository,
    eng: LoadoutSimilarityEngine,
    *,
    dt_alt: float = 1.0 / 30.0,
) -> tuple[list[PlacementExample], list[dict[str, Any]], dict[str, Any]]:
    """Re-simulate rows at dt=0.2 and dt_alt; drop rows whose cleared/stars label flips."""
    from src.core.roster import RosterEntry, UserRoster
    from src.sim.battle_sim import compute_default_deploy_order, extract_battle_schedule, simulate_stage_battle

    by_char: dict[str, Any] = {}
    for lo in eng.bundle.loadouts:
        by_char.setdefault(lo.operator.char_id, lo)
    stage_cache: dict[str, Any] = {}
    stable: list[PlacementExample] = []
    unstable: list[dict[str, Any]] = []
    sim_errors = 0
    for ex in rows:
        if ex.stage_id not in stage_cache:
            try:
                st = repo.load_stage(ex.stage_id)
                lvl = repo.load_level_json_for_stage(st.stage_id)
                stage_cache[ex.stage_id] = (st, lvl)
            except Exception:
                stage_cache[ex.stage_id] = None
        cached = stage_cache[ex.stage_id]
        if not cached or cached[1] is None:
            sim_errors += 1
            continue
        st, lvl = cached
        entries = {u.char_id: RosterEntry(char_id=u.char_id, phase=int(u.phase), level=int(u.level)) for u in ex.units}
        roster = UserRoster(entries=entries)
        hints = _example_to_hints(st, ex, eng, by_char, roster)
        if not hints:
            sim_errors += 1
            continue
        try:
            full = compute_default_deploy_order(st, hints, level_json=lvl, roster=roster)
            sched = extract_battle_schedule(st, lvl)
            r0 = simulate_stage_battle(st, full, level_json=lvl, roster=roster, respect_input_order=True, dt=0.2, snapshot_interval=999.0, _schedule=sched)
            r1 = simulate_stage_battle(st, full, level_json=lvl, roster=roster, respect_input_order=True, dt=dt_alt, snapshot_interval=999.0, _schedule=sched)
        except Exception:
            sim_errors += 1
            continue
        if bool(r0.cleared) == bool(r1.cleared) and int(r0.stars) == int(r1.stars):
            stable.append(ex)
        else:
            unstable.append(
                {
                    "stage_id": ex.stage_id,
                    "source": ex.source,
                    "cleared_dt02": bool(r0.cleared),
                    "cleared_dtalt": bool(r1.cleared),
                    "stars_dt02": int(r0.stars),
                    "stars_dtalt": int(r1.stars),
                }
            )
    info = {
        "input_rows": len(rows),
        "stable_rows": len(stable),
        "unstable_rows": len(unstable),
        "unstable_rate": round(len(unstable) / max(1, len(rows)), 4),
        "sim_errors": sim_errors,
        "dt_base": 0.2,
        "dt_alt": round(float(dt_alt), 6),
        "unstable_sample": unstable[:10],
    }
    return stable, unstable, info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_sel = sub.add_parser("select")
    p_sel.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p_sel.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    p_sel.add_argument("--target", type=int, default=64)
    p_sel.add_argument("--holdout-file", type=Path, default=None, help="optional JSON/text list of holdout stage ids")

    p_gen = sub.add_parser("generate")
    p_gen.add_argument("--selection", type=Path, default=DEFAULT_OUTDIR / "selection.json")
    p_gen.add_argument("--out", type=Path, default=DEFAULT_OUTDIR / "new_rows.jsonl")
    p_gen.add_argument("--max-evals-per-stage", type=int, default=10)
    p_gen.add_argument("--max-stages", type=int, default=None)
    p_gen.add_argument("--cost-modes", default="comfort_full,pure_spec,accessibility")

    p_aud = sub.add_parser("audit")
    p_aud.add_argument("--dataset", type=Path, required=True)
    p_aud.add_argument("--out", type=Path, default=None)
    p_aud.add_argument("--dt-sample", type=int, default=0, help="number of rows to re-simulate at dt=1/30 (0 disables)")
    p_aud.add_argument("--sample-seed", type=int, default=42)

    p_merge = sub.add_parser("merge")
    p_merge.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p_merge.add_argument("--new-rows", type=Path, required=True)
    p_merge.add_argument("--out", type=Path, default=None)
    p_merge.add_argument("--min-units", type=int, default=0)
    p_merge.add_argument("--max-units", type=int, default=0)
    p_merge.add_argument("--out-rejected", type=Path, default=None, help="optional JSON path for rejected row reasons/stats")
    p_merge.add_argument("--dry-run", action="store_true")

    args = ap.parse_args()
    eng = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    repo = StageRepository()
    if args.cmd == "select":
        ds_stage_ids = {e.stage_id for e in load_placement_examples(args.dataset)}
        holdouts = set(DEFAULT_HOLDOUT_STAGE_IDS)
        if args.holdout_file:
            holdouts |= {s.strip() for s in args.holdout_file.read_text(encoding="utf-8").split() if s.strip()}
        payload = select_diverse_stages(repo, ds_stage_ids, holdouts, target=args.target, outdir=args.outdir)
        print(json.dumps({k: payload[k] for k in ("target", "scanned_entries", "candidate_count", "skipped_reasons")}, ensure_ascii=False, indent=2))
        print("selected:", [s["stage_id"] for s in payload["selected"]])
    elif args.cmd == "generate":
        generate_rows(
            args.selection, args.out,
            max_evals_per_stage=args.max_evals_per_stage,
            cost_modes=tuple(s.strip() for s in args.cost_modes.split(",") if s.strip()),
            max_stages=args.max_stages,
        )
    elif args.cmd == "audit":
        rows = load_placement_examples(args.dataset)
        result = {
            "dataset": str(args.dataset),
            "legality": audit_legality(rows, repo, eng),
            "grids": audit_grid_leakage(rows, repo),
        }
        if args.dt_sample > 0:
            result["dt_audit"] = audit_dt_sensitivity(rows, repo, eng, sample=args.dt_sample, seed=args.sample_seed)
        text = json.dumps(result, ensure_ascii=False, indent=2)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text + "\n", encoding="utf-8")
        print(text)
    elif args.cmd == "merge":
        base = load_placement_examples(args.dataset)
        raw_new = load_placement_examples(args.new_rows)
        new, dropped, drop_details = filter_valid_rows(
            raw_new, repo, eng, min_units=int(args.min_units), max_units=int(args.max_units)
        )
        if dropped:
            print(f"[merge] dropped invalid new rows={len(raw_new)-len(new)} reasons={dropped} sample={drop_details[:5]}")
        # Deduplicate new stages that share the same tile-grid layout.
        seen_grid_hashes: dict[str, str] = {}
        grid_deduped: list[PlacementExample] = []
        dropped_dup_grid_stages: set[str] = set()
        for e in new:
            try:
                gh = stage_grid_hash(repo.load_stage(e.stage_id))
            except Exception:
                gh = e.stage_id
            if gh in seen_grid_hashes and seen_grid_hashes[gh] != e.stage_id:
                dropped_dup_grid_stages.add(e.stage_id)
                continue
            seen_grid_hashes.setdefault(gh, e.stage_id)
            grid_deduped.append(e)
        if dropped_dup_grid_stages:
            print(f"[merge] dropped duplicate-grid new stages={sorted(dropped_dup_grid_stages)}")
        new = grid_deduped
        if args.out_rejected:
            args.out_rejected.parent.mkdir(parents=True, exist_ok=True)
            args.out_rejected.write_text(json.dumps({"dropped": dropped, "details": drop_details, "duplicate_grid_stages": sorted(dropped_dup_grid_stages)}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        def sig(e: PlacementExample) -> tuple[Any, ...]:
            return (
                e.stage_id,
                tuple(sorted((u.char_id, int(u.skill_slot), int(u.phase), int(u.level), int(u.row), int(u.col), int(u.direction) % 4, bool(u.pre_deployed)) for u in e.units)),
                e.source,
            )
        seen = {sig(e) for e in base}
        added = []
        for e in new:
            s = sig(e)
            if s in seen:
                continue
            seen.add(s)
            added.append(e)
        print(f"[merge] base={len(base)} new={len(new)} added={len(added)} total={len(base)+len(added)}")
        if not args.dry_run:
            out = args.out or args.dataset
            save_placement_examples(list(base) + added, out)
            print(f"[merge] wrote {out}")


if __name__ == "__main__":
    main()
