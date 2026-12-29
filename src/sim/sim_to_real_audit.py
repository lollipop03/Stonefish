"""Sim-to-Real calibration & diagnostic audit harness powered by the native Rust `stonefish_sim` kernel.

Replays real human/MAA clear records (e.g. `records/contributors/zoot_plus.jsonl`) through the
battle simulator in parallel batches, quantifies Sim-to-Real Clear Recall and 3★ Recall, and
pinpoints the highest-impact failure modes, leaking enemies, under-modeled operators, and
missing stage gimmicks.

Usage:
    python -m src.sim.sim_to_real_audit --max-records 2500 --dt 0.0333333
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

from src.core.roster import RosterEntry, UserRoster
from src.ml.active_learner import can_place_loadout_on_cell, create_manual_placement_hint
from src.ml.placement_transformer import (
    _SUPPORTED_SIM_TILES,
    _UNSUPPORTED_ENEMY_GIMMICKS,
    _UNSUPPORTED_RUNE_KEYS,
)
from src.operators.loadout import LoadoutSimilarityEngine, OperatorLoadout
from src.sim.battle_sim import simulate_stage_battle
from src.sim.native_bridge import (
    compile_episode_json,
    compile_full_action_episode_json,
    compile_stage_native,
    is_native_sim_available,
)
from src.sim.stage import StageProfile, StageRepository

try:
    import stonefish_sim as _native  # type: ignore[import-not-found]
except Exception:
    _native = None


_SUPPORTED_DEVICES: frozenset[str] = frozenset(
    {
        "trap_001_crate",
        "trap_007_ballis",
        "trap_011_ore",
        "trap_012_mine",
        "trap_014_tower",
        "trap_018_bomb",
        "trap_019_electric",
        "trap_043_dupilr",
        "trap_050_blizzard",
        "trap_058_gunctrl",
        "trap_111_wdfarm",
    }
)


@dataclass
class StageGimmickAudit:
    stage_id: str
    stage_code: str
    is_clean: bool
    unsupported_tiles: list[str] = field(default_factory=list)
    unsupported_runes: list[str] = field(default_factory=list)
    unsupported_enemies: list[str] = field(default_factory=list)
    unsupported_devices: list[str] = field(default_factory=list)


@dataclass
class ReplayRecordOutcome:
    record_id: str
    stage_id: str
    stage_code: str
    stage_prefix: str
    challenge_mode: bool
    is_clean_stage: bool
    is_annihilation: bool
    has_redeploy_dup: bool
    has_invalid_tile: bool
    squad_size: int
    placed_count: int
    placed_char_ids: list[str]
    placed_loadout_keys: list[str]
    cleared: bool
    stars: int
    life_points_left: int
    max_life_points: int
    enemies_killed: int
    total_enemies: int
    leaked_count: int
    ally_deaths: int
    duration_sec: float
    first_leak_actor: str
    first_leak_time: float
    first_down_actor: str
    first_down_time: float
    failure_mode: str  # "cleared" | "timeout" | "unsupported_gimmick" | "redeploy_script" | "early_dp_or_rush" | "frontline_collapse" | "dps_or_block_leak"
    engine: str = ""  # "rust" | "python"
    replay_class: str = ""  # see REPLAY_CLASSES


# Per-record ledger classes. A failed replay is not evidence that the strategy is impossible.
REPLAY_CLASSES: tuple[str, ...] = (
    "reproduced_clear",
    "failed_to_reproduce",
    "unsupported_mechanics",
    "invalid_input",
    "native_incompatible",
    "execution_failure",
    "timeout",
)


def _replay_class(failure_mode: str) -> str:
    if failure_mode == "cleared":
        return "reproduced_clear"
    if failure_mode == "timeout":
        return "timeout"
    if failure_mode == "unsupported_gimmick":
        return "unsupported_mechanics"
    return "failed_to_reproduce"


def audit_stage_gimmicks(stage: StageProfile, level_json: dict[str, Any] | None) -> StageGimmickAudit:
    """Classify whether `stage` uses any tiles, runes, devices, or enemies not yet modeled in the simulator."""
    unsup_tiles: set[str] = set()
    for row in stage.tile_grid:
        for cell in row:
            if cell.tile_key and cell.tile_key not in _SUPPORTED_SIM_TILES:
                unsup_tiles.add(cell.tile_key)

    unsup_runes: set[str] = set()
    if level_json:
        for rn in level_json.get("runes") or []:
            rk = str(rn.get("key") or "")
            if rk in _UNSUPPORTED_RUNE_KEYS:
                unsup_runes.add(rk)
        for gb in (level_json.get("globalBuffs") or []):
            gk = str(gb.get("prefabKey") or "")
            if gk in _UNSUPPORTED_RUNE_KEYS:
                unsup_runes.add(gk)

    unsup_enemies: set[str] = set()
    for ent in stage.enemies.entries:
        if ent.enemy_id in _UNSUPPORTED_ENEMY_GIMMICKS:
            unsup_enemies.add(f"{ent.enemy_id}({ent.name})")

    unsup_devices: set[str] = set()
    for pdev in stage.predefined_devices:
        if pdev.device_id and pdev.device_id not in _SUPPORTED_DEVICES:
            unsup_devices.add(pdev.device_id)

    is_clean = not (unsup_tiles or unsup_runes or unsup_enemies or unsup_devices)
    return StageGimmickAudit(
        stage_id=stage.stage_id,
        stage_code=stage.code,
        is_clean=is_clean,
        unsupported_tiles=sorted(unsup_tiles),
        unsupported_runes=sorted(unsup_runes),
        unsupported_enemies=sorted(unsup_enemies),
        unsupported_devices=sorted(unsup_devices),
    )


def _resolve_loadout(
    eng: LoadoutSimilarityEngine,
    char_id: str,
    skill_slot: int,
) -> OperatorLoadout | None:
    items = eng._char_to_loadouts.get(char_id)
    if not items:
        return None
    los = [it[1] if isinstance(it, tuple) else it for it in items]
    for lo in los:
        if lo.skill_slot == skill_slot:
            return lo
    return los[0]


_REALISTIC_EQUIP_TABLE_CACHE: dict[str, Any] | None = None


def _build_roster_from_squad(
    squad: Sequence[dict[str, Any]],
    *,
    eng: LoadoutSimilarityEngine | None = None,
    realistic_roster: bool = False,
) -> UserRoster:
    global _REALISTIC_EQUIP_TABLE_CACHE
    equip_tbl: dict[str, Any] = {}
    if realistic_roster:
        if _REALISTIC_EQUIP_TABLE_CACHE is None:
            from src.sim.battle_sim import _load_excel_json_cached

            _REALISTIC_EQUIP_TABLE_CACHE = _load_excel_json_cached("battle_equip_table.json")
        equip_tbl = _REALISTIC_EQUIP_TABLE_CACHE
    entries: dict[str, RosterEntry] = {}
    for m in squad:
        cid = str(m.get("char_id") or "")
        if not cid:
            continue
        phase = max(0, min(2, int(m.get("phase", 2))))
        level = max(1, min(90, int(m.get("level", 90))))
        pot_rank = 0
        eq_id = ""
        eq_lv = 0
        if realistic_roster:
            # 3*-4* recruit/welfare ops & welfare 6* Gladiia are universally Pot 6 in real clear records
            rarity = 6
            if eng is not None:
                items = eng._char_to_loadouts.get(cid)
                if items:
                    lo0 = items[0][1] if isinstance(items[0], tuple) else items[0]
                    rarity = int(getattr(lo0.operator, "rarity", 6))
            if rarity <= 4 or cid == "char_474_glady":
                pot_rank = 5
            # E2 Lv60+ operators in modern clear records almost universally equip their primary combat module (Lv3)
            if phase >= 2 and level >= 60 and equip_tbl:
                cand_eq = f"uniequip_002_{cid.split('_')[-1]}"
                if cand_eq in equip_tbl:
                    eq_id = cand_eq
                    eq_lv = 3
        entries[cid] = RosterEntry(
            char_id=cid,
            owned=True,
            phase=phase,
            level=level,
            favor_percent=100,
            skill_level=10,
            potential_rank=pot_rank,
            equip_id=eq_id,
            equip_level=eq_lv,
        )
    return UserRoster(restrict_to_owned=False, default_max_level=True, entries=entries)


def _classify_failure(
    *,
    cleared: bool,
    is_clean_stage: bool,
    has_redeploy_dup: bool,
    lp: int,
    ally_deaths: int,
    first_leak_time: float,
    first_down_time: float,
    duration_sec: float,
) -> str:
    if cleared:
        return "cleared"
    if lp > 0:
        return "timeout"
    if not is_clean_stage:
        return "unsupported_gimmick"
    if has_redeploy_dup:
        return "redeploy_script"
    if first_leak_time > 0.0 and first_leak_time <= 45.0:
        return "early_dp_or_rush"
    if ally_deaths > 0 and (first_down_time <= first_leak_time + 10.0 or first_leak_time <= 0.0):
        return "frontline_collapse"
    return "dps_or_block_leak"


def run_sim_to_real_audit(
    records_path: Path | str = "records/contributors/zoot_plus.jsonl",
    *,
    dt: float = 0.20,
    max_records: int | None = None,
    max_per_stage: int = 25,
    include_annihilation: bool = True,
    stage_prefixes: Sequence[str] | None = None,
    use_native: bool = True,
    realistic_roster: bool = False,
    outcomes_path: Path | str | None = None,
) -> dict[str, Any]:
    """Replay cached cleared records through the simulator and return a comprehensive diagnostic report."""
    t_start = time.perf_counter()
    repo = StageRepository()
    eng = LoadoutSimilarityEngine.from_artifacts()
    known_chars = set(eng._char_to_loadouts.keys())
    use_rs = bool(use_native) and is_native_sim_available()

    p = Path(records_path)
    raw_lines = p.read_text(encoding="utf-8").splitlines()

    # Group eligible records by (stage_id, challenge_mode)
    grouped: dict[tuple[str, bool], list[dict[str, Any]]] = defaultdict(list)
    skipped_uncached = 0
    skipped_missing_char = 0
    skipped_no_pl = 0
    skipped_prefix = 0
    selected_total = 0
    prefix_filter = set(stage_prefixes) if stage_prefixes else None
    engine = "rust" if use_rs else "python"
    # Records that never produced a sim result, with the reason (written to the ledger).
    ledger_skips: list[dict[str, Any]] = []

    def _skip(rec: dict[str, Any], replay_class: str, detail: str) -> None:
        ledger_skips.append(
            {
                "record_id": str(rec.get("record_id") or rec.get("notes") or "")[:40],
                "stage_id": str(rec.get("stage_id") or ""),
                "challenge_mode": bool(rec.get("challenge_mode", False)),
                "engine": engine,
                "replay_class": replay_class,
                "detail": detail[:300],
            }
        )

    for ln in raw_lines:
        d = json.loads(ln)
        is_full_action = bool(d.get("actions")) and not d.get("placements")
        if not is_full_action and (not d.get("cleared") or not d.get("placements")):
            skipped_no_pl += 1
            _skip(d, "invalid_input", "no placements or not a clear")
            continue
        if is_full_action and not any(a.get("kind") == "deploy" for a in (d.get("actions") or [])):
            skipped_no_pl += 1
            _skip(d, "invalid_input", "no deploy action")
            continue
        sid = str(d.get("stage_id") or "")
        pref = sid.split("_")[0] if "_" in sid else sid
        if not include_annihilation and pref == "camp":
            skipped_prefix += 1
            continue
        if prefix_filter is not None and pref not in prefix_filter:
            skipped_prefix += 1
            continue
        try:
            if not repo.is_stage_cached(sid):
                skipped_uncached += 1
                _skip(d, "invalid_input", "stage level not cached")
                continue
        except Exception:
            skipped_uncached += 1
            _skip(d, "invalid_input", "stage level not cached")
            continue
        squad = d.get("squad") or []
        missing = [str(m.get("char_id") or "") for m in squad if str(m.get("char_id") or "") not in known_chars]
        if missing:
            skipped_missing_char += 1
            _skip(d, "invalid_input", "unknown char_id: " + ",".join(missing))
            continue
        key = (sid, bool(d.get("challenge_mode", False)))
        if max_per_stage > 0 and len(grouped[key]) >= max_per_stage:
            continue
        grouped[key].append(d)
        selected_total += 1
        if max_records is not None and selected_total >= max_records:
            break

    outcomes: list[ReplayRecordOutcome] = []
    stage_audits: dict[str, StageGimmickAudit] = {}
    stage_load_errors = 0
    sim_wall_sec = 0.0

    for (sid, cm), recs in sorted(grouped.items()):
        try:
            stage = repo.load_stage(sid)
            lvl = repo.load_level_json_for_stage(stage.stage_id)
        except Exception as exc:
            stage_load_errors += len(recs)
            for rec in recs:
                _skip(rec, "execution_failure", f"stage load: {type(exc).__name__}: {exc}")
            continue
        if lvl is None:
            stage_load_errors += len(recs)
            for rec in recs:
                _skip(rec, "execution_failure", "stage load: level JSON missing")
            continue

        g_audit = stage_audits.get(sid)
        if g_audit is None:
            g_audit = audit_stage_gimmicks(stage, lvl)
            stage_audits[sid] = g_audit

        rows = len(stage.tile_grid)
        cols = len(stage.tile_grid[0]) if rows else 0

        if use_rs:
            try:
                compiled, sched, runes = compile_stage_native(
                    stage, level_json=lvl, challenge_mode=cm, use_cache=True
                )
            except Exception as exc:
                stage_load_errors += len(recs)
                for rec in recs:
                    _skip(rec, "native_incompatible", f"compile_stage_native: {type(exc).__name__}: {exc}")
                continue
        else:
            compiled = sched = runes = None

        batch_meta: list[dict[str, Any]] = []
        batch_ep_jsons: list[str] = []
        batch_py_inputs: list[tuple[list[Any], UserRoster]] = []

        for rec in recs:
            squad = rec.get("squad") or []
            slot_by_cid: dict[str, int] = {}
            for m in squad:
                cid = str(m.get("char_id") or "")
                slot_by_cid[cid] = int(m.get("skill_slot", 1))
            roster = _build_roster_from_squad(squad, eng=eng, realistic_roster=realistic_roster)

            is_full_action = bool(rec.get("actions")) and not rec.get("placements")
            if is_full_action and use_rs:
                op_deploys = [
                    a for a in (rec.get("actions") or [])
                    if a.get("kind") == "deploy" and not a.get("is_token") and not a.get("is_trap")
                ]
                seen_cids_fa: set[str] = set()
                has_dup = False
                has_invalid_tile = False
                placed_cids = []
                placed_lkeys = []
                for a in op_deploys:
                    cid = str(a.get("unit_id") or "")
                    lo = _resolve_loadout(eng, cid, slot_by_cid.get(cid, 1))
                    # Checked on every deploy, redeploys included: the kernel itself does not check tile type (#9).
                    if lo is not None:
                        r, c = int(a.get("row", -1)), int(a.get("col", -1))
                        if not (0 <= r < rows and 0 <= c < cols) or not can_place_loadout_on_cell(lo, stage.tile_grid[r][c])[0]:
                            has_invalid_tile = True
                    if cid in seen_cids_fa:
                        has_dup = True
                        continue
                    if lo is None:
                        continue
                    seen_cids_fa.add(cid)
                    placed_cids.append(cid)
                    placed_lkeys.append(f"{cid}#S{lo.skill_slot}({lo.operator.name})")
                if not placed_cids:
                    _skip(rec, "invalid_input", "no deploy resolves to a known loadout")
                    continue
                try:
                    ep_json, _ = compile_full_action_episode_json(
                        stage,
                        rec,
                        eng=eng,
                        schedule=sched,
                        runes=runes,
                        roster=roster,
                        dt=dt,
                    )
                except Exception as exc:
                    _skip(rec, "native_incompatible", f"compile_full_action_episode_json: {type(exc).__name__}: {exc}")
                    continue
                meta = {
                    "record_id": str(rec.get("record_id") or rec.get("notes") or "")[:40],
                    "has_dup": has_dup,
                    "has_invalid_tile": has_invalid_tile,
                    "squad_size": len(squad),
                    "placed_count": len(placed_cids),
                    "placed_cids": placed_cids,
                    "placed_lkeys": placed_lkeys,
                }
                batch_ep_jsons.append(ep_json)
                batch_meta.append(meta)
                continue

            if is_full_action:
                # Full-action timelines only replay on the native kernel; the placement path below has nothing to run.
                _skip(rec, "native_incompatible", "full-action record without native kernel")
                continue
            pls_sorted = sorted(rec.get("placements") or [], key=lambda x: int(x.get("order", 0)))
            seen_cids: set[str] = set()
            first_rc_by_cid: dict[str, tuple[int, int]] = {}
            redeploy_specs: dict[tuple[int, int], dict[str, Any]] = {}
            redeploy_targets: dict[tuple[int, int], Any] = {}
            has_dup = False
            has_invalid_tile = False
            hints = []
            placed_cids: list[str] = []
            placed_lkeys: list[str] = []

            for pl in pls_sorted:
                cid = str(pl.get("char_id") or "")
                r = int(pl.get("row", -1))
                c = int(pl.get("col", -1))
                direction = int(pl.get("direction", 0)) % 4
                if cid in seen_cids:
                    has_dup = True
                    first_rc = first_rc_by_cid.get(cid)
                    if (
                        first_rc is not None
                        and first_rc not in redeploy_specs
                        and (r, c) != first_rc
                        and 0 <= r < rows
                        and 0 <= c < cols
                    ):
                        lo_rd = _resolve_loadout(eng, cid, slot_by_cid.get(cid, 1))
                        if lo_rd is not None and can_place_loadout_on_cell(lo_rd, stage.tile_grid[r][c])[0]:
                            rd_hint = create_manual_placement_hint(stage, lo_rd, r, c, direction)
                            redeploy_targets[first_rc] = rd_hint
                            redeploy_specs[first_rc] = {
                                "new_row": r,
                                "new_col": c,
                                "new_direction": direction,
                                "new_base_cells": [[int(rr_x), int(cc_x)] for (rr_x, cc_x) in rd_hint.base_range_cells],
                                "new_skill_cells": [[int(rr_x), int(cc_x)] for (rr_x, cc_x) in rd_hint.skill_range_cells],
                            }
                    continue
                if not (0 <= r < rows and 0 <= c < cols):
                    has_invalid_tile = True
                    continue
                lo = _resolve_loadout(eng, cid, slot_by_cid.get(cid, 1))
                if lo is None:
                    continue
                ok_tile, _ = can_place_loadout_on_cell(lo, stage.tile_grid[r][c])
                if not ok_tile:
                    has_invalid_tile = True
                seen_cids.add(cid)
                first_rc_by_cid[cid] = (r, c)
                hints.append(create_manual_placement_hint(stage, lo, r, c, direction))
                placed_cids.append(cid)
                placed_lkeys.append(f"{cid}#S{lo.skill_slot}({lo.operator.name})")

            if not hints:
                _skip(rec, "invalid_input", "no placement resolves to a known loadout on the map")
                continue

            # Preserve undeployed squad-passive bearers (e.g. Texas +2 init DP, Bagpipe +VG SP, Zima -VG cost, Nian +DEF HP, SilverAsh -respawn)
            from src.ml.active_learner import TilePlacementHint as _TPH

            for m_sq in squad:
                cid_sq = str(m_sq.get("char_id") or "")
                if not cid_sq or cid_sq in seen_cids:
                    continue
                lo_sq = _resolve_loadout(eng, cid_sq, slot_by_cid.get(cid_sq, 1))
                if lo_sq is None:
                    continue
                if any(
                    ("편성 시" in (t.description or "") or "모든 아군" in (t.description or ""))
                    for t in lo_sq.operator.talents
                ):
                    hints.append(
                        _TPH(
                            row=0,
                            col=0,
                            direction=0,
                            loadout=lo_sq,
                            role_tag="편성패시브",
                            reason="",
                            base_range_cells=((0, 0),),
                            skill_range_cells=((0, 0),),
                            bench_only=True,
                        )
                    )

            meta = {
                "record_id": str(rec.get("record_id") or ""),
                "has_dup": has_dup,
                "has_invalid_tile": has_invalid_tile,
                "squad_size": len(squad),
                "placed_count": len(placed_cids),
                "placed_cids": placed_cids,
                "placed_lkeys": placed_lkeys,
            }
            if use_rs:
                ep_json, _ = compile_episode_json(
                    stage,
                    hints,
                    schedule=sched,
                    runes=runes,
                    roster=roster,
                    redeploy_specs=redeploy_specs or None,
                    respect_input_order=True,
                    dt=dt,
                )
                batch_ep_jsons.append(ep_json)
            else:
                batch_py_inputs.append((hints, roster, redeploy_targets))
            batch_meta.append(meta)

        if not batch_meta:
            continue

        t_sim0 = time.perf_counter()
        if use_rs:
            try:
                sim_results = _native.run_batch_episodes(compiled, batch_ep_jsons, True)
            except Exception:
                # One bad episode fails the whole batch; rerun singly so only that record is lost.
                sim_results, kept_meta = [], []
                for meta, ep_json in zip(batch_meta, batch_ep_jsons):
                    try:
                        sim_results.append(_native.run_episode(compiled, ep_json, True))
                        kept_meta.append(meta)
                    except Exception as exc:
                        _skip(
                            {"record_id": meta["record_id"], "stage_id": sid, "challenge_mode": cm},
                            "execution_failure",
                            f"run_episode: {type(exc).__name__}: {exc}",
                        )
                batch_meta = kept_meta
        else:
            sim_results = [
                simulate_stage_battle(
                    stage,
                    hints,
                    level_json=lvl,
                    roster=roster,
                    redeploy_targets=r_tgts or None,
                    challenge_mode=cm,
                    respect_input_order=True,
                    dt=dt,
                    snapshot_interval=9999.0,
                )
                for hints, roster, r_tgts in batch_py_inputs
            ]
        sim_wall_sec += time.perf_counter() - t_sim0

        pref = sid.split("_")[0] if "_" in sid else sid
        for meta, res in zip(batch_meta, sim_results):
            evs = res.events or []
            first_leak_actor = ""
            first_leak_t = 0.0
            first_down_actor = ""
            first_down_t = 0.0
            for ev in evs:
                if ev.kind == "LEAK" and not first_leak_actor:
                    first_leak_actor = str(ev.actor)
                    first_leak_t = float(ev.time_sec)
                elif ev.kind == "ALLY_DOWN" and not first_down_actor:
                    first_down_actor = str(ev.actor)
                    first_down_t = float(ev.time_sec)

            fmode = _classify_failure(
                cleared=bool(res.cleared),
                is_clean_stage=g_audit.is_clean,
                has_redeploy_dup=meta["has_dup"],
                lp=int(res.life_points_left),
                ally_deaths=int(res.ally_deaths),
                first_leak_time=first_leak_t,
                first_down_time=first_down_t,
                duration_sec=float(res.duration_sec),
            )
            outcomes.append(
                ReplayRecordOutcome(
                    record_id=meta["record_id"],
                    stage_id=stage.stage_id,
                    stage_code=stage.code,
                    stage_prefix=pref,
                    challenge_mode=cm,
                    is_clean_stage=g_audit.is_clean,
                    is_annihilation=(pref == "camp"),
                    has_redeploy_dup=meta["has_dup"],
                    has_invalid_tile=meta["has_invalid_tile"],
                    squad_size=meta["squad_size"],
                    placed_count=meta["placed_count"],
                    placed_char_ids=meta["placed_cids"],
                    placed_loadout_keys=meta["placed_lkeys"],
                    cleared=bool(res.cleared),
                    stars=int(res.stars),
                    life_points_left=int(res.life_points_left),
                    max_life_points=int(res.max_life_points),
                    enemies_killed=int(res.enemies_killed),
                    total_enemies=int(res.total_enemies),
                    leaked_count=int(res.leaked_count),
                    ally_deaths=int(res.ally_deaths),
                    duration_sec=float(res.duration_sec),
                    first_leak_actor=first_leak_actor,
                    first_leak_time=first_leak_t,
                    first_down_actor=first_down_actor,
                    first_down_time=first_down_t,
                    failure_mode=fmode,
                    engine=engine,
                    replay_class=_replay_class(fmode),
                )
            )

    def _agg(subset: Sequence[ReplayRecordOutcome]) -> dict[str, Any]:
        n = len(subset)
        if n == 0:
            return {"count": 0, "clear_recall": 0.0, "star3_recall": 0.0, "avg_kill_ratio": 0.0}
        cl = sum(1 for x in subset if x.cleared)
        s3 = sum(1 for x in subset if x.stars == 3)
        kr = sum(x.enemies_killed / max(1, x.total_enemies) for x in subset) / n
        return {
            "count": n,
            "cleared": cl,
            "star3": s3,
            "clear_recall": round(cl / n, 4),
            "star3_recall": round(s3 / n, 4),
            "avg_kill_ratio": round(kr, 4),
        }

    non_camp = [o for o in outcomes if not o.is_annihilation]
    clean_static = [
        o for o in non_camp if o.is_clean_stage and not o.has_redeploy_dup and not o.has_invalid_tile
    ]
    clean_all = [o for o in non_camp if o.is_clean_stage]
    gimmick_all = [o for o in non_camp if not o.is_clean_stage]
    camp_all = [o for o in outcomes if o.is_annihilation]
    cm_clean = [o for o in clean_static if o.challenge_mode]
    norm_clean = [o for o in clean_static if not o.challenge_mode]

    # Prefix breakdown
    by_prefix: dict[str, list[ReplayRecordOutcome]] = defaultdict(list)
    for o in outcomes:
        by_prefix[o.stage_prefix].append(o)
    prefix_summary = {
        k: _agg(v) for k, v in sorted(by_prefix.items(), key=lambda kv: -len(kv[1]))[:15]
    }

    # Main chapter breakdown (main_00 .. main_16)
    by_chapter: dict[str, list[ReplayRecordOutcome]] = defaultdict(list)
    for o in outcomes:
        if o.stage_prefix in ("main", "tough", "hard") and "-" in o.stage_id:
            ch = o.stage_id.split("-")[0]
            by_chapter[ch].append(o)
    chapter_summary = {k: _agg(v) for k, v in sorted(by_chapter.items())}

    # Failure mode counts
    fmode_all = Counter(o.failure_mode for o in outcomes)
    fmode_non_camp = Counter(o.failure_mode for o in non_camp)
    fmode_clean_static = Counter(o.failure_mode for o in clean_static)

    # Top failing clean static stages
    clean_by_stage: dict[str, list[ReplayRecordOutcome]] = defaultdict(list)
    for o in clean_static:
        clean_by_stage[f"{o.stage_code} ({o.stage_id})"].append(o)
    top_failing_clean_stages = []
    for sk, vals in clean_by_stage.items():
        fails = [x for x in vals if not x.cleared]
        if not fails:
            continue
        leak_cnt = Counter(x.first_leak_actor for x in fails if x.first_leak_actor)
        fmodes = Counter(x.failure_mode for x in fails)
        top_failing_clean_stages.append(
            {
                "stage": sk,
                "total": len(vals),
                "fails": len(fails),
                "clear_recall": round((len(vals) - len(fails)) / len(vals), 3),
                "avg_kill_ratio": round(
                    sum(x.enemies_killed / max(1, x.total_enemies) for x in fails) / len(fails), 3
                ),
                "top_leaker": leak_cnt.most_common(2),
                "failure_modes": dict(fmodes),
            }
        )
    top_failing_clean_stages.sort(key=lambda x: (-x["fails"], x["clear_recall"]))

    # Top leaking enemies on clean static stages
    leaker_counter = Counter(o.first_leak_actor for o in clean_static if not o.cleared and o.first_leak_actor)
    downed_counter = Counter(o.first_down_actor for o in clean_static if not o.cleared and o.first_down_actor)

    # Operator discrepancy ranking on clean static stages (min 15 appearances)
    op_stats: dict[str, list[bool]] = defaultdict(list)
    for o in clean_static:
        for lk in o.placed_loadout_keys:
            op_stats[lk].append(o.cleared)
    op_discrepancy = []
    for lk, res_list in op_stats.items():
        if len(res_list) >= 15:
            rec_rate = sum(1 for x in res_list if x) / len(res_list)
            op_discrepancy.append(
                {
                    "loadout": lk,
                    "appearances": len(res_list),
                    "fails": sum(1 for x in res_list if not x),
                    "clear_recall": round(rec_rate, 3),
                }
            )
    op_discrepancy.sort(key=lambda x: (x["clear_recall"], -x["fails"]))

    # Highest-ROI unsupported gimmicks (weighted by failed gimmick records!)
    unsup_tile_impact = Counter()
    unsup_device_impact = Counter()
    unsup_enemy_impact = Counter()
    unsup_rune_impact = Counter()
    for o in gimmick_all:
        if o.cleared:
            continue
        ga = stage_audits[o.stage_id]
        for tk in ga.unsupported_tiles:
            unsup_tile_impact[tk] += 1
        for dk in ga.unsupported_devices:
            unsup_device_impact[dk] += 1
        for ek in ga.unsupported_enemies:
            unsup_enemy_impact[ek] += 1
        for rk in ga.unsupported_runes:
            unsup_rune_impact[rk] += 1

    if outcomes_path is not None:
        op = Path(outcomes_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        with op.open("w", encoding="utf-8") as f:
            for o in outcomes:
                f.write(json.dumps(asdict(o), ensure_ascii=False) + "\n")
            for row in ledger_skips:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    replay_classes = Counter(o.replay_class for o in outcomes)
    replay_classes.update(row["replay_class"] for row in ledger_skips)
    total_wall = time.perf_counter() - t_start
    return {
        "engine": "rust_stonefish_sim" if use_rs else "python_battle_sim",
        "replay_classes": {c: replay_classes.get(c, 0) for c in REPLAY_CLASSES},
        "dt": dt,
        "elapsed_total_sec": round(total_wall, 2),
        "elapsed_sim_sec": round(sim_wall_sec, 2),
        "sim_eps_per_sec": round(len(outcomes) / max(1e-6, sim_wall_sec), 1),
        "stages_evaluated": len({o.stage_id for o in outcomes}),
        "skipped": {
            "no_placements": skipped_no_pl,
            "uncached_stage": skipped_uncached,
            "missing_char": skipped_missing_char,
            "prefix_filtered": skipped_prefix,
            "stage_load_errors": stage_load_errors,
        },
        "overall": _agg(outcomes),
        "non_annihilation": _agg(non_camp),
        "annihilation_camp": _agg(camp_all),
        "clean_all_non_camp": _agg(clean_all),
        "gimmick_all_non_camp": _agg(gimmick_all),
        "clean_static_core": _agg(clean_static),
        "clean_static_normal": _agg(norm_clean),
        "clean_static_challenge": _agg(cm_clean),
        "failure_modes_all": dict(fmode_all),
        "failure_modes_non_camp": dict(fmode_non_camp),
        "failure_modes_clean_static": dict(fmode_clean_static),
        "by_prefix": prefix_summary,
        "by_chapter": chapter_summary,
        "top_failing_clean_stages": top_failing_clean_stages[:20],
        "top_leaking_enemies_clean": leaker_counter.most_common(20),
        "top_downed_allies_clean": downed_counter.most_common(15),
        "lowest_recall_loadouts_clean": op_discrepancy[:20],
        "highest_recall_loadouts_clean": sorted(op_discrepancy, key=lambda x: (-x["clear_recall"], -x["appearances"]))[:10],
        "top_unsupported_gimmick_impact": {
            "tiles": unsup_tile_impact.most_common(15),
            "devices": unsup_device_impact.most_common(15),
            "enemies": unsup_enemy_impact.most_common(15),
            "runes": unsup_rune_impact.most_common(10),
        },
    }


def format_report_summary(report: dict[str, Any]) -> str:
    lines = [
        f"=== Stonefish Sim-to-Real Audit ({report['engine']}, dt={report['dt']:.4f}s) ===",
        f"Evaluated: {report['overall']['count']} records across {report['stages_evaluated']} stages "
        f"(total {report['elapsed_total_sec']}s, pure sim {report['elapsed_sim_sec']}s = {report['sim_eps_per_sec']} eps/s)",
        "",
        "--- Recall Summary ---",
    ]
    for label, key in [
        ("Overall (all cached)       ", "overall"),
        ("Non-Annihilation           ", "non_annihilation"),
        ("Annihilation (camp_*)      ", "annihilation_camp"),
        ("Clean Non-Camp (all)       ", "clean_all_non_camp"),
        ("Gimmick Non-Camp (all)     ", "gimmick_all_non_camp"),
        ("CLEAN STATIC CORE          ", "clean_static_core"),
        ("  - Normal Mode            ", "clean_static_normal"),
        ("  - Challenge Mode         ", "clean_static_challenge"),
    ]:
        s = report[key]
        lines.append(
            f"  {label}: n={s['count']:4d} | Clear={s['clear_recall']*100:5.1f}% | 3*={s['star3_recall']*100:5.1f}% | AvgKill={s['avg_kill_ratio']*100:5.1f}%"
        )

    lines.append("\n--- Failure Modes (Clean Static Core) ---")
    for k, v in sorted(report["failure_modes_clean_static"].items(), key=lambda kv: -kv[1]):
        lines.append(f"  {k:22s}: {v}")

    lines.append("\n--- Top Failing Clean Stages ---")
    for st in report["top_failing_clean_stages"][:12]:
        lines.append(
            f"  {st['stage']:26s} fails={st['fails']:2d}/{st['total']:2d} (recall={st['clear_recall']*100:4.1f}%, kill={st['avg_kill_ratio']*100:4.1f}%) leaker={st['top_leaker']}"
        )

    lines.append("\n--- Top Leaking Enemies (Clean Static) ---")
    for name, cnt in report["top_leaking_enemies_clean"][:12]:
        lines.append(f"  {name:30s}: {cnt}")

    lines.append("\n--- Lowest-Recall Loadouts (Clean Static, n>=15) ---")
    for item in report["lowest_recall_loadouts_clean"][:12]:
        lines.append(
            f"  {item['loadout']:34s}: recall={item['clear_recall']*100:5.1f}% (fails={item['fails']}/{item['appearances']})"
        )

    lines.append("\n--- Highest-Impact Missing Gimmicks (Failed Non-Camp Gimmick Runs) ---")
    g = report["top_unsupported_gimmick_impact"]
    lines.append(f"  Devices: {g['devices'][:10]}")
    lines.append(f"  Tiles  : {g['tiles'][:10]}")
    lines.append(f"  Enemies: {g['enemies'][:10]}")
    lines.append(f"  Runes  : {g['runes'][:10]}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stonefish Sim-to-Real calibration audit")
    parser.add_argument("--records", default="records/contributors/zoot_plus.jsonl")
    parser.add_argument("--dt", type=float, default=0.20)
    parser.add_argument("--max-records", type=int, default=None)
    parser.add_argument("--max-per-stage", type=int, default=20)
    parser.add_argument("--no-camp", action="store_true")
    parser.add_argument("--realistic-roster", action="store_true")
    parser.add_argument("--out", default="artifacts/sim_to_real_report.json")
    parser.add_argument("--outcomes", default=None, help="write one JSONL line per record (simulated or skipped)")
    parser.add_argument("--python", action="store_true", help="force the Python kernel")
    args = parser.parse_args()

    rep = run_sim_to_real_audit(
        args.records,
        dt=args.dt,
        max_records=args.max_records,
        max_per_stage=args.max_per_stage,
        include_annihilation=not args.no_camp,
        realistic_roster=bool(args.realistic_roster),
        use_native=not args.python,
        outcomes_path=args.outcomes,
    )
    print(format_report_summary(rep))
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved full JSON report -> {out_p}")


if __name__ == "__main__":
    main()
