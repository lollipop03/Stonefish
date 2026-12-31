"""Per-Operator Placement Slack / Tolerance Analyzer (배치 허용 느슨함 척도).

Given a verified clear placement on a stage, perturbs each operator's facing direction,
local position (Manhattan dist 1..2), global position (dist >= 3), and presence
(essentiality check) while holding all other operators fixed — evaluated in ONE
parallel Rust `rayon` batch (`simulate_batch_genes_native`, ~0.2–0.4s per stage).

Grades every operator into:
  - `PINPOINT` (정밀 고정, slack < 0.20): moving 1 tile or rotating breaks the clear
  - `TIGHT`    (좁은 허용, 0.20 <= slack < 0.50): only a few adjacent alternatives work
  - `FLEXIBLE` (여유 배치, 0.50 <= slack < 0.80): robust across nearby tiles/directions
  - `FREE`     (자유 배치, slack >= 0.80): clears from almost any legal tile (e.g. Global/Flagbearer)

Headless-safe: zero PyQt5 dependency.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from src.core.roster import UserRoster
from src.ml.active_learner import TilePlacementHint, can_place_loadout_on_cell
from src.sim.stage import StageProfile, StageRepository

SLACK_GRADE_KR: dict[str, str] = {
    "PINPOINT": "정밀 고정",
    "TIGHT": "좁은 허용",
    "FLEXIBLE": "여유 배치",
    "FREE": "자유 배치",
}


def classify_slack_grade(overall_slack: float) -> tuple[str, str]:
    if overall_slack < 0.20:
        return "PINPOINT", SLACK_GRADE_KR["PINPOINT"]
    if overall_slack < 0.50:
        return "TIGHT", SLACK_GRADE_KR["TIGHT"]
    if overall_slack < 0.80:
        return "FLEXIBLE", SLACK_GRADE_KR["FLEXIBLE"]
    return "FREE", SLACK_GRADE_KR["FREE"]


@dataclass(frozen=True)
class OperatorPlacementSlack:
    """Placement tolerance / slack metrics for one operator inside a cleared squad."""

    char_id: str
    loadout_id: str
    name: str
    skill_slot: int
    row: int
    col: int
    direction: int
    dir_slack: float
    local_pos_slack: float
    global_pos_slack: float
    overall_slack: float
    star3_slack: float
    essential: bool
    grade: str  # "PINPOINT" | "TIGHT" | "FLEXIBLE" | "FREE"
    grade_kr: str
    tested_perturbations: int
    alt_clear_tiles: list[tuple[int, int, int]] = field(default_factory=list)


@dataclass(frozen=True)
class SquadPlacementSlackReport:
    """Stage-wide placement slack / robustness summary for a cleared placement."""

    stage_id: str
    stage_code: str
    baseline_cleared: bool
    baseline_stars: int
    squad_mean_slack: float
    squad_min_slack: float
    pinpoint_count: int
    free_count: int
    operators: list[OperatorPlacementSlack]
    total_evals: int
    elapsed_sec: float
    summary_kr: str


def analyze_placement_slack(
    stage: StageProfile,
    placements: Sequence[TilePlacementHint],
    *,
    level_json: dict[str, Any] | None = None,
    stage_repo: StageRepository | None = None,
    roster: UserRoster | None = None,
    skill_timings: Mapping[tuple[int, int], str] | None = None,
    retreat_policies: Mapping[tuple[int, int], str] | None = None,
    dt: float = 0.20,
    max_local_tiles: int = 8,
    max_global_tiles: int = 8,
    check_essential: bool = True,
    use_native: bool = True,
    seed: int = 42,
) -> SquadPlacementSlackReport:
    """Measure per-operator placement slack (dir / local / global / essentiality) in one parallel batch."""
    from src.sim.battle_sim import (
        apply_predefined_roster_overlay,
        extract_battle_schedule,
        simulate_stage_battle,
    )
    from src.sim.native_bridge import (
        RETREAT_POLICY_TO_ID,
        SKILL_TIMING_TO_ID,
        NativePoolEntrySpec,
        compile_loadout_pool_native,
        compile_stage_native,
        is_native_sim_available,
        simulate_batch_genes_native,
    )

    t0 = time.perf_counter()
    rng = random.Random(seed)
    hints = list(placements)
    if not hints or not stage.tile_grid:
        return SquadPlacementSlackReport(
            stage_id=stage.stage_id,
            stage_code=stage.code,
            baseline_cleared=False,
            baseline_stars=0,
            squad_mean_slack=0.0,
            squad_min_slack=0.0,
            pinpoint_count=0,
            free_count=0,
            operators=[],
            total_evals=0,
            elapsed_sec=0.0,
            summary_kr="분석할 배치가 없습니다.",
        )

    lvl_json = level_json
    if lvl_json is None:
        repo = stage_repo if stage_repo is not None else StageRepository()
        lvl_json = repo.load_level_json_for_stage(stage.stage_id)
    schedule = extract_battle_schedule(stage, level_json=lvl_json)
    eff_roster = apply_predefined_roster_overlay(stage, roster or UserRoster())
    forbid = schedule.runes.forbid_locations
    rows = len(stage.tile_grid)
    cols = len(stage.tile_grid[0]) if rows else 0

    sk_map = dict(skill_timings or {})
    ret_map = dict(retreat_policies or {})

    # Identify main (non-token, non-pre-deployed) operators to perturb
    target_indices = [
        idx
        for idx, h in enumerate(hints)
        if (not h.is_token) and (not getattr(h, "pre_deployed", False))
    ]
    occupied_all = {(int(h.row), int(h.col)) for h in hints}

    # Build perturbation plan: list of (op_idx, kind, alt_row, alt_col, alt_dir)
    # kind in ("baseline", "dir", "local", "global", "remove")
    plan: list[tuple[int, str, int, int, int]] = [(-1, "baseline", -1, -1, -1)]
    for idx in target_indices:
        h = hints[idx]
        r0, c0, d0 = int(h.row), int(h.col), int(h.direction) % 4

        # 1) Direction perturbations (other 3 directions on same tile)
        for nd in range(4):
            if nd != d0:
                plan.append((idx, "dir", r0, c0, nd))

        # 2) Legal unoccupied tiles for this operator
        local_cands: list[tuple[int, int]] = []
        global_cands: list[tuple[int, int]] = []
        for rr in range(rows):
            for cc in range(cols):
                if (rr, cc) in occupied_all or (rr, cc) in forbid:
                    continue
                ok, _ = can_place_loadout_on_cell(h.loadout, stage.tile_grid[rr][cc])
                if not ok:
                    continue
                md = abs(rr - r0) + abs(cc - c0)
                if 1 <= md <= 2:
                    local_cands.append((rr, cc))
                elif md >= 3:
                    global_cands.append((rr, cc))

        rng.shuffle(local_cands)
        rng.shuffle(global_cands)
        for rr, cc in local_cands[: max(0, int(max_local_tiles))]:
            plan.append((idx, "local", rr, cc, d0))
        for rr, cc in global_cands[: max(0, int(max_global_tiles))]:
            plan.append((idx, "global", rr, cc, d0))

        # 3) Essentiality check (remove operator)
        if check_essential and len(target_indices) >= 2:
            plan.append((idx, "remove", -1, -1, -1))

    # Execute all episodes in ONE Rust parallel batch (with Python fallback)
    native_ok = bool(use_native) and is_native_sim_available()
    sim_results = []
    if native_ok:
        compiled_stage, sched_n, runes_n = compile_stage_native(
            stage, level_json=level_json, stage_repo=stage_repo, schedule=schedule
        )
        pool_specs = [
            NativePoolEntrySpec(
                key=f"h:{i}",
                loadout=h.loadout,
                is_token=bool(h.is_token),
                token_name=str(getattr(h, "token_name", "") or ""),
                role_tag=str(getattr(h, "role_tag", "") or ""),
            )
            for i, h in enumerate(hints)
        ]
        compiled_pool, pool_k2i, pool_labels = compile_loadout_pool_native(
            stage, pool_specs, schedule=sched_n, runes=runes_n, roster=eff_roster
        )

        episodes: list[tuple[float, bool, list[tuple[Any, ...]]]] = []
        for op_idx, kind, nr, nc, nd in plan:
            units: list[tuple[Any, ...]] = []
            for i, h in enumerate(hints):
                if kind == "remove" and i == op_idx:
                    continue
                r, c, d = (nr, nc, nd) if (i == op_idx and kind in ("dir", "local", "global")) else (
                    int(h.row), int(h.col), int(h.direction) % 4
                )
                sk_str = sk_map.get((int(h.row), int(h.col)), "auto")
                ret_str = ret_map.get((int(h.row), int(h.col)), "auto")
                sk_id = SKILL_TIMING_TO_ID.get(str(sk_str).lower(), 0)
                ret_id = RETREAT_POLICY_TO_ID.get(str(ret_str).lower(), 0)
                units.append(
                    (
                        pool_k2i[f"h:{i}"],
                        r,
                        c,
                        d,
                        -1,
                        -1,
                        sk_id,
                        ret_id,
                        -1,
                        bool(getattr(h, "pre_deployed", False)),
                        None,
                        None,
                    )
                )
            episodes.append((float(dt), True, units))

        sim_results = simulate_batch_genes_native(
            stage,
            compiled_stage,
            compiled_pool,
            episodes,
            labels_by_idx=pool_labels,
            record_events=False,
        )
    else:
        from dataclasses import replace

        for op_idx, kind, nr, nc, nd in plan:
            mod_hints: list[TilePlacementHint] = []
            for i, h in enumerate(hints):
                if kind == "remove" and i == op_idx:
                    continue
                if i == op_idx and kind in ("dir", "local", "global"):
                    mod_hints.append(replace(h, row=nr, col=nc, direction=nd))
                else:
                    mod_hints.append(h)
            res = simulate_stage_battle(
                stage,
                mod_hints,
                level_json=level_json,
                stage_repo=stage_repo,
                roster=eff_roster,
                respect_input_order=True,
                dt=float(dt),
                record_events=False,
            )
            sim_results.append(res)

    base_res = sim_results[0]
    base_cleared = bool(base_res.cleared)
    base_stars = int(base_res.stars if base_cleared else 0)
    req_stars = max(1, base_stars) if base_cleared else 1

    # Aggregate per-operator slack metrics
    per_op_buckets: dict[int, dict[str, list[tuple[bool, bool, int, int, int]]]] = {
        idx: {"dir": [], "local": [], "global": [], "remove": []} for idx in target_indices
    }
    for (op_idx, kind, nr, nc, nd), res in zip(plan[1:], sim_results[1:]):
        ok_base = bool(res.cleared and int(res.stars) >= req_stars)
        ok_3star = bool(res.cleared and int(res.stars) == 3)
        per_op_buckets[op_idx][kind].append((ok_base, ok_3star, nr, nc, nd))

    op_reports: list[OperatorPlacementSlack] = []
    for idx in target_indices:
        h = hints[idx]
        b = per_op_buckets[idx]

        def _rate(items: list[tuple[bool, bool, int, int, int]]) -> float | None:
            if not items:
                return None
            return sum(1.0 for ok, _, _, _, _ in items if ok) / float(len(items))

        d_r = _rate(b["dir"])
        l_r = _rate(b["local"])
        g_r = _rate(b["global"])

        # Weighted combination across non-empty perturbation buckets
        w_sum = 0.0
        v_sum = 0.0
        for val, w in ((d_r, 0.25), (l_r, 0.45), (g_r, 0.30)):
            if val is not None:
                v_sum += w * val
                w_sum += w
        overall = (v_sum / w_sum) if w_sum > 1e-6 else 0.0

        all_pos_dir = b["dir"] + b["local"] + b["global"]
        star3_ratio = (
            sum(1.0 for _, ok3, _, _, _ in all_pos_dir if ok3) / float(len(all_pos_dir))
            if all_pos_dir
            else 0.0
        )
        essential = True
        if b["remove"]:
            # If removing this operator still preserves baseline clear+stars, it is non-essential
            essential = not b["remove"][0][0]

        alt_tiles = [
            (nr, nc, nd)
            for ok, _, nr, nc, nd in all_pos_dir
            if ok
        ][:12]

        grade, grade_kr = classify_slack_grade(overall)
        op_reports.append(
            OperatorPlacementSlack(
                char_id=h.loadout.operator.char_id,
                loadout_id=h.loadout.loadout_id,
                name=h.loadout.operator.name,
                skill_slot=h.loadout.skill_slot,
                row=int(h.row),
                col=int(h.col),
                direction=int(h.direction) % 4,
                dir_slack=round(d_r if d_r is not None else 0.0, 4),
                local_pos_slack=round(l_r if l_r is not None else 0.0, 4),
                global_pos_slack=round(g_r if g_r is not None else 0.0, 4),
                overall_slack=round(overall, 4),
                star3_slack=round(star3_ratio, 4),
                essential=essential,
                grade=grade,
                grade_kr=grade_kr,
                tested_perturbations=len(all_pos_dir),
                alt_clear_tiles=alt_tiles,
            )
        )

    # Sort tightest (most critical PINPOINT) first so users see must-keep placements at top
    op_reports.sort(key=lambda o: (o.overall_slack, not o.essential))

    mean_slack = (
        sum(o.overall_slack for o in op_reports) / float(len(op_reports)) if op_reports else 0.0
    )
    min_slack = min((o.overall_slack for o in op_reports), default=0.0)
    pin_cnt = sum(1 for o in op_reports if o.grade == "PINPOINT")
    free_cnt = sum(1 for o in op_reports if o.grade == "FREE")
    elapsed = round(time.perf_counter() - t0, 3)

    summary = (
        f"배치 느슨함 분석 완료 ({len(op_reports)}명 · 시뮬 {len(plan)}회 · {elapsed:.2f}s): "
        f"평균 느슨함 {mean_slack*100:.1f}% (정밀 고정 {pin_cnt}명 / 자유 배치 {free_cnt}명)"
    )
    return SquadPlacementSlackReport(
        stage_id=stage.stage_id,
        stage_code=stage.code,
        baseline_cleared=base_cleared,
        baseline_stars=base_stars,
        squad_mean_slack=round(mean_slack, 4),
        squad_min_slack=round(min_slack, 4),
        pinpoint_count=pin_cnt,
        free_count=free_cnt,
        operators=op_reports,
        total_evals=len(plan),
        elapsed_sec=elapsed,
        summary_kr=summary,
    )
