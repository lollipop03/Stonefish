"""Exact-Python timeline replay, click counting, backward click pruning, and certificate persistence."""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from src.battle_sim import BattleSimResult, simulate_stage_battle
from src.level_policy import effective_skill_level
from src.rl_env import PreparedStage, TimelineEvent
from src.roster import UserRoster


def count_timeline_clicks(timeline: Sequence[TimelineEvent]) -> tuple[int, dict[str, int]]:
    """Count interactive clicks (`DEPLOY + REDEPLOY + SKILL + RETREAT`), ignoring `HOLD`."""
    deploys = 0
    redeploys = 0
    skills = 0
    retreats = 0
    for ev in timeline:
        if ev.kind == "DEPLOY":
            deploys += 1
        elif ev.kind == "REDEPLOY":
            redeploys += 1
        elif ev.kind == "SKILL":
            skills += 1
        elif ev.kind == "RETREAT":
            retreats += 1
    total = deploys + redeploys + skills + retreats
    return total, {
        "initial_deploys": deploys,
        "redeploys": redeploys,
        "skills": skills,
        "retreats": retreats,
    }


def _is_star3(res: BattleSimResult) -> bool:
    return bool(res.cleared and int(res.stars) == 3 and int(res.leaked_count) == 0 and int(res.ally_deaths) == 0)


def replay_timeline_python(
    ps: PreparedStage,
    roster: UserRoster | None,
    timeline: Sequence[TimelineEvent],
) -> BattleSimResult:
    """Replay an exact `TimelineEvent` sequence in Python `battle_sim` (truth oracle)."""
    first_order: list[int] = []
    first_hints: dict[int, Any] = {}
    for ev in timeline:
        if ev.kind == "DEPLOY" and ev.pool_u_idx not in first_hints and ev.hint is not None:
            first_order.append(int(ev.pool_u_idx))
            first_hints[int(ev.pool_u_idx)] = ev.hint

    hints = tuple(first_hints[u] for u in first_order)
    u_to_uid = {u: idx for idx, u in enumerate(first_order)}
    scripted: list[dict[str, Any]] = []
    for ev in timeline:
        if ev.kind == "HOLD":
            continue
        uid = u_to_uid.get(int(ev.pool_u_idx), -1)
        if uid < 0:
            continue
        if ev.kind in ("DEPLOY", "REDEPLOY"):
            if ev.hint is None:
                continue
            scripted.append({"time_sec": float(ev.time_sec), "kind": "DEPLOY", "uid": uid, "hint": ev.hint})
        elif ev.kind == "RETREAT":
            scripted.append({"time_sec": float(ev.time_sec), "kind": "RETREAT", "uid": uid})
        elif ev.kind == "SKILL":
            scripted.append({"time_sec": float(ev.time_sec), "kind": "SKILL", "uid": uid})

    return simulate_stage_battle(
        ps.stage,
        hints,
        level_json=ps.level_json,
        roster=(roster if roster is not None else ps.roster),
        respect_input_order=True,
        scripted_events=scripted,
        dt=ps.packed_sim.dt,
        snapshot_interval=1e9,
        _schedule=ps.schedule,
        _danger_map=ps.danger_map,
        _enemy_threat_cache=ps.enemy_threat_cache,
    )


@dataclass(frozen=True)
class PruneResult:
    timeline: tuple[TimelineEvent, ...]
    outcome_py: BattleSimResult
    clicks_before: int
    clicks_after: int
    breakdown_before: dict[str, int]
    breakdown_after: dict[str, int]
    pruned_count: int
    eval_calls: int
    elapsed_sec: float
    verified_3star: bool


def prune_timeline_clicks(
    ps: PreparedStage,
    roster: UserRoster | None,
    timeline: Sequence[TimelineEvent],
    *,
    max_passes: int = 2,
    max_sec: float = 30.0,
) -> PruneResult:
    """Backward-prune redundant clicks while keeping exact-Python `3★` on every deletion.

    Survivability-preserving order:
      1. Backward `REDEPLOY` cycle drop (the `REDEPLOY` + any subsequent `SKILL`/`RETREAT` of that unit until its next `REDEPLOY`).
      2. Backward leaf `RETREAT` drop (a `RETREAT` with no later `REDEPLOY` of that unit).
      3. Backward whole-operator drop (all events of last-deployed -> first-deployed unit).
      4. Backward `SKILL` drop (last, because skills often carry survivability).
    """
    t0 = time.perf_counter()
    clicks_before, bd_before = count_timeline_clicks(timeline)
    cur_tl = [ev for ev in timeline if ev.kind != "HOLD"]
    eval_calls = 1
    base_res = replay_timeline_python(ps, roster, cur_tl)
    if not _is_star3(base_res):
        return PruneResult(
            timeline=tuple(cur_tl),
            outcome_py=base_res,
            clicks_before=clicks_before,
            clicks_after=clicks_before,
            breakdown_before=bd_before,
            breakdown_after=bd_before,
            pruned_count=0,
            eval_calls=eval_calls,
            elapsed_sec=round(time.perf_counter() - t0, 3),
            verified_3star=False,
        )

    cur_res = base_res

    def _try_candidate(cand: list[TimelineEvent]) -> bool:
        nonlocal cur_tl, cur_res, eval_calls
        if time.perf_counter() - t0 > float(max_sec):
            return False
        eval_calls += 1
        res = replay_timeline_python(ps, roster, cand)
        if _is_star3(res):
            cur_tl = cand
            cur_res = res
            return True
        return False

    for _ in range(max(1, int(max_passes))):
        if time.perf_counter() - t0 > float(max_sec):
            break
        changed = False

        # 1. Backward REDEPLOY cycle drop
        redep_indices = [i for i, ev in enumerate(cur_tl) if ev.kind == "REDEPLOY"]
        for r_idx in reversed(redep_indices):
            if r_idx >= len(cur_tl) or cur_tl[r_idx].kind != "REDEPLOY":
                continue
            u = int(cur_tl[r_idx].pool_u_idx)
            drop_ids = {r_idx}
            for j in range(r_idx + 1, len(cur_tl)):
                if int(cur_tl[j].pool_u_idx) != u:
                    continue
                if cur_tl[j].kind == "REDEPLOY":
                    break
                if cur_tl[j].kind in ("SKILL", "RETREAT"):
                    drop_ids.add(j)
            cand = [ev for k, ev in enumerate(cur_tl) if k not in drop_ids]
            if _try_candidate(cand):
                changed = True

        # 2. Backward leaf RETREAT drop (no later REDEPLOY of same unit)
        ret_indices = [i for i, ev in enumerate(cur_tl) if ev.kind == "RETREAT"]
        for r_idx in reversed(ret_indices):
            if r_idx >= len(cur_tl) or cur_tl[r_idx].kind != "RETREAT":
                continue
            u = int(cur_tl[r_idx].pool_u_idx)
            has_later_redep = any(
                int(cur_tl[j].pool_u_idx) == u and cur_tl[j].kind == "REDEPLOY"
                for j in range(r_idx + 1, len(cur_tl))
            )
            if has_later_redep:
                continue
            cand = [ev for k, ev in enumerate(cur_tl) if k != r_idx]
            if _try_candidate(cand):
                changed = True

        # 3. Backward whole-operator drop
        deploy_order: list[int] = []
        seen_u: set[int] = set()
        for ev in cur_tl:
            if ev.kind == "DEPLOY" and int(ev.pool_u_idx) not in seen_u:
                seen_u.add(int(ev.pool_u_idx))
                deploy_order.append(int(ev.pool_u_idx))
        for u in reversed(deploy_order):
            cand = [ev for ev in cur_tl if int(ev.pool_u_idx) != u]
            if not cand:
                continue
            if _try_candidate(cand):
                changed = True

        # 4. Backward SKILL drop (last, preserving survivability)
        sk_indices = [i for i, ev in enumerate(cur_tl) if ev.kind == "SKILL"]
        for s_idx in reversed(sk_indices):
            if s_idx >= len(cur_tl) or cur_tl[s_idx].kind != "SKILL":
                continue
            cand = [ev for k, ev in enumerate(cur_tl) if k != s_idx]
            if _try_candidate(cand):
                changed = True

        if not changed:
            break

    # Final independent replay verification
    eval_calls += 1
    final_res = replay_timeline_python(ps, roster, cur_tl)
    if not _is_star3(final_res):
        # Should never happen, but enforce strict invariant by reverting to base_res.
        cur_tl = [ev for ev in timeline if ev.kind != "HOLD"]
        final_res = base_res

    clicks_after, bd_after = count_timeline_clicks(cur_tl)
    return PruneResult(
        timeline=tuple(cur_tl),
        outcome_py=final_res,
        clicks_before=clicks_before,
        clicks_after=clicks_after,
        breakdown_before=bd_before,
        breakdown_after=bd_after,
        pruned_count=max(0, clicks_before - clicks_after),
        eval_calls=eval_calls,
        elapsed_sec=round(time.perf_counter() - t0, 3),
        verified_3star=_is_star3(final_res),
    )


def current_git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return ""


def _file_sha256_short(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    except Exception:
        return ""


def _gamedata_commit(root: Path = Path(".")) -> str:
    try:
        lock = json.loads((root / "gamedata.lock.json").read_text(encoding="utf-8"))
        return str(lock.get("commit_sha") or "")[:12]
    except Exception:
        return ""


def write_verified_certificate(
    out_path: Path,
    *,
    stage_code: str,
    danger_level: tuple[int, int] | None,
    provenance: str,
    policy_checkpoint: str,
    squad_arm: str,
    squad_char_ids: Sequence[str],
    timeline: Sequence[TimelineEvent],
    py_res: BattleSimResult,
    clicks_before: int,
    clicks_after: int,
    clicks_breakdown: dict[str, int],
    dt: float = 0.25,
    git_head: str = "",
) -> dict[str, Any]:
    """Persist an exact-Python verified 0.25s timeline JSON certificate with SHA-256."""
    ser_tl = [
        {
            "time_sec": round(float(ev.time_sec), 3),
            "kind": str(ev.kind),
            "pool_u_idx": int(ev.pool_u_idx),
            "char_id": (
                str(squad_char_ids[int(ev.pool_u_idx)])
                if 0 <= int(ev.pool_u_idx) < len(squad_char_ids)
                else ""
            ),
            "label": str(ev.label),
            "row": int(ev.row),
            "col": int(ev.col),
            "direction": int(ev.direction),
        }
        for ev in timeline
        if ev.kind != "HOLD"
    ]
    canon_payload = json.dumps(
        {
            "stage_code": str(stage_code),
            "danger_level": list(danger_level) if danger_level is not None else None,
            "timeline": ser_tl,
        },
        sort_keys=True,
        ensure_ascii=False,
    ).encode("utf-8")
    cert_sha256 = hashlib.sha256(canon_payload).hexdigest()

    cert: dict[str, Any] = {
        "schema_version": 1,
        "sim_backend": "python:battle_sim",
        "dt": float(dt),
        "spec": {
            "max_rarity": 4,
            "skill_level": int(effective_skill_level(int(danger_level[0]))) if danger_level is not None else 7,
            "equip_level": 0,
            "favor_percent": 100,
        },
        "stage_code": str(stage_code),
        "danger_level": {"phase": int(danger_level[0]), "level": int(danger_level[1])}
        if danger_level is not None
        else None,
        "danger_level_provenance": str(provenance),
        "git_head": str(git_head or current_git_head()),
        "backend_identity": {
            "battle_sim_sha256": _file_sha256_short(Path("src/battle_sim.py")),
            "fast_sim_cpp_sha256": _file_sha256_short(Path("src/fast_sim.cpp")),
            "gamedata_commit": _gamedata_commit(Path(".")),
        },
        "policy_checkpoint": str(policy_checkpoint),
        "squad_arm": str(squad_arm),
        "squad_char_ids": [str(c) for c in squad_char_ids],
        "clicks_before": int(clicks_before),
        "clicks_after": int(clicks_after),
        "clicks_breakdown": dict(clicks_breakdown),
        "outcome": {
            "cleared": bool(py_res.cleared),
            "stars": int(py_res.stars),
            "life_points_left": int(py_res.life_points_left),
            "max_life_points": int(py_res.max_life_points),
            "enemies_killed": int(py_res.enemies_killed),
            "total_enemies": int(py_res.total_enemies),
            "leaked_count": int(py_res.leaked_count),
            "ally_deaths": int(py_res.ally_deaths),
            "duration_sec": round(float(py_res.duration_sec), 3),
        },
        "timeline": ser_tl,
        "cert_sha256": cert_sha256,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(cert, indent=2, ensure_ascii=False), encoding="utf-8")
    return cert
