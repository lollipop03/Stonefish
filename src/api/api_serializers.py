"""Pure JSON-friendly serialization helpers for the Stonefish local REST API."""

from __future__ import annotations

from typing import Any

from src.ml.active_learner import TilePlacementHint


def serialize_sim_result(res: Any, *, max_frames: int = 640, max_events: int = 500) -> dict[str, Any]:
    """Serialize a `BattleSimResult` into a compact JSON-ready dictionary."""
    frames = list(res.frames or ())
    stride = max(1, len(frames) // max(1, max_frames)) if len(frames) > max_frames else 1
    sampled = frames[::stride]
    if frames and sampled[-1] is not frames[-1]:
        sampled.append(frames[-1])
    return {
        "stage_id": res.stage_id,
        "stage_code": res.stage_code,
        "cleared": bool(res.cleared),
        "stars": int(res.stars),
        "life_points_left": int(res.life_points_left),
        "max_life_points": int(res.max_life_points),
        "enemies_killed": int(res.enemies_killed),
        "total_enemies": int(res.total_enemies),
        "leaked_count": int(res.leaked_count),
        "ally_deaths": int(res.ally_deaths),
        "duration_sec": round(float(res.duration_sec), 2),
        "peak_dp_wait_sec": round(float(getattr(res, "peak_dp_wait_sec", 0.0)), 2),
        "retreats": int(res.retreats),
        "deploy_order_labels": list(getattr(res, "deploy_order_labels", ()) or ()),
        "unkilled_damage_progress": round(float(getattr(res, "unkilled_damage_progress", 0.0)), 3),
        "boss_damage_progress": round(float(getattr(res, "boss_damage_progress", 0.0)), 3),
        "bottleneck_summary_kr": str(res.bottleneck_summary_kr),
        "events": [
            {
                "time_sec": round(float(ev.time_sec), 2),
                "kind": ev.kind,
                "actor": ev.actor,
                "pos": [int(ev.pos[0]), int(ev.pos[1])],
                "detail": ev.detail,
            }
            for ev in (res.events or ())[:max_events]
        ],
        "frames": [
            {
                "time_sec": round(float(fr.time_sec), 2),
                "dp": round(float(fr.dp), 1),
                "life_points": int(fr.life_points),
                "killed": int(fr.killed),
                "total_enemies": int(fr.total_enemies),
                "deploy_used": int(fr.deploy_used),
                "deploy_limit": int(fr.deploy_limit),
                "next_deploy_label": str(getattr(fr, "next_deploy_label", "") or ""),
                "next_deploy_cost": int(getattr(fr, "next_deploy_cost", 0)),
                "retreat_count": int(getattr(fr, "retreat_count", 0)),
                "cooldowns": [
                    [str(lbl), round(float(sec), 1)]
                    for lbl, sec in (getattr(fr, "cooldowns", ()) or ())
                ],
                "danger_cells": [
                    [int(r), int(c), round(float(th), 3), round(float(ex), 3)]
                    for r, c, th, ex in (getattr(fr, "danger_cells", ()) or ())
                ],
                "enemies": [
                    {
                        "uid": int(getattr(e, "uid", -1)),
                        "enemy_id": str(getattr(e, "enemy_id", "") or ""),
                        "col": round(float(e.col), 2),
                        "row": round(float(e.row), 2),
                        "hp_ratio": round(float(e.hp_ratio), 3),
                        "is_fly": bool(e.is_fly),
                        "is_boss": bool(e.is_boss),
                        "is_stealth": bool(e.is_stealth),
                        "is_reviving": bool(getattr(e, "is_reviving", False)),
                        "name": e.name,
                    }
                    for e in fr.enemies
                ],
                "allies": [
                    {
                        "col": int(a.col),
                        "row": int(a.row),
                        "hp_ratio": round(float(a.hp_ratio), 3),
                        "skill_active": bool(a.skill_active),
                        "has_skill": bool(getattr(a, "has_skill", not a.is_token)),
                        "sp_ratio": round(float(a.sp_ratio), 3),
                        "sp_ready": bool(a.sp_ready),
                        "skill_ratio": round(float(getattr(a, "skill_ratio", 0.0)), 3),
                        "ammo_left": int(getattr(a, "ammo_left", 0)),
                        "ammo_max": int(getattr(a, "ammo_max", 0)),
                        "is_infinite_active": bool(getattr(a, "is_infinite_active", False)),
                        "is_token": bool(a.is_token),
                        "label": a.label,
                        "direction": int(a.direction),
                        "role_tag": str(getattr(a, "role_tag", "") or ""),
                        "deploy_order": int(getattr(a, "deploy_order", 0)),
                        "owner_rc": (
                            [int(a.owner_rc[0]), int(a.owner_rc[1])]
                            if getattr(a, "owner_rc", None) is not None
                            else None
                        ),
                        "shield_stacks": int(getattr(a, "shield_stacks", 0)),
                        "barrier_ratio": round(float(getattr(a, "barrier_ratio", 0.0)), 3),
                        "icon_id": str(getattr(a, "icon_id", "") or ""),
                    }
                    for a in fr.allies
                ],
                "blasts": [
                    {
                        "col": round(float(b.col), 2),
                        "row": round(float(b.row), 2),
                        "radius": round(float(b.radius), 2),
                        "is_arts": bool(b.is_arts),
                        "actor": b.actor,
                        "shape": str(getattr(b, "shape", "circle") or "circle"),
                    }
                    for b in fr.blasts
                ],
                "projectiles": [
                    {
                        "id": int(getattr(p, "id", 0)),
                        "from_col": round(float(p.from_col), 2),
                        "from_row": round(float(p.from_row), 2),
                        "from_z": round(float(p.from_z), 2),
                        "to_col": round(float(p.to_col), 2),
                        "to_row": round(float(p.to_row), 2),
                        "to_z": round(float(p.to_z), 2),
                        "progress": round(float(p.progress), 2),
                        "dur": round(float(getattr(p, "dur", 0.40)), 2),
                        "kind": str(p.kind),
                        "skill_boost": bool(p.skill_boost),
                    }
                    for p in getattr(fr, "projectiles", ()) or ()
                ],
            }
            for fr in sampled
        ],
    }


def serialize_placement_hint(p: TilePlacementHint) -> dict[str, Any]:
    """Serialize a `TilePlacementHint` into a JSON-ready dictionary."""
    return {
        "char_id": p.loadout.operator.char_id,
        "name": p.loadout.operator.name,
        "skill_slot": p.loadout.skill_slot,
        "row": p.row,
        "col": p.col,
        "direction": p.direction,
        "role_tag": p.role_tag,
        "is_token": p.is_token,
        "token_name": p.token_name,
        "token_index": int(p.token_index),
        "token_total": int(p.token_total),
        "uses_deploy_limit": bool(p.uses_deploy_limit),
        "owner_rc": [int(p.owner_rc[0]), int(p.owner_rc[1])] if p.owner_rc is not None else None,
        "pre_deployed": p.pre_deployed,
        "reason": p.reason,
        "base_range_cells": [[int(r), int(c)] for r, c in p.base_range_cells],
        "skill_range_cells": [[int(r), int(c)] for r, c in p.skill_range_cells],
    }
