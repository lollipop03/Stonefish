"""Verified human BC + ReST-EM + KL-anchored PPO trainer for tile-aware RCSP policy.

Uses real Clean Static Core records from `records/zoot_full_actions.jsonl` (strictly
stage-disjoint from held-out evaluation benchmarks) with all 6 fixed environment invariants:
  1. tile-aware event mask & readiness (`step_until_tile_aware`, `deploy_ready_mask`)
  2. dynamic, `pair_gate`-aligned `pair_feats`
  3. aligned `(row/(R-1), col/(C-1))` ALiBi coordinates
  4. per-decision GAE `lam` with per-second `gamma_sec`
  5. monotonic `boss_progress` (0.0 before spawn, 1.0 after defeat)
  6. real human squads (and deduplicated `char_id` in synthetic helper)
"""

from __future__ import annotations

import copy
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
import torch.nn.functional as F

from src.ml.active_learner import _classify_unit_role, create_manual_placement_hint
from src.ml.placement_transformer import enumerate_operator_candidates, extract_stage_map_context
from src.ml.rcsp.rl_v2 import (
    RL_EVENT_ALL,
    V2Config,
    collect_rollout,
    gae_per_env,
    shaped_step_reward,
    transitions_to_arrays,
)
from src.ml.rcsp.semi_mdp import SemiMdpConfig, discounted_gae
from src.ml.rcsp.tile_observation import (
    GRID_H,
    GRID_W,
    TileAwareObservationBuilder,
    TileAwareTokens,
    dispatch_tile_aware_action,
)
from src.ml.rl_model import (
    DIR_FEAT_DIM,
    NUM_DIRS,
    PAIR_TILE_FEAT_DIM,
    TacticalTransformer,
    TransformerConfig,
)
from src.ml.rl_train import infer_num_allies
from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.native_rl_env import NativeTacticalEnv
from src.sim.sim_to_real_audit import _build_roster_from_squad
from src.sim.stage import StageRepository


def _get_loadout(eng: LoadoutSimilarityEngine, cid: str, skill_slot: int) -> Any | None:
    """Resolve loadout matching `compile_full_action_episode_json` (handles 1★/2★ S0 ops)."""
    items = eng._char_to_loadouts.get(cid)
    if not items:
        return None
    los = [it[1] if isinstance(it, tuple) else it for it in items]
    for lo in los:
        if int(lo.skill_slot) == int(skill_slot):
            return lo
    return los[0]


def _initial_hints(stage: Any, squad: Sequence[dict[str, Any]], eng: LoadoutSimilarityEngine, roster: Any) -> list[Any]:
    """Collision-free legal template placements matching `tools/benchmark_tile_policy.py`."""
    ctx = extract_stage_map_context(stage)
    used: set[tuple[int, int]] = set()
    melee: set[tuple[int, int]] = set()
    ranged: set[tuple[int, int]] = set()
    all_placed: set[tuple[int, int]] = set()
    engage: set[tuple[int, int]] = set()
    hints = []
    seen_chars: set[str] = set()

    for member in squad:
        cid = str(member.get("char_id") or "")
        if not cid or cid in seen_chars:
            continue
        slot = int(member.get("skill_slot", 1))
        lo = _get_loadout(eng, cid, slot)
        if lo is None:
            continue
        role = _classify_unit_role(lo)
        phase = max(0, min(2, int(member.get("phase", lo.operator.max_phase))))
        candidates, _rid, _skill = enumerate_operator_candidates(
            ctx,
            lo,
            role,
            phase,
            used_tiles=used,
            melee_placed=melee,
            ranged_placed=ranged,
            melee_engage_tiles=engage,
            all_placed=all_placed,
        )
        if not candidates and used:
            # Crowded squad: allow overlapping template tile (policy selects actual tile at runtime).
            candidates, _rid, _skill = enumerate_operator_candidates(
                ctx,
                lo,
                role,
                phase,
                used_tiles=set(),
                melee_placed=melee,
                ranged_placed=ranged,
                melee_engage_tiles=engage,
                all_placed=all_placed,
            )
        if not candidates:
            continue
        cand = max(candidates, key=lambda a: (a.physics_score, -a.row, -a.col, -a.direction))
        hint = create_manual_placement_hint(
            stage,
            lo,
            cand.row,
            cand.col,
            cand.direction,
            roster=roster,
            reason="rcsp template (policy controls actual tile)",
        )
        hints.append(hint)
        seen_chars.add(cid)
        rc = (cand.row, cand.col)
        used.add(rc)
        all_placed.add(rc)
        if float(lo.features.get("is_ranged", 0.0)) >= 0.5:
            ranged.add(rc)
        else:
            melee.add(rc)
            for r, c in ctx.tactical_tiles:
                if ctx.ground_hits[r, c] > 0.0 and abs(r - cand.row) + abs(c - cand.col) <= 2:
                    engage.add((r, c))
    return hints


def load_clean_records(
    records_path: Path,
    ledger_path: Path,
    *,
    exclude_stages: Sequence[str] = (),
    max_squad_size: int = 12,
    max_records: int = 0,
    max_per_stage: int = 0,
    require_star3: bool = False,
) -> list[dict[str, Any]]:
    """Load eligible Clean Static Core records matching a ledger (stage-disjoint filter)."""
    excluded = {s.strip() for s in exclude_stages if s.strip()}
    eligible: list[dict[str, Any]] = []
    with ledger_path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not (
                row.get("is_clean_stage")
                and not row.get("is_annihilation")
                and not row.get("has_redeploy_dup")
                and not row.get("has_invalid_tile")
                and row.get("engine") == "rust"
            ):
                continue
            if str(row.get("stage_id", "")) in excluded:
                continue
            if require_star3 and not (bool(row.get("cleared")) and int(row.get("stars", 0)) >= 3):
                continue
            eligible.append(row)

    wanted = {str(r.get("record_id") or "") for r in eligible}
    raw_by_id: dict[str, dict[str, Any]] = {}
    with records_path.open(encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            rid = str(rec.get("record_id") or "")
            if rid not in wanted:
                continue
            if rec.get("has_traps") or rec.get("has_tokens") or rec.get("challenge_mode"):
                continue
            squad = rec.get("squad") or []
            if not (1 <= len(squad) <= max_squad_size):
                continue
            raw_by_id[rid] = rec
            if len(raw_by_id) == len(wanted):
                break

    per_stage: dict[str, int] = {}
    selected: list[dict[str, Any]] = []
    eligible.sort(key=lambda r: (str(r.get("stage_id", "")), str(r.get("record_id", ""))))
    for row in eligible:
        rid = str(row.get("record_id") or "")
        rec = raw_by_id.get(rid)
        if rec is None:
            continue
        sid = str(rec.get("stage_id", ""))
        if max_per_stage > 0 and per_stage.get(sid, 0) >= max_per_stage:
            continue
        selected.append(rec)
        per_stage[sid] = per_stage.get(sid, 0) + 1
        if max_records > 0 and len(selected) >= max_records:
            break
    return selected


_LEVEL_JSON_CACHE: dict[tuple[int, str], dict[str, Any] | None] = {}


def _load_level_json_cached(repo: StageRepository, stage_id: str) -> dict[str, Any] | None:
    """Cache raw `level_*.json` lookups per `(repo, stage_id)`."""
    key = (id(repo), str(stage_id))
    if key not in _LEVEL_JSON_CACHE:
        _LEVEL_JSON_CACHE[key] = repo.load_level_json_for_stage(stage_id)
    return _LEVEL_JSON_CACHE[key]


def build_record_env(
    record: dict[str, Any],
    repo: StageRepository,
    eng: LoadoutSimilarityEngine,
    *,
    stage_cache: dict[str, Any] | None = None,
    env_cache: dict[str, tuple[NativeTacticalEnv, TileAwareObservationBuilder, list[Any]]] | None = None,
    dt: float = 0.20,
    ticks_per_step: int = 1,
    max_units: int = 24,
) -> tuple[NativeTacticalEnv, TileAwareObservationBuilder, list[Any]] | None:
    """Build or reuse a cached tile-aware native env + builder for one full-action record."""
    rid = str(record.get("record_id") or "")
    if env_cache is not None and rid and rid in env_cache:
        env, builder, hints = env_cache[rid]
        builder.reset()
        return env, builder, hints
    sid = str(record["stage_id"])
    if stage_cache is not None and sid in stage_cache:
        stage = stage_cache[sid]
    else:
        stage = repo.load_stage(sid)
        if stage_cache is not None:
            stage_cache[sid] = stage
    rows = len(stage.tile_grid)
    cols = len(stage.tile_grid[0]) if rows else 0
    if rows > GRID_H or cols > GRID_W:
        return None
    squad = record.get("squad") or []
    roster = _build_roster_from_squad(squad, eng=eng)
    hints = _initial_hints(stage, squad, eng, roster)
    if not hints or len(hints) > max_units:
        return None
    level_json = _load_level_json_cached(repo, stage.stage_id)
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
    env.tile_observation_builder = TileAwareObservationBuilder(
        stage, hints, max_units=max_units, level_json=level_json
    )
    entry = (env, env.tile_observation_builder, hints)
    if env_cache is not None and rid:
        env_cache[rid] = entry
    return entry


@dataclass
class SupervisedSample:
    """Compact CPU transition for BC / ReST-EM (stores only the selected unit's pair/dir features)."""

    meta: torch.Tensor                  # (32,)
    tiles: torch.Tensor                 # (192, 26)
    tile_valid: torch.Tensor            # (192,)
    units: torch.Tensor                 # (max_units, 44)
    unit_valid: torch.Tensor            # (max_units,)
    enemies: torch.Tensor               # (12, 22)
    enemy_valid: torch.Tensor           # (12,)
    action_mask: torch.Tensor           # (3*max_units+2,)
    tile_action_mask: torch.Tensor      # (192,) selected unit
    direction_action_mask: torch.Tensor # (4,) selected unit+tile
    tile_pair_feats: torch.Tensor       # (192, 12) selected unit
    dir_feats: torch.Tensor             # (4, 9) selected unit+tile
    act_id: int
    t_act: int
    d_act: int
    return_target: float
    star3: float
    weight: float
    source: str = "human_bc"


def _tokens_to_sample(
    tokens: TileAwareTokens,
    *,
    act_id: int,
    t_act: int,
    d_act: int,
    max_units: int,
    return_target: float = 0.0,
    star3: float = 1.0,
    wait_weight: float = 0.35,
    source: str = "human_bc",
    saved_pf: torch.Tensor | None = None,
    saved_df: torch.Tensor | None = None,
) -> SupervisedSample:
    n_tiles = tokens.tile_action_mask.shape[1]
    if 0 <= act_id < max_units:
        t_mask = tokens.tile_action_mask[act_id].clone()
        if not bool(t_mask.any()):
            t_mask[0] = True
        dm = tokens.direction_action_mask[act_id, t_act].clone()
        if not bool(dm.any()):
            dm[0] = True
        pf = (saved_pf if saved_pf is not None else tokens.pair_feats[act_id]).detach().float().cpu().clone()
        df = (saved_df if saved_df is not None else tokens.dir_feats[act_id, t_act]).detach().float().cpu().clone()
    else:
        t_mask = torch.zeros((n_tiles,), dtype=torch.bool)
        t_mask[0] = True
        dm = torch.zeros((NUM_DIRS,), dtype=torch.bool)
        dm[0] = True
        pf = torch.zeros((n_tiles, PAIR_TILE_FEAT_DIM), dtype=torch.float32)
        df = torch.zeros((NUM_DIRS, DIR_FEAT_DIM), dtype=torch.float32)
    weight = wait_weight if act_id == 3 * max_units else 1.0
    return SupervisedSample(
        meta=tokens.meta.detach().cpu().clone(),
        tiles=tokens.tiles.detach().cpu().clone(),
        tile_valid=tokens.tile_valid.detach().cpu().clone(),
        units=tokens.units.detach().cpu().clone(),
        unit_valid=tokens.unit_valid.detach().cpu().clone(),
        enemies=tokens.enemies.detach().cpu().clone(),
        enemy_valid=tokens.enemy_valid.detach().cpu().clone(),
        action_mask=tokens.action_mask.detach().cpu().clone(),
        tile_action_mask=t_mask.cpu(),
        direction_action_mask=dm.cpu(),
        tile_pair_feats=pf,
        dir_feats=df,
        act_id=int(act_id),
        t_act=int(t_act),
        d_act=int(d_act),
        return_target=float(return_target),
        star3=float(star3),
        weight=float(weight),
        source=source,
    )


def _pad_stack_samples(tensors: list[torch.Tensor], max_nt: int, pad_value: float | bool = 0.0) -> torch.Tensor:
    if all(int(t.size(0)) == max_nt for t in tensors):
        return torch.stack(tensors)
    t0 = tensors[0]
    out = t0.new_full((len(tensors), max_nt, *t0.shape[1:]), pad_value)
    for i, t in enumerate(tensors):
        out[i, : int(t.size(0))] = t
    return out


def _collate_samples(samples: Sequence[SupervisedSample], device: torch.device) -> dict[str, torch.Tensor]:
    fixed_keys = (
        "meta",
        "units",
        "unit_valid",
        "enemies",
        "enemy_valid",
        "action_mask",
        "direction_action_mask",
        "dir_feats",
    )
    max_nt = max(int(s.tiles.shape[0]) for s in samples)
    batch = {k: torch.stack([getattr(s, k) for s in samples]).to(device) for k in fixed_keys}
    batch["tiles"] = _pad_stack_samples([s.tiles for s in samples], max_nt, 0.0).to(device)
    batch["tile_valid"] = _pad_stack_samples([s.tile_valid for s in samples], max_nt, False).to(device)
    batch["tile_action_mask"] = _pad_stack_samples([s.tile_action_mask for s in samples], max_nt, False).to(device)
    batch["tile_pair_feats"] = _pad_stack_samples([s.tile_pair_feats for s in samples], max_nt, 0.0).to(device)
    batch["act_id"] = torch.tensor([s.act_id for s in samples], dtype=torch.long, device=device)
    batch["t_act"] = torch.tensor([s.t_act for s in samples], dtype=torch.long, device=device)
    batch["d_act"] = torch.tensor([s.d_act for s in samples], dtype=torch.long, device=device)
    batch["returns"] = torch.tensor([s.return_target for s in samples], dtype=torch.float32, device=device)
    batch["star3"] = torch.tensor([s.star3 for s in samples], dtype=torch.float32, device=device)
    batch["weights"] = torch.tensor([s.weight for s in samples], dtype=torch.float32, device=device)
    return batch


def _action_signature(samples: Sequence[SupervisedSample], max_units: int) -> tuple[tuple[int, int, int], ...]:
    """Deduplication signature over non-WAIT actions."""
    return tuple((s.act_id, s.t_act, s.d_act) for s in samples if s.act_id != 3 * max_units)


def replay_record_to_bc_samples(
    record: dict[str, Any],
    repo: StageRepository,
    eng: LoadoutSimilarityEngine,
    *,
    stage_cache: dict[str, Any] | None = None,
    env_cache: dict[str, tuple[NativeTacticalEnv, TileAwareObservationBuilder, list[Any]]] | None = None,
    cfg: V2Config,
    wait_weight: float = 0.35,
    max_steps: int = 400,
) -> tuple[list[SupervisedSample], dict[str, Any]]:
    """Replay one human full-action record inside `NativeTacticalEnv` (event mode).

    Returns `(samples, info)`. Only trajectories with `cleared and stars >= 3` and
    `invalid_deploys == 0` yield non-empty `samples` (verified human BC).
    """
    built = build_record_env(
        record,
        repo,
        eng,
        stage_cache=stage_cache,
        env_cache=env_cache,
        dt=cfg.dt,
        ticks_per_step=cfg.ticks_per_step,
        max_units=cfg.max_units,
    )
    if built is None:
        return [], {"status": "build_failed"}
    env, builder, hints = built
    uid_by_cid = {h.loadout.operator.char_id: i for i, h in enumerate(hints)}
    squad_by_cid = {str(m.get("char_id") or ""): m for m in (record.get("squad") or [])}
    skill_usage_by_uid = {
        uid: int((squad_by_cid.get(cid) or {}).get("skill_usage", -1))
        for cid, uid in uid_by_cid.items()
    }
    skill_times_left = {
        uid: max(1, int((squad_by_cid.get(cid) or {}).get("skill_times", 1)))
        for cid, uid in uid_by_cid.items()
    }

    # Build ordered action queue from human record (ignore daemon/token/trap entries).
    queue: list[dict[str, Any]] = []
    pending_skill_uids: set[int] = set()
    for act in record.get("actions") or []:
        kind = str(act.get("kind") or "")
        if kind not in ("deploy", "skill", "retreat"):
            continue
        if act.get("is_token") or act.get("is_trap"):
            continue
        cid = str(act.get("unit_id") or "")
        uid = uid_by_cid.get(cid)
        if uid is None:
            return [], {"status": "unmapped_unit", "char_id": cid, "stage_id": record["stage_id"]}
        item = {
            "kind": kind,
            "uid": uid,
            "char_id": cid,
            "row": act.get("row"),
            "col": act.get("col"),
            "direction": int(act.get("direction", 0)) % NUM_DIRS,
            "kills": act.get("kills"),
            "costs": act.get("costs"),
            "pre_delay": float(act.get("pre_delay_sec") or 0.0),
        }
        if kind == "skill":
            pending_skill_uids.add(uid)
        queue.append(item)

    if not any(q["kind"] == "deploy" for q in queue):
        return [], {"status": "no_deploy_actions"}

    obs, mask = env.reset()
    boss_seen = bool(len(obs) > 7 and float(obs[7]) > 0.0)
    raw_steps: list[tuple[TileAwareTokens, int, int, int, float, float, bool]] = []
    invalid_deploys = 0
    action_ready_since: float | None = None
    last_stall_diag: dict[str, Any] = {}
    q_idx = 0
    done = False
    steps = 0

    while not done and steps < max_steps:
        k = infer_num_allies(obs)
        now = float(env.current_time())
        ready_mask = env.deploy_ready_mask()
        tile_legal = [env.legal_deploy_tile_mask(u) for u in range(min(k, builder.n_hints))]
        tokens = builder.build(
            obs,
            mask,
            deploy_ready_mask=ready_mask,
            legal_deploy_tile_masks=tile_legal,
            current_time=now,
        )
        if steps == 0 and tokens.native_units != len(hints):
            return [], {"status": "slot_mismatch"}

        act_id = 3 * cfg.max_units
        t_act = 0
        d_act = 0
        popped = False

        if q_idx < len(queue):
            nxt = queue[q_idx]
            req_kills = nxt["kills"]
            kills_ok = req_kills is None or int(req_kills) <= 0
            if not kills_ok:
                total_e = max(1, int(getattr(env.raw.result(), "total_enemies", 1)))
                est_kills = int(round(float(obs[3]) * total_e)) if len(obs) > 3 else 0
                kills_ok = est_kills >= int(req_kills)
            req_dp = nxt["costs"]
            dp_now = float(obs[1]) * 99.0 if len(obs) > 1 else 0.0
            dp_ok = req_dp is None or float(req_dp) <= 0.0 or (dp_now + 1e-3 >= float(req_dp))
            delay_ok = True
            if nxt["pre_delay"] > 0.0:
                if action_ready_since is None:
                    action_ready_since = now
                delay_ok = (now - action_ready_since) >= nxt["pre_delay"]

            uid = int(nxt["uid"])
            if kills_ok and dp_ok and delay_ok:
                if nxt["kind"] == "deploy":
                    rr, cc, dd = nxt["row"], nxt["col"], int(nxt["direction"]) % NUM_DIRS
                    if rr is not None and cc is not None and 0 <= int(rr) < builder.rows and 0 <= int(cc) < builder.cols:
                        flat = builder.encode_tile(int(rr), int(cc))
                        if flat is not None:
                            a_ok = bool(tokens.action_mask[uid])
                            t_ok = bool(tokens.tile_action_mask[uid, flat])
                            d_ok = bool(tokens.direction_action_mask[uid, flat, dd])
                        else:
                            a_ok = t_ok = d_ok = False
                        if a_ok and t_ok and d_ok and flat is not None:
                            act_id, t_act, d_act = uid, flat, dd
                            popped = True
                        else:
                            last_stall_diag = {
                                "kind": "deploy",
                                "cid": nxt["char_id"],
                                "rcd": [int(rr), int(cc), dd],
                                "a_ok": a_ok,
                                "t_ok": t_ok,
                                "d_ok": d_ok,
                                "dp": round(dp_now, 1),
                            }
                elif nxt["kind"] == "skill":
                    if bool(tokens.action_mask[cfg.max_units + uid]):
                        act_id = cfg.max_units + uid
                        popped = True
                    else:
                        last_stall_diag = {"kind": "skill", "cid": nxt["char_id"], "s_ok": False}
                elif nxt["kind"] == "retreat":
                    if bool(tokens.action_mask[2 * cfg.max_units + uid]):
                        act_id = 2 * cfg.max_units + uid
                        popped = True
                    else:
                        last_stall_diag = {"kind": "retreat", "cid": nxt["char_id"], "r_ok": False}

        # Cast ready skills for units without explicit pending manual skill actions:
        # AutoReady/AutoTimes follow their MAA mode; Heuristic/ManualOnly fire only when
        # tactically useful (DP skill, enemies in range, or injured ally in range).
        if act_id == 3 * cfg.max_units:
            for u in range(min(k, builder.n_hints)):
                if u in pending_skill_uids or not bool(tokens.action_mask[cfg.max_units + u]):
                    continue
                su = skill_usage_by_uid.get(u, -1)
                if su == 0:
                    continue
                if su == 2 and skill_times_left.get(u, 0) <= 0:
                    continue
                if su in (1, 2):
                    act_id = cfg.max_units + u
                    if su == 2:
                        skill_times_left[u] -= 1
                    break
                is_dp_gen = float(tokens.units[u, 15]) >= 0.5
                enemies_in_rng = float(tokens.units[u, 24 + 12]) > 0.0
                injured_in_rng = float(tokens.units[u, 24 + 14]) > 0.0
                if is_dp_gen or enemies_in_rng or injured_in_rng:
                    act_id = cfg.max_units + u
                    break

        obs2, reward, done, mask2, dt_sec, ok = dispatch_tile_aware_action(
            env,
            act_id,
            t_act,
            d_act,
            policy_units=cfg.max_units,
            native_units=tokens.native_units,
            event_mode=True,
            max_ticks=cfg.max_ticks,
            event_mask=cfg.event_mask,
            dt=cfg.dt,
        )
        if act_id < cfg.max_units:
            if ok:
                row, col = builder.decode_tile(t_act)
                builder.record_deploy(act_id, row, col, d_act, float(env.current_time()))
            else:
                invalid_deploys += 1

        if popped:
            if queue[q_idx]["kind"] == "skill":
                u_sk = int(queue[q_idx]["uid"])
                # Remove from pending_skill_uids if no later skill action exists for this unit.
                if not any(q["kind"] == "skill" and int(q["uid"]) == u_sk for q in queue[q_idx + 1 :]):
                    pending_skill_uids.discard(u_sk)
            q_idx += 1
            action_ready_since = None

        boss_seen_prev = boss_seen
        boss_seen_next = boss_seen_prev or bool(len(obs2) > 7 and float(obs2[7]) > 0.0)
        r_shaped = shaped_step_reward(
            obs,
            obs2,
            float(reward),
            dt_sec=max(1e-3, dt_sec),
            cfg=cfg,
            done=bool(done),
            boss_seen_prev=boss_seen_prev,
            boss_seen_next=boss_seen_next,
        )
        boss_seen = boss_seen_next
        raw_steps.append((tokens, act_id, t_act, d_act, r_shaped, max(1e-3, dt_sec), bool(done)))
        obs, mask = obs2, mask2
        steps += 1

    res = env.result()
    terminal = bool(done or env.is_done())
    verified_3star = bool(terminal and res.cleared and int(res.stars) >= 3 and invalid_deploys == 0)
    info = {
        "status": "ok_3star" if verified_3star else ("clear_non3" if (terminal and res.cleared) else "failed"),
        "stage_id": record["stage_id"],
        "terminal": terminal,
        "cleared": bool(res.cleared),
        "stars": int(res.stars),
        "leaks": int(res.leaked_count),
        "steps": steps,
        "invalid_deploys": invalid_deploys,
        "queue_done": q_idx == len(queue),
        "q_idx": q_idx,
        "queue_len": len(queue),
        "stall": last_stall_diag if q_idx < len(queue) else None,
    }
    if not verified_3star or not raw_steps:
        return [], info

    # Compute exact discounted Monte-Carlo returns for critic warm-start.
    rewards = [s[4] for s in raw_steps]
    dts = [s[5] for s in raw_steps]
    dones = [s[6] for s in raw_steps]
    zeros = [0.0] * len(raw_steps)
    gae = discounted_gae(rewards, zeros, dts, config=cfg.semi(), dones=dones, last_value=0.0)
    samples = [
        _tokens_to_sample(
            tok,
            act_id=a,
            t_act=t,
            d_act=d,
            max_units=cfg.max_units,
            return_target=float(gae.returns[i]),
            star3=1.0,
            wait_weight=wait_weight,
            source="human_bc",
        )
        for i, (tok, a, t, d, _r, _dt, _dn) in enumerate(raw_steps)
    ]
    return samples, info


def _k3_kl(ref_logprob: torch.Tensor, logprob: torch.Tensor) -> torch.Tensor:
    """Non-negative Schulman k3 KL estimator clamped safely for numerical stability."""
    delta = (ref_logprob.detach() - logprob).clamp(-10.0, 5.0)
    return (torch.exp(delta) - delta - 1.0).mean()


def _critic_parameters(model: TacticalTransformer) -> list[torch.nn.Parameter]:
    """Return trainable parameters belonging solely to the value and star3 auxiliary heads."""
    params: list[torch.nn.Parameter] = []
    for mod in (model.val_trunk, model.value_out, model.star3_out):
        params.extend(p for p in mod.parameters() if p.requires_grad)
    return params


def _eval_supervised(
    model: TacticalTransformer,
    samples: Sequence[SupervisedSample],
    *,
    minibatch: int,
    device: torch.device,
) -> tuple[float, float]:
    """Compute weighted `(val_nll, val_v_loss)` without updating weights."""
    was_training = model.training
    model.eval()
    nll_num = 0.0
    w_sum = 0.0
    v_sum = 0.0
    cnt = 0
    with torch.no_grad():
        for start in range(0, len(samples), minibatch):
            mb_samples = samples[start : start + minibatch]
            batch = _collate_samples(mb_samples, device)
            logprob, _ent, value, _star3_logit = model.evaluate_actions(batch, return_star3_logit=True)
            w = batch["weights"]
            nll_num += float(-(logprob * w).sum().item())
            w_sum += float(w.sum().item())
            v_sum += float(F.smooth_l1_loss(value, batch["returns"], beta=2.0, reduction="sum").item())
            cnt += len(mb_samples)
    if was_training:
        model.train()
    return nll_num / max(1.0, w_sum), v_sum / max(1, cnt)


def train_supervised(
    model: TacticalTransformer,
    samples: Sequence[SupervisedSample],
    *,
    epochs: int,
    lr: float,
    minibatch: int = 64,
    weight_decay: float = 1e-4,
    ref_model: TacticalTransformer | None = None,
    kl_coef: float = 0.0,
    val_samples: Sequence[SupervisedSample] | None = None,
    early_stop_patience: int = 0,
    device: torch.device = torch.device("cpu"),
    seed: int = 42,
    log_prefix: str = "BC",
) -> list[dict[str, float]]:
    """Train policy + critic + aux star3 head on compact `SupervisedSample`s."""
    if not samples:
        raise ValueError("no supervised samples provided")
    torch.manual_seed(seed)
    model.to(device).train()
    if ref_model is not None:
        ref_model.to(device).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    n = len(samples)
    history: list[dict[str, float]] = []
    use_val = bool(val_samples)
    best_val_nll = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    stale = 0

    for ep in range(1, epochs + 1):
        model.train()
        idxs = list(range(n))
        random.Random(seed + ep).shuffle(idxs)
        ep_nll = 0.0
        ep_val = 0.0
        ep_s3 = 0.0
        ep_kl = 0.0
        ep_mb = 0
        for start in range(0, n, minibatch):
            mb_idx = idxs[start : start + minibatch]
            mb_samples = [samples[i] for i in mb_idx]
            batch = _collate_samples(mb_samples, device)
            logprob, _ent, value, star3_logit = model.evaluate_actions(batch, return_star3_logit=True)
            w = batch["weights"]
            nll = -(logprob * w).sum() / w.sum().clamp_min(1.0)
            v_loss = F.smooth_l1_loss(value, batch["returns"], beta=2.0)
            s3_loss = F.binary_cross_entropy_with_logits(star3_logit, batch["star3"])
            loss = nll + 0.25 * v_loss + 0.25 * s3_loss
            kl_val = 0.0
            if ref_model is not None and kl_coef > 0.0:
                with torch.no_grad():
                    ref_lp, _, _ = ref_model.evaluate_actions(batch)
                kl_t = _k3_kl(ref_lp, logprob)
                loss = loss + kl_coef * kl_t
                kl_val = float(kl_t.item())
            if not torch.isfinite(loss):
                continue
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()
            ep_nll += float(nll.item())
            ep_val += float(v_loss.item())
            ep_s3 += float(s3_loss.item())
            ep_kl += kl_val
            ep_mb += 1
        d = max(1, ep_mb)
        row: dict[str, float] = {
            "epoch": ep,
            "nll": round(ep_nll / d, 4),
            "v_loss": round(ep_val / d, 4),
            "s3_loss": round(ep_s3 / d, 4),
            "kl": round(ep_kl / d, 4),
        }
        stop_early = False
        is_best = False
        if use_val:
            assert val_samples is not None
            val_nll, val_v = _eval_supervised(model, val_samples, minibatch=minibatch, device=device)
            row["val_nll"] = round(val_nll, 4)
            row["val_v_loss"] = round(val_v, 4)
            if val_nll < best_val_nll - 1e-4:
                best_val_nll = val_nll
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                stale = 0
                is_best = True
            else:
                stale += 1
                if early_stop_patience > 0 and stale >= early_stop_patience:
                    stop_early = True
            row["best_epoch"] = best_epoch
        history.append(row)
        if ep == 1 or ep == epochs or stop_early or ep % max(1, epochs // 4) == 0:
            extra = (
                f" | val_nll {row['val_nll']:.4f} | val_v {row['val_v_loss']:.4f}{' *' if is_best else ''}"
                if use_val
                else ""
            )
            print(
                f"[{log_prefix}] ep {ep:2d}/{epochs} | nll {row['nll']:.4f} | v {row['v_loss']:.4f} "
                f"| s3 {row['s3_loss']:.4f} | kl {row['kl']:.4f}{extra}",
                flush=True,
            )
        if stop_early:
            print(
                f"[{log_prefix}] early stop at ep {ep} (restoring best ep {best_epoch}, val_nll={best_val_nll:.4f})",
                flush=True,
            )
            break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return history


def _rollout_episode_samples(
    model: TacticalTransformer,
    record: dict[str, Any],
    repo: StageRepository,
    eng: LoadoutSimilarityEngine,
    *,
    stage_cache: dict[str, Any],
    env_cache: dict[str, tuple[NativeTacticalEnv, TileAwareObservationBuilder, list[Any]]] | None = None,
    cfg: V2Config,
    deterministic: bool,
    temperature: float,
    wait_weight: float,
    max_steps: int = 200,
    source: str = "rest_em",
) -> tuple[list[SupervisedSample], bool, int]:
    """Run one policy rollout on a training record; return `(samples, is_verified_3star, invalid_deploys)`."""
    built = build_record_env(
        record,
        repo,
        eng,
        stage_cache=stage_cache,
        env_cache=env_cache,
        dt=cfg.dt,
        ticks_per_step=cfg.ticks_per_step,
        max_units=cfg.max_units,
    )
    if built is None:
        return [], False, 0
    env, builder, hints = built
    device = next(model.parameters()).device
    obs, mask = env.reset()
    boss_seen = bool(len(obs) > 7 and float(obs[7]) > 0.0)
    raw_steps: list[tuple[TileAwareTokens, int, int, int, float, float, bool, torch.Tensor, torch.Tensor]] = []
    invalid_deploys = 0
    done = False
    steps = 0

    while not done and steps < max_steps:
        k = infer_num_allies(obs)
        ready = env.deploy_ready_mask()
        tile_legal = [env.legal_deploy_tile_mask(u) for u in range(min(k, builder.n_hints))]
        tokens = builder.build(
            obs, mask, deploy_ready_mask=ready, legal_deploy_tile_masks=tile_legal, current_time=float(env.current_time())
        )
        if steps == 0 and tokens.native_units != len(hints):
            return [], False, 0
        model_obs = {name: v.to(device) for name, v in tokens.obs_dict().items()}
        with torch.inference_mode():
            act_id, tile_idx, direction, _lp, _val, pf, df = model.act(
                model_obs,
                lambda u, t=tokens, d=device: t.pair_features_for(u).to(d),
                lambda u, ti, t=tokens, d=device: t.direction_features_for(u, ti).to(d),
                deterministic=deterministic,
                temperature=temperature,
            )
        obs2, reward, done, mask2, dt_sec, ok = dispatch_tile_aware_action(
            env,
            int(act_id),
            int(tile_idx),
            int(direction),
            policy_units=cfg.max_units,
            native_units=tokens.native_units,
            event_mode=True,
            max_ticks=cfg.max_ticks,
            event_mask=cfg.event_mask,
            dt=cfg.dt,
        )
        if int(act_id) < cfg.max_units:
            if ok:
                row, col = builder.decode_tile(int(tile_idx))
                builder.record_deploy(int(act_id), row, col, int(direction), float(env.current_time()))
            else:
                invalid_deploys += 1
        boss_seen_prev = boss_seen
        boss_seen_next = boss_seen_prev or bool(len(obs2) > 7 and float(obs2[7]) > 0.0)
        r_shaped = shaped_step_reward(
            obs,
            obs2,
            float(reward),
            dt_sec=max(1e-3, dt_sec),
            cfg=cfg,
            done=bool(done),
            boss_seen_prev=boss_seen_prev,
            boss_seen_next=boss_seen_next,
        )
        boss_seen = boss_seen_next
        raw_steps.append((tokens, int(act_id), int(tile_idx), int(direction), r_shaped, max(1e-3, dt_sec), bool(done), pf, df))
        obs, mask = obs2, mask2
        steps += 1

    res = env.result()
    terminal = bool(done or env.is_done())
    is_3star = bool(terminal and res.cleared and int(res.stars) >= 3 and invalid_deploys == 0)
    if not is_3star or not raw_steps:
        return [], False, invalid_deploys

    rewards = [s[4] for s in raw_steps]
    dts = [s[5] for s in raw_steps]
    dones = [s[6] for s in raw_steps]
    gae = discounted_gae(rewards, [0.0] * len(raw_steps), dts, config=cfg.semi(), dones=dones, last_value=0.0)
    samples = [
        _tokens_to_sample(
            tok,
            act_id=a,
            t_act=t,
            d_act=d,
            max_units=cfg.max_units,
            return_target=float(gae.returns[i]),
            star3=1.0,
            wait_weight=wait_weight,
            source=source,
            saved_pf=pf,
            saved_df=df,
        )
        for i, (tok, a, t, d, _r, _dt, _dn, pf, df) in enumerate(raw_steps)
    ]
    return samples, True, invalid_deploys


def run_rest_em(
    model: TacticalTransformer,
    bc_anchor: TacticalTransformer,
    records: Sequence[dict[str, Any]],
    human_bc_samples: Sequence[SupervisedSample],
    repo: StageRepository,
    eng: LoadoutSimilarityEngine,
    *,
    stage_cache: dict[str, Any],
    env_cache: dict[str, tuple[NativeTacticalEnv, TileAwareObservationBuilder, list[Any]]] | None = None,
    cfg: V2Config,
    rounds: int = 3,
    episodes_per_round: int = 40,
    rollouts_per_ep: int = 4,
    m_epochs: int = 4,
    lr: float = 7e-4,
    kl_coef: float = 0.05,
    wait_weight: float = 0.35,
    device: torch.device = torch.device("cpu"),
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Run ReST-EM (Grow verified 3★ trajectories -> Improve with KL anchor to BC)."""
    rng = random.Random(seed)
    elite_buffer: list[SupervisedSample] = list(human_bc_samples)
    seen_sigs: set[tuple[str, tuple[tuple[int, int, int], ...]]] = set()
    temps = (0.6, 0.9, 1.2)
    round_logs: list[dict[str, Any]] = []

    for r_idx in range(1, rounds + 1):
        t0 = time.perf_counter()
        pool = list(records)
        rng.shuffle(pool)
        picked = pool[: min(len(pool), episodes_per_round)]

        model.eval()
        attempts = 0
        hits_3star = 0
        added_trajs = 0
        added_samples = 0
        for ep_i, rec in enumerate(picked, 1):
            rid = str(rec.get("record_id") or rec["stage_id"])
            for k_roll in range(rollouts_per_ep):
                det = k_roll == 0
                temp = 1.0 if det else temps[(k_roll - 1) % len(temps)]
                attempts += 1
                traj, ok3, _inv = _rollout_episode_samples(
                    model,
                    rec,
                    repo,
                    eng,
                    stage_cache=stage_cache,
                    env_cache=env_cache,
                    cfg=cfg,
                    deterministic=det,
                    temperature=temp,
                    wait_weight=wait_weight,
                    source=f"rest_em_r{r_idx}",
                )
                if not ok3 or not traj:
                    continue
                hits_3star += 1
                sig = (rid, _action_signature(traj, cfg.max_units))
                if sig in seen_sigs:
                    continue
                seen_sigs.add(sig)
                elite_buffer.extend(traj)
                added_trajs += 1
                added_samples += len(traj)
            if ep_i % 20 == 0 or ep_i == len(picked):
                print(
                    f"[ReST-R{r_idx}] rollout ep {ep_i}/{len(picked)} | hits={hits_3star}/{attempts}",
                    flush=True,
                )

        m_hist = train_supervised(
            model,
            elite_buffer,
            epochs=m_epochs,
            lr=lr,
            minibatch=cfg.minibatch,
            ref_model=bc_anchor,
            kl_coef=kl_coef,
            device=device,
            seed=seed + 100 * r_idx,
            log_prefix=f"ReST-R{r_idx}",
        )
        info = {
            "round": r_idx,
            "attempts": attempts,
            "hits_3star": hits_3star,
            "hit_rate": round(hits_3star / max(1, attempts), 4),
            "added_trajs": added_trajs,
            "added_samples": added_samples,
            "buffer_size": len(elite_buffer),
            "elapsed_sec": round(time.perf_counter() - t0, 1),
            "m_step": m_hist[-1],
        }
        round_logs.append(info)
        print(
            f"[ReST-EM R{r_idx}] 3★ {hits_3star}/{attempts} ({info['hit_rate']:.1%}) | "
            f"+{added_trajs} unique trajs ({added_samples} steps) | buf={len(elite_buffer)} | {info['elapsed_sec']}s",
            flush=True,
        )
    return round_logs


class SquadDiversifier:
    """Mildly diversify PPO squads with role-matched substitutes while banning overused staples."""

    def __init__(
        self,
        records: Sequence[dict[str, Any]],
        eng: LoadoutSimilarityEngine,
        *,
        overused_threshold: float = 0.12,
        min_similarity: float = 0.72,
        max_swaps: int = 2,
    ) -> None:
        from collections import Counter

        self.eng = eng
        self.overused_threshold = float(overused_threshold)
        self.min_similarity = float(min_similarity)
        self.max_swaps = max(1, int(max_swaps))

        counts: Counter[str] = Counter()
        n_rec = max(1, len(records))
        for rec in records:
            seen_in_rec: set[str] = set()
            for member in rec.get("squad") or []:
                cid = str(member.get("char_id") or "")
                if cid and cid not in seen_in_rec:
                    seen_in_rec.add(cid)
                    counts[cid] += 1
        self.op_frequencies: dict[str, float] = {cid: cnt / n_rec for cid, cnt in counts.most_common()}
        self.overused_ops: frozenset[str] = frozenset(
            cid for cid, freq in self.op_frequencies.items() if freq >= self.overused_threshold
        )
        self._sub_cache: dict[tuple[str, int], list[Any]] = {}

    def substitutes_for(self, char_id: str, skill_slot: int) -> list[Any]:
        key = (str(char_id), int(skill_slot))
        if key in self._sub_cache:
            return self._sub_cache[key]
        src_lo = _get_loadout(self.eng, key[0], key[1])
        if src_lo is None:
            self._sub_cache[key] = []
            return []
        try:
            _resolved, matches = self.eng.find_similar(
                key[0],
                skill_slot=int(src_lo.skill_slot),
                top_k=15,
                same_profession=True,
                exclude_same_operator=True,
            )
        except Exception:
            self._sub_cache[key] = []
            return []
        src_ranged = float(src_lo.features.get("is_ranged", 0.0)) >= 0.5
        src_heal = float(src_lo.features.get("active_is_heal", 0.0)) >= 0.5
        src_dp = float(src_lo.features.get("cap_dp_gen", 0.0)) >= 0.5
        src_rarity = int(src_lo.operator.rarity)
        src_cost = float(src_lo.features.get("cost", 0.0))

        subs: list[Any] = []
        seen_cids: set[str] = set()
        for m in matches:
            if float(m.cosine_similarity) < self.min_similarity:
                continue
            cand = m.loadout
            cand_cid = str(cand.operator.char_id)
            if cand_cid in self.overused_ops or cand_cid in seen_cids:
                continue
            if (float(cand.features.get("is_ranged", 0.0)) >= 0.5) != src_ranged:
                continue
            if (float(cand.features.get("active_is_heal", 0.0)) >= 0.5) != src_heal:
                continue
            if (float(cand.features.get("cap_dp_gen", 0.0)) >= 0.5) != src_dp:
                continue
            if abs(int(cand.operator.rarity) - src_rarity) > 1:
                continue
            if float(cand.features.get("cost", 0.0)) > src_cost + 4.0:
                continue
            seen_cids.add(cand_cid)
            subs.append(cand)
        self._sub_cache[key] = subs
        return subs

    def sample_record(self, record: dict[str, Any], rng: random.Random, prob: float) -> tuple[dict[str, Any], int]:
        squad = record.get("squad") or []
        if prob <= 0.0 or len(squad) < 2 or rng.random() >= prob:
            return record, 0

        k_swaps = rng.randint(1, min(self.max_swaps, max(1, len(squad) // 3)))
        candidate_indices = list(range(len(squad)))
        chosen_indices: list[int] = []
        for _ in range(k_swaps):
            if not candidate_indices:
                break
            weights = [
                2.5 if str(squad[idx].get("char_id") or "") in self.overused_ops else 1.0
                for idx in candidate_indices
            ]
            pick = rng.choices(candidate_indices, weights=weights, k=1)[0]
            chosen_indices.append(pick)
            candidate_indices.remove(pick)

        new_squad = [dict(m) for m in squad]
        present_cids = {str(m.get("char_id") or "") for m in new_squad if m.get("char_id")}
        actual_swaps = 0
        for idx in chosen_indices:
            member = new_squad[idx]
            cid = str(member.get("char_id") or "")
            if not cid:
                continue
            slot = int(member.get("skill_slot", 1))
            subs = [s for s in self.substitutes_for(cid, slot) if str(s.operator.char_id) not in present_cids]
            if not subs:
                continue
            sub = rng.choice(subs)
            sub_cid = str(sub.operator.char_id)
            present_cids.discard(cid)
            present_cids.add(sub_cid)
            member["char_id"] = sub_cid
            member["skill_slot"] = int(sub.skill_slot)
            member["phase"] = max(0, min(int(sub.operator.max_phase), int(member.get("phase", sub.operator.max_phase))))
            member["level"] = max(1, min(90, int(member.get("level", 60))))
            actual_swaps += 1

        if actual_swaps == 0:
            return record, 0
        mutated = dict(record)
        mutated["squad"] = new_squad
        return mutated, actual_swaps


def run_kl_ppo(
    model: TacticalTransformer,
    ref_model: TacticalTransformer,
    records: Sequence[dict[str, Any]],
    repo: StageRepository,
    eng: LoadoutSimilarityEngine,
    *,
    stage_cache: dict[str, Any],
    env_cache: dict[str, tuple[NativeTacticalEnv, TileAwareObservationBuilder, list[Any]]] | None = None,
    cfg: V2Config,
    kl_coef: float = 0.10,
    critic_warmup_updates: int = 0,
    critic_warmup_lr: float = 5e-4,
    target_kl: float = 0.15,
    adaptive_kl: bool = True,
    anchor_refresh_every: int = 0,
    eval_every: int = 0,
    eval_callback: Callable[[int, TacticalTransformer], dict[str, Any]] | None = None,
    squad_diversifier: SquadDiversifier | None = None,
    diversify_prob: float = 0.0,
    lr_end_ratio: float = 1.0,
    entropy_end_coef: float | None = None,
    start_update: int = 0,
    total_updates: int | None = None,
    save_every: int = 0,
    save_callback: Callable[[int, TacticalTransformer, list[dict[str, Any]]], None] | None = None,
    log_prefix: str = "PPO",
    device: torch.device = torch.device("cpu"),
) -> list[dict[str, Any]]:
    """Fine-tune a BC/ReST-EM initialized policy with critic warmup and KL-stabilized PPO."""
    from src.ml.rcsp.rl_v2 import _collate_tile_aware_batch

    model.to(device)
    ref_model.to(device).eval()
    rng = random.Random(cfg.seed)
    pool = list(records)
    rng.shuffle(pool)
    cursor = (int(start_update) * int(cfg.envs)) % max(1, len(pool))

    def _sample_envs() -> tuple[list[NativeTacticalEnv], int]:
        nonlocal cursor
        envs: list[NativeTacticalEnv] = []
        used_rids: set[str] = set()
        swapped_count = 0
        for _ in range(cfg.envs):
            for _try in range(len(pool)):
                rec = pool[cursor % len(pool)]
                cursor += 1
                rid = str(rec.get("record_id") or "")
                # Never share one mutable cached NativeTacticalEnv instance twice in one batch.
                if env_cache is not None and rid and rid in used_rids:
                    continue
                target_rec = rec
                n_sw = 0
                if squad_diversifier is not None and diversify_prob > 0.0:
                    target_rec, n_sw = squad_diversifier.sample_record(rec, rng, diversify_prob)
                built = build_record_env(
                    target_rec,
                    repo,
                    eng,
                    stage_cache=stage_cache,
                    env_cache=None if n_sw > 0 else env_cache,
                    dt=cfg.dt,
                    ticks_per_step=cfg.ticks_per_step,
                    max_units=cfg.max_units,
                )
                if built is not None:
                    if rid:
                        used_rids.add(rid)
                    if n_sw > 0:
                        swapped_count += 1
                    envs.append(built[0])
                    break
        if not envs:
            raise RuntimeError("no valid training record envs could be built for PPO")
        return envs, swapped_count

    # Phase 1: Critic-only warmup (policy and encoder stay frozen while calibrating on failures).
    if start_update == 0 and critic_warmup_updates > 0:
        critic_params = _critic_parameters(model)
        critic_opt = torch.optim.AdamW(critic_params, lr=critic_warmup_lr, weight_decay=1e-4)
        for wu in range(1, critic_warmup_updates + 1):
            envs, _sw = _sample_envs()
            model.eval()
            transitions = collect_rollout(model, envs, cfg, update_index=wu)
            arrays = transitions_to_arrays(transitions)
            n = len(arrays["live"])
            _adv, returns = gae_per_env(arrays, cfg)
            batch = {k: v.to(device) for k, v in _collate_tile_aware_batch(arrays).items()}
            returns = returns.to(device)
            star3_target = arrays["star3"].to(device)
            star3_valid = arrays["star3_valid"].to(device)

            model.train()
            v_sum = 0.0
            s3_sum = 0.0
            mb_cnt = 0
            for _ep in range(cfg.epochs):
                perm = torch.randperm(n)
                for start in range(0, n, cfg.minibatch):
                    mb = perm[start : start + cfg.minibatch]
                    mb_batch = {k: v[mb] for k, v in batch.items()}
                    _lp, _ent, value, star3_logit = model.evaluate_actions(mb_batch, return_star3_logit=True)
                    v_loss = 0.5 * (value - returns[mb]).pow(2).mean()
                    s3_mask = star3_valid[mb].float()
                    s3_cnt = s3_mask.sum()
                    if bool(s3_cnt.item() > 0):
                        s3_loss = (
                            F.binary_cross_entropy_with_logits(star3_logit, star3_target[mb], reduction="none")
                            * s3_mask
                        ).sum() / s3_cnt
                    else:
                        s3_loss = torch.zeros((), dtype=star3_logit.dtype, device=device)
                    loss = v_loss + cfg.aux_s3_coef * s3_loss
                    if not torch.isfinite(loss):
                        continue
                    critic_opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(critic_params, cfg.max_grad_norm)
                    critic_opt.step()
                    v_sum += float(v_loss.item())
                    s3_sum += float(s3_loss.item())
                    mb_cnt += 1
            clears = sum(1 for t in transitions if t.action < 0 and t.star3 > 0)
            print(
                f"[{log_prefix}-CRITIC] warmup {wu}/{critic_warmup_updates} | 3★ {clears}/{len(envs)} | "
                f"n={n} | v={v_sum / max(1, mb_cnt):.3f} | s3={s3_sum / max(1, mb_cnt):.3f}",
                flush=True,
            )

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    cur_kl_coef = float(kl_coef)
    tot_u = max(1, int(total_updates or cfg.updates))
    history: list[dict[str, Any]] = []

    for upd in range(int(start_update) + 1, cfg.updates + 1):
        prog = min(1.0, max(0.0, (upd - 1) / max(1, tot_u - 1)))
        if lr_end_ratio != 1.0:
            cur_lr = float(cfg.lr) * (
                float(lr_end_ratio) + 0.5 * (1.0 - float(lr_end_ratio)) * (1.0 + math.cos(math.pi * prog))
            )
        else:
            cur_lr = float(cfg.lr)
        for pg_opt in optimizer.param_groups:
            pg_opt["lr"] = cur_lr
        if entropy_end_coef is not None:
            cur_ent_coef = float(cfg.entropy_coef) + (float(entropy_end_coef) - float(cfg.entropy_coef)) * prog
        else:
            cur_ent_coef = float(cfg.entropy_coef)

        envs, swapped_count = _sample_envs()
        model.eval()
        transitions = collect_rollout(model, envs, cfg, update_index=upd)
        arrays = transitions_to_arrays(transitions)
        live = arrays["live"]
        n = len(live)
        adv, returns = gae_per_env(arrays, cfg)
        if n > 1:
            adv = (adv - adv.mean()) / (adv.std() + 1e-6)

        batch = _collate_tile_aware_batch(arrays)
        batch = {k: v.to(device) for k, v in batch.items()}
        adv = adv.to(device)
        returns = returns.to(device)
        star3_target = arrays["star3"].to(device)
        star3_valid = arrays["star3_valid"].to(device)
        policy_valid = arrays["policy_valid"].to(device)
        old_logprobs = arrays["logprobs"].to(device)
        old_values = arrays["values"].to(device)

        with torch.no_grad():
            ref_logprobs_all, _, _ = ref_model.evaluate_actions(batch)

        model.train()
        tot_pg = 0.0
        tot_v = 0.0
        tot_kl_ref = 0.0
        tot_kl_old = 0.0
        tot_ent = 0.0
        tot_mb = 0
        kl_stopped = False

        for _ep in range(cfg.epochs):
            ep_kl_ref = 0.0
            ep_kl_old = 0.0
            ep_mb = 0
            perm = torch.randperm(n)
            for start in range(0, n, cfg.minibatch):
                mb = perm[start : start + cfg.minibatch]
                mb_batch = {k: v[mb] for k, v in batch.items()}
                logprob, entropy, value, star3_logit = model.evaluate_actions(mb_batch, return_star3_logit=True)
                vp = policy_valid[mb].float()
                vc = vp.sum().clamp_min(1.0)
                ratio = torch.exp(torch.clamp(logprob - old_logprobs[mb], -20.0, 20.0))
                pg_items = -torch.minimum(
                    ratio * adv[mb],
                    torch.clamp(ratio, 1.0 - cfg.clip, 1.0 + cfg.clip) * adv[mb],
                )
                pg = (pg_items * vp).sum() / vc
                ent_mean = (entropy * vp).sum() / vc
                kl_ref = _k3_kl(ref_logprobs_all[mb], logprob)
                kl_old = _k3_kl(old_logprobs[mb], logprob)
                v_clipped = old_values[mb] + (value - old_values[mb]).clamp(-cfg.clip, cfg.clip)
                v_loss = 0.5 * torch.max((value - returns[mb]).pow(2), (v_clipped - returns[mb]).pow(2)).mean()
                s3_mask = star3_valid[mb].float()
                s3_cnt = s3_mask.sum()
                if bool(s3_cnt.item() > 0):
                    s3_loss = (
                        F.binary_cross_entropy_with_logits(star3_logit, star3_target[mb], reduction="none") * s3_mask
                    ).sum() / s3_cnt
                else:
                    s3_loss = torch.zeros((), dtype=star3_logit.dtype, device=device)

                loss = (
                    pg
                    + cfg.value_coef * v_loss
                    - cur_ent_coef * ent_mean
                    + cfg.aux_s3_coef * s3_loss
                    + cur_kl_coef * kl_ref
                )
                if not torch.isfinite(loss):
                    continue
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                optimizer.step()

                kl_ref_f = float(kl_ref.item())
                kl_old_f = float(kl_old.item())
                tot_pg += float(pg.item())
                tot_v += float(v_loss.item())
                tot_kl_ref += kl_ref_f
                tot_kl_old += kl_old_f
                tot_ent += float(ent_mean.item())
                tot_mb += 1
                ep_kl_ref += kl_ref_f
                ep_kl_old += kl_old_f
                ep_mb += 1

            if ep_mb > 0 and target_kl > 0.0:
                mean_ep_old = ep_kl_old / ep_mb
                mean_ep_ref = ep_kl_ref / ep_mb
                if mean_ep_old > target_kl or mean_ep_ref > 2.5 * target_kl:
                    kl_stopped = True
                    break

        d = max(1, tot_mb)
        mean_kl_ref = tot_kl_ref / d
        mean_kl_old = tot_kl_old / d
        used_kl_coef = cur_kl_coef
        if adaptive_kl and target_kl > 0.0:
            if mean_kl_ref > 1.5 * target_kl:
                cur_kl_coef = min(2.0, cur_kl_coef * 1.25)
            elif mean_kl_ref < 0.3 * target_kl:
                cur_kl_coef = max(0.05, cur_kl_coef * 0.90)

        stats = {
            "pg": round(tot_pg / d, 4),
            "v_loss": round(tot_v / d, 4),
            "kl": round(mean_kl_ref, 4),
            "kl_old": round(mean_kl_old, 4),
            "kl_coef": round(used_kl_coef, 4),
            "kl_stopped": kl_stopped,
            "ent": round(tot_ent / d, 4),
            "lr": round(cur_lr, 7),
            "ent_coef": round(cur_ent_coef, 5),
            "mean_dt": round(sum(arrays["dts"]) / n, 3),
            "critic_warmup_updates": int(critic_warmup_updates),
        }
        clears = sum(1 for t in transitions if t.action < 0 and t.star3 > 0)
        entry = {
            "update": upd,
            "transitions": n,
            "episodes_3star": clears,
            "num_envs": len(envs),
            "swapped_envs": swapped_count,
            "invalid_deploys": arrays.get("invalid_deploys", 0),
            **stats,
        }
        history.append(entry)
        if upd == 1 or upd % 3 == 0 or upd == cfg.updates:
            stop_tag = " [KL-STOP]" if kl_stopped else ""
            print(
                f"[{log_prefix}] upd {upd:2d}/{cfg.updates} | 3★ {clears}/{len(envs)} | "
                f"n={n} | v={stats['v_loss']:.3f} | kl={stats['kl']:.4f} | "
                f"kl_old={stats['kl_old']:.4f} | β={stats['kl_coef']:.3f} | "
                f"ent={stats['ent']:.3f} | inv={entry['invalid_deploys']}{stop_tag}",
                flush=True,
            )
        if eval_callback is not None and eval_every > 0 and (upd % eval_every == 0 or upd == cfg.updates):
            model.eval()
            entry["eval"] = eval_callback(upd, model)
        if anchor_refresh_every > 0 and upd % anchor_refresh_every == 0 and upd < cfg.updates:
            ref_model.load_state_dict({k: v.detach().clone() for k, v in model.state_dict().items()})
            ref_model.eval()
            cur_kl_coef = float(kl_coef)
            entry["anchor_refreshed"] = True
            print(
                f"[{log_prefix}] anchor refreshed at upd {upd}/{cfg.updates} (β reset -> {cur_kl_coef:.3f})",
                flush=True,
            )
        if save_callback is not None and save_every > 0 and (upd % save_every == 0 or upd == cfg.updates):
            save_callback(upd, model, history)
    return history
