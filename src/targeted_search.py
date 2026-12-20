"""Failure-Driven Targeted Offline Search & Near-Miss Local Repair (Phase 1).

Uses zero-physics-change C++ first-failure diagnostics (`FailDiag`: exact `kind`, `fail_time`,
leaking `route_idx` + enemy DEF/RES/FLY/STEALTH, or dying `ally_u` + `(row, col)`) to:
  1. Pinpoint rollback snapshots immediately preceding the first leak or ally death.
  2. Propose legal tactical counter-actions blended with neural policy log-probs:
     - Ground/stealth leak -> melee blockers directly on the leaking route + armor/RES-matched DPS + route-covering skills.
     - Aerial leak -> anti-air operators & skills covering the leaking route.
     - Ally death -> emergency save-retreat, healer covering `(row, col)`, defensive/heal/burst skills, aggro-pull tank.
  3. Chain multi-failure fixes via a deduplicated priority frontier (`F=3`) ranked by
     `(stars, cleared, -(leaks + 1.25*deaths), kill_ratio, fail_time, reward)`.
  4. Apply fine-grained micro-repair (exact timing retreats, facing flips, tile swaps, early skills)
     on `1★ / 2★` near-misses, with lazy exact-Python early exit when `python_verify_fn` is provided.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from src.fast_sim import FailDiag
from src.rl_env import EpisodeOutcome, PreparedStage, TacticalDeploymentEnv
from src.rl_model import (
    NUM_DIRS,
    TacticalTransformer,
    UNIT_COL_HP_RATIO,
    UNIT_COL_IS_DEPLOYED,
    UNIT_COL_IS_READY,
    UNIT_COL_RECENT_DMG,
    _masked_logits,
)

ActionTuple = tuple[int, int, int]
RankKey = tuple[int, int, float, float, float, float]


@dataclass
class _FrontierEntry:
    rank: RankKey
    actions: list[ActionTuple]
    outcome: EpisodeOutcome
    diag: FailDiag
    sig: tuple[int, int, int, tuple[ActionTuple, ...]]
    expansions: int = 0


def trace_rank_key(out: EpisodeOutcome, diag: FailDiag) -> RankKey:
    """Lexicographic progress score rewarding 3★ > clear > fewer leaks/deaths > later failure > reward."""
    fail_t = float(diag.fail_time) if (diag.kind != 0 and diag.fail_time >= 0.0) else 1e5
    kill_frac = float(out.enemies_killed) / float(max(1, int(out.total_enemies)))
    return (
        int(out.stars),
        1 if out.cleared else 0,
        -float(out.leaked_count) - 1.25 * float(out.ally_deaths),
        kill_frac,
        fail_t,
        float(out.reward),
    )


def route_grid_cells(ps: PreparedStage, packed_route_idx: int) -> list[int]:
    """Interpolate a packed C++ route index to ordered spawn->goal flat grid cell indices."""
    keys = getattr(ps.packed_sim, "packed_route_keys", ())
    if not (0 <= packed_route_idx < len(keys)):
        return []
    orig_idx = keys[packed_route_idx]
    rt = ps.schedule.routes.get(orig_idx)
    if rt is None or not rt.steps:
        return []
    rows, cols = ps.rows, ps.cols
    ordered: list[int] = []
    seen: set[int] = set()

    def _add(r_i: int, c_i: int) -> None:
        rr = max(0, min(rows - 1, r_i))
        cc = max(0, min(cols - 1, c_i))
        flat = rr * cols + cc
        if flat not in seen:
            seen.add(flat)
            ordered.append(flat)

    for st_i, st_p in enumerate(rt.steps):
        r0 = int(round(st_p.row))
        c0 = int(round(st_p.col))
        _add(r0, c0)
        if st_i + 1 < len(rt.steps) and not rt.steps[st_i + 1].teleport_jump:
            nxt = rt.steps[st_i + 1]
            dist = math.hypot(nxt.row - st_p.row, nxt.col - st_p.col)
            steps_n = max(1, int(math.ceil(dist * 2.0)))
            for k in range(1, steps_n):
                frac = k / float(steps_n)
                rr = int(round(st_p.row + (nxt.row - st_p.row) * frac))
                cc = int(round(st_p.col + (nxt.col - st_p.col) * frac))
                _add(rr, cc)
    return ordered


def _route_cell_weights(ps: PreparedStage, packed_route_idx: int) -> dict[int, float]:
    """Weight cells along a leaking route, favoring the downstream intercept/goal approach."""
    cells = route_grid_cells(ps, packed_route_idx)
    if not cells:
        return {}
    n = len(cells)
    denom = float(max(1, n - 1))
    return {cell: (0.60 + 0.80 * (idx / denom)) for idx, cell in enumerate(cells)}


def _active_unit_range_cells(env: TacticalDeploymentEnv, u_idx: int, *, use_skill: bool = True) -> tuple[int, ...]:
    """Return flat grid cell indices covered by deployed unit `u_idx` using latest timeline hint."""
    cur = env.current_stage
    cols = cur.cols
    hint = None
    for ev in reversed(env._timeline):
        if ev.pool_u_idx == u_idx and ev.kind in ("DEPLOY", "REDEPLOY") and ev.hint is not None:
            hint = ev.hint
            break
    if hint is None:
        hint = env._first_hints.get(u_idx)
    if hint is None:
        return ()
    rc_list = hint.skill_range_cells if (use_skill and hint.skill_range_cells) else hint.base_range_cells
    return tuple(int(r) * cols + int(c) for r, c in rc_list if 0 <= r < cur.rows and 0 <= c < cols)


@torch.inference_mode()
def propose_targeted_actions(
    model: TacticalTransformer,
    env: TacticalDeploymentEnv,
    obs: dict[str, torch.Tensor],
    diag: FailDiag,
    *,
    banned: set[ActionTuple] | None = None,
    max_cands: int = 6,
    allow_dp_wait: bool = True,
) -> list[ActionTuple]:
    """Rank legal counter-actions at `obs` by blending policy log-probs with failure-targeted geometry."""
    banned_set = banned or set()
    cur = env.current_stage
    nu = env.num_active_units
    nt = cur.num_tiles
    if nu <= 0 or nt <= 0:
        return []

    act_mask = obs["action_mask"]
    t_mask_all = obs["tile_action_mask"]
    need_adj = model.arch in ("gnn", "hybrid_gnn_attn") and ("tile_adj_up" in obs)
    au = obs["tile_adj_up"].unsqueeze(0) if need_adj else None
    ad = obs["tile_adj_dn"].unsqueeze(0) if need_adj else None
    need_grid = model.use_grid_cnn and ("grid_static" in obs) and ("grid_dyn" in obs) and ("tile_rc" in obs)
    g_st = obs["grid_static"].unsqueeze(0) if need_grid else None
    g_dy = obs["grid_dyn"].unsqueeze(0) if need_grid else None
    t_rc = obs["tile_rc"].unsqueeze(0) if need_grid else None
    need_lanes = model.use_lanes and ("lanes" in obs) and ("lane_valid" in obs)
    ln_t = obs["lanes"].unsqueeze(0) if need_lanes else None
    lv_t = obs["lane_valid"].unsqueeze(0) if need_lanes else None
    tli_t = obs["tile_lane_inc"].unsqueeze(0) if (need_lanes and "tile_lane_inc" in obs) else None

    meta_b = obs["meta"].unsqueeze(0)
    tiles_b = obs["tiles"].unsqueeze(0)
    units_b = obs["units"].unsqueeze(0)
    h_cls, h_tile, h_unit, h_ctx, _, _ = model.encode(
        meta_b,
        tiles_b,
        obs["tile_valid"].unsqueeze(0),
        units_b,
        obs["unit_valid"].unsqueeze(0),
        obs["enemies"].unsqueeze(0),
        obs["enemy_valid"].unsqueeze(0),
        tile_adj_up=au,
        tile_adj_dn=ad,
        grid_static=g_st,
        grid_dyn=g_dy,
        tile_rc=t_rc,
        lanes=ln_t,
        lane_valid=lv_t,
        tile_lane_inc=tli_t,
    )
    joint_ut = (
        model.compute_joint_ut(h_cls, h_ctx, h_tile, h_unit, tiles_b, units_b)
        if model.joint_unit_tile
        else None
    )
    p_logits = model.primary_logits(
        h_ctx,
        h_unit,
        meta_b,
        units_b,
        tile_mask_all=(t_mask_all.unsqueeze(0) if model.joint_unit_tile else None),
        joint_ut=joint_ut,
    )
    p_lprobs = F.log_softmax(_masked_logits(p_logits, act_mask.unsqueeze(0)), dim=-1)[0]

    scored: list[tuple[float, ActionTuple]] = []
    pool_idx = env.active_pool_indices
    cat = env.catalog
    cols = cur.cols
    cur_t = env.current_time
    cur_dp = env.current_dp

    # Precompute failure geometry
    rc_weights: dict[int, float] = {}
    d_cell = -1
    d_neighbors: set[int] = set()
    if diag.kind == 1:
        rc_weights = _route_cell_weights(cur, diag.route_idx)
        if not rc_weights and 0 <= diag.row < cur.rows and 0 <= diag.col < cols:
            rc_weights = {diag.row * cols + diag.col: 1.4}
    elif diag.kind == 2 and 0 <= diag.row < cur.rows and 0 <= diag.col < cols:
        d_cell = diag.row * cols + diag.col
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                nr, nc = diag.row + dr, diag.col + dc
                if 0 <= nr < cur.rows and 0 <= nc < cols:
                    d_neighbors.add(nr * cols + nc)

    is_fly = bool(diag.enemy_fly)
    is_stealth = bool(diag.enemy_stealth)
    is_armored = float(diag.enemy_def) >= 350.0
    is_high_res = float(diag.enemy_res) >= 30.0

    # 1) Score legal DEPLOY(u, t, d) counter-actions
    for u in range(nu):
        if not bool(act_mask[u].item()):
            continue
        cat_idx = pool_idx[u]
        tpl = cat.templates[cat_idx]
        is_heal = bool(cat.is_healer[cat_idx])
        is_hyb_heal = bool(cat.is_hybrid_healer[cat_idx])
        is_ranged = bool(cat.is_ranged[cat_idx])
        is_dp_gen = bool(cat.is_dp_gen[cat_idx])
        proj = cur.get_range_proj(cat.base_shapes[cat_idx])

        pf = env.tile_pair_features(u).unsqueeze(0)
        t_mask_u = t_mask_all[u]
        js_u = joint_ut[:, u, :] if joint_ut is not None else None
        t_logits = model.tile_logits(h_cls, h_unit[:, u, :], h_tile, pf, joint_scores_sel=js_u)
        t_lprobs = F.log_softmax(_masked_logits(t_logits, t_mask_u.unsqueeze(0)), dim=-1)[0]
        legal_ts = np.flatnonzero(t_mask_u[:nt].numpy())
        if legal_ts.size == 0:
            continue

        lp_u = max(-5.0, float(p_lprobs[u].item()))
        eff_dmg_t = tpl.skill_dmg_type if tpl.skill_dmg_type in (1, 2) else tpl.base_dmg_type
        peak_dps = max(
            (tpl.base_atk * max(1, tpl.base_hits) * max(1, tpl.base_targets)) / max(0.25, tpl.base_interval),
            (tpl.skill_atk * max(1, tpl.skill_hits) * max(1, tpl.skill_targets)) / max(0.25, tpl.skill_interval),
        )
        dps_f = min(2.0, math.log1p(peak_dps) / 6.2)

        # Evaluate top candidate tiles for unit u
        unit_best: list[tuple[float, int, int]] = []
        for t_i_np in legal_ts:
            t_i = int(t_i_np)
            cell_flat = int(cur.tile_flat_idx[t_i])
            lp_t = max(-5.0, float(t_lprobs[t_i].item()))

            best_d_tac = -1e9
            best_d = 0
            if diag.kind == 1:
                if is_heal and not is_hyb_heal:
                    # Pure healers don't plug leaks directly unless policy strongly wants them
                    if is_dp_gen:
                        best_d_tac = 1.0
                    else:
                        continue
                on_route = cell_flat in rc_weights
                for d_i in range(NUM_DIRS):
                    cov_w = sum(rc_weights.get(c, 0.0) for c in proj.flat_lists[t_i][d_i])
                    if not on_route and cov_w <= 0.0:
                        if is_dp_gen and cur_t <= 30.0:
                            tac_d = 1.2
                        else:
                            continue
                    else:
                        tac_d = 0.0
                        if not is_fly:
                            if on_route and not is_ranged and tpl.block_cnt >= 1:
                                tac_d += 4.6 + 1.1 * min(3, tpl.block_cnt) + 1.4 * rc_weights[cell_flat]
                                if is_stealth:
                                    tac_d += 2.6
                            role_mult = 1.0
                            if eff_dmg_t == 2:
                                role_mult = 1.65
                            elif is_armored:
                                role_mult = 1.85 if eff_dmg_t == 1 else 0.55
                            elif is_high_res:
                                role_mult = 1.45 if eff_dmg_t == 0 else 0.70
                            tac_d += 1.65 * min(3.2, cov_w) * role_mult * dps_f
                        else:
                            if tpl.can_hit_air == 0:
                                continue
                            aa_mult = 2.6 if tpl.air_priority != 0 else 1.55
                            tac_d += 2.1 * min(3.5, cov_w) * aa_mult * dps_f
                        if is_dp_gen and cur_t <= 25.0:
                            tac_d += 1.2
                    if tac_d > best_d_tac:
                        best_d_tac = tac_d
                        best_d = d_i
            elif diag.kind == 2:
                t_row = int(cur.tile_rows[t_i])
                t_col = int(cur.tile_cols[t_i])
                dist_d = math.hypot(t_row - diag.row, t_col - diag.col)
                for d_i in range(NUM_DIRS):
                    rc_set = proj.flat_lists[t_i][d_i]
                    tac_d = 0.0
                    if (is_heal or is_hyb_heal) and d_cell in rc_set:
                        tac_d += 5.8 if is_heal else 4.2
                    if not is_heal:
                        nb_hit = sum(1 for c in rc_set if c in d_neighbors)
                        if nb_hit > 0:
                            tac_d += 1.5 * min(2.5, float(nb_hit)) * dps_f
                        if (not is_ranged) and tpl.block_cnt >= 2 and dist_d <= 2.6:
                            tac_d += 3.0 + (0.8 if tpl.defense >= 350.0 else 0.0)
                    if tac_d > 0.0 and tac_d > best_d_tac:
                        best_d_tac = tac_d
                        best_d = d_i
            else:
                best_d_tac = 0.0
                best_d = 0

            if best_d_tac <= -1e8:
                continue
            df = env.dir_features(u, t_i).unsqueeze(0)
            d_logits = model.dir_logits(h_cls, h_unit[:, u, :], h_tile[:, t_i, :], df)
            d_lprobs = F.log_softmax(d_logits, dim=-1)[0]
            lp_d = max(-3.0, float(d_lprobs[best_d].item()))
            if diag.kind == 0:
                best_d = int(d_logits.argmax(dim=-1).item())
                lp_d = max(-3.0, float(d_lprobs[best_d].item()))
            total_sc = best_d_tac + 0.45 * (lp_u + lp_t) + 0.35 * lp_d
            unit_best.append((total_sc, t_i, best_d))

        unit_best.sort(key=lambda x: x[0], reverse=True)
        for sc, t_i, d_i in unit_best[:2]:
            act = (u, t_i, d_i)
            if act not in banned_set:
                scored.append((sc, act))

    # 2) Score legal SKILL(u) counter-actions
    for u in range(nu):
        sk_id = env.act_skill_offset + u
        if not bool(act_mask[sk_id].item()) or (sk_id, 0, 0) in banned_set:
            continue
        cat_idx = pool_idx[u]
        tpl = cat.templates[cat_idx]
        lp_s = max(-5.0, float(p_lprobs[sk_id].item()))
        u_cells = _active_unit_range_cells(env, u, use_skill=True)
        tac_s = 0.0
        if diag.kind == 1:
            ov = sum(rc_weights.get(c, 0.0) for c in u_cells)
            if ov > 0.0 and (not is_fly or tpl.can_hit_air != 0):
                tac_s += 4.2 + 0.9 * min(3.0, ov)
                if is_armored and tpl.skill_dmg_type in (1, 2):
                    tac_s += 1.6
            if tpl.skill_dp_gain > 0.0:
                tac_s += 2.8
        elif diag.kind == 2:
            if u == diag.ally_u:
                tac_s += 5.2
            elif (tpl.skill_is_heal != 0 or tpl.is_heal != 0) and d_cell in u_cells:
                tac_s += 5.8
            elif any(c in d_neighbors for c in u_cells):
                tac_s += 3.8
        if tac_s > 0.0:
            scored.append((tac_s + 0.40 * lp_s, (sk_id, 0, 0)))

    # 3) Score legal RETREAT(u) rescue actions (especially emergency save before ally death!)
    if diag.kind == 2 and 0 <= diag.ally_u < nu:
        ret_id = env.act_retreat_offset + diag.ally_u
        if bool(act_mask[ret_id].item()) and (ret_id, 0, 0) not in banned_set:
            dt_to_death = float(diag.fail_time) - cur_t
            if -0.5 <= dt_to_death <= 8.0:
                tac_r = 6.2 if dt_to_death <= 4.5 else 3.8
                scored.append((tac_r, (ret_id, 0, 0)))

    # 4) DP-wait escape hatch if an ideal READY counter unit is just waiting for DP
    if allow_dp_wait and bool(act_mask[env.act_wait_id].item()) and (env.act_wait_id, 0, 0) not in banned_set:
        has_unaffordable_counter = False
        for u in range(nu):
            if bool(act_mask[u].item()):
                continue
            if float(obs["units"][u, UNIT_COL_IS_READY].item()) < 0.5:
                continue
            cat_idx = pool_idx[u]
            tpl = cat.templates[cat_idx]
            if tpl.cost > cur_dp and tpl.cost <= cur_dp + 14.0:
                if diag.kind == 1 and ((not is_fly and tpl.block_cnt >= 1) or (is_fly and tpl.can_hit_air != 0)):
                    has_unaffordable_counter = True
                    break
                if diag.kind == 2 and (cat.is_healer[cat_idx] or cat.is_hybrid_healer[cat_idx] or tpl.block_cnt >= 2):
                    has_unaffordable_counter = True
                    break
        if has_unaffordable_counter:
            lp_w = max(-4.0, float(p_lprobs[env.act_wait_id].item()))
            scored.append((3.4 + 0.35 * lp_w, (env.act_wait_id, 0, 0)))

    # 5) Always include top policy-prior actions as fallback diversity
    top_p = torch.topk(_masked_logits(p_logits[0], act_mask), k=min(4, int(act_mask.sum().item()))).indices.tolist()
    for a_id in top_p:
        if a_id == env.act_hold_id:
            continue
        if a_id < nu:
            pf = env.tile_pair_features(a_id).unsqueeze(0)
            js_a = joint_ut[:, a_id, :] if joint_ut is not None else None
            t_logits = model.tile_logits(h_cls, h_unit[:, a_id, :], h_tile, pf, joint_scores_sel=js_a)
            t_i = int(_masked_logits(t_logits[0], t_mask_all[a_id]).argmax().item())
            df = env.dir_features(a_id, t_i).unsqueeze(0)
            d_i = int(model.dir_logits(h_cls, h_unit[:, a_id, :], h_tile[:, t_i, :], df)[0].argmax().item())
            act = (a_id, t_i, d_i)
        else:
            act = (a_id, 0, 0)
        if act not in banned_set:
            scored.append((0.5 + 0.6 * max(-4.0, float(p_lprobs[a_id].item())), act))

    # Deduplicate keeping highest score per action, and ensure unit diversity across top picks
    best_by_act: dict[ActionTuple, float] = {}
    for sc, act in scored:
        if act not in best_by_act or sc > best_by_act[act]:
            best_by_act[act] = sc
    ranked = sorted(best_by_act.items(), key=lambda kv: kv[1], reverse=True)

    out_acts: list[ActionTuple] = []
    u_counts: dict[int, int] = {}
    for act, _ in ranked:
        if len(out_acts) >= max_cands:
            break
        key_u = act[0] if act[0] < nu else (-10 - act[0])
        if u_counts.get(key_u, 0) >= 2:
            continue
        u_counts[key_u] = u_counts.get(key_u, 0) + 1
        out_acts.append(act)
    return out_acts


def _rollout_tail(
    model: TacticalTransformer,
    env: TacticalDeploymentEnv,
    obs: dict[str, torch.Tensor],
    prefix_acts: list[ActionTuple],
    *,
    temp: float = 0.0,
    block_hold_until_t: float = -1.0,
    first_step_targeted_diag: FailDiag | None = None,
) -> tuple[list[ActionTuple], EpisodeOutcome, FailDiag]:
    """Continue rolling out from current `env` state to episode end."""
    acts = list(prefix_acts)
    cur_o = obs
    done = False
    out: EpisodeOutcome | None = None
    nu = env.num_active_units
    det = temp <= 1e-4

    if first_step_targeted_diag is not None and not env._done:
        cands = propose_targeted_actions(
            model, env, cur_o, first_step_targeted_diag, max_cands=1, allow_dp_wait=False
        )
        if cands:
            a_i, t_i, d_i = cands[0]
            acts.append((a_i, t_i, d_i))
            cur_o, _, done, out = env.step(a_i, t_i, d_i)

    while not done:
        step_o = cur_o
        if (
            block_hold_until_t > 0.0
            and env.current_time < block_hold_until_t
            and bool(cur_o["action_mask"][env.act_hold_id].item())
        ):
            cam = cur_o["action_mask"]
            if int(cam.sum().item()) > 1:
                cam_m = cam.clone()
                cam_m[env.act_hold_id] = False
                step_o = dict(cur_o)
                step_o["action_mask"] = cam_m
        a2, t2, d2, *_ = model.act(
            step_o,
            env.tile_pair_features,
            env.dir_features,
            deterministic=det,
            temperature=1.0 if det else temp,
        )
        acts.append((int(a2), int(t2), int(d2)))
        cur_o, _, done, out = env.step(int(a2), int(t2), int(d2))

    assert out is not None
    return acts, out, env.get_fail_diag()


def _select_rollback_steps(
    prefix_acts: list[ActionTuple],
    step_times: list[float],
    diag: FailDiag,
    hold_act_id: int,
) -> list[int]:
    """Select up to 5 rollback step indices aligned directly to `diag.fail_time`."""
    n = len(prefix_acts)
    if n == 0:
        return []
    fail_t = float(diag.fail_time) if (diag.kind != 0 and diag.fail_time >= 0.0) else (step_times[-1] + 5.0)
    pts: list[int] = []
    seen: set[int] = set()

    def _add(idx: int) -> None:
        i = max(0, min(n - 1, idx))
        if i not in seen:
            seen.add(i)
            pts.append(i)

    # 1) Always probe rewinding a premature HOLD occurring before failure
    for idx in range(n - 1, -1, -1):
        if prefix_acts[idx][0] == hold_act_id and step_times[idx] <= fail_t + 0.5:
            _add(idx)
            break

    # 2) Target time-aligned lookbacks right before `fail_time`
    lookbacks = (1.5, 5.5, 12.0, 20.0) if diag.kind == 2 else (3.0, 9.0, 16.0, 24.0)
    for lb in lookbacks:
        target_t = fail_t - lb
        best_idx = 0
        for idx, st_t in enumerate(step_times):
            if st_t <= target_t + 1e-4:
                best_idx = idx
            else:
                break
        _add(best_idx)

    # 3) On early failures, also include opening step 0
    if fail_t <= 38.0:
        _add(0)
    return pts[:5]


def _advance_exact_sec(env: TacticalDeploymentEnv, dt_sec: float) -> tuple[bool, dict[str, torch.Tensor]]:
    """Advance live C++ session by exact `dt_sec` (without logging a timeline click) for micro-repair timing."""
    assert env._sess is not None
    if dt_sec > 1e-4 and not env._done:
        d = env._sess.advance(
            max_wait_sec=dt_sec,
            min_wait_sec=dt_sec,
            wake_on_events=False,
            auto_skip_idle_sec=dt_sec,
        )
        env._leaks_so_far += int(d.delta_leaks)
        if env._sess.done:
            env._done = True
        env._obs_dirty = True
    return env._done, env.observe()


def _step_and_rollout(
    model: TacticalTransformer,
    env: TacticalDeploymentEnv,
    prefix_before: Sequence[ActionTuple],
    act: ActionTuple,
    *,
    block_hold_until_t: float,
) -> tuple[list[ActionTuple], EpisodeOutcome, FailDiag]:
    """Step one candidate action on live `env` and roll out the remaining episode deterministically."""
    n_obs, _, done_s, o_imm = env.step(*act)
    prefix_new = list(prefix_before) + [act]
    if done_s and o_imm is not None:
        return prefix_new, o_imm, env.get_fail_diag()
    return _rollout_tail(model, env, n_obs, prefix_new, temp=0.0, block_hold_until_t=block_hold_until_t)


def _propose_c5_rescue_acts(
    env: TacticalDeploymentEnv,
    obs_c5: dict[str, torch.Tensor],
    diag: FailDiag,
) -> list[ActionTuple]:
    """Propose up to 1 ready healer covering `(diag.row, diag.col)` + 1 nearby melee bait-aggro tank."""
    cur = env.current_stage
    rows, cols = cur.rows, cur.cols
    if diag.kind != 2 or not (0 <= diag.row < rows and 0 <= diag.col < cols):
        return []
    nu = env.num_active_units
    nt = cur.num_tiles
    if nu <= 0 or nt <= 0:
        return []

    d_cell = int(diag.row) * cols + int(diag.col)
    act_mask = obs_c5["action_mask"]
    t_mask_all = obs_c5["tile_action_mask"]
    pool_idx = env.active_pool_indices
    cat = env.catalog

    best_heal: tuple[float, ActionTuple] | None = None
    best_bait: tuple[float, ActionTuple] | None = None

    for u in range(nu):
        if not bool(act_mask[u].item()):
            continue
        ci = pool_idx[u]
        tpl = cat.templates[ci]
        is_heal_op = bool(cat.is_healer[ci]) or bool(cat.is_hybrid_healer[ci])
        is_melee_blk = (not bool(cat.is_ranged[ci])) and (int(tpl.block_cnt) >= 1)
        if not (is_heal_op or is_melee_blk):
            continue
        legal_ts = np.flatnonzero(t_mask_all[u, :nt].numpy())
        if legal_ts.size == 0:
            continue
        proj = cur.get_range_proj(cat.base_shapes[ci])

        if is_heal_op:
            heal_hps = max(
                float(tpl.base_atk) / max(0.25, float(tpl.base_interval)),
                float(tpl.skill_atk) / max(0.25, float(tpl.skill_interval)),
            )
            role_bonus = 200.0 if bool(cat.is_healer[ci]) else 0.0
            for t_i_np in legal_ts:
                t_i = int(t_i_np)
                dist_d = math.hypot(int(cur.tile_rows[t_i]) - diag.row, int(cur.tile_cols[t_i]) - diag.col)
                for d_i in range(NUM_DIRS):
                    if d_cell in proj.flat_lists[t_i][d_i]:
                        sc = role_bonus + heal_hps - 5.0 * dist_d
                        if best_heal is None or sc > best_heal[0]:
                            best_heal = (sc, (u, t_i, d_i))

        if is_melee_blk:
            for t_i_np in legal_ts:
                t_i = int(t_i_np)
                dist_d = math.hypot(int(cur.tile_rows[t_i]) - diag.row, int(cur.tile_cols[t_i]) - diag.col)
                if dist_d > 3.5 + 1e-6:
                    continue
                best_d = 0
                for d_i in range(NUM_DIRS):
                    if d_cell in proj.flat_lists[t_i][d_i]:
                        best_d = d_i
                        break
                tank_sc = float(tpl.max_hp) + 2.0 * float(tpl.defense) - 300.0 * dist_d
                if best_bait is None or tank_sc > best_bait[0]:
                    best_bait = (tank_sc, (u, t_i, best_d))

    out: list[ActionTuple] = []
    if best_heal is not None:
        out.append(best_heal[1])
    if best_bait is not None and (best_heal is None or best_bait[1] != best_heal[1]):
        out.append(best_bait[1])
    return out


def _find_c6_drop_indices(
    env: TacticalDeploymentEnv,
    actions: Sequence[ActionTuple],
    times_m: Sequence[float],
    diag: FailDiag,
    fail_t: float,
) -> list[int]:
    """Find up to 2 recent non-DP-gen deploys with zero coverage overlap on the leaking route."""
    cur = env.current_stage
    rc_weights = _route_cell_weights(cur, diag.route_idx)
    if not rc_weights:
        return []
    nu = env.num_active_units
    nt = cur.num_tiles
    pool_idx = env.active_pool_indices
    cat = env.catalog

    drops: list[int] = []
    n_lim = min(len(actions), len(times_m))
    for idx in range(n_lim - 1, -1, -1):
        a_i, t_i, d_i = actions[idx]
        if a_i >= nu or times_m[idx] >= fail_t - 4.0:
            continue
        if not (0 <= t_i < nt):
            continue
        ci = pool_idx[a_i]
        if bool(cat.is_dp_gen[ci]):
            continue
        cell_flat = int(cur.tile_flat_idx[t_i])
        if cell_flat in rc_weights:
            continue
        proj = cur.get_range_proj(cat.base_shapes[ci])
        if any(c in rc_weights for c in proj.flat_lists[t_i][d_i]):
            continue
        drops.append(idx)
        if len(drops) >= 2:
            break
    return drops


def _pick_c7_skill_id(
    env: TacticalDeploymentEnv,
    o_c7: dict[str, torch.Tensor],
    diag: FailDiag,
) -> int | None:
    """Pick the best ready defensive/heal or threatened-ally skill right before an ally death."""
    cur = env.current_stage
    nu = env.num_active_units
    pool_idx = env.active_pool_indices
    cat = env.catalog
    act_mask = o_c7["action_mask"]
    d_cell = (
        int(diag.row) * cur.cols + int(diag.col)
        if (0 <= diag.row < cur.rows and 0 <= diag.col < cur.cols)
        else -1
    )
    best_sk: tuple[int, int] | None = None
    for u_i in range(nu):
        sk_id = env.act_skill_offset + u_i
        if not bool(act_mask[sk_id].item()):
            continue
        ci = pool_idx[u_i]
        tpl = cat.templates[ci]
        is_ally = u_i == int(diag.ally_u)
        is_def_heal = (
            int(tpl.skill_is_heal) != 0
            or bool(cat.is_healer[ci])
            or bool(cat.is_hybrid_healer[ci])
            or float(tpl.skill_defense) > float(tpl.defense) + 1.0
            or float(tpl.skill_dmg_reduction) > float(tpl.dmg_reduction) + 1e-4
        )
        covers_d = d_cell >= 0 and d_cell in _active_unit_range_cells(env, u_i, use_skill=True)
        if not (is_ally or (is_def_heal and covers_d)):
            continue
        prio = 2 if is_ally else 1
        if best_sk is None or prio > best_sk[0]:
            best_sk = (prio, sk_id)
    return None if best_sk is None else best_sk[1]


@torch.inference_mode()
def search_stage_targeted(
    model: TacticalTransformer,
    env: TacticalDeploymentEnv,
    stage_idx: int,
    pool_indices: Sequence[int] | None = None,
    *,
    budget: int = 48,
    base_temp: float = 0.85,
    frontier_size: int = 4,
    collect_outcomes: list[EpisodeOutcome] | None = None,
    stop_on_star3: bool = True,
    star3_target: int = 1,
    python_verify_fn: Callable[[EpisodeOutcome], EpisodeOutcome] | None = None,
    best_actions_out: list[ActionTuple] | None = None,
) -> EpisodeOutcome:
    """Run Failure-Driven Targeted Offline Search + Near-Miss Micro-Repair on a single `(stage, pool)`."""
    model.eval()
    max_b = max(1, int(budget))
    used = 0
    s3_cpp_found = 0
    s3_goal = max(1, int(star3_target))
    best_out: EpisodeOutcome | None = None
    best_rank: RankKey | None = None
    confirmed_py_3star: EpisodeOutcome | None = None
    frontier: list[_FrontierEntry] = []

    def _register(acts: list[ActionTuple], out: EpisodeOutcome, diag: FailDiag) -> bool:
        nonlocal best_out, best_rank, s3_cpp_found, confirmed_py_3star
        if collect_outcomes is not None:
            collect_outcomes.append(out)
        eff_out = out
        eff_diag = diag
        if out.stars == 3:
            s3_cpp_found += 1
            if python_verify_fn is not None:
                py_o = python_verify_fn(out)
                if py_o.stars == 3:
                    confirmed_py_3star = py_o
                    if best_actions_out is not None:
                        best_actions_out[:] = list(acts)
                    return True
                # Demote C++ false-positive 3★ to its Python near-miss outcome so Phase B/C can repair it!
                eff_out = py_o
                if eff_diag.kind == 0:
                    syn_kind = 2 if int(py_o.ally_deaths) > 0 else (1 if int(py_o.leaked_count) > 0 else 0)
                    eff_diag = FailDiag(
                        kind=syn_kind,
                        fail_time=max(15.0, float(py_o.duration_sec) * 0.72),
                        ally_u=-1,
                    )
            elif stop_on_star3 and s3_cpp_found >= s3_goal:
                rk_s3 = trace_rank_key(out, diag)
                if best_rank is None or rk_s3 > best_rank:
                    best_rank = rk_s3
                    best_out = out
                if best_actions_out is not None:
                    best_actions_out[:] = list(acts)
                return True

        rk = trace_rank_key(eff_out, eff_diag)
        if best_rank is None or rk > best_rank:
            best_rank = rk
            best_out = eff_out
            if best_actions_out is not None:
                best_actions_out[:] = list(acts)

        # Maintain deduplicated top-F frontier for iterative multi-failure repair
        sig = (int(eff_out.stars), int(eff_out.leaked_count), int(eff_out.ally_deaths), tuple(acts[:3]))
        replaced = False
        for idx, fe in enumerate(frontier):
            if fe.sig == sig:
                if rk > fe.rank:
                    frontier[idx] = _FrontierEntry(rk, list(acts), eff_out, eff_diag, sig, expansions=0)
                replaced = True
                break
        if not replaced:
            frontier.append(_FrontierEntry(rk, list(acts), eff_out, eff_diag, sig, expansions=0))
            frontier.sort(key=lambda e: e.rank, reverse=True)
            if len(frontier) > frontier_size:
                frontier.pop()
        return False

    # =====================================================================
    # Phase A: Greedy K=1 root + targeted/diverse openings
    # =====================================================================
    obs0 = env.reset(stage_idx, pool_indices=pool_indices)
    acts0, out0, diag0 = _rollout_tail(model, env, obs0, [], temp=0.0)
    used += 1
    if _register(acts0, out0, diag0) or used >= max_b:
        return confirmed_py_3star or best_out  # type: ignore[return-value]

    open_target = min(max_b, max(6, min(14, int(round(max_b * 0.35)))))

    # A1: If greedy leaked early (t <= 40s), force targeted counter openings right at t=0!
    if diag0.kind == 1 and 0.0 <= diag0.fail_time <= 42.0 and used < open_target:
        obs_r = env.reset(stage_idx, pool_indices=pool_indices)
        cands_0 = propose_targeted_actions(
            model, env, obs_r, diag0, banned={acts0[0]} if acts0 else set(), max_cands=3, allow_dp_wait=True
        )
        for act_c in cands_0[:2]:
            if used >= open_target:
                break
            obs_r = env.reset(stage_idx, pool_indices=pool_indices)
            n_obs, _, done, o_imm = env.step(*act_c)
            if done and o_imm is not None:
                a_tr, o_tr, d_tr = [act_c], o_imm, env.get_fail_diag()
            else:
                follow_diag = diag0 if act_c[0] == env.act_wait_id else None
                a_tr, o_tr, d_tr = _rollout_tail(
                    model, env, n_obs, [act_c], temp=0.0, block_hold_until_t=diag0.fail_time + 15.0,
                    first_step_targeted_diag=follow_diag,
                )
            used += 1
            if _register(a_tr, o_tr, d_tr):
                return confirmed_py_3star or best_out  # type: ignore[return-value]

    # A2: On zero-natural-DP-regen stages, probe DP-generator openings
    if env.current_stage.is_no_dp_regen and used < open_target:
        dp_units = [u for u, ci in enumerate(env.active_pool_indices) if bool(env.catalog.is_dp_gen[ci])]
        for dp_u in dp_units[:2]:
            if used >= open_target:
                break
            obs_r = env.reset(stage_idx, pool_indices=pool_indices)
            if not bool(obs_r["action_mask"][dp_u].item()):
                continue
            legal_t = np.flatnonzero(obs_r["tile_action_mask"][dp_u, : env.current_stage.num_tiles].numpy())
            if legal_t.size == 0:
                continue
            t_best = int(legal_t[0])
            n_obs, _, done, o_imm = env.step(dp_u, t_best, 0)
            if done and o_imm is not None:
                a_tr, o_tr, d_tr = [(dp_u, t_best, 0)], o_imm, env.get_fail_diag()
            else:
                a_tr, o_tr, d_tr = _rollout_tail(model, env, n_obs, [(dp_u, t_best, 0)], temp=0.55)
            used += 1
            if _register(a_tr, o_tr, d_tr):
                return confirmed_py_3star or best_out  # type: ignore[return-value]

    # A3: Multi-temperature diverse openings
    open_temps = (0.65, 0.85, 1.05, 1.25, 0.75, 0.95)
    ot_i = 0
    while used < open_target:
        obs_r = env.reset(stage_idx, pool_indices=pool_indices)
        a_tr, o_tr, d_tr = _rollout_tail(model, env, obs_r, [], temp=open_temps[ot_i % len(open_temps)])
        ot_i += 1
        used += 1
        if _register(a_tr, o_tr, d_tr):
            return confirmed_py_3star or best_out  # type: ignore[return-value]

    # =====================================================================
    # Phase B: Iterative Failure-Driven Frontier Repair (Multi-Fix Chaining)
    # =====================================================================
    micro_reserve = min(12, max(4, max_b // 4)) if max_b >= 14 else 0
    repair_limit = max_b - micro_reserve

    while used < repair_limit:
        # Pick highest-ranked unsolved frontier entry with remaining expansion quota
        frontier.sort(key=lambda e: e.rank, reverse=True)
        target_fe: _FrontierEntry | None = None
        for fe in frontier:
            if fe.outcome.stars < 3 and fe.expansions < 2:
                target_fe = fe
                break
        if target_fe is None:
            break
        exp_round = target_fe.expansions
        target_fe.expansions += 1

        # Replay parent trace ONCE to collect snapshots and timestamps
        snaps: list[dict[str, object]] = []
        step_times: list[float] = []
        try:
            obs_p = env.reset(stage_idx, pool_indices=pool_indices)
            for act_p in target_fe.actions:
                sp = env.create_snapshot()
                env.save_snapshot(sp)
                snaps.append(sp)
                step_times.append(env.current_time)
                obs_p, _, done_p, _ = env.step(*act_p)
                if done_p:
                    break

            if not snaps:
                continue

            rb_steps = _select_rollback_steps(target_fe.actions, step_times, target_fe.diag, env.act_hold_id)
            tail_temp = 0.0 if exp_round == 0 else min(0.75, base_temp * 0.75)
            cands_per_pt = 3 if exp_round == 0 else 2
            improved_any = False

            for tb in rb_steps:
                if used >= repair_limit:
                    break
                b_obs = env.restore_snapshot(snaps[tb])
                failed_act = target_fe.actions[tb] if tb < len(target_fe.actions) else None
                banned_tb: set[ActionTuple] = {failed_act} if failed_act is not None else set()
                cands = propose_targeted_actions(
                    model, env, b_obs, target_fe.diag, banned=banned_tb, max_cands=cands_per_pt, allow_dp_wait=True
                )
                for cand_act in cands:
                    if used >= repair_limit:
                        break
                    env.restore_snapshot(snaps[tb])
                    n_obs, _, done_c, o_imm = env.step(*cand_act)
                    prefix_c = target_fe.actions[:tb] + [cand_act]
                    if done_c and o_imm is not None:
                        a_tr, o_tr, d_tr = prefix_c, o_imm, env.get_fail_diag()
                    else:
                        follow_d = target_fe.diag if cand_act[0] == env.act_wait_id else None
                        blk_t = (target_fe.diag.fail_time + 15.0) if target_fe.diag.fail_time > 0.0 else -1.0
                        a_tr, o_tr, d_tr = _rollout_tail(
                            model, env, n_obs, prefix_c, temp=tail_temp,
                            block_hold_until_t=blk_t, first_step_targeted_diag=follow_d,
                        )
                    used += 1
                    if _register(a_tr, o_tr, d_tr):
                        return confirmed_py_3star or best_out  # type: ignore[return-value]
                    if trace_rank_key(o_tr, d_tr) > target_fe.rank:
                        improved_any = True
                        # Chain immediately onto the improved frontier entry on next outer loop!
                        if o_tr.stars >= 2 and target_fe.outcome.stars < 2:
                            break
                if improved_any and frontier[0].rank > target_fe.rank and exp_round == 0:
                    # Immediately chain onto the better solution rather than exhausting stale parent points
                    if frontier[0].outcome.stars > target_fe.outcome.stars or (
                        frontier[0].diag.fail_time > target_fe.diag.fail_time + 12.0
                    ):
                        break
        finally:
            for sp in snaps:
                env.destroy_snapshot(sp)

    # Phase B fallback: if frontier saturated before budget exhausted, spend leftover budget on fresh diverse probes
    extra_temps = (0.95, 1.15, 1.35, 0.75)
    et_i = 0
    while used < repair_limit:
        obs_e = env.reset(stage_idx, pool_indices=pool_indices)
        a_tr, o_tr, d_tr = _rollout_tail(model, env, obs_e, [], temp=extra_temps[et_i % len(extra_temps)])
        et_i += 1
        used += 1
        if _register(a_tr, o_tr, d_tr):
            return confirmed_py_3star or best_out  # type: ignore[return-value]

    # =====================================================================
    # Phase C: Focused 1★ / 2★ Near-Miss Micro-Repair Polish (Top-2 entries)
    # =====================================================================
    if used < max_b and frontier:
        frontier.sort(key=lambda e: e.rank, reverse=True)
        cands_c = [fe for fe in frontier if 1 <= fe.outcome.stars <= 2 and fe.diag.kind in (1, 2)][:2]
        for top_fe in cands_c:
            if used >= max_b:
                break
            snaps_m: list[dict[str, object]] = []
            times_m: list[float] = []
            try:
                env.reset(stage_idx, pool_indices=pool_indices)
                for act_p in top_fe.actions:
                    sp = env.create_snapshot()
                    env.save_snapshot(sp)
                    snaps_m.append(sp)
                    times_m.append(env.current_time)
                    _, _, done_p, _ = env.step(*act_p)
                    if done_p:
                        break

                fail_t = float(top_fe.diag.fail_time)
                nu = env.num_active_units

                # C1: Ally-death micro-repair -> fine-grained timed RETREAT right before death
                if top_fe.diag.kind == 2 and snaps_m:
                    anchor_tb = 0
                    for idx, st_t in enumerate(times_m):
                        if st_t <= fail_t - 0.5:
                            anchor_tb = idx
                        else:
                            break
                    retreat_targets: list[int] = []
                    if 0 <= top_fe.diag.ally_u < nu:
                        retreat_targets = [int(top_fe.diag.ally_u)]
                    else:
                        a_obs = env.restore_snapshot(snaps_m[anchor_tb])
                        scored_ret: list[tuple[float, int]] = []
                        for u_i in range(nu):
                            if not bool(a_obs["unit_valid"][u_i].item()):
                                continue
                            if float(a_obs["units"][u_i, UNIT_COL_IS_DEPLOYED].item()) <= 0.5:
                                continue
                            hpr = float(a_obs["units"][u_i, UNIT_COL_HP_RATIO].item())
                            rdmg = float(a_obs["units"][u_i, UNIT_COL_RECENT_DMG].item())
                            scored_ret.append((rdmg - hpr, u_i))
                        scored_ret.sort(reverse=True)
                        retreat_targets = [u_i for _, u_i in scored_ret[:2]]

                    leads = (1.0, 2.5, 4.5, 0.5) if len(retreat_targets) == 1 else (1.0, 2.5)
                    for ally_u in retreat_targets:
                        ret_id = env.act_retreat_offset + ally_u
                        for lead_sec in leads:
                            if used >= max_b:
                                break
                            target_ret_t = max(times_m[anchor_tb], fail_t - lead_sec)
                            delta_adv = max(0.0, target_ret_t - times_m[anchor_tb])
                            env.restore_snapshot(snaps_m[anchor_tb])
                            done_a, o_adv = _advance_exact_sec(env, delta_adv)
                            if done_a or not bool(o_adv["action_mask"][ret_id].item()):
                                continue
                            n_obs, _, done_r, o_imm = env.step(ret_id, 0, 0)
                            prefix_r = top_fe.actions[:anchor_tb] + [(ret_id, 0, 0)]
                            if done_r and o_imm is not None:
                                a_tr, o_tr, d_tr = prefix_r, o_imm, env.get_fail_diag()
                            else:
                                a_tr, o_tr, d_tr = _rollout_tail(
                                    model, env, n_obs, prefix_r, temp=0.0, block_hold_until_t=fail_t + 10.0
                                )
                            used += 1
                            if _register(a_tr, o_tr, d_tr):
                                return confirmed_py_3star or best_out  # type: ignore[return-value]

                # C5: Healer covering dying ally / nearby melee bait-aggro tank (`fail_t - 7s`, `fail_t - 11s`)
                cur_c = env.current_stage
                if (
                    used < max_b
                    and top_fe.diag.kind == 2
                    and snaps_m
                    and 0 <= top_fe.diag.row < cur_c.rows
                    and 0 <= top_fe.diag.col < cur_c.cols
                ):
                    c5_probes = 0
                    for lead_sec in (7.0, 11.0):
                        if used >= max_b or c5_probes >= 2:
                            break
                        anchor_c5 = 0
                        for idx, st_t in enumerate(times_m):
                            if st_t <= max(0.0, fail_t - lead_sec):
                                anchor_c5 = idx
                            else:
                                break
                        target_c5_t = max(times_m[anchor_c5], fail_t - lead_sec)
                        delta_c5 = max(0.0, target_c5_t - times_m[anchor_c5])
                        env.restore_snapshot(snaps_m[anchor_c5])
                        done_c5, o_c5 = _advance_exact_sec(env, delta_c5)
                        if done_c5:
                            continue
                        c5_acts = _propose_c5_rescue_acts(env, o_c5, top_fe.diag)
                        for c5_act in c5_acts:
                            if used >= max_b or c5_probes >= 2:
                                break
                            env.restore_snapshot(snaps_m[anchor_c5])
                            done_c5b, _ = _advance_exact_sec(env, delta_c5)
                            if done_c5b:
                                continue
                            a_tr, o_tr, d_tr = _step_and_rollout(
                                model, env, top_fe.actions[:anchor_c5], c5_act, block_hold_until_t=fail_t + 10.0
                            )
                            used += 1
                            c5_probes += 1
                            if _register(a_tr, o_tr, d_tr):
                                return confirmed_py_3star or best_out  # type: ignore[return-value]

                # C2: Facing-direction flip of last 2 deployed units before `fail_t`
                dep_steps = [
                    idx
                    for idx, a in enumerate(top_fe.actions)
                    if a[0] < nu and idx < len(times_m) and times_m[idx] <= fail_t
                ]
                for tb in reversed(dep_steps[-2:]):
                    u_i, t_i, orig_d = top_fe.actions[tb]
                    for alt_d in range(NUM_DIRS):
                        if alt_d == orig_d or used >= max_b:
                            continue
                        env.restore_snapshot(snaps_m[tb])
                        n_obs, _, done_f, o_imm = env.step(u_i, t_i, alt_d)
                        prefix_f = top_fe.actions[:tb] + [(u_i, t_i, alt_d)]
                        if done_f and o_imm is not None:
                            a_tr, o_tr, d_tr = prefix_f, o_imm, env.get_fail_diag()
                        else:
                            a_tr, o_tr, d_tr = _rollout_tail(
                                model, env, n_obs, prefix_f, temp=0.0, block_hold_until_t=fail_t + 10.0
                            )
                        used += 1
                        if _register(a_tr, o_tr, d_tr):
                            return confirmed_py_3star or best_out  # type: ignore[return-value]

                # C3: Timed early manual skill activation right before `fail_t`
                if used < max_b and snaps_m:
                    anchor_tb = 0
                    for idx, st_t in enumerate(times_m):
                        if st_t <= fail_t - 2.0:
                            anchor_tb = idx
                        else:
                            break
                    for lead_sec in (4.0, 2.0):
                        if used >= max_b:
                            break
                        target_sk_t = max(times_m[anchor_tb], fail_t - lead_sec)
                        delta_adv = max(0.0, target_sk_t - times_m[anchor_tb])
                        env.restore_snapshot(snaps_m[anchor_tb])
                        done_a, o_adv = _advance_exact_sec(env, delta_adv)
                        if done_a:
                            continue
                        ready_skills = [
                            env.act_skill_offset + u_i
                            for u_i in range(nu)
                            if bool(o_adv["action_mask"][env.act_skill_offset + u_i].item())
                        ]
                        for sk_id in ready_skills[:2]:
                            if used >= max_b:
                                break
                            env.restore_snapshot(snaps_m[anchor_tb])
                            done_a2, _ = _advance_exact_sec(env, delta_adv)
                            if done_a2:
                                continue
                            n_obs, _, done_s, o_imm = env.step(sk_id, 0, 0)
                            prefix_s = top_fe.actions[:anchor_tb] + [(sk_id, 0, 0)]
                            if done_s and o_imm is not None:
                                a_tr, o_tr, d_tr = prefix_s, o_imm, env.get_fail_diag()
                            else:
                                a_tr, o_tr, d_tr = _rollout_tail(
                                    model, env, n_obs, prefix_s, temp=0.0, block_hold_until_t=fail_t + 12.0
                                )
                            used += 1
                            if _register(a_tr, o_tr, d_tr):
                                return confirmed_py_3star or best_out  # type: ignore[return-value]

                # C4: Late-stage targeted insertion (`fail_t - 4.0s`) for near-miss leaks/deaths
                if used < max_b and snaps_m:
                    anchor_c4 = 0
                    for idx, st_t in enumerate(times_m):
                        if st_t <= max(0.0, fail_t - 4.0):
                            anchor_c4 = idx
                        else:
                            break
                    target_c4_t = max(times_m[anchor_c4], fail_t - 4.0)
                    delta_c4 = max(0.0, target_c4_t - times_m[anchor_c4])
                    env.restore_snapshot(snaps_m[anchor_c4])
                    done_c4, o_c4 = _advance_exact_sec(env, delta_c4)
                    if not done_c4:
                        c4_cands = propose_targeted_actions(
                            model, env, o_c4, top_fe.diag, max_cands=2, allow_dp_wait=False
                        )
                        for c4_act in c4_cands[:2]:
                            if used >= max_b:
                                break
                            env.restore_snapshot(snaps_m[anchor_c4])
                            done_c4b, _ = _advance_exact_sec(env, delta_c4)
                            if done_c4b:
                                continue
                            n_obs, _, done_4, o_imm = env.step(*c4_act)
                            prefix_4 = top_fe.actions[:anchor_c4] + [c4_act]
                            if done_4 and o_imm is not None:
                                a_tr, o_tr, d_tr = prefix_4, o_imm, env.get_fail_diag()
                            else:
                                a_tr, o_tr, d_tr = _rollout_tail(
                                    model, env, n_obs, prefix_4, temp=0.0, block_hold_until_t=fail_t + 12.0
                                )
                            used += 1
                            if _register(a_tr, o_tr, d_tr):
                                return confirmed_py_3star or best_out  # type: ignore[return-value]

                # C6: DP-swap off-route deploy drop + targeted leak insertion on 1★ 1-2 leak near-misses
                if used < max_b and top_fe.diag.kind == 1 and int(top_fe.outcome.leaked_count) <= 2 and snaps_m:
                    drop_indices = _find_c6_drop_indices(env, top_fe.actions, times_m, top_fe.diag, fail_t)
                    target_c6_t = max(0.0, fail_t - 7.5)
                    for drop_idx in drop_indices:
                        if used >= max_b:
                            break
                        cur_obs = env.restore_snapshot(snaps_m[drop_idx])
                        replayed_prefix = list(top_fe.actions[:drop_idx])
                        cur_done = False
                        for a_k, t_k, d_k in top_fe.actions[drop_idx + 1 :]:
                            if env.current_time >= target_c6_t - 1e-4 or cur_done or a_k == env.act_hold_id:
                                break
                            if not bool(cur_obs["action_mask"][a_k].item()):
                                continue
                            if a_k < nu and not bool(cur_obs["tile_action_mask"][a_k, t_k].item()):
                                continue
                            cur_obs, _, cur_done, _ = env.step(a_k, t_k, d_k)
                            replayed_prefix.append((a_k, t_k, d_k))
                        if cur_done:
                            continue
                        if env.current_time < target_c6_t - 1e-4:
                            done_c6, o_swap = _advance_exact_sec(env, target_c6_t - env.current_time)
                        else:
                            done_c6, o_swap = False, cur_obs
                        if done_c6:
                            continue
                        c6_cands = propose_targeted_actions(
                            model,
                            env,
                            o_swap,
                            top_fe.diag,
                            banned={top_fe.actions[drop_idx]},
                            max_cands=2,
                            allow_dp_wait=False,
                        )
                        if not c6_cands:
                            continue
                        a_tr, o_tr, d_tr = _step_and_rollout(
                            model, env, replayed_prefix, c6_cands[0], block_hold_until_t=fail_t + 12.0
                        )
                        used += 1
                        if _register(a_tr, o_tr, d_tr):
                            return confirmed_py_3star or best_out  # type: ignore[return-value]

                # C7: Sequential defensive/heal skill -> retreat rescue on 2★ ally death (`fail_t - 3.5s`)
                if (
                    used < max_b
                    and top_fe.diag.kind == 2
                    and int(top_fe.outcome.ally_deaths) >= 1
                    and 0 <= int(top_fe.diag.ally_u) < nu
                    and snaps_m
                ):
                    anchor_c7 = 0
                    for idx, st_t in enumerate(times_m):
                        if st_t <= max(0.0, fail_t - 3.5):
                            anchor_c7 = idx
                        else:
                            break
                    target_c7_t = max(times_m[anchor_c7], fail_t - 3.5)
                    delta_c7 = max(0.0, target_c7_t - times_m[anchor_c7])
                    env.restore_snapshot(snaps_m[anchor_c7])
                    done_c7, o_c7 = _advance_exact_sec(env, delta_c7)
                    if not done_c7:
                        sk_id_c7 = _pick_c7_skill_id(env, o_c7, top_fe.diag)
                        if sk_id_c7 is not None:
                            n_obs, _, done_s7, o_imm7 = env.step(sk_id_c7, 0, 0)
                            prefix_c7 = list(top_fe.actions[:anchor_c7]) + [(sk_id_c7, 0, 0)]
                            if done_s7 and o_imm7 is not None:
                                a_tr, o_tr, d_tr = prefix_c7, o_imm7, env.get_fail_diag()
                            else:
                                done_w7, o_w7 = _advance_exact_sec(env, 1.5)
                                if done_w7:
                                    a_tr = prefix_c7
                                    o_tr = env.evaluate_current(backend="cpp" if env.backend == "cpp" else "python")
                                    d_tr = env.get_fail_diag()
                                else:
                                    ally_u = int(top_fe.diag.ally_u)
                                    ret_id = env.act_retreat_offset + ally_u
                                    is_dep = float(o_w7["units"][ally_u, UNIT_COL_IS_DEPLOYED].item()) > 0.5
                                    hp_low = float(o_w7["units"][ally_u, UNIT_COL_HP_RATIO].item()) < 0.60
                                    if is_dep and hp_low and bool(o_w7["action_mask"][ret_id].item()):
                                        a_tr, o_tr, d_tr = _step_and_rollout(
                                            model,
                                            env,
                                            prefix_c7,
                                            (ret_id, 0, 0),
                                            block_hold_until_t=fail_t + 10.0,
                                        )
                                    else:
                                        a_tr, o_tr, d_tr = _rollout_tail(
                                            model,
                                            env,
                                            o_w7,
                                            prefix_c7,
                                            temp=0.0,
                                            block_hold_until_t=fail_t + 10.0,
                                        )
                            used += 1
                            if _register(a_tr, o_tr, d_tr):
                                return confirmed_py_3star or best_out  # type: ignore[return-value]
            finally:
                for sp in snaps_m:
                    env.destroy_snapshot(sp)

    # Spend any leftover budget (e.g. when cands_c was empty or exhausted early) on diverse stochastic rollouts
    et_post_i = 0
    while used < max_b:
        obs_e = env.reset(stage_idx, pool_indices=pool_indices)
        a_tr, o_tr, d_tr = _rollout_tail(
            model, env, obs_e, [], temp=extra_temps[et_post_i % len(extra_temps)]
        )
        et_post_i += 1
        used += 1
        if _register(a_tr, o_tr, d_tr):
            return confirmed_py_3star or best_out  # type: ignore[return-value]

    assert best_out is not None
    return confirmed_py_3star or best_out


@torch.inference_mode()
def search_stage_targeted_with_transitions(
    model: TacticalTransformer,
    env: TacticalDeploymentEnv,
    stage_idx: int,
    pool_indices: Sequence[int] | None = None,
    *,
    budget: int = 24,
    base_temp: float = 0.85,
    frontier_size: int = 4,
    python_verify_fn: Callable[[EpisodeOutcome], EpisodeOutcome] | None = None,
) -> tuple[EpisodeOutcome, list[Any]]:
    """Run targeted offline search and replay the winning MDP action sequence to record exact `_RawTrans`."""
    best_acts: list[ActionTuple] = []
    out = search_stage_targeted(
        model,
        env,
        stage_idx,
        pool_indices=pool_indices,
        budget=budget,
        base_temp=base_temp,
        frontier_size=frontier_size,
        python_verify_fn=python_verify_fn,
        best_actions_out=best_acts,
    )
    if not best_acts:
        return out, []
    rep_out, trs = replay_actions_to_transitions(env, stage_idx, pool_indices, best_acts)
    if rep_out is None or not trs or int(rep_out.stars) < int(out.stars):
        return out, []
    return out, trs


def replay_actions_to_transitions(
    env: TacticalDeploymentEnv,
    stage_idx: int,
    pool_indices: Sequence[int] | None,
    actions: Sequence[ActionTuple],
) -> tuple[EpisodeOutcome | None, list[Any]]:
    """Deterministically replay `actions` on `env` and collect exact `_RawTrans` tuples."""
    obs = env.reset(stage_idx, pool_indices=pool_indices)
    nu = env.max_units
    nt = env.max_tiles
    trs: list[Any] = []
    out: EpisodeOutcome | None = None
    zero_pf = torch.zeros((nt, 12), dtype=torch.float32)
    zero_df = torch.zeros((NUM_DIRS, 9), dtype=torch.float32)
    for a_i, t_i, d_i in actions:
        if not bool(obs["action_mask"][a_i].item()):
            return None, []
        if a_i < nu:
            if not bool(obs["tile_action_mask"][a_i, t_i].item()):
                return None, []
            pf = env.tile_pair_features(a_i)
            df = env.dir_features(a_i, t_i)
        else:
            pf = zero_pf
            df = zero_df
        n_obs, rw, done, out = env.step(a_i, t_i, d_i)
        safe_u = min(a_i, nu - 1)
        trs.append((obs, obs["tile_action_mask"][safe_u], pf, df, int(a_i), int(t_i), int(d_i), 0.0, 0.0, float(rw)))
        if done:
            return out, trs
        obs = n_obs
    return out, trs
