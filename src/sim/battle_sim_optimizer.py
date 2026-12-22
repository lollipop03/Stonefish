"""Simulation-guided iterative placement, deploy-order, retreat & skill-timing optimizer."""

from __future__ import annotations

from typing import Any, Sequence

from src.ml.active_learner import (
    TilePlacementHint,
    can_place_loadout_on_cell,
    create_manual_placement_hint,
)
from src.sim.battle_sim_models import (
    BattleSimResult,
    PlacementOptimizationResult,
    _sim_objective,
    compute_clear_speed_bonus,
    compute_sim_total_score,
)
from src.core.roster import UserRoster
from src.sim.stage import HAZARD_TILE_KEYS, StageProfile, StageRepository


def optimize_placements_with_simulator(
    stage: StageProfile,
    placements: Sequence[TilePlacementHint],
    *,
    level_json: dict[str, Any] | None = None,
    stage_repo: StageRepository | None = None,
    roster: UserRoster | None = None,
    retreat_policies: dict[tuple[int, int], str] | None = None,
    skill_timings: dict[tuple[int, int], str] | None = None,
    redeploy_targets: dict[tuple[int, int], TilePlacementHint] | None = None,
    max_evals: int = 36,
    locked_rcs: set[tuple[int, int]] | None = None,
    placement_model: Any | None = None,
    use_placement_transformer: bool = True,
) -> PlacementOptimizationResult:
    """Iteratively refine operator tile positions, facing directions & deploy order via live battle simulation.

    Uses failure-guided local search:
      1. Extracts the exact enemy routes responsible for leaks & downed frontline positions.
      2. Scores unoccupied legal melee/ranged tiles around leaked chokepoints & injured tanks.
      3. Evaluates targeted mutations (deploy-order promotion, directional rotation, tile
         relocation, and blocker-role swaps) using fast snapshot-free 0.25s-tick sims (~8-15 ms/eval).
      4. Stops immediately on 3★ clear and returns a full-fidelity 0.20s-tick simulation result.
    """
    from src.sim.battle_sim import (
        _build_ally_unit,
        apply_predefined_roster_overlay,
        compute_default_deploy_order,
        extract_battle_schedule,
        simulate_stage_battle,
    )

    if not placements:
        empty_res = simulate_stage_battle(
            stage,
            [],
            level_json=level_json,
            stage_repo=stage_repo,
            roster=roster,
        )
        return PlacementOptimizationResult(
            placements=[],
            sim_result=empty_res,
            initial_stars=0,
            initial_leaks=empty_res.leaked_count,
            final_stars=0,
            final_leaks=empty_res.leaked_count,
            evals_used=1,
            improved=False,
            summary_kr="배치된 오퍼레이터가 없습니다.",
        )

    if level_json is None and stage_repo is not None:
        level_json = stage_repo.load_level_json_for_stage(stage.stage_id)
    schedule = extract_battle_schedule(stage, level_json)
    eff_roster = apply_predefined_roster_overlay(stage, roster)

    grid = stage.tile_grid
    rows = len(grid)
    cols = len(grid[0]) if rows else 0
    locked = set(locked_rcs or ())
    for h in placements:
        if h.pre_deployed:
            locked.add((h.row, h.col))

    # Precompute tile route-traffic maps & forwardness (`min_route_prog`: 0=spawn, 1=goal)
    last_spawn_t = schedule.spawns[-1].spawn_time if schedule.spawns else 30.0
    route_cells_by_idx: dict[int, list[tuple[int, int]]] = {}
    upstream_cells_by_tile: dict[tuple[int, int], set[tuple[int, int]]] = {}
    ground_traffic: dict[tuple[int, int], float] = {}
    all_traffic: dict[tuple[int, int], float] = {}
    goal_dist_weight: dict[tuple[int, int], float] = {}
    min_route_prog: dict[tuple[int, int], float] = {}

    spawn_weight_by_rt: dict[int, float] = {}
    for sp in schedule.spawns:
        spawn_weight_by_rt[sp.route_index] = spawn_weight_by_rt.get(sp.route_index, 0.0) + 1.0

    for r_idx, rt in schedule.routes.items():
        w = max(1.0, spawn_weight_by_rt.get(r_idx, 1.0))
        cells_rt: list[tuple[int, int]] = []
        n_stp = max(1, len(rt.steps))
        for si, stp in enumerate(rt.steps):
            rc = (max(0, min(rows - 1, int(round(stp.row)))), max(0, min(cols - 1, int(round(stp.col)))))
            if not cells_rt or cells_rt[-1] != rc:
                cells_rt.append(rc)
            all_traffic[rc] = all_traffic.get(rc, 0.0) + w
            if rt.motion_mode != "FLY":
                ground_traffic[rc] = ground_traffic.get(rc, 0.0) + w
            # Prefer chokepoints closer to defense line (60-90% along route) so all branches converge
            prog = si / max(1, n_stp - 1)
            gw = 1.0 + (1.4 if 0.50 <= prog <= 0.92 else 0.3)
            if gw > goal_dist_weight.get(rc, 0.0):
                goal_dist_weight[rc] = gw
            if rc not in min_route_prog or prog < min_route_prog[rc]:
                min_route_prog[rc] = prog
        route_cells_by_idx[r_idx] = cells_rt
        if rt.motion_mode != "FLY":
            for ci in range(1, len(cells_rt)):
                upstream_cells_by_tile.setdefault(cells_rt[ci], set()).add(cells_rt[ci - 1])

    cur_ret_pols: dict[tuple[int, int], str] = dict(retreat_policies or {})
    cur_sk_timings: dict[tuple[int, int], str] = dict(skill_timings or {})
    cur_redep_targets: dict[tuple[int, int], TilePlacementHint] = dict(redeploy_targets or {})

    def _remap_tactical_move(
        old_rc: tuple[int, int],
        new_rc: tuple[int, int],
        rp_src: dict[tuple[int, int], str],
        st_src: dict[tuple[int, int], str],
        rd_src: dict[tuple[int, int], TilePlacementHint],
    ) -> tuple[dict[tuple[int, int], str], dict[tuple[int, int], str], dict[tuple[int, int], TilePlacementHint]]:
        if old_rc == new_rc:
            return dict(rp_src), dict(st_src), dict(rd_src)
        rp_n = dict(rp_src)
        st_n = dict(st_src)
        rd_n = dict(rd_src)
        if old_rc in rp_n:
            rp_n[new_rc] = rp_n.pop(old_rc)
        if old_rc in st_n:
            st_n[new_rc] = st_n.pop(old_rc)
        if old_rc in rd_n:
            rd_n[new_rc] = rd_n.pop(old_rc)
        return rp_n, st_n, rd_n

    def _layout_sig(
        cand: Sequence[TilePlacementHint],
        rp: dict[tuple[int, int], str] | None = None,
        st: dict[tuple[int, int], str] | None = None,
        rd: dict[tuple[int, int], TilePlacementHint] | None = None,
    ) -> tuple[tuple[str, int, int, int, str, str, tuple[int, int, int] | None], ...]:
        rp_m = cur_ret_pols if rp is None else rp
        st_m = cur_sk_timings if st is None else st
        rd_m = cur_redep_targets if rd is None else rd
        out_sig = []
        for h in cand:
            if h.is_token:
                continue
            rc = (h.row, h.col)
            rd_h = rd_m.get(rc)
            rd_key = (rd_h.row, rd_h.col, rd_h.direction) if rd_h is not None else None
            out_sig.append(
                (
                    h.loadout.operator.char_id,
                    h.row,
                    h.col,
                    h.direction,
                    rp_m.get(rc, "auto"),
                    st_m.get(rc, "auto"),
                    rd_key,
                )
            )
        return tuple(out_sig)

    clear_variant_sigs: set[tuple[Any, ...]] = set()
    evaluated_sigs: set[tuple[Any, ...]] = set()

    def _sync_tokens(cand: Sequence[TilePlacementHint]) -> list[TilePlacementHint]:
        """Keep every token strictly bound to its owner's current `(row, col)` and placed after its owner."""
        ops_list = [h for h in cand if not h.is_token]
        toks_list = [h for h in cand if h.is_token]
        op_rcs = {(h.row, h.col) for h in ops_list}
        out_sync: list[TilePlacementHint] = []
        used_t_idx: set[int] = set()
        for op_h in ops_list:
            out_sync.append(op_h)
            o_rc = (op_h.row, op_h.col)
            o_cid = op_h.loadout.operator.char_id
            for ti, th in enumerate(toks_list):
                if ti in used_t_idx:
                    continue
                if th.loadout.operator.char_id != o_cid:
                    continue
                used_t_idx.add(ti)
                if (th.row, th.col) in op_rcs:
                    continue
                if th.owner_rc != o_rc:
                    out_sync.append(
                        TilePlacementHint(
                            row=th.row,
                            col=th.col,
                            direction=th.direction,
                            loadout=th.loadout,
                            role_tag=th.role_tag,
                            reason=th.reason,
                            base_range_cells=th.base_range_cells,
                            skill_range_cells=th.skill_range_cells,
                            base_range_id=th.base_range_id,
                            skill_range_label=th.skill_range_label,
                            is_token=True,
                            token_name=th.token_name,
                            token_index=th.token_index,
                            token_total=th.token_total,
                            uses_deploy_limit=th.uses_deploy_limit,
                            owner_rc=o_rc,
                            pre_deployed=th.pre_deployed,
                        )
                    )
                else:
                    out_sync.append(th)
        return out_sync

    def _fast_eval(
        cand: list[TilePlacementHint],
        *,
        rp: dict[tuple[int, int], str] | None = None,
        st: dict[tuple[int, int], str] | None = None,
        rd: dict[tuple[int, int], TilePlacementHint] | None = None,
    ) -> BattleSimResult:
        synced = _sync_tokens(cand)
        rp_use = cur_ret_pols if rp is None else rp
        st_use = cur_sk_timings if st is None else st
        rd_use = cur_redep_targets if rd is None else rd
        sig = _layout_sig(synced, rp_use, st_use, rd_use)
        evaluated_sigs.add(sig)
        res = simulate_stage_battle(
            stage,
            synced,
            roster=eff_roster,
            respect_input_order=True,
            retreat_policies=rp_use,
            skill_timings=st_use,
            # Empty -> None so simulate_stage_battle keeps using the Rust kernel.
            redeploy_targets=rd_use or None,
            dt=0.20,
            snapshot_interval=999.0,
            _schedule=schedule,
        )
        if res.cleared:
            clear_variant_sigs.add(sig)
        return res

    def _obj(res: BattleSimResult) -> tuple[int, int, int, int, float, float, int, float, float]:
        return _sim_objective(res, last_spawn_t)

    def _is_clean_3star(res: BattleSimResult) -> bool:
        return bool(res.cleared and res.stars >= 3 and res.ally_deaths == 0)

    def _rebuilt_hint(old_h: TilePlacementHint, nr: int, nc: int, ndir: int, reason: str) -> TilePlacementHint:
        h_new = create_manual_placement_hint(
            stage,
            old_h.loadout,
            nr,
            nc,
            ndir,
            roster=eff_roster,
            reason=reason,
        )
        if not old_h.is_token and not old_h.pre_deployed and old_h.uses_deploy_limit:
            return h_new
        return TilePlacementHint(
            row=h_new.row,
            col=h_new.col,
            direction=h_new.direction,
            loadout=h_new.loadout,
            role_tag=old_h.role_tag or h_new.role_tag,
            reason=h_new.reason,
            base_range_cells=h_new.base_range_cells,
            skill_range_cells=h_new.skill_range_cells,
            base_range_id=h_new.base_range_id,
            skill_range_label=h_new.skill_range_label,
            is_token=old_h.is_token,
            token_name=old_h.token_name,
            token_index=old_h.token_index,
            token_total=old_h.token_total,
            uses_deploy_limit=old_h.uses_deploy_limit,
            owner_rc=old_h.owner_rc,
            pre_deployed=old_h.pre_deployed,
        )

    def _best_dir_for_tile(
        old_h: TilePlacementHint,
        nr: int,
        nc: int,
        target_weights: dict[tuple[int, int], float],
        ally_rcs: set[tuple[int, int]],
    ) -> tuple[int, TilePlacementHint]:
        is_heal = old_h.role_tag == "힐러" or old_h.loadout.operator.basic_damage_type == "HEAL"
        best_d = old_h.direction % 4
        best_hint = _rebuilt_hint(old_h, nr, nc, best_d, old_h.reason)
        best_sc = -1e9
        for d in range(4):
            h_d = _rebuilt_hint(old_h, nr, nc, d, old_h.reason)
            cov = set(h_d.base_range_cells) | set(h_d.skill_range_cells)
            if is_heal:
                sc = sum(3.0 for rc in ally_rcs if rc in cov and rc != (nr, nc))
                sc += sum(target_weights.get(rc, 0.0) * 0.15 for rc in cov)
            else:
                sc = sum(target_weights.get(rc, 0.0) for rc in h_d.base_range_cells)
                sc += sum(target_weights.get(rc, 0.0) * 0.35 for rc in h_d.skill_range_cells)
            if sc > best_sc:
                best_sc = sc
                best_d = d
                best_hint = h_d
        return best_d, best_hint

    def _leak_heat_map(sim_res: BattleSimResult) -> dict[tuple[int, int], float]:
        """Weight tiles along routes that actually leaked enemies in `sim_res`."""
        heat: dict[tuple[int, int], float] = {
            rc: v * goal_dist_weight.get(rc, 1.0) for rc, v in all_traffic.items()
        }
        leak_evs = [ev for ev in sim_res.events if ev.kind == "LEAK"]
        if not leak_evs:
            return heat
        leaked_names = {ev.actor for ev in leak_evs}
        leaked_goals = {(ev.pos[1], ev.pos[0]) for ev in leak_evs}  # (row, col)
        for sp in schedule.spawns:
            rt = schedule.routes.get(sp.route_index)
            if rt is None or not rt.steps:
                continue
            end_rc = (int(round(rt.steps[-1].row)), int(round(rt.steps[-1].col)))
            if sp.enemy.name in leaked_names or end_rc in leaked_goals:
                cells_rt = route_cells_by_idx.get(sp.route_index, [])
                n_c = max(1, len(cells_rt))
                for idx_c, rc in enumerate(cells_rt):
                    # Strongly weight chokepoints approaching the leaked defense box
                    prog = idx_c / max(1, n_c - 1)
                    boost = 18.0 if 0.45 <= prog <= 0.94 else 8.0
                    heat[rc] = heat.get(rc, 0.0) + boost
        return heat

    # Start with smart default order (or respect current list) & compare both quickly
    cur_best = list(placements)
    best_res = _fast_eval(cur_best)
    evals = 1
    init_stars = best_res.stars
    init_leaks = best_res.leaked_count
    init_dur = float(best_res.duration_sec)
    init_obj = _obj(best_res)
    best_obj = init_obj

    auto_ordered = compute_default_deploy_order(stage, cur_best, level_json=level_json, roster=eff_roster)
    if _layout_sig(auto_ordered) not in evaluated_sigs and evals < max_evals:
        res_auto = _fast_eval(auto_ordered)
        evals += 1
        if _obj(res_auto) > best_obj:
            cur_best = auto_ordered
            best_res = res_auto
            best_obj = _obj(res_auto)

    # Pre-collect legal deployable tiles on map
    all_melee_tiles = [
        (r, c)
        for r in range(rows)
        for c in range(cols)
        if grid[r][c].buildable_type in ("MELEE", "ALL")
    ]
    all_ranged_tiles = [
        (r, c)
        for r in range(rows)
        for c in range(cols)
        if grid[r][c].buildable_type in ("RANGED", "ALL")
    ]

    # Build a route-covering candidate parameterized by spatial zone ("rear" | "mid" | "forward"):
    # - "rear": defensive chokepoints near defense box (0.55..0.94)
    # - "mid": midfield crossfire interception (0.32..0.72)
    # - "forward": aggressive spawn-cut interception (0.10..0.48) for fastest possible clears!
    def _build_lane_balanced_candidate(zone_mode: str = "rear") -> list[TilePlacementHint]:
        fixed_h = [h for h in cur_best if h.is_token or (h.row, h.col) in locked]
        mov_ops = [h for h in cur_best if not h.is_token and (h.row, h.col) not in locked]
        if not mov_ops:
            return list(cur_best)
        used: set[tuple[int, int]] = {(h.row, h.col) for h in fixed_h}
        out_ops: list[TilePlacementHint] = []

        if zone_mode == "forward":
            z_lo, z_hi = 0.08, 0.48
        elif zone_mode == "mid":
            z_lo, z_hi = 0.30, 0.72
        else:
            z_lo, z_hi = 0.55, 0.94

        # Group ground routes by traffic weight
        ground_rts = [
            (r_idx, route_cells_by_idx[r_idx], spawn_weight_by_rt.get(r_idx, 1.0))
            for r_idx, rt in schedule.routes.items()
            if rt.motion_mode != "FLY" and route_cells_by_idx.get(r_idx)
        ]
        ground_rts.sort(key=lambda x: -x[2])

        melee_mov = [h for h in mov_ops if h.loadout.features.get("is_ranged", 0.0) < 0.5]
        ranged_dps_mov = [
            h
            for h in mov_ops
            if h.loadout.features.get("is_ranged", 0.0) >= 0.5 and h.role_tag != "힐러"
        ]
        healer_mov = [
            h
            for h in mov_ops
            if h.loadout.features.get("is_ranged", 0.0) >= 0.5 and h.role_tag == "힐러"
        ]
        melee_mov.sort(key=lambda h: (-h.loadout.operator.block_cnt, h.loadout.operator.cost))
        melee_placed_rcs: set[tuple[int, int]] = {
            (h.row, h.col)
            for h in fixed_h
            if not h.is_token and h.loadout.features.get("is_ranged", 0.0) < 0.5
        }
        covered_rt_ids: set[int] = set()
        for r_idx, r_cells, _w in ground_rts:
            if any(rc in melee_placed_rcs for rc in r_cells):
                covered_rt_ids.add(r_idx)

        heat_base: dict[tuple[int, int], float] = {}
        for rc, v in all_traffic.items():
            pr = min_route_prog.get(rc, 0.5)
            z_mult = 2.0 if z_lo <= pr <= z_hi else (1.1 if abs(pr - 0.5 * (z_lo + z_hi)) <= 0.30 else 0.55)
            heat_base[rc] = v * z_mult

        for h_m in melee_mov:
            best_rc = None
            best_sc = -1e9
            for r, c in all_melee_tiles:
                if (r, c) in used:
                    continue
                ok_t, _ = can_place_loadout_on_cell(h_m.loadout, grid[r][c])
                if not ok_t:
                    continue
                unblock_bonus = 0.0
                for r_idx, r_cells, w in ground_rts:
                    if (r, c) in r_cells:
                        idx_p = r_cells.index((r, c))
                        prog = idx_p / max(1, len(r_cells) - 1)
                        pos_w = 1.8 if z_lo <= prog <= z_hi else 0.65
                        if r_idx not in covered_rt_ids:
                            unblock_bonus += (25.0 + w * 2.0) * pos_w
                        else:
                            unblock_bonus += w * 0.45 * pos_w
                adj_ranged = sum(
                    1
                    for rr, cc in all_ranged_tiles
                    if abs(rr - r) + abs(cc - c) <= 2
                )
                sc = unblock_bonus + min(4, adj_ranged) * 1.4
                if grid[r][c].tile_key in HAZARD_TILE_KEYS:
                    sc -= 12.0
                if sc > best_sc:
                    best_sc = sc
                    best_rc = (r, c)
            if best_rc is None:
                continue
            used.add(best_rc)
            melee_placed_rcs.add(best_rc)
            for r_idx, r_cells, _w in ground_rts:
                if best_rc in r_cells:
                    covered_rt_ids.add(r_idx)
            _, placed_m = _best_dir_for_tile(h_m, best_rc[0], best_rc[1], heat_base, melee_placed_rcs)
            out_ops.append(placed_m)

        # Place ranged DPS aiming at the real hitbox-offset engagement tiles upstream of melee blockers!
        dps_heat = dict(heat_base)
        for mrc in melee_placed_rcs:
            up_tiles = upstream_cells_by_tile.get(mrc)
            if up_tiles:
                for urc in up_tiles:
                    dps_heat[urc] = dps_heat.get(urc, 0.0) + 22.0
                dps_heat[mrc] = dps_heat.get(mrc, 0.0) + 6.0
            else:
                dps_heat[mrc] = dps_heat.get(mrc, 0.0) + 16.0
        for h_r in ranged_dps_mov:
            best_h = None
            best_sc = -1e9
            for r, c in all_ranged_tiles:
                if (r, c) in used:
                    continue
                ok_t, _ = can_place_loadout_on_cell(h_r.loadout, grid[r][c])
                if not ok_t:
                    continue
                _, cand_h = _best_dir_for_tile(h_r, r, c, dps_heat, melee_placed_rcs)
                sc = sum(dps_heat.get(rc, 0.0) for rc in cand_h.base_range_cells)
                if grid[r][c].tile_key in HAZARD_TILE_KEYS:
                    sc -= 12.0
                if sc > best_sc:
                    best_sc = sc
                    best_h = cand_h
            if best_h is not None:
                used.add((best_h.row, best_h.col))
                out_ops.append(best_h)

        # Place healers covering frontline melee blockers
        all_placed_rcs = set(melee_placed_rcs) | {(h.row, h.col) for h in out_ops}
        healed_melee: set[tuple[int, int]] = set()
        for h_heal in healer_mov:
            best_h = None
            best_sc = -1e9
            for r, c in all_ranged_tiles:
                if (r, c) in used:
                    continue
                ok_t, _ = can_place_loadout_on_cell(h_heal.loadout, grid[r][c])
                if not ok_t:
                    continue
                for d in range(4):
                    cand_h = _rebuilt_hint(h_heal, r, c, d, "전방 저지 힐 커버")
                    cov = set(cand_h.base_range_cells)
                    unhealed_m = sum(18.0 for mrc in melee_placed_rcs if mrc in cov and mrc not in healed_melee)
                    any_m = sum(6.0 for mrc in melee_placed_rcs if mrc in cov)
                    any_a = sum(2.0 for arc in all_placed_rcs if arc in cov and arc != (r, c))
                    sc = unhealed_m + any_m + any_a
                    if grid[r][c].tile_key in HAZARD_TILE_KEYS:
                        sc -= 12.0
                    if sc > best_sc:
                        best_sc = sc
                        best_h = cand_h
            if best_h is not None:
                used.add((best_h.row, best_h.col))
                healed_melee.update(mrc for mrc in melee_placed_rcs if mrc in best_h.base_range_cells)
                out_ops.append(best_h)

        combined = fixed_h + out_ops
        ordered_c = compute_default_deploy_order(stage, combined, level_json=level_json, roster=eff_roster)
        char_limit = max(1, int(stage.character_limit))
        if len(ordered_c) > char_limit:
            core: list[TilePlacementHint] = []
            reserves: list[TilePlacementHint] = []
            quotas = {"뱅가드": 2, "탱커": 2, "힐러": 2, "대공/원딜": 2, "원거리/마딜": 2, "근거리/딜러": 2}
            used_q: dict[str, int] = {}
            for h_c in ordered_c:
                if h_c.pre_deployed or h_c.is_token:
                    core.append(h_c)
                    continue
                rt_tag = h_c.role_tag
                if len(core) < char_limit and used_q.get(rt_tag, 0) < quotas.get(rt_tag, 1):
                    core.append(h_c)
                    used_q[rt_tag] = used_q.get(rt_tag, 0) + 1
                else:
                    reserves.append(h_c)
            while len(core) < char_limit and reserves:
                core.append(reserves.pop(0))
            ordered_c = compute_default_deploy_order(stage, core, level_json=level_json, roster=eff_roster) + reserves
        return ordered_c

    lane_cand = _build_lane_balanced_candidate("rear")
    if lane_cand and _layout_sig(lane_cand) not in evaluated_sigs and evals < max_evals:
        res_lane = _fast_eval(lane_cand)
        evals += 1
        if _obj(res_lane) > best_obj:
            cur_best = lane_cand
            best_res = res_lane
            best_obj = _obj(res_lane)

    # ------------------------------------------------------------------
    # Neural-Guided Beam Search Candidates (Placement Policy & Value Transformer)
    # Generates diverse multi-operator joint formations ranked by the Surrogate Value Head.
    # ------------------------------------------------------------------
    _pm_active: Any | None = None
    if use_placement_transformer:
        try:
            from src.ml.placement_transformer import get_default_placement_manager

            _pm_cand = placement_model if placement_model is not None else get_default_placement_manager()
            if _pm_cand is not None and _pm_cand.is_trained:
                _pm_active = _pm_cand
        except Exception:
            _pm_active = None

    def _build_transformer_beam_candidates(beam_width: int = 4) -> list[list[TilePlacementHint]]:
        if _pm_active is None:
            return []
        from src.ml.active_learner import RecommendedSquadMember

        fixed_h = [h for h in cur_best if h.is_token or (h.row, h.col) in locked]
        mov_ops = [h for h in cur_best if not h.is_token and (h.row, h.col) not in locked]
        if not mov_ops:
            return []
        fixed_rcs = {(h.row, h.col) for h in fixed_h if not h.is_token}

        mem_list: list[RecommendedSquadMember] = []
        for h_m in mov_ops:
            cid = h_m.loadout.operator.char_id
            ph, lv = 2, 90
            if eff_roster is not None and cid in eff_roster.entries:
                ph = int(eff_roster.entries[cid].phase)
                lv = int(eff_roster.entries[cid].level)
            mem_list.append(
                RecommendedSquadMember(
                    loadout=h_m.loadout,
                    phase=ph,
                    level=lv,
                    spec_cost=0.0,
                    primary_gate_idx=0,
                    primary_gate_name="",
                    synergy_scale=1.0,
                    role_tag=h_m.role_tag or "근거리/딜러",
                )
            )
        try:
            beams = _pm_active.generate_beam_operator_placements(
                stage,
                mem_list,
                beam_width=max(2, int(beam_width)),
            )
        except Exception:
            return []

        built_beams: list[list[TilePlacementHint]] = []
        for bm in beams:
            if any((h.row, h.col) in fixed_rcs for h in bm.hints):
                continue
            combined = fixed_h + list(bm.hints)
            ordered_b = compute_default_deploy_order(stage, combined, level_json=level_json, roster=eff_roster)
            built_beams.append(ordered_b)
        return built_beams

    if _pm_active is not None and not _is_clean_3star(best_res) and evals < max_evals:
        for bm_cand in _build_transformer_beam_candidates(beam_width=4)[:3]:
            if evals >= max_evals or _is_clean_3star(best_res):
                break
            if _layout_sig(bm_cand) in evaluated_sigs:
                continue
            r_bm = _fast_eval(bm_cand)
            evals += 1
            if _obj(r_bm) > best_obj:
                cur_best = bm_cand
                best_res = r_bm
                best_obj = _obj(r_bm)

    # ------------------------------------------------------------------
    # General Temporal-Lane Clustering & Phased Tactical Retreat Candidates
    # Detects stages whose enemy lanes activate sequentially (e.g., Phase-1 early lane
    # finishes before/near Phase-2 late lane), assigns early cheap/refund ops to Phase-1
    # with `lane_clear` retreat (and Phase-2 redeploy target if cooldown fits!), and
    # reserves heavy tanks / Arts armor-breakers for Phase-2 funded by refunded DP.
    # ------------------------------------------------------------------
    def _cluster_temporal_lanes() -> list[dict[str, Any]]:
        active_rids = sorted({sp.route_index for sp in schedule.spawns if route_cells_by_idx.get(sp.route_index)})
        if not active_rids:
            return []
        parent = {r: r for r in active_rids}

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        r_sets = {r: set(route_cells_by_idx[r]) for r in active_rids}
        for i_a in range(len(active_rids)):
            for i_b in range(i_a + 1, len(active_rids)):
                ra, rb = active_rids[i_a], active_rids[i_b]
                sa, sb = r_sets[ra], r_sets[rb]
                inter = len(sa & sb)
                denom = max(1, min(len(sa), len(sb)))
                if inter / denom >= 0.40:
                    pa, pb = _find(ra), _find(rb)
                    if pa != pb:
                        parent[pb] = pa

        groups: dict[int, list[int]] = {}
        for r in active_rids:
            groups.setdefault(_find(r), []).append(r)

        lanes_out: list[dict[str, Any]] = []
        for g_rids in groups.values():
            g_spawns = [sp for sp in schedule.spawns if sp.route_index in g_rids]
            if not g_spawns:
                continue
            g_cells_ordered: list[tuple[int, int]] = []
            seen_c: set[tuple[int, int]] = set()
            for r in g_rids:
                for rc in route_cells_by_idx.get(r, []):
                    if rc not in seen_c:
                        seen_c.add(rc)
                        g_cells_ordered.append(rc)
            g_ground_cells: set[tuple[int, int]] = set()
            for r in g_rids:
                rt_obj = schedule.routes.get(r)
                if rt_obj is not None and rt_obj.motion_mode != "FLY":
                    g_ground_cells.update(route_cells_by_idx.get(r, []))
            lanes_out.append(
                {
                    "rids": g_rids,
                    "first_spawn": min(sp.spawn_time for sp in g_spawns),
                    "last_spawn": max(sp.spawn_time for sp in g_spawns),
                    "max_hp": max(float(sp.enemy.max_hp) for sp in g_spawns),
                    "max_atk": max(float(sp.enemy.atk) for sp in g_spawns),
                    "max_def": max(float(sp.enemy.defense) for sp in g_spawns),
                    "count": len(g_spawns),
                    "cells": g_cells_ordered,
                    "cell_set": seen_c,
                    "ground_set": g_ground_cells,
                }
            )
        lanes_out.sort(key=lambda ln: (ln["first_spawn"], -ln["count"]))
        return lanes_out

    temporal_lanes = _cluster_temporal_lanes()

    def _place_group_on_lane(
        group_ops: list[TilePlacementHint],
        lane_info: dict[str, Any],
        used_rcs: set[tuple[int, int]],
        zone_lo: float = 0.42,
        zone_hi: float = 0.88,
    ) -> list[TilePlacementHint]:
        l_cells = lane_info["cells"]
        l_ground = lane_info["ground_set"] or lane_info["cell_set"]
        n_lc = max(1, len(l_cells))
        l_heat: dict[tuple[int, int], float] = {}
        for idx_c, rc in enumerate(l_cells):
            pr = idx_c / max(1, n_lc - 1)
            zw = 2.2 if zone_lo <= pr <= zone_hi else 1.0
            l_heat[rc] = 10.0 * zw

        melee_g = [h for h in group_ops if h.loadout.features.get("is_ranged", 0.0) < 0.5]
        ranged_g = [
            h for h in group_ops if h.loadout.features.get("is_ranged", 0.0) >= 0.5 and h.role_tag != "힐러"
        ]
        heal_g = [
            h for h in group_ops if h.loadout.features.get("is_ranged", 0.0) >= 0.5 and h.role_tag == "힐러"
        ]
        # Place highest-block melee at rear chokepoint, cheaper/1-block melee slightly ahead or adjacent
        melee_g.sort(key=lambda h: (-h.loadout.operator.block_cnt, h.loadout.operator.cost))
        placed_out: list[TilePlacementHint] = []
        lane_melee_rcs: list[tuple[int, int]] = []

        for m_i, h_m in enumerate(melee_g):
            best_rc = None
            best_sc = -1e9
            for r, c in all_melee_tiles:
                if (r, c) in used_rcs or (r, c) not in l_ground:
                    continue
                ok_t, _ = can_place_loadout_on_cell(h_m.loadout, grid[r][c])
                if not ok_t:
                    continue
                idx_p = l_cells.index((r, c)) if (r, c) in l_cells else n_lc // 2
                prog = idx_p / max(1, n_lc - 1)
                # First blocker prefers rear-mid chokepoint; second blocker prefers just ahead so both fight/cover!
                target_prog = 0.72 if m_i == 0 else 0.52
                sc = 30.0 - abs(prog - target_prog) * 28.0
                adj_r = sum(1 for rr, cc in all_ranged_tiles if abs(rr - r) + abs(cc - c) <= 2)
                sc += min(4, adj_r) * 2.2
                if grid[r][c].tile_key in HAZARD_TILE_KEYS:
                    sc -= 14.0
                if sc > best_sc:
                    best_sc = sc
                    best_rc = (r, c)
            if best_rc is None:
                continue
            used_rcs.add(best_rc)
            lane_melee_rcs.append(best_rc)
            _, pm = _best_dir_for_tile(h_m, best_rc[0], best_rc[1], l_heat, set(lane_melee_rcs))
            placed_out.append(pm)

        dps_heat = dict(l_heat)
        lane_engage_rcs: set[tuple[int, int]] = set()
        for mrc in lane_melee_rcs:
            up_tiles = [urc for urc in upstream_cells_by_tile.get(mrc, ()) if urc in lane_info["cell_set"]]
            if up_tiles:
                for urc in up_tiles:
                    dps_heat[urc] = dps_heat.get(urc, 0.0) + 34.0
                    lane_engage_rcs.add(urc)
                dps_heat[mrc] = dps_heat.get(mrc, 0.0) + 8.0
            else:
                dps_heat[mrc] = dps_heat.get(mrc, 0.0) + 24.0
                lane_engage_rcs.add(mrc)
        for h_r in ranged_g:
            best_h = None
            best_sc = -1e9
            for r, c in all_ranged_tiles:
                if (r, c) in used_rcs:
                    continue
                ok_t, _ = can_place_loadout_on_cell(h_r.loadout, grid[r][c])
                if not ok_t:
                    continue
                _, ch = _best_dir_for_tile(h_r, r, c, dps_heat, set(lane_melee_rcs))
                cov_engage = sum(1 for erc in lane_engage_rcs if erc in ch.base_range_cells)
                cov_lane = sum(dps_heat.get(rc, 0.0) for rc in ch.base_range_cells if rc in lane_info["cell_set"])
                sc = cov_engage * 28.0 + cov_lane
                if grid[r][c].tile_key in HAZARD_TILE_KEYS:
                    sc -= 14.0
                if sc > best_sc:
                    best_sc = sc
                    best_h = ch
            if best_h is not None:
                used_rcs.add((best_h.row, best_h.col))
                placed_out.append(best_h)

        lane_all_rcs = set(lane_melee_rcs) | {(h.row, h.col) for h in placed_out}
        for h_heal in heal_g:
            best_h = None
            best_sc = -1e9
            for r, c in all_ranged_tiles:
                if (r, c) in used_rcs:
                    continue
                ok_t, _ = can_place_loadout_on_cell(h_heal.loadout, grid[r][c])
                if not ok_t:
                    continue
                for d in range(4):
                    ch = _rebuilt_hint(h_heal, r, c, d, "단계별 라인 힐 커버")
                    cov = set(ch.base_range_cells)
                    sc = sum(24.0 for mrc in lane_melee_rcs if mrc in cov) + sum(
                        4.0 for arc in lane_all_rcs if arc in cov and arc != (r, c)
                    )
                    if grid[r][c].tile_key in HAZARD_TILE_KEYS:
                        sc -= 14.0
                    if sc > best_sc:
                        best_sc = sc
                        best_h = ch
            if best_h is not None:
                used_rcs.add((best_h.row, best_h.col))
                placed_out.append(best_h)

        return placed_out

    def _build_phased_retreat_candidates() -> list[
        tuple[list[TilePlacementHint], dict[tuple[int, int], str], dict[tuple[int, int], str], dict[tuple[int, int], TilePlacementHint]]
    ]:
        if len(temporal_lanes) < 2:
            return []
        early_ln = temporal_lanes[0]
        late_ln = temporal_lanes[-1]
        if late_ln["first_spawn"] - early_ln["first_spawn"] < 12.0:
            return []
        fixed_h = [h for h in cur_best if h.is_token or (h.row, h.col) in locked]
        mov_ops = [h for h in cur_best if not h.is_token and (h.row, h.col) not in locked]
        if len(mov_ops) < 3:
            return []

        vanguards = [h for h in mov_ops if h.role_tag == "뱅가드"]
        tanks = [h for h in mov_ops if h.role_tag == "탱커"]
        melee_other = [
            h
            for h in mov_ops
            if h.loadout.features.get("is_ranged", 0.0) < 0.5 and h.role_tag not in ("뱅가드", "탱커")
        ]
        healers = [h for h in mov_ops if h.role_tag == "힐러"]
        ranged_dps = [
            h for h in mov_ops if h.loadout.features.get("is_ranged", 0.0) >= 0.5 and h.role_tag != "힐러"
        ]
        arts_dps = [h for h in ranged_dps if h.loadout.operator.basic_damage_type == "ARTS" or h.role_tag == "원거리/마딜"]
        phys_dps = [h for h in ranged_dps if h not in arts_dps]

        # Prioritize Charger (100% DP refund!) & low-cost vanguards for Phase-1 early lane
        vanguards.sort(
            key=lambda h: (
                0 if h.loadout.operator.sub_profession_id == "charger" else 1,
                h.loadout.operator.cost,
            )
        )
        tanks.sort(key=lambda h: (-h.loadout.operator.block_cnt, h.loadout.operator.cost))
        melee_other.sort(key=lambda h: h.loadout.operator.cost)

        # Match damage type to lane armor (Arts vs high-DEF lane, Physical vs low-DEF lane!)
        late_needs_arts = late_ln["max_def"] >= 180.0 and early_ln["max_def"] < late_ln["max_def"]
        early_dps_pref = (phys_dps + arts_dps) if late_needs_arts else (arts_dps + phys_dps)

        variants: list[tuple[list[TilePlacementHint], list[TilePlacementHint]]] = []
        # Variant A: Vanguards + Early DPS + Early Healer (if early has heavy hitter!) -> Retreat on lane clear -> Tank + Late DPS
        for heal_on_early in ([True, False] if healers else [False]):
            p1: list[TilePlacementHint] = []
            p2: list[TilePlacementHint] = []
            used_ids: set[int] = set()

            # Early blockers: all vanguards (up to 2) or cheapest melee
            early_blk_pool = vanguards[:2] if vanguards else (melee_other[:1] or tanks[:1])
            for h in early_blk_pool:
                p1.append(h)
                used_ids.add(id(h))
            # Early DPS: cheapest matching DPS (1 unit)
            if early_dps_pref:
                p1.append(early_dps_pref[0])
                used_ids.add(id(early_dps_pref[0]))
            # Optional early healer when early lane hits hard (e.g. high-ATK enemy)
            if heal_on_early and healers:
                p1.append(healers[0])
                used_ids.add(id(healers[0]))
            # Everyone else handles Late Lane (Phase 2) funded by passive + refunded DP!
            for h in mov_ops:
                if id(h) not in used_ids:
                    p2.append(h)
            if p1 and p2:
                variants.append((p1, p2))

        # Variant B: Minimal-cost Phase-1 (1 vanguard + 1 DPS + 1 healer) so remaining vanguard/tank/caster defend Phase-2
        if len(vanguards) >= 2 and healers and early_dps_pref:
            p1_b = [vanguards[0], early_dps_pref[0], healers[0]]
            p1_ids = {id(h) for h in p1_b}
            p2_b = [h for h in mov_ops if id(h) not in p1_ids]
            if p2_b:
                variants.append((p1_b, p2_b))

        built: list[
            tuple[list[TilePlacementHint], dict[tuple[int, int], str], dict[tuple[int, int], str], dict[tuple[int, int], TilePlacementHint]]
        ] = []
        for p1_ops, p2_ops in variants:
            used_rcs: set[tuple[int, int]] = {(h.row, h.col) for h in fixed_h}
            placed_p1 = _place_group_on_lane(p1_ops, early_ln, used_rcs, zone_lo=0.42, zone_hi=0.86)
            placed_p2 = _place_group_on_lane(p2_ops, late_ln, used_rcs, zone_lo=0.45, zone_hi=0.88)
            if not placed_p1 or not placed_p2:
                continue
            # Deploy order: Phase-1 (early lane) ops first, then Phase-2 (late lane) ops!
            ord_p1 = compute_default_deploy_order(stage, placed_p1, level_json=level_json, roster=eff_roster)
            ord_p2 = compute_default_deploy_order(stage, placed_p2, level_json=level_json, roster=eff_roster)
            full_cand = fixed_h + ord_p1 + ord_p2

            rp_map: dict[tuple[int, int], str] = {}
            st_map: dict[tuple[int, int], str] = {}
            rd_map: dict[tuple[int, int], TilePlacementHint] = {}
            for h1 in ord_p1:
                rc1 = (h1.row, h1.col)
                # Explicit `lane_clear` retreat when Phase-1 lane finishes well before stage end!
                if early_ln["last_spawn"] + 18.0 < late_ln["last_spawn"] + 25.0:
                    rp_map[rc1] = "lane_clear"
                # If this Phase-1 op's effective respawn time fits before Phase-2 finishes, attach a Phase-2 redeploy tile!
                op_rsp = _build_ally_unit(0, h1, stage, eff_roster).respawn_time
                if early_ln["last_spawn"] + 16.0 + op_rsp <= late_ln["last_spawn"] + 12.0:
                    reloc = _place_group_on_lane([h1], late_ln, set(used_rcs), zone_lo=0.35, zone_hi=0.85)
                    if reloc:
                        rd_map[rc1] = reloc[0]
                        used_rcs.add((reloc[0].row, reloc[0].col))
                if h1.role_tag == "힐러":
                    st_map[rc1] = "save_emergency"
                elif h1.loadout.operator.basic_damage_type == "ARTS" or early_ln["max_hp"] >= 3500.0:
                    st_map[rc1] = "save_high_threat"
            for h2 in ord_p2:
                rc2 = (h2.row, h2.col)
                st_map[rc2] = "auto"
            built.append((full_cand, rp_map, st_map, rd_map))
        return built

    for ph_cand, ph_rp, ph_st, ph_rd in _build_phased_retreat_candidates():
        if evals >= max_evals:
            break
        if _layout_sig(ph_cand, ph_rp, ph_st, ph_rd) in evaluated_sigs:
            continue
        r_ph = _fast_eval(ph_cand, rp=ph_rp, st=ph_st, rd=ph_rd)
        evals += 1
        if _obj(r_ph) > best_obj:
            cur_best = ph_cand
            cur_ret_pols = dict(ph_rp)
            cur_sk_timings = dict(ph_st)
            cur_redep_targets = dict(ph_rd)
            best_res = r_ph
            best_obj = _obj(r_ph)
            if _is_clean_3star(best_res):
                break

    # Iterative failure-guided hill climbing until clean 3★ clear or eval budget exhausted
    round_idx = 0
    while evals < max_evals and not _is_clean_3star(best_res):
        round_idx += 1
        heat = _leak_heat_map(best_res)
        improved_in_round = False

        op_indices = [
            i for i, h in enumerate(cur_best) if (not h.is_token) and ((h.row, h.col) not in locked)
        ]
        if not op_indices:
            break

        occupied = {(h.row, h.col) for h in cur_best}
        melee_occupied = {(h.row, h.col) for h in cur_best if not h.is_token and h.loadout.features.get("is_ranged", 0.0) < 0.5}
        first_leak = next((ev for ev in best_res.events if ev.kind == "LEAK"), None)
        first_down = next((ev for ev in best_res.events if ev.kind == "ALLY_DOWN"), None)

        # (1) Deploy-order promotion on early leaks (<55s) or early ally deaths
        if first_leak is not None and first_leak.time_sec <= 55.0 and len(op_indices) >= 2:
            # Try promoting low-cost melee blockers or vanguards earlier in queue
            for oi in op_indices[1:]:
                if evals >= max_evals:
                    break
                h_op = cur_best[oi]
                if h_op.is_token or (h_op.row, h_op.col) in locked:
                    continue
                is_rng = h_op.loadout.features.get("is_ranged", 0.0) >= 0.5
                if is_rng and first_down is None:
                    continue
                if h_op.loadout.operator.cost > 22 and h_op.role_tag != "힐러":
                    continue
                cand = list(cur_best)
                cand.insert(0, cand.pop(oi))
                r_try = _fast_eval(cand)
                evals += 1
                obj_try = _obj(r_try)
                if obj_try > best_obj:
                    cur_best, best_res, best_obj = cand, r_try, obj_try
                    improved_in_round = True
                    if _is_clean_3star(best_res):
                        break
            if _is_clean_3star(best_res):
                break
            op_indices = [
                i for i, h in enumerate(cur_best) if (not h.is_token) and ((h.row, h.col) not in locked)
            ]

        # (2) If an ally died, try promoting, rotating & relocating healers to cover the downed ally!
        if first_down is not None and evals < max_evals:
            down_rc = (int(first_down.pos[1]), int(first_down.pos[0]))
            for oi in op_indices:
                if evals >= max_evals:
                    break
                h_op = cur_best[oi]
                if h_op.role_tag != "힐러":
                    continue
                # Try moving healer earlier if deployed after first_down
                if oi > 1:
                    cand = list(cur_best)
                    cand.insert(1, cand.pop(oi))
                    r_try = _fast_eval(cand)
                    evals += 1
                    if _obj(r_try) > best_obj:
                        cur_best, best_res, best_obj = cand, r_try, _obj(r_try)
                        improved_in_round = True
                        break
                # Try rotating healer toward downed ally + melee frontline
                heal_targets = set(melee_occupied) | {down_rc}
                _, rot_h = _best_dir_for_tile(h_op, h_op.row, h_op.col, heat, heal_targets)
                if rot_h.direction != h_op.direction and evals < max_evals:
                    cand = list(cur_best)
                    cand[oi] = rot_h
                    r_try = _fast_eval(cand)
                    evals += 1
                    if _obj(r_try) > best_obj:
                        cur_best, best_res, best_obj = cand, r_try, _obj(r_try)
                        improved_in_round = True
                        break
                # Try relocating healer onto top unoccupied ranged tiles that actually cover `down_rc`!
                if down_rc not in h_op.base_range_cells and evals < max_evals:
                    near_ranged = sorted(
                        [rc for rc in all_ranged_tiles if rc not in occupied and abs(rc[0] - down_rc[0]) + abs(rc[1] - down_rc[1]) <= 4],
                        key=lambda rc: abs(rc[0] - down_rc[0]) + abs(rc[1] - down_rc[1]),
                    )[:3]
                    for nr, nc in near_ranged:
                        if evals >= max_evals:
                            break
                        _, rel_h = _best_dir_for_tile(h_op, nr, nc, heat, heal_targets)
                        if down_rc not in rel_h.base_range_cells:
                            continue
                        cand = list(cur_best)
                        cand[oi] = rel_h
                        r_try = _fast_eval(cand)
                        evals += 1
                        if _obj(r_try) > best_obj:
                            cur_best, best_res, best_obj = cand, r_try, _obj(r_try)
                            improved_in_round = True
                            occupied = {(h.row, h.col) for h in cur_best}
                            break

        if _is_clean_3star(best_res):
            break

        # (3) Failure-guided tile relocation: prioritize operators contributing least to leaked heat
        def _current_heat_cov(h: TilePlacementHint) -> float:
            if h.role_tag == "힐러":
                return sum(12.0 for mrc in melee_occupied if mrc in h.base_range_cells)
            return sum(heat.get(rc, 0.0) for rc in h.base_range_cells)

        # Sort movable operators: lowest coverage of leaked routes first!
        ordered_movers = sorted(op_indices, key=lambda idx: _current_heat_cov(cur_best[idx]))

        # Rank unoccupied melee tiles by leaked ground heat, ranged tiles by nearby leaked heat
        free_melee = sorted(
            [rc for rc in all_melee_tiles if rc not in occupied],
            key=lambda rc: heat.get(rc, 0.0) * (1.5 if ground_traffic.get(rc, 0.0) > 0 else 0.1),
            reverse=True,
        )
        free_ranged = sorted(
            [rc for rc in all_ranged_tiles if rc not in occupied],
            key=lambda rc: sum(
                w for hrc, w in heat.items() if abs(hrc[0] - rc[0]) + abs(hrc[1] - rc[1]) <= 3
            ),
            reverse=True,
        )

        for oi in ordered_movers[:4]:
            if evals >= max_evals or _is_clean_3star(best_res):
                break
            h_op = cur_best[oi]
            if h_op.is_token or (h_op.row, h_op.col) in locked:
                continue
            is_rng = h_op.loadout.features.get("is_ranged", 0.0) >= 0.5
            cand_pool = free_ranged[:4] if is_rng else free_melee[:4]
            # Also try rotating on current tile for ranged/healers
            if is_rng:
                for d_alt in range(4):
                    if d_alt == h_op.direction or evals >= max_evals:
                        continue
                    cand = list(cur_best)
                    cand[oi] = _rebuilt_hint(h_op, h_op.row, h_op.col, d_alt, "시뮬 방향 최적화")
                    r_try = _fast_eval(cand)
                    evals += 1
                    if _obj(r_try) > best_obj:
                        cur_best, best_res, best_obj = cand, r_try, _obj(r_try)
                        improved_in_round = True
                        break
            if _is_clean_3star(best_res):
                break

            for nr, nc in cand_pool:
                if evals >= max_evals:
                    break
                ok_tile, _ = can_place_loadout_on_cell(h_op.loadout, grid[nr][nc])
                if not ok_tile:
                    continue
                _, moved_h = _best_dir_for_tile(h_op, nr, nc, heat, melee_occupied)
                moved_h = TilePlacementHint(
                    row=moved_h.row,
                    col=moved_h.col,
                    direction=moved_h.direction,
                    loadout=moved_h.loadout,
                    role_tag=moved_h.role_tag,
                    reason="시뮬 누수 보완 재배치",
                    base_range_cells=moved_h.base_range_cells,
                    skill_range_cells=moved_h.skill_range_cells,
                    base_range_id=moved_h.base_range_id,
                    skill_range_label=moved_h.skill_range_label,
                    is_token=False,
                    uses_deploy_limit=True,
                )
                cand = list(cur_best)
                cand[oi] = moved_h
                rp_m, st_m, rd_m = _remap_tactical_move(
                    (h_op.row, h_op.col), (nr, nc), cur_ret_pols, cur_sk_timings, cur_redep_targets
                )
                r_try = _fast_eval(cand, rp=rp_m, st=st_m, rd=rd_m)
                evals += 1
                if _obj(r_try) > best_obj:
                    cur_best, best_res, best_obj = cand, r_try, _obj(r_try)
                    cur_ret_pols, cur_sk_timings, cur_redep_targets = rp_m, st_m, rd_m
                    improved_in_round = True
                    occupied = {(h.row, h.col) for h in cur_best}
                    break

        if _is_clean_3star(best_res):
            break

        # (4) Position swap between two compatible placed operators (e.g. Defender <-> Vanguard)
        if not improved_in_round and len(op_indices) >= 2 and evals < max_evals:
            for a_i in range(len(op_indices)):
                if evals >= max_evals or improved_in_round:
                    break
                for b_i in range(a_i + 1, len(op_indices)):
                    if evals >= max_evals:
                        break
                    ia, ib = op_indices[a_i], op_indices[b_i]
                    ha, hb = cur_best[ia], cur_best[ib]
                    ok_a, _ = can_place_loadout_on_cell(ha.loadout, grid[hb.row][hb.col])
                    ok_b, _ = can_place_loadout_on_cell(hb.loadout, grid[ha.row][ha.col])
                    if not (ok_a and ok_b):
                        continue
                    _, new_ha = _best_dir_for_tile(ha, hb.row, hb.col, heat, melee_occupied)
                    _, new_hb = _best_dir_for_tile(hb, ha.row, ha.col, heat, melee_occupied)
                    cand = list(cur_best)
                    cand[ia] = new_ha
                    cand[ib] = new_hb
                    r_try = _fast_eval(cand)
                    evals += 1
                    if _obj(r_try) > best_obj:
                        cur_best, best_res, best_obj = cand, r_try, _obj(r_try)
                        improved_in_round = True
                        break

        # (5) Tactical Policy Tuning: Skill Timing, Retreat-for-DP & Phase-2 Redeploy Relocation
        if not _is_clean_3star(best_res) and evals < max_evals:
            # (5a) Skill-timing mutations for DPS / Tank / Healer on ally deaths or high-HP leaks
            timing_targets = ("save_high_threat", "save_emergency", "immediate")
            for oi in op_indices:
                if evals >= max_evals or _is_clean_3star(best_res):
                    break
                h_op = cur_best[oi]
                rc_op = (h_op.row, h_op.col)
                sk_obj = h_op.loadout.skill
                if sk_obj is None or sk_obj.sp_cost <= 0 or sk_obj.is_infinite:
                    continue
                cur_tm = cur_sk_timings.get(rc_op, "auto")
                pref_tms = (
                    ("save_emergency", "immediate")
                    if h_op.role_tag in ("힐러", "탱커")
                    else ("save_high_threat", "immediate")
                )
                for tm_try in pref_tms:
                    if tm_try == cur_tm or evals >= max_evals:
                        continue
                    st_try = dict(cur_sk_timings)
                    st_try[rc_op] = tm_try
                    if _layout_sig(cur_best, cur_ret_pols, st_try, cur_redep_targets) in evaluated_sigs:
                        continue
                    r_try = _fast_eval(cur_best, rp=cur_ret_pols, st=st_try, rd=cur_redep_targets)
                    evals += 1
                    if _obj(r_try) > best_obj:
                        best_res, best_obj = r_try, _obj(r_try)
                        cur_sk_timings = st_try
                        improved_in_round = True
                        break

            # (5b) Retreat-policy & Phase-2 Redeploy mutations when DP shortage or late leak occurs
            if not _is_clean_3star(best_res) and evals < max_evals and first_leak is not None:
                deployed_labels = {ev.actor for ev in best_res.events if ev.kind == "DEPLOY"}
                has_undeployed = any(
                    (f"{h.loadout.operator.name} S{h.loadout.skill_slot}" if h.loadout.skill_slot > 0 else h.loadout.operator.name)
                    not in deployed_labels
                    for h in cur_best
                    if not h.is_token
                )
                if has_undeployed:
                    for oi in op_indices[:3]:
                        if evals >= max_evals or _is_clean_3star(best_res):
                            break
                        h_op = cur_best[oi]
                        rc_op = (h_op.row, h_op.col)
                        for rp_try_val in ("lane_clear", "swap_out"):
                            if cur_ret_pols.get(rc_op, "auto") == rp_try_val or evals >= max_evals:
                                continue
                            rp_try = dict(cur_ret_pols)
                            rp_try[rc_op] = rp_try_val
                            if _layout_sig(cur_best, rp_try, cur_sk_timings, cur_redep_targets) in evaluated_sigs:
                                continue
                            r_try = _fast_eval(cur_best, rp=rp_try, st=cur_sk_timings, rd=cur_redep_targets)
                            evals += 1
                            if _obj(r_try) > best_obj:
                                best_res, best_obj = r_try, _obj(r_try)
                                cur_ret_pols = rp_try
                                improved_in_round = True
                                break

                # (5c) Phase-2 Redeploy target onto leaked chokepoint for fast-redeploy or early-finished units
                if first_leak.time_sec >= 35.0 and evals < max_evals and not _is_clean_3star(best_res):
                    for oi in op_indices[:3]:
                        if evals >= max_evals or _is_clean_3star(best_res):
                            break
                        h_op = cur_best[oi]
                        rc_op = (h_op.row, h_op.col)
                        if rc_op in cur_redep_targets:
                            continue
                        rsp = _build_ally_unit(0, h_op, stage, eff_roster).respawn_time
                        if rsp > first_leak.time_sec - 12.0:
                            continue
                        is_rng = h_op.loadout.features.get("is_ranged", 0.0) >= 0.5
                        pool_rd = free_ranged[:2] if is_rng else free_melee[:2]
                        for nr, nc in pool_rd:
                            if evals >= max_evals:
                                break
                            ok_t, _ = can_place_loadout_on_cell(h_op.loadout, grid[nr][nc])
                            if not ok_t:
                                continue
                            _, rd_hint = _best_dir_for_tile(h_op, nr, nc, heat, melee_occupied)
                            rd_try = dict(cur_redep_targets)
                            rd_try[rc_op] = rd_hint
                            rp_try = dict(cur_ret_pols)
                            if rp_try.get(rc_op, "auto") == "keep":
                                rp_try[rc_op] = "auto"
                            if _layout_sig(cur_best, rp_try, cur_sk_timings, rd_try) in evaluated_sigs:
                                continue
                            r_try = _fast_eval(cur_best, rp=rp_try, st=cur_sk_timings, rd=rd_try)
                            evals += 1
                            if _obj(r_try) > best_obj:
                                best_res, best_obj = r_try, _obj(r_try)
                                cur_ret_pols, cur_redep_targets = rp_try, rd_try
                                improved_in_round = True
                                break

        if not improved_in_round:
            break

    # ------------------------------------------------------------------
    # Phase 2: Post-Clear Alternative Layouts & Speedrun Optimization
    # Once a clear is found, DO NOT stop at the first clearing layout:
    # try distinct forward/midfield alternative formations + forward-push
    # & early-DPS refinements to maximize the Clear Speed Bonus!
    # ------------------------------------------------------------------
    if best_res.cleared:
        phase2_cap = max(max_evals, evals + 14)

        # (2a) Try completely distinct full-board alternative formations (forward spawn-cut, midfield & neural beams)
        for z_mode in ("forward", "mid"):
            if evals >= phase2_cap:
                break
            alt_cand = _build_lane_balanced_candidate(z_mode)
            if not alt_cand or _layout_sig(alt_cand) in evaluated_sigs:
                continue
            r_alt = _fast_eval(alt_cand)
            evals += 1
            if _obj(r_alt) > best_obj:
                cur_best, best_res, best_obj = alt_cand, r_alt, _obj(r_alt)

        if _pm_active is not None and evals < phase2_cap:
            for bm_alt in _build_transformer_beam_candidates(beam_width=4)[:2]:
                if evals >= phase2_cap:
                    break
                if _layout_sig(bm_alt) in evaluated_sigs:
                    continue
                r_bm_alt = _fast_eval(bm_alt)
                evals += 1
                if _obj(r_bm_alt) > best_obj:
                    cur_best, best_res, best_obj = bm_alt, r_bm_alt, _obj(r_bm_alt)

        # Forward-weighted tile heat map (strongly rewards tiles close to enemy spawns!)
        fwd_heat: dict[tuple[int, int], float] = {
            rc: v * (2.2 - 1.4 * min_route_prog.get(rc, 0.5))
            for rc, v in all_traffic.items()
        }

        # (2b) Speedrun local refinement: push units forward toward spawns & accelerate DPS deploy order
        for _spd_round in range(2):
            if evals >= phase2_cap:
                break
            spd_improved = False
            op_indices = [
                i for i, h in enumerate(cur_best) if (not h.is_token) and ((h.row, h.col) not in locked)
            ]
            occupied = {(h.row, h.col) for h in cur_best}
            melee_occ = {
                (h.row, h.col)
                for h in cur_best
                if not h.is_token and h.loadout.features.get("is_ranged", 0.0) < 0.5
            }

            # Try moving operators (starting with rear-most ones) onto more forward active-route tiles
            def _unit_forwardness(idx: int) -> float:
                h = cur_best[idx]
                if h.loadout.features.get("is_ranged", 0.0) < 0.5:
                    return min_route_prog.get((h.row, h.col), 0.9)
                cov_progs = [min_route_prog[rc] for rc in h.base_range_cells if rc in min_route_prog]
                return min(cov_progs) if cov_progs else 0.9

            # Rear-most operators first (largest progress = closest to goal = most room to push forward!)
            rear_first = sorted(op_indices, key=_unit_forwardness, reverse=True)
            fwd_melee = sorted(
                [rc for rc in all_melee_tiles if rc not in occupied and ground_traffic.get(rc, 0.0) > 0.0],
                key=lambda rc: (min_route_prog.get(rc, 1.0), -ground_traffic.get(rc, 0.0)),
            )
            fwd_ranged = sorted(
                [rc for rc in all_ranged_tiles if rc not in occupied],
                key=lambda rc: sum(
                    w for hrc, w in fwd_heat.items() if abs(hrc[0] - rc[0]) + abs(hrc[1] - rc[1]) <= 3
                ),
                reverse=True,
            )

            for oi in rear_first[:4]:
                if evals >= phase2_cap:
                    break
                h_op = cur_best[oi]
                if h_op.is_token or (h_op.row, h_op.col) in locked or h_op.role_tag == "힐러":
                    continue
                is_rng = h_op.loadout.features.get("is_ranged", 0.0) >= 0.5

                # Try aiming current tile toward spawns first (cheap & often trims seconds!)
                _, fwd_rot = _best_dir_for_tile(h_op, h_op.row, h_op.col, fwd_heat, melee_occ)
                if fwd_rot.direction != h_op.direction and evals < phase2_cap:
                    cand = list(cur_best)
                    cand[oi] = TilePlacementHint(
                        row=fwd_rot.row,
                        col=fwd_rot.col,
                        direction=fwd_rot.direction,
                        loadout=fwd_rot.loadout,
                        role_tag=fwd_rot.role_tag,
                        reason="속도 최적화 전방 조준",
                        base_range_cells=fwd_rot.base_range_cells,
                        skill_range_cells=fwd_rot.skill_range_cells,
                        base_range_id=fwd_rot.base_range_id,
                        skill_range_label=fwd_rot.skill_range_label,
                        is_token=False,
                        uses_deploy_limit=True,
                    )
                    if _layout_sig(cand) not in evaluated_sigs:
                        r_try = _fast_eval(cand)
                        evals += 1
                        if _obj(r_try) > best_obj:
                            cur_best, best_res, best_obj = cand, r_try, _obj(r_try)
                            spd_improved = True
                            continue

                # Try pushing unit onto top forward tiles
                pool = fwd_ranged[:3] if is_rng else fwd_melee[:3]
                for nr, nc in pool:
                    if evals >= phase2_cap:
                        break
                    ok_t, _ = can_place_loadout_on_cell(h_op.loadout, grid[nr][nc])
                    if not ok_t:
                        continue
                    _, moved_h = _best_dir_for_tile(h_op, nr, nc, fwd_heat, melee_occ)
                    cand = list(cur_best)
                    cand[oi] = TilePlacementHint(
                        row=moved_h.row,
                        col=moved_h.col,
                        direction=moved_h.direction,
                        loadout=moved_h.loadout,
                        role_tag=moved_h.role_tag,
                        reason="속도 최적화 전진 배치",
                        base_range_cells=moved_h.base_range_cells,
                        skill_range_cells=moved_h.skill_range_cells,
                        base_range_id=moved_h.base_range_id,
                        skill_range_label=moved_h.skill_range_label,
                        is_token=False,
                        uses_deploy_limit=True,
                    )
                    rp_m, st_m, rd_m = _remap_tactical_move(
                        (h_op.row, h_op.col), (nr, nc), cur_ret_pols, cur_sk_timings, cur_redep_targets
                    )
                    if _layout_sig(cand, rp_m, st_m, rd_m) in evaluated_sigs:
                        continue
                    r_try = _fast_eval(cand, rp=rp_m, st=st_m, rd=rd_m)
                    evals += 1
                    if _obj(r_try) > best_obj:
                        cur_best, best_res, best_obj = cand, r_try, _obj(r_try)
                        cur_ret_pols, cur_sk_timings, cur_redep_targets = rp_m, st_m, rd_m
                        occupied = {(h.row, h.col) for h in cur_best}
                        spd_improved = True
                        break

            # Try promoting a DPS operator earlier in deploy order (faster early-wave kill!)
            for oi in op_indices[1:]:
                if evals >= phase2_cap:
                    break
                if cur_best[oi].role_tag not in ("원거리/마딜", "대공/원딜", "근거리/딜러"):
                    continue
                target_pos = max(0, oi - 2)
                cand = list(cur_best)
                cand.insert(target_pos, cand.pop(oi))
                if _layout_sig(cand) in evaluated_sigs:
                    continue
                r_try = _fast_eval(cand)
                evals += 1
                if _obj(r_try) > best_obj:
                    cur_best, best_res, best_obj = cand, r_try, _obj(r_try)
                    spd_improved = True
                    break

            if not spd_improved:
                break

    # Final full-fidelity 0.20s-tick simulation with playback frames
    cur_best = _sync_tokens(cur_best)
    # Prune tactical dicts to only active operator coordinates
    active_op_rcs = {(h.row, h.col) for h in cur_best if not h.is_token}
    final_ret_pols = {rc: pol for rc, pol in cur_ret_pols.items() if rc in active_op_rcs and pol != "auto"}
    final_sk_timings = {rc: tm for rc, tm in cur_sk_timings.items() if rc in active_op_rcs and tm != "auto"}
    final_redep_targets = {rc: rh for rc, rh in cur_redep_targets.items() if rc in active_op_rcs}

    final_res = simulate_stage_battle(
        stage,
        cur_best,
        roster=eff_roster,
        respect_input_order=True,
        retreat_policies=final_ret_pols,
        skill_timings=final_sk_timings,
        redeploy_targets=final_redep_targets or None,
        dt=0.20,
        snapshot_interval=0.60,
        _schedule=schedule,
    )
    final_spd_bonus = compute_clear_speed_bonus(final_res, last_spawn_t)
    final_total_sc = compute_sim_total_score(final_res, last_spawn_t)
    if final_res.cleared:
        clear_variant_sigs.add(_layout_sig(cur_best, final_ret_pols, final_sk_timings, final_redep_targets))
    n_variants = len(clear_variant_sigs)
    dt_saved = round(init_dur - float(final_res.duration_sec), 1)
    improved = (
        final_res.stars > init_stars
        or final_res.leaked_count < init_leaks
        or (final_res.cleared and init_stars == final_res.stars and dt_saved >= 1.0)
    )

    spd_tag = f" · 속도 가산 +{final_spd_bonus:.1f}점 (총점 {final_total_sc:.1f})" if final_res.cleared else ""
    var_tag = f" · 클리어 대안 {n_variants}종 비교" if n_variants >= 2 else ""
    ret_tag = f" · 전술퇴각 {final_res.retreats}회" if final_res.retreats > 0 else ""
    time_tag = (
        f" · {init_dur:.0f}s→{final_res.duration_sec:.0f}s (-{dt_saved:.0f}s 단축)"
        if (final_res.cleared and init_stars > 0 and dt_saved >= 1.0)
        else f" · {final_res.duration_sec:.0f}s"
    )

    if final_res.cleared and final_res.stars >= 3:
        msg = f"3★ 최적화 완료 ({evals}회 탐색{var_tag}{ret_tag}{time_tag}{spd_tag})"
    elif improved:
        msg = (
            f"시뮬 배치 개선 ({evals}회 탐색{var_tag}{ret_tag}): "
            f"{init_stars}★(누수 {init_leaks}) → {final_res.stars}★(누수 {final_res.leaked_count}){time_tag}{spd_tag}"
        )
    else:
        msg = f"시뮬 배치 탐색 완료 ({evals}회): 현재 최선 {final_res.stars}★ · {final_res.bottleneck_summary_kr}"

    return PlacementOptimizationResult(
        placements=cur_best,
        sim_result=final_res,
        initial_stars=init_stars,
        initial_leaks=init_leaks,
        final_stars=final_res.stars,
        final_leaks=final_res.leaked_count,
        evals_used=evals,
        improved=improved,
        summary_kr=msg,
        initial_duration_sec=round(init_dur, 1),
        final_duration_sec=round(float(final_res.duration_sec), 1),
        speed_bonus=final_spd_bonus,
        total_score=final_total_sc,
        clear_variants_found=n_variants,
        retreat_policies=final_ret_pols,
        skill_timings=final_sk_timings,
        redeploy_targets=final_redep_targets,
    )
