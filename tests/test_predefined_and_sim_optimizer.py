"""Tests for official predefined story stage parsing and simulation-guided placement optimization."""

from __future__ import annotations

import os

import pytest

from src.ml.active_learner import ActiveLearningController
from src.sim.battle_sim import build_predefined_roster, simulate_stage_battle
from src.core.config import ARTIFACTS_DIR
from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.stage import StageRepository


def test_predefined_stage_parsing_main_01_02_and_pre_deployed_insts() -> None:
    repo = StageRepository()
    st12 = repo.load_stage("1-2")
    assert st12.is_predefined is True
    assert len(st12.predefined_units) == 8
    char_ids = {u.char_id for u in st12.predefined_units}
    assert char_ids == {
        "char_123_fang",
        "char_192_falco",
        "char_122_beagle",
        "char_235_jesica",
        "char_120_hibisc",
        "char_212_ansel",
        "char_121_lava",
        "char_210_stward",
    }
    assert all(u.phase == 0 and u.level == 10 and u.skill_slot == 1 and not u.pre_deployed for u in st12.predefined_units)

    # Exact predefined roster honors E0 Lv.10
    pre_r = build_predefined_roster(st12)
    assert pre_r is not None
    assert pre_r.restrict_to_owned is True
    assert pre_r.entries["char_123_fang"].phase == 0
    assert pre_r.entries["char_123_fang"].level == 10

    # Pre-deployed characterInsts parsed with top-down coordinates (6-17 = main_06-15)
    st617 = repo.load_stage("6-17")
    assert st617.is_predefined is True
    pre_dep = [u for u in st617.predefined_units if u.pre_deployed]
    assert len(pre_dep) >= 1
    for u in pre_dep:
        assert 0 <= u.row < st617.tiles.rows
        assert 0 <= u.col < st617.tiles.cols
        assert 0 <= u.direction <= 3


def test_predefined_stage_sim_optimizer_achieves_3_star_clear_on_1_2_and_tr_s_1() -> None:
    engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    repo = StageRepository()
    ctrl = ActiveLearningController(engine, repo)

    # 1-2 (확산): proven clearable with 8 fixed E0 Lv.10 operators -> optimizer must find 3★ layout!
    st12 = repo.load_stage("1-2")
    lvl12 = repo.load_level_json_for_stage("1-2")
    rec12 = ctrl.find_min_spec_squad(st12)
    assert rec12.is_predefined_stage is True
    assert len(rec12.members) == 8
    assert all(m.phase == 0 and m.level == 10 for m in rec12.members)
    assert rec12.sim_verified_stars == 3

    sim12 = simulate_stage_battle(
        st12,
        rec12.placements,
        level_json=lvl12,
        respect_input_order=True,
        retreat_policies=rec12.retreat_policies,
        skill_timings=rec12.skill_timings,
        redeploy_targets=rec12.redeploy_targets,
    )
    assert sim12.cleared is True
    assert sim12.stars == 3
    assert sim12.leaked_count == 0
    assert sim12.enemies_killed == sim12.total_enemies

    # TR-S-1: predefined tutorial with pre-deployed unit + hidden cards -> 3★ clear!
    st_tr1 = repo.load_stage("TR-S-1")
    rec_tr1 = ctrl.find_min_spec_squad(st_tr1)
    assert rec_tr1.is_predefined_stage is True
    assert rec_tr1.sim_verified_stars == 3


def test_predefined_stage_api_returns_fixed_squad_and_placements() -> None:
    from src.api.api_server import StonefishApiService

    svc = StonefishApiService()
    detail = svc.get_stage_detail("1-2")
    assert detail["is_predefined"] is True
    assert len(detail["predefined_squad"]) == 8
    by_cid = {u["char_id"]: u for u in detail["predefined_squad"]}
    assert by_cid["char_123_fang"]["phase"] == 0
    assert by_cid["char_123_fang"]["level"] == 10


def test_post_clear_alternative_search_and_clear_speed_bonus() -> None:
    from src.ml.active_learner import RecommendedSquadMember, recommend_tile_placements
    from src.sim.battle_sim import (
        compute_clear_speed_bonus,
        compute_default_deploy_order,
        compute_sim_total_score,
        optimize_placements_with_simulator,
    )

    engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    repo = StageRepository()
    st17 = repo.load_stage("1-7")
    lvl17 = repo.load_level_json_for_stage("1-7")

    picks = [
        ("이네스", 3, "뱅가드"),
        ("사리아", 3, "탱커"),
        ("무에나", 3, "근거리/딜러"),
        ("켈시", 3, "힐러/유지"),
        ("에이야퍄들라", 3, "원거리/마딜"),
        ("엑시아", 3, "대공/원딜"),
    ]
    members = [
        RecommendedSquadMember(
            loadout=engine.resolve_loadout(n, skill_slot=s)[1],
            phase=2,
            level=90,
            spec_cost=10.0,
            primary_gate_idx=0,
            primary_gate_name="화력",
            synergy_scale=1.0,
            role_tag=r,
        )
        for n, s, r in picks
    ]
    init_pl = compute_default_deploy_order(st17, recommend_tile_placements(st17, members), level_json=lvl17)
    opt = optimize_placements_with_simulator(st17, init_pl, level_json=lvl17, max_evals=24)

    # Even though initial layout already 3★ clears 1-7, optimizer MUST explore multiple alternative layouts!
    assert opt.initial_stars == 3
    assert opt.final_stars == 3
    assert opt.clear_variants_found >= 2
    assert opt.final_duration_sec <= opt.initial_duration_sec
    assert opt.speed_bonus > 0.0
    assert opt.total_score > 100.0

    # Strict monotonicity of clear-speed bonus: faster clear strictly scores higher
    fast_res = type(opt.sim_result)(**{**opt.sim_result.__dict__, "duration_sec": 120.0})
    slow_res = type(opt.sim_result)(**{**opt.sim_result.__dict__, "duration_sec": 170.0})
    assert compute_clear_speed_bonus(fast_res, 110.0) > compute_clear_speed_bonus(slow_res, 110.0)
    assert compute_sim_total_score(fast_res, 110.0) > compute_sim_total_score(slow_res, 110.0)


def test_summon_never_deploys_before_or_without_owner() -> None:
    from src.ml.active_learner import RecommendedSquadMember, TilePlacementHint, recommend_tile_placements
    from src.sim.battle_sim import compute_default_deploy_order, optimize_placements_with_simulator

    engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    repo = StageRepository()
    st = repo.load_stage("1-7")
    lvl = repo.load_level_json_for_stage("1-7")

    picks = [
        ("켈시", 3, "힐러"),
        ("씬", 2, "원거리/마딜"),
        ("빈스토크", 1, "뱅가드"),
    ]
    members = [
        RecommendedSquadMember(
            loadout=engine.resolve_loadout(n, skill_slot=s)[1],
            phase=2,
            level=80,
            spec_cost=8.0,
            primary_gate_idx=0,
            primary_gate_name="화력",
            synergy_scale=1.0,
            role_tag=r,
        )
        for n, s, r in picks
    ]
    raw_pl = recommend_tile_placements(st, members)
    ordered = compute_default_deploy_order(st, raw_pl, level_json=lvl)

    # 1) In compute_default_deploy_order, every token MUST come strictly AFTER its owner
    op_index_by_char = {h.loadout.operator.char_id: i for i, h in enumerate(ordered) if not h.is_token}
    for i, h in enumerate(ordered):
        if h.is_token:
            assert h.loadout.operator.char_id in op_index_by_char
            assert i > op_index_by_char[h.loadout.operator.char_id]

    # 2) Deliberately place tokens BEFORE owners & corrupt owner_rc -> simulator must still gate on owner!
    toks_first = [
        TilePlacementHint(
            **{**h.__dict__, "owner_rc": (99, 99)}
        )
        for h in raw_pl
        if h.is_token
    ] + [h for h in raw_pl if not h.is_token]
    res = simulate_stage_battle(st, toks_first, level_json=lvl, respect_input_order=True)
    tok_labels = {h.token_name for h in raw_pl if h.is_token and h.token_name}
    owner_by_tok_label = {
        h.token_name: f"{h.loadout.operator.name} S{h.loadout.skill_slot}"
        for h in raw_pl
        if h.is_token and h.token_name
    }
    for fr in res.frames:
        deployed_labels = {a.label for a in fr.allies}
        for a in fr.allies:
            if a.is_token and a.label in owner_by_tok_label:
                assert owner_by_tok_label[a.label] in deployed_labels
        # Next-deploy HUD must NEVER queue a token while its owner is not yet on the field
        if fr.next_deploy_label in tok_labels:
            assert owner_by_tok_label[fr.next_deploy_label] in deployed_labels

    # 3) Orphan tokens (owner absent from placements) must NEVER deploy!
    orphan_only = [h for h in raw_pl if h.is_token]
    res_orphan = simulate_stage_battle(st, orphan_only, level_json=lvl, respect_input_order=True)
    assert all(len(fr.allies) == 0 for fr in res_orphan.frames)
    assert all(fr.next_deploy_label == "" for fr in res_orphan.frames)

    # 4) Even after simulator placement optimization moves owners, token owner_rc stays valid
    opt = optimize_placements_with_simulator(st, ordered, level_json=lvl, max_evals=10)
    opt_ops = {h.loadout.operator.char_id: (h.row, h.col) for h in opt.placements if not h.is_token}
    for h in opt.placements:
        if h.is_token:
            assert h.owner_rc == opt_ops[h.loadout.operator.char_id]


def test_tr15_tactical_retreat_and_skill_timing_achieves_3_star_clear() -> None:
    """TR-15 (전략상 후퇴): optimizer must discover a verified 3★ clear using tactical retreats & skill timing."""
    engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    repo = StageRepository()
    ctrl = ActiveLearningController(engine, repo)

    st = repo.load_stage("TR-15")
    lvl = repo.load_level_json_for_stage("TR-15")
    assert st.is_predefined is True
    assert st.max_life_point == 1

    rec = ctrl.find_min_spec_squad(st)
    assert rec.is_predefined_stage is True
    assert len(rec.members) == 6
    assert rec.sim_verified_stars == 3

    sim = simulate_stage_battle(
        st,
        rec.placements,
        level_json=lvl,
        respect_input_order=True,
        retreat_policies=rec.retreat_policies,
        skill_timings=rec.skill_timings,
        redeploy_targets=rec.redeploy_targets,
    )
    assert sim.cleared is True
    assert sim.stars == 3
    assert sim.leaked_count == 0
    assert sim.ally_deaths == 0
    assert sim.enemies_killed == sim.total_enemies == 7
    assert sim.retreats >= 1
    assert any(ev.kind == "RETREAT" for ev in sim.events)


def test_phase2_redeploy_relocation_and_charger_dp_authenticity() -> None:
    """Fast-redeploy/retreated unit with a redeploy_target relocates across lanes; Charger S1 has authentic DP rules."""
    from src.ml.active_learner import create_manual_placement_hint
    from src.sim.battle_sim import _build_ally_unit
    from src.core.roster import UserRoster

    engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    repo = StageRepository()
    st = repo.load_stage("TR-15")
    lvl = repo.load_level_json_for_stage("TR-15")

    # 1) Authentic Charger Vanguard check: Plume S1 does NOT get fake passive skill DP, only on-kill DP + 100% retreat refund
    _, lo_plume = engine.resolve_loadout("플룸", skill_slot=1)
    h_plume = create_manual_placement_hint(st, lo_plume, 2, 6, 2)
    u_plume = _build_ally_unit(0, h_plume, st, build_predefined_roster(st))
    assert u_plume.dp_gen_amount == 0.0
    assert u_plume.dp_on_kill == 1.0
    assert u_plume.retreat_refund_ratio == 1.0

    # 2) Phase-2 cross-lane redeploy relocation: fast-redeploy Gravel fights Top Lane (2,6), retreats on lane clear,
    #    and redeploys onto Bottom Lane (4,4) to intercept bottom-lane waves!
    _, lo_gravel = engine.resolve_loadout("그라벨", skill_slot=2)
    _, lo_jessica = engine.resolve_loadout("제시카", skill_slot=1)
    _, lo_amiya = engine.resolve_loadout("아미야", skill_slot=1)
    h_top = create_manual_placement_hint(st, lo_gravel, 2, 6, 2)
    h_bot = create_manual_placement_hint(st, lo_gravel, 4, 4, 2)
    # Aim Jessica LEFT (dir=2) so she kills top lane early, letting Gravel retreat & redeploy to (4,4) in time!
    h_dps = create_manual_placement_hint(st, lo_jessica, 1, 4, 2)
    h_arts = create_manual_placement_hint(st, lo_amiya, 4, 6, 2)

    sim = simulate_stage_battle(
        st,
        [h_dps, h_top, h_arts],
        level_json=lvl,
        roster=UserRoster(),
        respect_input_order=True,
        retreat_policies={(2, 6): "lane_clear", (1, 4): "lane_clear"},
        redeploy_targets={(2, 6): h_bot},
    )
    ret_evs = [ev for ev in sim.events if ev.kind == "RETREAT" and "그라벨" in ev.actor]
    redep_evs = [ev for ev in sim.events if ev.kind == "REDEPLOY" and "그라벨" in ev.actor]
    assert sim.cleared is True
    assert sim.stars == 3
    assert len(ret_evs) >= 1
    assert len(redep_evs) >= 1
    assert any(ev.pos == (4, 4) and "이동 재배치" in ev.detail for ev in redep_evs)
    # Confirm 3D snapshot frames also render the relocated operator at its new tile (col=4, row=4)!
    assert any(
        any("그라벨" in al.label and (al.col, al.row) == (4, 4) for al in fr.allies)
        for fr in sim.frames
    )


def test_blocking_hitbox_offset_prevents_out_of_range_allies_from_hitting() -> None:
    """Blocked enemies stop at the blocker's hitbox edge (not tile center), excluding allies that only cover blocker's tile."""
    from src.ml.active_learner import create_manual_placement_hint
    from src.sim.battle_sim import BLOCK_STOP_OFFSET, _segment_circle_entry
    from src.core.roster import UserRoster

    # 1) Unit geometry verification: approach stops at -0.55; drop-in past center offsets to +0.55
    hit_in = _segment_circle_entry(4.0, 2.0, 5.0, 2.0, 5.0, 2.0)
    assert hit_in is not None
    assert abs(hit_in[1] - (5.0 - BLOCK_STOP_OFFSET)) < 1e-4
    assert abs(hit_in[2] - 2.0) < 1e-4

    hit_drop = _segment_circle_entry(5.2, 2.0, 5.3, 2.0, 5.0, 2.0)
    assert hit_drop is not None
    assert abs(hit_drop[1] - (5.0 + BLOCK_STOP_OFFSET)) < 1e-4

    # 2) Live battle sim verification on TR-15 Top Lane: (3,2) -> (4,2) -> (5,2) -> (6,2)
    engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    repo = StageRepository()
    st = repo.load_stage("TR-15")
    lvl = repo.load_level_json_for_stage("TR-15")
    pre_r = build_predefined_roster(st)

    # Beagle (0-tile range, base_cells={(2,5)} only) blocks on (row=2, col=5)
    # Use a non-predefined Sniper (Exusiai) so the hitbox-offset DPS delta is clean & unmistakable
    _, lo_beagle = engine.resolve_loadout("비글", skill_slot=1)
    _, lo_snip = engine.resolve_loadout("엑시아", skill_slot=1)
    h_beagle = create_manual_placement_hint(st, lo_beagle, 2, 5, 2, roster=pre_r)
    assert set(h_beagle.base_range_cells) == {(2, 5)}

    # Case A: Sniper on (row=1, col=5) facing RIGHT (dir=0): covers (2,5) ONLY, does NOT cover (2,4)!
    h_snip_right = create_manual_placement_hint(st, lo_snip, 1, 5, 0, roster=UserRoster())
    assert (2, 5) in h_snip_right.base_range_cells
    assert (2, 4) not in h_snip_right.base_range_cells

    # Case B: Same Sniper on (row=1, col=5) facing LEFT (dir=2): covers BOTH (2,5) AND (2,4)!
    h_snip_left = create_manual_placement_hint(st, lo_snip, 1, 5, 2, roster=UserRoster())
    assert (2, 4) in h_snip_left.base_range_cells

    sim_right = simulate_stage_battle(
        st,
        [h_beagle, h_snip_right],
        level_json=lvl,
        roster=UserRoster(),
        respect_input_order=True,
        retreat_policies={(2, 5): "keep", (1, 5): "keep"},
        snapshot_interval=0.40,
    )
    sim_left = simulate_stage_battle(
        st,
        [h_beagle, h_snip_left],
        level_json=lvl,
        roster=UserRoster(),
        respect_input_order=True,
        retreat_policies={(2, 5): "keep", (1, 5): "keep"},
        snapshot_interval=0.40,
    )

    # Verify blocked enemy physically halts at col ≈ 4.45 (< 4.50, outside tile (5,2)!)
    blocked_xs = [
        en.col
        for fr in sim_right.frames
        for en in fr.enemies
        if en.name == "부랑자" and abs(en.row - 2.0) < 0.15 and 4.30 <= en.col <= 4.60
    ]
    assert blocked_xs, "부랑자 should halt on Beagle's hitbox edge around col=4.45"
    assert all(x < 4.50 for x in blocked_xs)

    # Verify Beagle herself STILL kills enemies she blocks (0-tile melee always hits blocked targets!)
    # Note: Beagle is enforced to TR-15's authentic E0 Lv30 spec (so solo she kills >=1 before falling, while LEFT sniper kills more)
    assert sim_right.enemies_killed >= 1
    assert sim_left.enemies_killed > sim_right.enemies_killed

    # Facing LEFT (covering (2,4)) kills 부랑자 dramatically faster than facing RIGHT (missing (2,4))!
    def _vagrant_last_t(res) -> float:
        ts = [fr.time_sec for fr in res.frames if any(e.name == "부랑자" for e in fr.enemies)]
        return max(ts) if ts else 0.0

    t_right = _vagrant_last_t(sim_right)
    t_left = _vagrant_last_t(sim_left)
    assert t_right > t_left + 4.0, f"Expected RIGHT sniper (missing (2,4)) to not hit blocked 부랑자: right={t_right}, left={t_left}"


def test_predefined_exact_e0_level_trust_zero_and_skill_level_1_specs() -> None:
    """Predefined tutorial/story units must use exact phase/level/trust-0/skill-level-1 stats (not max trust or SL7)."""
    from src.ml.active_learner import create_manual_placement_hint
    from src.sim.battle_sim import _build_ally_unit

    engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    repo = StageRepository()
    st = repo.load_stage("TR-15")
    lvl = repo.load_level_json_for_stage("TR-15")
    pre_r = build_predefined_roster(st)
    assert pre_r is not None

    # Verify exact E0 Lv.30 Trust 0% Skill Lv.1 specs for Plume, Jessica, Amiya, Beagle
    _, lo_plume = engine.resolve_loadout("플룸", skill_slot=1)
    _, lo_jessica = engine.resolve_loadout("제시카", skill_slot=1)
    _, lo_amiya = engine.resolve_loadout("아미야", skill_slot=1)
    _, lo_beagle = engine.resolve_loadout("비글", skill_slot=1)

    h_p = create_manual_placement_hint(st, lo_plume, 2, 6, 2, roster=pre_r)
    h_j = create_manual_placement_hint(st, lo_jessica, 1, 4, 0, roster=pre_r)
    h_a = create_manual_placement_hint(st, lo_amiya, 5, 3, 0, roster=pre_r)
    h_b = create_manual_placement_hint(st, lo_beagle, 5, 5, 0, roster=pre_r)

    u_p = _build_ally_unit(0, h_p, st, pre_r)
    u_j = _build_ally_unit(1, h_j, st, pre_r)
    u_a = _build_ally_unit(2, h_a, st, pre_r)
    u_b = _build_ally_unit(3, h_b, st, pre_r)

    # Exact E0 Lv.30 Trust 0% base stats & costs
    assert abs(u_p.base_atk - 306.3) < 1.0 and u_p.deploy_cost == 8.0 and u_p.sp_cost == 55.0
    assert abs(u_j.base_atk - 234.8) < 1.0 and u_j.deploy_cost == 10.0 and u_j.sp_cost == 5.0
    assert abs(u_j.active_atk - 234.8 * 1.7) < 2.0 and h_j.base_range_id == "3-1"
    assert abs(u_a.max_hp - 852.3) < 1.5 and abs(u_a.base_atk - 343.5) < 1.0 and u_a.deploy_cost == 18.0 and h_a.base_range_id == "3-6"
    assert abs(u_b.base_def - 331.2) < 1.0 and u_b.deploy_cost == 16.0 and u_b.sp_cost == 50.0

    # Authentic in-game behavior: unhealed E0 Lv.30 Plume + Jessica cannot kill the 3rd top-lane enemy (부랑자) before Plume dies!
    sim_pj = simulate_stage_battle(st, [h_j, h_p], level_json=lvl, roster=pre_r, respect_input_order=True)
    assert sim_pj.ally_deaths >= 1
    assert any(ev.kind == "ALLY_DOWN" and "플룸" in ev.actor for ev in sim_pj.events)


def test_per_operator_redeploy_cooldowns_talents_and_hud_countdown() -> None:
    """Verify exact per-operator respawn cooldowns, talent/squad-aura modifiers, strict wait gating & HUD telemetry."""
    from src.ml.active_learner import create_manual_placement_hint
    from src.sim.battle_sim import _build_ally_unit
    from src.core.roster import UserRoster

    engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    repo = StageRepository()
    st = repo.load_stage("TR-15")
    lvl = repo.load_level_json_for_stage("TR-15")
    max_r = UserRoster()

    # 1) Exact per-operator & talent-modified respawn times
    _, lo_gravel = engine.resolve_loadout("그라벨", skill_slot=2)
    _, lo_plume = engine.resolve_loadout("플룸", skill_slot=1)
    _, lo_skadi = engine.resolve_loadout("스카디", skill_slot=2)
    _, lo_yato = engine.resolve_loadout("야토", skill_slot=0)
    _, lo_sa = engine.resolve_loadout("실버애쉬", skill_slot=3)

    u_gravel = _build_ally_unit(0, create_manual_placement_hint(st, lo_gravel, 2, 6, 2), st, max_r)
    u_plume = _build_ally_unit(1, create_manual_placement_hint(st, lo_plume, 2, 5, 2), st, max_r)
    u_skadi = _build_ally_unit(2, create_manual_placement_hint(st, lo_skadi, 2, 4, 2), st, max_r)
    u_yato = _build_ally_unit(3, create_manual_placement_hint(st, lo_yato, 2, 3, 2), st, max_r)
    u_sa = _build_ally_unit(4, create_manual_placement_hint(st, lo_sa, 4, 4, 2), st, max_r)

    assert u_gravel.respawn_time == 18.0
    assert u_plume.respawn_time == 70.0
    assert u_skadi.respawn_time == 60.0  # 70 - 10s talent
    assert u_yato.respawn_time == 40.0   # 70 - 30s talent
    assert 0.85 <= u_sa.squad_respawn_mult <= 0.92  # SilverAsh T2 squad-wide -10%/-12%

    # 2) Strict redeploy cooldown enforcement + SilverAsh squad-wide reduction + live SimFrameSnapshot.cooldowns
    _, lo_exu = engine.resolve_loadout("엑시아", skill_slot=1)
    _, lo_amiya = engine.resolve_loadout("아미야", skill_slot=1)
    h_dps = create_manual_placement_hint(st, lo_exu, 1, 4, 2)
    h_top = create_manual_placement_hint(st, lo_gravel, 2, 6, 2)
    h_bot = create_manual_placement_hint(st, lo_gravel, 4, 4, 2)
    h_arts = create_manual_placement_hint(st, lo_amiya, 4, 6, 2)

    # Without SilverAsh: Gravel waits full 18.0s between RETREAT and REDEPLOY
    sim_base = simulate_stage_battle(
        st,
        [h_dps, h_top, h_arts],
        level_json=lvl,
        roster=max_r,
        respect_input_order=True,
        retreat_policies={(2, 6): "lane_clear", (1, 4): "lane_clear"},
        redeploy_targets={(2, 6): h_bot},
    )
    ret_b = next(ev for ev in sim_base.events if ev.kind == "RETREAT" and "그라벨" in ev.actor)
    redep_b = next(ev for ev in sim_base.events if ev.kind == "REDEPLOY" and "그라벨" in ev.actor)
    gap_base = redep_b.time_sec - ret_b.time_sec
    assert gap_base >= 17.9, f"Gravel redeployed too early: {gap_base:.1f}s < 18.0s"
    assert any(
        any("그라벨" in lbl and sec > 0.0 for lbl, sec in fr.cooldowns)
        for fr in sim_base.frames
        if ret_b.time_sec < fr.time_sec < redep_b.time_sec
    )

    # With SilverAsh in squad (even placed later!): Gravel's cooldown shrinks by SilverAsh's squad passive (~15.8s)!
    h_sa = create_manual_placement_hint(st, lo_sa, 5, 5, 2)
    sim_sa = simulate_stage_battle(
        st,
        [h_dps, h_top, h_arts, h_sa],
        level_json=lvl,
        roster=max_r,
        respect_input_order=True,
        retreat_policies={(2, 6): "lane_clear", (1, 4): "lane_clear"},
        redeploy_targets={(2, 6): h_bot},
    )
    ret_s = next(ev for ev in sim_sa.events if ev.kind == "RETREAT" and "그라벨" in ev.actor)
    redep_s = next(ev for ev in sim_sa.events if ev.kind == "REDEPLOY" and "그라벨" in ev.actor)
    gap_sa = redep_s.time_sec - ret_s.time_sec
    assert 15.0 <= gap_sa < gap_base - 1.5, f"Expected SilverAsh T2 to reduce Gravel cooldown: base={gap_base:.1f}s vs sa={gap_sa:.1f}s"


def test_predefined_stage_exact_specs_and_tr15_plume_benchmark() -> None:
    """Verify fixed-squad exact specs (E0/E1/Lv/skillLv/no-skill/trust/pot/module/talents) & TR-15 Plume benchmark."""
    from src.ml.active_learner import create_manual_placement_hint
    from src.sim.battle_sim import _build_ally_unit, apply_predefined_roster_overlay, build_predefined_roster
    from src.core.roster import RosterEntry, UserRoster

    engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    repo = StageRepository()
    lo_by_cs = {(lo.operator.char_id, lo.skill_slot): lo for lo in engine.bundle.loadouts}
    lo_by_c = {}
    for lo in engine.bundle.loadouts:
        lo_by_c.setdefault(lo.operator.char_id, lo)

    # 1) TR-15 Plume benchmark: even when caller passes a MAXED UserRoster(), Plume is locked to E0 Lv30 (ATK 306, DP 8)
    #    and CANNOT kill Enemy #1 (병사, 1650 HP, 100 DEF, t=3s) before Enemy #2 (병사, t=7s) slips past on ANY top-lane tile!
    st_tr15 = repo.load_stage("TR-15")
    lvl_tr15 = repo.load_level_json_for_stage("TR-15")
    _, lo_pl = engine.resolve_loadout("플룸", skill_slot=1)
    max_user_roster = UserRoster(default_max_level=True)
    ov_tr15 = apply_predefined_roster_overlay(st_tr15, max_user_roster)
    u_pl = _build_ally_unit(0, create_manual_placement_hint(st_tr15, lo_pl, 1, 2, 2, roster=ov_tr15), st_tr15, ov_tr15)
    assert u_pl.base_atk == 306.0
    assert u_pl.deploy_cost == 8.0
    assert u_pl.sp_cost == 55.0

    for (r, c, d) in [(1, 1, 2), (1, 2, 2), (1, 3, 2), (2, 3, 3), (2, 4, 2), (2, 5, 2), (2, 6, 2)]:
        if st_tr15.tile_grid[r][c].buildable_type != "MELEE":
            continue
        h_pl = create_manual_placement_hint(st_tr15, lo_pl, r, c, d, roster=max_user_roster)
        res = simulate_stage_battle(st_tr15, [h_pl], level_json=lvl_tr15, roster=max_user_roster, respect_input_order=True)
        leaks = [(e.time_sec, e.actor) for e in res.events if e.kind == "LEAK"]
        assert any(t < 30.0 and act == "병사" for t, act in leaks), (
            f"TR-15 Plume E0 Lv30 should NOT solo-kill Enemy #1 before Enemy #2 passes at ({r},{c}); leaks={leaks}"
        )

    # 2) TR-1 code resolution (tr_01, not lt_tr01) + TR-5 skillIndex=-1 (no skill) & hidden Durin (E0 Lv10)
    st_tr1 = repo.load_stage("TR-1")
    assert st_tr1.stage_id == "tr_01"
    st_tr5 = repo.load_stage("TR-5")
    ov_tr5 = build_predefined_roster(st_tr5)
    assert ov_tr5 is not None and len(ov_tr5.entries) == 4
    mc5 = next(c for row in st_tr5.tile_grid for c in row if c.buildable_type == "MELEE")
    rc5 = next(c for row in st_tr5.tile_grid for c in row if c.buildable_type == "RANGED")
    _, lo_kroos = engine.resolve_loadout("크루스", skill_slot=1)
    u_kroos = _build_ally_unit(0, create_manual_placement_hint(st_tr5, lo_kroos, rc5.row, rc5.col, 0, roster=ov_tr5), st_tr5, ov_tr5)
    assert u_kroos.sp_cost == 0.0 and u_kroos.is_power_strike is False and u_kroos.label == "크루스"
    _, lo_durin = engine.resolve_loadout("두린", skill_slot=0)
    u_durin = _build_ally_unit(1, create_manual_placement_hint(st_tr5, lo_durin, rc5.row, rc5.col, 0, roster=ov_tr5), st_tr5, ov_tr5)
    assert u_durin.max_hp < 750.0 and u_durin.base_atk < 290.0  # E0 Lv10, NOT E0 Lv30 MAX (952/370)!

    # 3) Trust (favorPoint), PotentialRank, Module (uniEquipIds), and Gavial S1 HoT fix
    st_67 = repo.load_stage("6-7")
    ov_67 = build_predefined_roster(st_67)
    assert ov_67 is not None
    assert ov_67.entries["char_002_amiya"].favor_percent == 50
    mc67 = next(c for row in st_67.tile_grid for c in row if c.buildable_type == "MELEE")
    rc67 = next(c for row in st_67.tile_grid for c in row if c.buildable_type == "RANGED")
    u_ami = _build_ally_unit(0, create_manual_placement_hint(st_67, lo_by_cs[("char_002_amiya", 3)], rc67.row, rc67.col, 0, roster=ov_67), st_67, ov_67)
    assert u_ami.deploy_cost == 19.0  # Pot 4 -> -1 DP!
    u_gav = _build_ally_unit(1, create_manual_placement_hint(st_67, lo_by_cs[("char_187_ccheal", 1)], rc67.row, rc67.col, 0, roster=ov_67), st_67, ov_67)
    assert u_gav.active_atk >= u_gav.base_atk  # Gavial S1 HoT does NOT halve heal!

    st_tr19 = repo.load_stage("TR-19")
    ov_19 = build_predefined_roster(st_tr19)
    assert ov_19 is not None and ov_19.entries["char_208_melan"].favor_percent == 100
    mc19 = next(c for row in st_tr19.tile_grid for c in row if c.buildable_type == "MELEE")
    u_mel = _build_ally_unit(0, create_manual_placement_hint(st_tr19, lo_by_cs[("char_208_melan", 1)], mc19.row, mc19.col, 0, roster=ov_19), st_tr19, ov_19)
    assert u_mel.deploy_cost == 13.0 and u_mel.base_atk >= 820.0  # E1 Lv55 + 100% trust + Pot 6!

    st_tr21 = repo.load_stage("TR-21")
    ov_21 = build_predefined_roster(st_tr21)
    assert ov_21 is not None and ov_21.entries["char_128_plosis"].equip_level == 1
    rc21 = next(c for row in st_tr21.tile_grid for c in row if c.buildable_type == "RANGED")
    u_plo = _build_ally_unit(0, create_manual_placement_hint(st_tr21, lo_by_cs[("char_128_plosis", 2)], rc21.row, rc21.col, 0, roster=ov_21), st_tr21, ov_21)
    assert u_plo.max_hp >= 1540.0 and u_plo.base_atk >= 365.0  # Includes uniequip_002_plosis Lv1 (+60 HP, +30 ATK)

    # 4) Event fixed-squad stages (SE-S-1, TW-S-1) & normal stage story guest overlay (14-20 Logos Module Lv3)
    st_se1 = repo.load_stage("SE-S-1")
    assert st_se1.is_predefined is True
    ov_se1 = apply_predefined_roster_overlay(st_se1, max_user_roster)
    assert ov_se1 is not None and ov_se1.entries["char_328_cammou"].phase == 1 and ov_se1.entries["char_328_cammou"].level == 60

    st_1420 = repo.load_stage("14-20")
    assert st_1420.is_predefined is False
    ov_1420 = apply_predefined_roster_overlay(st_1420, max_user_roster)
    assert ov_1420 is not None and ov_1420.entries["char_4133_logos"].equip_level == 3
    rc14 = next(c for row in st_1420.tile_grid for c in row if c.buildable_type == "RANGED")
    u_log = _build_ally_unit(0, create_manual_placement_hint(st_1420, lo_by_cs[("char_4133_logos", 3)], rc14.row, rc14.col, 0, roster=ov_1420), st_1420, ov_1420)
    assert u_log.max_hp == 1833.0 and u_log.base_atk == 783.0  # E2 Lv90 + 50% trust + Module Lv3!

    # 5) Phase-exact talents: E1 Ptilopsis gives +0.15 SP/s (NOT E2's +0.30 SP/s!)
    e1_plo_r = UserRoster(entries={"char_128_plosis": RosterEntry(char_id="char_128_plosis", phase=1, level=50, favor_percent=0)})
    u_plo_e1 = _build_ally_unit(0, create_manual_placement_hint(st_tr21, lo_by_cs[("char_128_plosis", 2)], rc21.row, rc21.col, 0, roster=e1_plo_r), st_tr21, e1_plo_r)
    assert abs(u_plo_e1.sp_aura_bonus - 0.15) < 1e-4


def test_full_deploy_ai_recommendation_utilizes_stage_limit_and_clears_3_star() -> None:
    """Default AI recommendation builds a 12-operator squad, respects live deploy cap, & verifies 3★ clear."""
    engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    repo = StageRepository()
    ctrl = ActiveLearningController(engine, repo)

    # 1) Comfortable full 12-op squad (new default preset) clears 4-8 with 3★ & strictly obeys live character_limit!
    st48 = repo.load_stage("4-8")
    lvl48 = repo.load_level_json_for_stage("4-8")
    rec48 = ctrl.find_min_spec_squad(
        st48,
        target_prob=0.88,
        cost_mode="comfort_full",
        mc_samples=4,
        fill_deploy_limit=True,
    )
    assert len(rec48.members) == 12
    roles_48 = {m.role_tag for m in rec48.members}
    assert {"뱅가드", "탱커", "힐러"}.issubset(roles_48)
    assert rec48.sim_verified_stars == 3
    sim48 = simulate_stage_battle(
        st48,
        rec48.placements,
        level_json=lvl48,
        respect_input_order=True,
        retreat_policies=rec48.retreat_policies,
        skill_timings=rec48.skill_timings,
        redeploy_targets=rec48.redeploy_targets,
    )
    assert sim48.stars == 3 and sim48.leaked_count == 0
    assert max(fr.deploy_used for fr in sim48.frames) <= st48.character_limit

    # 2) Budget full-deploy (`pure_spec`, `fill_deploy_limit=True`) also builds a 12-op squad!
    st17 = repo.load_stage("1-7")
    rec17_full = ctrl.find_min_spec_squad(
        st17, target_prob=0.72, cost_mode="pure_spec", mc_samples=4, fill_deploy_limit=True
    )
    assert len(rec17_full.members) == 12
    assert rec17_full.sim_verified_stars == 3

    # 3) Explicit minimal-count challenge (`fill_deploy_limit=False`) stays compact
    rec17_min = ctrl.find_min_spec_squad(
        st17, target_prob=0.60, cost_mode="pure_spec", mc_samples=4, fill_deploy_limit=False, verify_with_sim=False
    )
    assert len(rec17_min.members) < len(rec17_full.members)

    # 4) Token-preserving rebuild & live deploy cap hold cleanly on 7-18 (Patriot) with 12-op squad!
    st718 = repo.load_stage("7-18")
    lvl718 = repo.load_level_json_for_stage("7-18")
    rec718 = ctrl.find_min_spec_squad(
        st718, target_prob=0.88, cost_mode="comfort_full", mc_samples=4, fill_deploy_limit=True
    )
    assert len(rec718.members) == 12
    assert rec718.sim_verified_stars == 3
    sim718 = simulate_stage_battle(
        st718,
        rec718.placements,
        level_json=lvl718,
        respect_input_order=True,
        retreat_policies=rec718.retreat_policies,
        skill_timings=rec718.skill_timings,
        redeploy_targets=rec718.redeploy_targets,
    )
    assert max(fr.deploy_used for fr in sim718.frames) <= st718.character_limit
    assert sim718.stars == 3


def test_dynamic_multi_tile_redeploy_and_least_needed_deploy_cap_retreat() -> None:
    """Verify (1) dynamic multi-tile redeployment onto a new lane & (2) retreating least-needed unit when deploy cap is full."""
    from src.ml.active_learner import create_manual_placement_hint
    from src.sim.battle_sim import SimRoute, SimRouteStep, SimSpawnEvent, SimWaveSpec, StageBattleSchedule
    from src.sim.stage import StageEnemyEntry

    engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    repo = StageRepository()
    st_base = repo.load_stage("1-7")

    melee_cells = [c for row in st_base.tile_grid for c in row if c.buildable_type == "MELEE"]
    # Pick two melee tiles on DIFFERENT rows (two distinct lanes!)
    top_cell = min(melee_cells, key=lambda c: (c.row, c.col))
    bot_cell = max(melee_cells, key=lambda c: (c.row, -c.col))
    assert top_cell.row != bot_cell.row

    rt_top = SimRoute(
        motion_mode="WALK",
        steps=(
            SimRouteStep(col=max(0.0, float(top_cell.col) - 2.0), row=float(top_cell.row)),
            SimRouteStep(col=float(top_cell.col), row=float(top_cell.row)),
            SimRouteStep(col=min(float(st_base.tiles.cols - 1), float(top_cell.col) + 2.0), row=float(top_cell.row)),
        ),
    )
    rt_bot = SimRoute(
        motion_mode="WALK",
        steps=(
            SimRouteStep(col=max(0.0, float(bot_cell.col) - 2.0), row=float(bot_cell.row)),
            SimRouteStep(col=float(bot_cell.col), row=float(bot_cell.row)),
            SimRouteStep(col=min(float(st_base.tiles.cols - 1), float(bot_cell.col) + 2.0), row=float(bot_cell.row)),
        ),
    )

    # 1) Dynamic Multi-Tile Redeployment:
    # Texas Alt (Fast-Redeploy) starts on top_cell to kill Enemy #1, auto-retreats after skill,
    # then Enemy #2 arrives on bot_cell (different row!) -> Texas Alt MUST dynamically redeploy onto bot lane & clear!
    _, lo_tex = engine.resolve_loadout("텍사스 디 오메르토사", skill_slot=3)
    h_tex_top = create_manual_placement_hint(st_base, lo_tex, top_cell.row, top_cell.col, 0)
    en_lane = StageEnemyEntry(
        enemy_id="t_lane", name="테스트 라인적", max_hp=2500.0, atk=120.0,
        defense=100.0, magic_resistance=0.0, move_speed=0.45, base_attack_time=2.0,
    )
    sched_dyn = StageBattleSchedule(
        routes={0: rt_top, 1: rt_bot},
        spawns=[
            SimSpawnEvent(1.0, en_lane, 0, 0, 1.0),
            SimSpawnEvent(38.0, en_lane, 1, 0, 38.0),
        ],
        waves=(SimWaveSpec(0),),
    )
    res_dyn = simulate_stage_battle(st_base, [h_tex_top], _schedule=sched_dyn, respect_input_order=True)
    assert res_dyn.cleared is True and res_dyn.enemies_killed == 2
    redep_evs = [ev for ev in res_dyn.events if ev.kind == "REDEPLOY"]
    assert redep_evs, "Expected a dynamic REDEPLOY event for Enemy #2 on bottom lane"
    assert any(ev.pos != (top_cell.col, top_cell.row) for ev in redep_evs), (
        f"Expected redeploy onto a DIFFERENT tile from {(top_cell.col, top_cell.row)}, got {redep_evs}"
    )

    # 2) Least-Needed Retreat on Full Deploy Cap:
    # Stage character_limit = 2. Deploy:
    #   #1 Hoshiguma on top_cell (actively blocking a tough 15,000 HP enemy!)
    #   #2 Fang (Vanguard) on bot_cell (completely idle, 0 enemies on bot lane!)
    #   #3 SilverAsh queued to deploy onto top lane -> deploy cap (2/2) is FULL!
    # Simulator MUST retreat Fang (least needed), keep Hoshiguma blocking, and deploy SilverAsh!
    st_cap2 = st_base.model_copy(update={"character_limit": 2, "initial_cost": 40})
    _, lo_hosh = engine.resolve_loadout("호시구마", skill_slot=2)
    _, lo_fang = engine.resolve_loadout("팽", skill_slot=1)
    _, lo_sa = engine.resolve_loadout("실버애쉬", skill_slot=3)
    sa_cell = next(
        c for c in melee_cells
        if (c.row, c.col) not in {(top_cell.row, top_cell.col), (bot_cell.row, bot_cell.col)}
        and abs(c.row - top_cell.row) + abs(c.col - top_cell.col) <= 2
    )
    h_hosh = create_manual_placement_hint(st_cap2, lo_hosh, top_cell.row, top_cell.col, 0)
    h_fang = create_manual_placement_hint(st_cap2, lo_fang, bot_cell.row, bot_cell.col, 0)
    h_sa = create_manual_placement_hint(st_cap2, lo_sa, sa_cell.row, sa_cell.col, 0)

    tough_en = StageEnemyEntry(
        enemy_id="t_tough", name="테스트 중장적", max_hp=15000.0, atk=200.0,
        defense=300.0, magic_resistance=0.0, move_speed=0.5, base_attack_time=2.0,
    )
    sched_cap2 = StageBattleSchedule(
        routes={0: rt_top, 1: rt_bot},
        spawns=[
            SimSpawnEvent(1.0, tough_en, 0, 0, 1.0),
            # Put a late dummy on bot_lane at t=120s so Fang's lane is NOT finished yet -> tests necessity scoring directly!
            SimSpawnEvent(120.0, en_lane, 1, 0, 120.0),
        ],
        waves=(SimWaveSpec(0),),
    )
    res_cap2 = simulate_stage_battle(
        st_cap2, [h_hosh, h_fang, h_sa], _schedule=sched_cap2, respect_input_order=True
    )
    assert max(fr.deploy_used for fr in res_cap2.frames) <= 2
    retreat_evs = [ev for ev in res_cap2.events if ev.kind == "RETREAT"]
    deploy_evs = [ev for ev in res_cap2.events if ev.kind == "DEPLOY"]
    assert retreat_evs and "팽" in retreat_evs[0].actor, (
        f"Expected idle Fang to be retreated FIRST while Hoshiguma blocks, got {[(e.time_sec, e.actor, e.detail) for e in retreat_evs]}"
    )
    sa_dep = next((ev for ev in deploy_evs if "실버애쉬" in ev.actor), None)
    assert sa_dep is not None, f"Expected SilverAsh to deploy after Fang retreated, got {[e.actor for e in deploy_evs]}"
    assert sa_dep.time_sec >= retreat_evs[0].time_sec
    # Busy blocker Hoshiguma must NOT be retreated before SilverAsh enters!
    assert not any("호시구마" in ev.actor and ev.time_sec <= sa_dep.time_sec for ev in retreat_evs)



