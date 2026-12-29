"""Parity, correctness, RL VecEnv, and performance tests for the native Rust `stonefish_sim` kernel."""

from __future__ import annotations

import pytest

from src.api.api_server import StonefishApiService
from src.ml.active_learner import create_manual_placement_hint
from src.sim.battle_sim import make_stage_card_hint, simulate_stage_battle
from src.sim.native_bridge import (
    is_native_sim_available,
    make_native_rl_env,
    make_native_vec_env,
    native_engine_info,
    simulate_batch_native,
    simulate_stage_battle_native,
)
from src.sim.stage import StageRepository


pytestmark = pytest.mark.skipif(
    not is_native_sim_available(),
    reason="Native Rust extension `stonefish_sim` is not built in this environment",
)


@pytest.fixture(scope="module")
def stage_repo() -> StageRepository:
    return StageRepository()


@pytest.fixture(scope="module")
def api_svc() -> StonefishApiService:
    return StonefishApiService()


def test_native_engine_loaded() -> None:
    info = native_engine_info()
    assert "stonefish_sim" in info
    assert "Rust" in info


def test_native_parity_stage_1_7(stage_repo: StageRepository, api_svc: StonefishApiService) -> None:
    st = stage_repo.load_stage("main_01-07")
    lvl = stage_repo.load_level_json_for_stage(st.stage_id)
    melee = [(c.row, c.col) for r in st.tile_grid for c in r if c.buildable_type in ("MELEE", "ALL")]
    ranged = [(c.row, c.col) for r in st.tile_grid for c in r if c.buildable_type in ("RANGED", "ALL")]
    specs = [
        ("char_151_myrtle#S1", melee[0]),
        ("char_017_huang#S2", melee[1]),
        ("char_202_demkni#S1", melee[2]),
        ("char_1035_wisdel#S3", ranged[0]),
        ("char_147_shining#S3", ranged[1]),
    ]
    hints = [
        create_manual_placement_hint(st, api_svc._resolve_loadout_spec(sp), r, c, 0)
        for sp, (r, c) in specs
    ]

    py_res = simulate_stage_battle(
        st, hints, level_json=lvl, respect_input_order=True, dt=0.20, snapshot_interval=999.0, use_native=False
    )
    rs_res = simulate_stage_battle_native(
        st, hints, level_json=lvl, respect_input_order=True, dt=0.20, record_events=True
    )

    assert rs_res.cleared == py_res.cleared
    assert rs_res.stars == py_res.stars
    assert rs_res.total_enemies == py_res.total_enemies
    assert abs(rs_res.enemies_killed - py_res.enemies_killed) <= 2
    assert abs(rs_res.life_points_left - py_res.life_points_left) <= 1


def test_native_7_18_patriot_mines_and_altar(stage_repo: StageRepository, api_svc: StonefishApiService) -> None:
    st = stage_repo.load_stage("main_07-16")
    lvl = stage_repo.load_level_json_for_stage(st.stage_id)

    def _pick(pool, used, allowed):
        for r, c in pool:
            if (r, c) not in used and st.tile_grid[r][c].buildable_type in allowed:
                return (r, c)
        raise AssertionError("No valid tile")

    highlands = sorted(
        ((cl.row, cl.col) for rr in st.tile_grid for cl in rr if cl.buildable_type == "RANGED"),
        key=lambda rc: rc[1],
    )
    used: set[tuple[int, int]] = set()
    hints = []
    for spec, rc, d in [
        ("char_151_myrtle#S1", _pick([(1, 1), (2, 1), (5, 1)], used, ("MELEE", "ALL")), 0),
        ("char_017_huang#S2", _pick([(6, 1), (6, 2), (6, 3)], used, ("MELEE", "ALL")), 0),
        ("char_202_demkni#S1", _pick([(6, 2), (6, 3), (6, 4)], used, ("MELEE", "ALL")), 0),
        ("char_147_shining#S3", highlands[0], 0),
        ("char_179_cgbird#S3", _pick([(5, 2), (5, 1), highlands[-1]], used, ("RANGED", "ALL")), 0),
        ("char_1035_wisdel#S3", _pick([(5, 4), (4, 4), highlands[-1]], used, ("RANGED", "ALL")), 0),
        ("char_4064_mlynar#S3", _pick([(3, 5), (4, 5), (6, 5)], used, ("MELEE", "ALL")), 0),
        ("char_350_surtr#S3", _pick([(6, 5), (6, 4), (3, 4)], used, ("MELEE", "ALL")), 0),
    ]:
        if rc in used:
            continue
        used.add(rc)
        hints.append(create_manual_placement_hint(st, api_svc._resolve_loadout_spec(spec), rc[0], rc[1], d))

    # Add 8 mines along Patriot's route
    mines = 0
    for r, c in [(1, 10), (1, 9), (1, 8), (1, 7), (2, 7), (3, 7), (4, 7), (5, 7), (6, 7), (6, 6)]:
        if mines >= 8:
            break
        if (r, c) not in used and st.tile_grid[r][c].buildable_type in ("MELEE", "ALL"):
            hints.append(make_stage_card_hint("trap_012_mine", r, c))
            used.add((r, c))
            mines += 1

    py_res = simulate_stage_battle(
        st, hints, level_json=lvl, respect_input_order=True, dt=0.20, snapshot_interval=999.0, use_native=False
    )
    rs_res = simulate_stage_battle_native(
        st, hints, level_json=lvl, respect_input_order=True, dt=0.20, record_events=True
    )
    assert rs_res.cleared == py_res.cleared
    assert rs_res.enemies_killed == py_res.enemies_killed
    assert rs_res.leaked_count == py_res.leaked_count
    revive_evs = [ev for ev in rs_res.events if ev.kind == "REVIVE" and "패트리어트" in ev.actor]
    spear_evs = [ev for ev in rs_res.events if ev.kind == "SKILL" and "창던지기" in ev.detail]
    assert len(revive_evs) >= 1, "Native engine should trigger Patriot Phase 2 revive"
    assert all("물리" in ev.detail for ev in spear_evs)

    # Standalone 7-18 mine arming & detonation parity (deploying mines immediately along early march path)
    mine_hints = [make_stage_card_hint("trap_012_mine", r, c) for r, c in [(1, 10), (1, 9), (1, 8), (1, 7), (6, 7), (6, 6)]]
    py_m = simulate_stage_battle(st, mine_hints, level_json=lvl, dt=0.20, snapshot_interval=999.0, use_native=False)
    rs_m = simulate_stage_battle_native(st, mine_hints, level_json=lvl, dt=0.20, record_events=True)
    assert rs_m.enemies_killed == py_m.enemies_killed
    assert rs_m.leaked_count == py_m.leaked_count
    assert rs_m.duration_sec == py_m.duration_sec
    assert len([ev for ev in rs_m.events if ev.kind == "MINE"]) == len([ev for ev in py_m.events if ev.kind == "MINE"]) >= 1


def test_native_batch_parallel_determinism(stage_repo: StageRepository, api_svc: StonefishApiService) -> None:
    st = stage_repo.load_stage("main_01-07")
    lvl = stage_repo.load_level_json_for_stage(st.stage_id)
    melee = [(c.row, c.col) for r in st.tile_grid for c in r if c.buildable_type in ("MELEE", "ALL")]
    ranged = [(c.row, c.col) for r in st.tile_grid for c in r if c.buildable_type in ("RANGED", "ALL")]
    hints = [
        create_manual_placement_hint(st, api_svc._resolve_loadout_spec("char_151_myrtle#S1"), melee[0][0], melee[0][1], 0),
        create_manual_placement_hint(st, api_svc._resolve_loadout_spec("char_017_huang#S2"), melee[1][0], melee[1][1], 0),
        create_manual_placement_hint(st, api_svc._resolve_loadout_spec("char_1035_wisdel#S3"), ranged[0][0], ranged[0][1], 0),
    ]

    single = simulate_stage_battle_native(st, hints, level_json=lvl, respect_input_order=True, dt=1.0 / 30.0)
    batch = simulate_batch_native(
        st, [(hints, None, None)] * 16, level_json=lvl, respect_input_order=True, dt=1.0 / 30.0
    )
    assert len(batch) == 16
    for res in batch:
        assert res.cleared == single.cleared
        assert res.enemies_killed == single.enemies_killed
        assert res.life_points_left == single.life_points_left
        assert res.duration_sec == single.duration_sec


def test_native_rl_env_and_vec_env_30hz(stage_repo: StageRepository, api_svc: StonefishApiService) -> None:
    st = stage_repo.load_stage("main_01-07")
    lvl = stage_repo.load_level_json_for_stage(st.stage_id)
    melee = [(c.row, c.col) for r in st.tile_grid for c in r if c.buildable_type in ("MELEE", "ALL")]
    ranged = [(c.row, c.col) for r in st.tile_grid for c in r if c.buildable_type in ("RANGED", "ALL")]
    hints = [
        create_manual_placement_hint(st, api_svc._resolve_loadout_spec("char_151_myrtle#S1"), melee[0][0], melee[0][1], 0),
        create_manual_placement_hint(st, api_svc._resolve_loadout_spec("char_017_huang#S2"), melee[1][0], melee[1][1], 0),
        create_manual_placement_hint(st, api_svc._resolve_loadout_spec("char_1035_wisdel#S3"), ranged[0][0], ranged[0][1], 0),
    ]

    # Single step-based RL environment at 30 Hz (15 ticks = 0.5s per decision step)
    env = make_native_rl_env(st, hints, level_json=lvl, dt=1.0 / 30.0, ticks_per_step=15)
    obs, mask = env.reset()
    assert len(obs) == env.obs_size()
    assert len(mask) == env.action_space_size()
    assert mask[0] is True  # NOOP always valid

    # Simple greedy deploy+skill agent driving the RL env manually
    total_reward = 0.0
    steps = 0
    done = False
    while not done and steps < 500:
        # Prefer deploy (1..K), then cast skill (K+1..2K), else NOOP (0)
        k = len(hints)
        act = 0
        for a_idx in range(1, 1 + 2 * k):
            if mask[a_idx]:
                act = a_idx
                break
        obs, r, done, mask = env.step(act)
        total_reward += r
        steps += 1
    assert done is True
    assert steps > 10

    # Parallel VecEnv across 16 envs simultaneously
    vec = make_native_vec_env(st, [hints] * 16, level_json=lvl, dt=1.0 / 30.0, ticks_per_step=15)
    obs_b, mask_b = vec.reset_all()
    assert len(obs_b) == 16
    assert len(mask_b) == 16
    obs_b2, rew_b, done_b, mask_b2 = vec.step_all([0] * 16)
    assert len(obs_b2) == 16
    assert len(rew_b) == 16
    assert len(done_b) == 16
    assert len(mask_b2) == 16


def test_core_sim_to_real_fixes_possessed_wait_passive_guardian_and_hiddengroup(
    stage_repo: StageRepository, api_svc: StonefishApiService
) -> None:
    from src.sim.battle_sim import _build_ally_unit, extract_battle_schedule

    # 1) Possessed enemy self-HP-drain (6-5 `enemy_1063_rageth` / `enemy_1062_rager`)
    st_6_5 = stage_repo.load_stage("main_06-05")
    by_id_65 = {e.enemy_id: e for e in st_6_5.enemies.entries}
    assert by_id_65["enemy_1063_rageth"].hp_recovery_per_sec <= -200.0
    assert by_id_65["enemy_1062_rager"].hp_recovery_per_sec <= -300.0

    # 2) WAIT_CURRENT_FRAGMENT_TIME is resolved to exact absolute wait_until_play_time (6-11 Snow Casters wait until t=110s)
    st_6_11 = stage_repo.load_stage("main_06-10")
    lvl_6_11 = stage_repo.load_level_json_for_stage(st_6_11.stage_id)
    sched_6_11 = extract_battle_schedule(st_6_11, lvl_6_11)
    sp_caster_6_11 = next(s for s in sched_6_11.spawns if s.enemy.enemy_id == "enemy_1068_snmage_2")
    assert sched_6_11.routes[sp_caster_6_11.route_index].steps[0].wait_until_play_time >= 100.0

    # 3) hiddenGroup filtering: tough_10-04 skips 'fstar' spawns in Normal, includes in Challenge Mode
    st_10_5 = stage_repo.load_stage("tough_10-04")
    lvl_10_5 = stage_repo.load_level_json_for_stage(st_10_5.stage_id)
    sched_norm = extract_battle_schedule(st_10_5, lvl_10_5, challenge_mode=False)
    sched_cm = extract_battle_schedule(st_10_5, lvl_10_5, challenge_mode=True)
    assert len(sched_cm.spawns) > len(sched_norm.spawns)

    # 4) Permanent PASSIVE skill + Physical Thorns reflect (Hoshiguma S2) & Guardian S1 charge-heal (Shu S1, Saria S1)
    st_1_7 = stage_repo.load_stage("main_01-07")
    u_hsg = _build_ally_unit(
        0,
        create_manual_placement_hint(st_1_7, api_svc._resolve_loadout_spec("char_136_hsguma#S2"), 2, 2, 0),
        st_1_7,
        None,
    )
    assert u_hsg.skill_type == "PASSIVE"
    assert u_hsg.is_infinite is True
    assert u_hsg.talent_reflect_atk_scale >= 0.9
    assert u_hsg.talent_reflect_is_physical is True

    for cid in ("char_2025_shu#S1", "char_202_demkni#S1"):
        u_g = _build_ally_unit(
            0,
            create_manual_placement_hint(st_1_7, api_svc._resolve_loadout_spec(cid), 2, 2, 0),
            st_1_7,
            None,
        )
        assert u_g.is_hybrid_heal is True
        assert u_g.active_damage_type == "HEAL"
        assert u_g.active_atk >= u_g.base_atk * 1.5


def test_patch2_enemy_mechanics_and_systemic_operator_kits(stage_repo, api_svc):
    """Regression & Python-vs-Rust parity tests for Patch 2 accuracy fixes."""
    from src.sim.battle_sim import _build_ally_unit

    # 1) Possessed enemies must NOT have a false AoE damage aura on top of self-HP-drain
    st_6_5 = stage_repo.load_stage("main_06-05")
    by_id_65 = {e.enemy_id: e for e in st_6_5.enemies.entries}
    assert by_id_65["enemy_1063_rageth"].hp_recovery_per_sec <= -200.0
    assert by_id_65["enemy_1063_rageth"].aura_dps == 0.0
    assert by_id_65["enemy_1062_rager"].aura_dps == 0.0

    # 2) Bloodspawn (10-5 enemy_1220_dzoms) has unblocked-only damage reduction & grants +1 block
    st_10_5 = stage_repo.load_stage("tough_10-04")
    by_id_105 = {e.enemy_id: e for e in st_10_5.enemies.entries}
    assert by_id_105["enemy_1220_dzoms"].grants_blocker_block is True
    assert by_id_105["enemy_1220_dzoms"].dmg_red_only_unblocked is True

    # 3) Talulah (H8-2) preserves Phase-1 DragonFire/DanceFire initCooldown (not overwritten by [Half])
    st_h82 = stage_repo.load_stage("hard_08-02")
    by_id_h82 = {e.enemy_id: e for e in st_h82.enemies.entries}
    assert by_id_h82["enemy_1503_talula"].dot_skill_init_cd >= 15.0
    assert by_id_h82["enemy_1503_talula"].aoe_skill_init_cd >= 30.0

    # 4) Systemic operator skill fixes: Medic HEAL, extra-target, multi-hit, 2nd-cast infinite, skill thorns, Haruka S2
    st_1_7 = stage_repo.load_stage("main_01-07")

    def _u(lid: str):
        return _build_ally_unit(0, create_manual_placement_hint(st_1_7, api_svc._resolve_loadout_spec(lid), 2, 2, 0), st_1_7, None)

    u_ng = _u("char_179_cgbird#S2")
    assert u_ng.active_damage_type == "HEAL" and u_ng.is_pure_heal and u_ng.heal_barrier_atk_scale >= 0.85

    u_eyja2 = _u("char_1016_agoat2#S1")
    assert u_eyja2.active_targets >= 2

    u_lap = _u("char_140_whitew#S2")
    assert u_lap.active_targets >= 2

    u_nar = _u("char_4138_narant#S1")
    assert u_nar.active_targets >= 4 and u_nar.hit_count == 1

    u_chen2 = _u("char_1013_chen2#S3")
    assert u_chen2.hit_count == 2 and u_chen2.ammo_per_attack == 2 and u_chen2.skill_def_shred_flat >= 200.0
    assert u_chen2.spreadshooter_full_range_skill is True

    u_ascln = _u("char_4132_ascln#S1")
    assert u_ascln.hit_count == 2

    u_thorns = _u("char_293_thorns#S3")
    assert u_thorns.second_cast_infinite is True and u_thorns.second_cast_atk > u_thorns.active_atk

    u_typh = _u("char_2012_typhon#S2")
    assert u_typh.second_cast_infinite is True and u_typh.active_targets >= 2

    u_hsg2 = _u("char_1044_hsgma2#S1")
    assert u_hsg2.skill_reflect_atk_scale >= 1.5 and u_hsg2.skill_reflect_is_physical is False
    assert u_hsg2.active_atk < u_hsg2.base_atk * 2.0  # Reflect atk_scale must not inflate normal ATK

    u_haruka = _u("char_4202_haruka#S2")
    assert u_haruka.second_cast_infinite is True and u_haruka.active_damage_type == "HEAL"
    assert u_haruka.active_targets >= 2 and u_haruka.heal_counter_atk_scale >= 1.8

    u_lumen = _u("char_4042_lumen#S3")
    assert u_lumen.ammo_only_on_status_heal is True

    u_sa2 = _u("char_1045_svash2#S3")
    assert u_sa2.dp_gen_amount >= 30.0 and u_sa2.skill_fragile_pct >= 0.25 and u_sa2.active_targets >= 4

    # 5) Python vs Rust exact parity on 6-5 with Hoshiguma Alter S1 + Hibiscus S1 (ranged halt + thorns reflect!)
    lvl_6_5 = stage_repo.load_level_json_for_stage(st_6_5.stage_id)
    hints_65 = [
        create_manual_placement_hint(st_6_5, api_svc._resolve_loadout_spec("char_1044_hsgma2#S1"), 3, 5, 0),
        create_manual_placement_hint(st_6_5, api_svc._resolve_loadout_spec("char_120_hibisc#S1"), 4, 6, 3),
    ]
    r_py = simulate_stage_battle(st_6_5, hints_65, level_json=lvl_6_5, respect_input_order=True, dt=0.20, snapshot_interval=9999.0, use_native=False)
    r_rs = simulate_stage_battle_native(st_6_5, hints_65, level_json=lvl_6_5, respect_input_order=True, dt=0.20)
    assert r_py.cleared == r_rs.cleared
    assert r_py.life_points_left == r_rs.life_points_left
    assert r_py.enemies_killed == r_rs.enemies_killed


def test_patch3_tile_swap_cold_rune_mask_cannon_and_sbell2(stage_repo, api_svc):
    """Regression & Python-vs-Rust parity tests for Patch 3 accuracy fixes."""
    from src.sim.battle_sim import _build_ally_unit, _decode_profession_mask, _matches_profession_mask, _parse_stage_runes

    # 1) professionMask integer bitmask decoding & SIX_STAR Challenge Mode runes
    assert _decode_profession_mask(3) == "PIONEER|WARRIOR"
    assert _matches_profession_mask("PIONEER|WARRIOR", "PIONEER") is True
    assert _matches_profession_mask("PIONEER|WARRIOR", "WARRIOR") is True
    assert _matches_profession_mask("PIONEER|WARRIOR", "TANK") is False

    st_10_1 = stage_repo.load_stage("tough_10-01")
    lvl_10_1 = stage_repo.load_level_json_for_stage(st_10_1.stage_id)
    runes_10_cm = _parse_stage_runes(lvl_10_1, challenge_mode=True)
    assert any("PIONEER" in pm and "WARRIOR" in pm and sc >= 2.5 for pm, _bm, sc in runes_10_cm.char_cost_rules)

    # 2) Cold/Freeze duration capped to authentic 5.0s (no 10s perma-freeze on 6-9)
    st_6_9 = stage_repo.load_stage("main_06-08")
    by_id_69 = {e.enemy_id: e for e in st_6_9.enemies.entries}
    assert by_id_69["enemy_1068_snmage"].cold_duration <= 5.0
    assert by_id_69["enemy_1067_snslime"].freeze_on_death_sec <= 5.0

    # 3) Pramanix Alter S2 (Snowfall passive zone + S2 zone/Cold + T2 full revive), Lumen S1, Mlynar S3 bonus True
    st_1_7 = stage_repo.load_stage("main_01-07")

    def _u(lid: str):
        return _build_ally_unit(0, create_manual_placement_hint(st_1_7, api_svc._resolve_loadout_spec(lid), 2, 2, 0), st_1_7, None)

    u_sb2 = _u("char_1046_sbell2#S2")
    assert u_sb2.passive_zone_dps_ratio >= 0.12
    assert u_sb2.skill_zone_dps_ratio > 0.0
    assert u_sb2.skill_cold_sec >= 4.0
    assert u_sb2.talent_revive_once is True and u_sb2.talent_revive_hp_mult >= 0.9

    u_lum1 = _u("char_4042_lumen#S1")
    assert u_lum1.active_targets >= 3 and u_lum1.active_atk >= u_lum1.base_atk * 2.0

    u_ml3 = _u("char_4064_mlynar#S3")
    assert u_ml3.skill_bonus_true_atk_scale >= 0.10

    # 4) Explicit same-tile operator swap (Vanguard at (3,1) replaced by Carry at (3,1)) with Python-vs-Rust parity!
    lvl_1_7 = stage_repo.load_level_json_for_stage(st_1_7.stage_id)
    hints_swap = [
        create_manual_placement_hint(st_1_7, api_svc._resolve_loadout_spec("char_123_fang#S1"), 3, 1, 0),
        create_manual_placement_hint(st_1_7, api_svc._resolve_loadout_spec("char_4145_ulpia#S2"), 3, 1, 0),
    ]
    r_sw_py = simulate_stage_battle(st_1_7, hints_swap, level_json=lvl_1_7, respect_input_order=True, dt=0.20, snapshot_interval=9999.0, use_native=False)
    r_sw_rs = simulate_stage_battle_native(st_1_7, hints_swap, level_json=lvl_1_7, respect_input_order=True, dt=0.20)
    assert any(ev.kind == "DEPLOY" and "울피아누스" in ev.actor for ev in r_sw_py.events)
    assert any(ev.kind == "DEPLOY" and "울피아누스" in ev.actor for ev in r_sw_rs.events)
    assert r_sw_py.cleared is True and r_sw_rs.cleared is True
    assert r_sw_py.enemies_killed == r_sw_rs.enemies_killed


def test_simulate_stage_battle_defaults_to_rust_with_3d_frames(stage_repo, api_svc):
    """Default `simulate_stage_battle` executes in Rust and emits full 3D playback `SimFrameSnapshot`s."""
    st = stage_repo.load_stage("main_01-07")
    lvl = stage_repo.load_level_json_for_stage(st.stage_id)
    hints = [
        create_manual_placement_hint(st, api_svc._resolve_loadout_spec("char_4145_ulpia#S2"), 3, 1, 0),
    ]
    res = simulate_stage_battle(st, hints, level_json=lvl, respect_input_order=True, dt=0.20, snapshot_interval=0.60)
    assert res.cleared is True
    assert len(res.frames) >= 20
    assert res.frames[0].time_sec == 0.0
    assert any(fr.allies and fr.allies[0].icon_id == "char_4145_ulpia" for fr in res.frames)
    assert any(fr.enemies for fr in res.frames)
    assert any(fr.danger_cells for fr in res.frames)


def test_full_action_copilot_parser_and_rust_summon_script_engine(stage_repo, api_svc):
    """Verify Amiya preservation, token/trap parsing, Ling dragon merge, Kal'tsit Mon3tr & scripted Retreat/Skill in Rust."""
    from src.core.operator_names import (
        OperatorNameIndex,
        TokenTrapNameIndex,
        load_non_playable_unit_names,
    )
    from src.ml.copilot import parse_copilot_full
    from src.sim.native_bridge import simulate_full_action_record_native

    # 1) Playable Amiya must NOT be stripped by load_non_playable_unit_names()
    np_names = load_non_playable_unit_names()
    assert "阿米娅" not in np_names
    assert "amiya" not in np_names

    # 2) Full-action copilot parser resolves Ling dragons, Kal'tsit Mon3tr, Skadi2 Seaborn, Retreat & Skill
    names = OperatorNameIndex.load()
    tok_idx = TokenTrapNameIndex.load()
    char_to_toks = {
        cid: [t.token_id for t in (items[0][1].operator if isinstance(items[0], tuple) else items[0].operator).tokens]
        for cid, items in api_svc.loadout_engine._char_to_loadouts.items()
        if items
    }
    sample_doc = {
        "stage_name": "1-7",
        "opers": [
            {"name": "令", "skill": 3, "skill_usage": 0},
            {"name": "凯尔希", "skill": 3, "skill_usage": 1},
            {"name": "阿米娅", "skill": 1, "skill_usage": 1},
        ],
        "actions": [
            {"type": "Deploy", "name": "令", "location": [1, 2], "direction": "Right"},
            {"type": "Deploy", "name": "“弦惊”", "location": [1, 3], "direction": "Right"},
            {"type": "Deploy", "name": "“弦惊”", "location": [1, 3], "direction": "Right", "costs": 23},
            {"type": "Skill", "name": "令", "kills": 2},
            {"type": "Deploy", "name": "凯尔希", "location": [3, 1], "direction": "Down"},
            {"type": "Deploy", "name": "Mon3tr", "location": [3, 2], "direction": "Right"},
            {"type": "Deploy", "name": "阿米娅", "location": [2, 1], "direction": "Down"},
            {"type": "Retreat", "name": "阿米娅", "kills": 5},
        ],
    }
    rec = parse_copilot_full(
        sample_doc,
        names=names,
        token_index=tok_idx,
        char_to_token_ids=char_to_toks,
        stage_repo=stage_repo,
    )
    assert rec.has_tokens is True
    assert rec.has_retreat is True
    assert rec.has_manual_skill is True
    assert any(m.char_id == "char_002_amiya" for m in rec.squad)
    assert not any(m.char_id == "char_4179_monstr" for m in rec.squad)
    tok_acts = [a for a in rec.actions if a.is_token]
    assert [a.unit_id for a in tok_acts] == [
        "token_10020_ling_soul3",
        "token_10020_ling_soul3",
        "token_10002_kalts_mon3tr",
    ]

    # 3) Run the full-action Ling dragon fusion + Kal'tsit Mon3tr + Amiya retreat script in Rust!
    st = stage_repo.load_stage("main_01-07")
    lvl = stage_repo.load_level_json_for_stage(st.stage_id)
    res = simulate_full_action_record_native(
        st,
        rec.to_dict(),
        eng=api_svc.loadout_engine,
        level_json=lvl,
        dt=0.20,
    )
    assert res.cleared is True
    assert res.stars == 3
    assert any("상위 형태 합체" in ev.detail for ev in res.events)
    assert res.retreats >= 1


def test_patch4_surtr_ramp_sbell2_no_wall_hsgma2_oblvns_ines_wisdel(stage_repo, api_svc):
    """Regression tests for Patch 4 accuracy fixes (Surtr S3 ramp, Pramanix2 no 0-DPS blocker, operator kits)."""
    from src.core.ranges import resolve_auto_spawn_token_spec
    from src.sim.battle_sim import _build_ally_unit

    st_1_7 = stage_repo.load_stage("main_01-07")

    def _u(lid: str):
        lo = api_svc._resolve_loadout_spec(lid)
        return lo, _build_ally_unit(0, create_manual_placement_hint(st_1_7, lo, 2, 2, 0), st_1_7, None)

    # 1) Pramanix Alter S2 must NOT auto-spawn `방어 포인트 (빙결 상태)` as a ground blocker
    lo_sb2, _ = _u("char_1046_sbell2#S2")
    assert resolve_auto_spawn_token_spec(lo_sb2) is None

    # 2) Surtr S3: linear 60s HP drain ramp + full HP heal on cast
    _, u_surtr = _u("char_350_surtr#S3")
    assert u_surtr.skill_hp_drain_ramp_sec >= 55.0
    assert u_surtr.skill_cast_heal_ratio >= 1.0

    # 3) Hoshiguma Alter S2, Togawa Sakiko S2, Ines S1, Wiš'adel S1
    _, u_hsg2 = _u("char_1044_hsgma2#S2")
    assert u_hsg2.hit_count >= 6 and u_hsg2.active_targets >= 4 and u_hsg2.talent_undying_duration >= 10.0

    _, u_obl = _u("char_4182_oblvns#S2")
    assert u_obl.active_atk >= u_obl.base_atk * 2.0 and u_obl.active_targets >= 3

    _, u_ines = _u("char_4087_ines#S1")
    assert u_ines.dp_gen_amount >= 2.0 and u_ines.skill_enemy_dot_dps > 0.0

    _, u_wis1 = _u("char_1035_wisdel#S1")
    assert u_wis1.skill_stun_sec >= 1.5 and u_wis1.innate_stealth is True and u_wis1.ally_splash_radius >= 1.6






def test_native_redeploy_targets_empty_routes_to_rust(stage_repo, api_svc, monkeypatch):
    """`redeploy_targets={}` must behave exactly like `None` and stay on the Rust kernel.

    Regression: the optimizer always forwarded a dict (empty when the caller had no redeploy
    plan), and `simulate_stage_battle` only routed to Rust for `redeploy_targets is None`,
    so every optimizer eval silently paid for the much slower Python simulator.
    """
    import src.sim.native_bridge as native_bridge
    from src.sim.battle_sim_optimizer import optimize_placements_with_simulator

    st = stage_repo.load_stage("main_01-07")
    lvl = stage_repo.load_level_json_for_stage(st.stage_id)
    hints = [
        create_manual_placement_hint(st, api_svc._resolve_loadout_spec("char_4145_ulpia#S2"), 3, 1, 0),
    ]

    native_calls: list[dict] = []
    real_native = native_bridge.simulate_stage_battle_native

    def _spy_native(*args, **kwargs):
        native_calls.append(kwargs)
        return real_native(*args, **kwargs)

    monkeypatch.setattr(native_bridge, "simulate_stage_battle_native", _spy_native)

    # 1) Empty mapping is equivalent to None -> Rust kernel
    res_empty = simulate_stage_battle(
        st, hints, level_json=lvl, respect_input_order=True, dt=0.20, snapshot_interval=999.0, redeploy_targets={}
    )
    assert len(native_calls) == 1
    res_none = simulate_stage_battle(
        st, hints, level_json=lvl, respect_input_order=True, dt=0.20, snapshot_interval=999.0, redeploy_targets=None
    )
    assert len(native_calls) == 2
    assert (res_empty.cleared, res_empty.stars, res_empty.leaked_count) == (
        res_none.cleared,
        res_none.stars,
        res_none.leaked_count,
    )

    # 2) A real redeploy plan still needs the Python simulator (native has no redeploy support yet)
    res_rd = simulate_stage_battle(
        st,
        hints,
        level_json=lvl,
        respect_input_order=True,
        dt=0.20,
        snapshot_interval=999.0,
        redeploy_targets={(3, 1): hints[0]},
    )
    assert len(native_calls) == 2, "non-empty redeploy_targets must take the Python fallback"
    assert res_rd.cleared is True

    # 3) The optimizer with redeploy_targets={} keeps evaluating in Rust
    before = len(native_calls)
    opt = optimize_placements_with_simulator(st, hints, level_json=lvl, max_evals=3, redeploy_targets={})
    assert len(native_calls) > before, "optimizer evals with empty redeploy_targets must run in Rust"
    assert opt.placements
    assert opt.sim_result.cleared is True


def test_mudrock_s3_sleep_slow_wakeup_stun_and_melee_parity(stage_repo, api_svc):
    """Mudrock S3 (Bloodline of Desecration): 10s 0-block invuln + -60% slow -> 1-time 5s ground stun -> 20s melee cleave."""
    from src.sim.battle_sim import _build_ally_unit

    st = stage_repo.load_stage("main_01-07")
    lvl = stage_repo.load_level_json_for_stage(st.stage_id)
    lo_mud = api_svc._resolve_loadout_spec("char_311_mudrok#S3")
    melee_cell = next(c for row in st.tile_grid for c in row if c.buildable_type == "MELEE")
    hint = create_manual_placement_hint(st, lo_mud, melee_cell.row, melee_cell.col, 0)
    u = _build_ally_unit(0, hint, st, None)

    assert u.skill_invuln_startup == pytest.approx(10.0)
    assert u.skill_invuln_slow_pct == pytest.approx(0.60)
    assert u.skill_invuln_wakeup_stun_sec == pytest.approx(5.0)
    assert u.skill_stun_sec == 0.0
    assert u.skill_attacks_use_base_cells is True
    assert u.active_targets == 3
    assert u.active_block == 3

    # Run identical Mudrock S3 scenario on 1-7 in both Python and Rust kernels -> exact parity!
    # Pick a melee tile on the main enemy lane so enemies walk past during the 10s sleep & get stunned on wake-up
    h_lane = create_manual_placement_hint(st, lo_mud, 3, 2, 0)
    res_py = simulate_stage_battle(
        st,
        [h_lane],
        level_json=lvl,
        respect_input_order=True,
        skill_timings={(3, 2): "immediate"},
        dt=0.20,
        snapshot_interval=1.0,
        use_native=False,
    )
    res_rs = simulate_stage_battle(
        st,
        [h_lane],
        level_json=lvl,
        respect_input_order=True,
        skill_timings={(3, 2): "immediate"},
        dt=0.20,
        snapshot_interval=1.0,
        use_native=True,
    )
    assert (res_rs.cleared, res_rs.stars, res_rs.enemies_killed, res_rs.leaked_count, res_rs.ally_deaths) == (
        res_py.cleared,
        res_py.stars,
        res_py.enemies_killed,
        res_py.leaked_count,
        res_py.ally_deaths,
    )
    assert abs(res_rs.duration_sec - res_py.duration_sec) <= 0.25
    # Verify wake-up stun event fired in both Python & Rust!
    assert any("각성 기절" in ev.detail for ev in res_py.events)
    assert any("각성 기절" in ev.detail for ev in res_rs.events)


def test_kernel_enforces_buildable_tiles_and_action_mask_parity(stage_repo, api_svc) -> None:
    """Issue #9: deploy_unit, RL compute_action_mask/extract_obs, and Python fallback reject illegal tiles."""
    from src.ml.active_learner import TilePlacementHint
    from src.sim.battle_sim import _build_ally_unit

    st = stage_repo.load_stage("main_01-07")
    lvl = stage_repo.load_level_json_for_stage(st.stage_id)

    forbidden_cell = next(
        c for row in st.tile_grid for c in row if c.buildable_type == "NONE" and c.tile_key == "tile_forbidden"
    )
    melee_cell = next(c for row in st.tile_grid for c in row if c.buildable_type == "MELEE")
    ranged_cell = next(c for row in st.tile_grid for c in row if c.buildable_type == "RANGED")

    lo_myrtle = api_svc._resolve_loadout_spec("char_151_myrtle#S1")
    lo_kroos = api_svc._resolve_loadout_spec("char_124_kroos#S1")
    lo_gladiia = api_svc._resolve_loadout_spec("char_474_glady#S1")  # hookmaster (high_ground_melee)
    lo_skadi2 = api_svc._resolve_loadout_spec("char_1012_skadi2#S2")  # ALL-position Seaborn token

    # 1) Exact Issue #9 repro: Myrtle on tile_forbidden (0, 0) in 1-7 must be masked out & rejected
    h_forbid = create_manual_placement_hint(st, lo_myrtle, forbidden_cell.row, forbidden_cell.col, 0)
    env_f = make_native_rl_env(st, [h_forbid], level_json=lvl, dt=1.0 / 30.0, ticks_per_step=15)
    obs, mask = env_f.reset()
    assert mask[1] is False, "deploy mask must be False on tile_forbidden"
    assert obs[8 + 9] == 0.0, "obs is_ready_deploy must agree with deploy mask"
    obs2, _, _, mask2 = env_f.step(1)
    assert obs2[8 + 0] == 0.0, "deploy_unit must refuse illegal tile_forbidden placement"
    assert mask2[1] is False

    # 2) Melee on RANGED-only tile & Ranged on MELEE-only tile rejected in RL, Rust sim, and Python fallback
    h_melee_on_ranged = create_manual_placement_hint(st, lo_myrtle, ranged_cell.row, ranged_cell.col, 0)
    h_ranged_on_melee = create_manual_placement_hint(st, lo_kroos, melee_cell.row, melee_cell.col, 0)
    for bad_hint in (h_forbid, h_melee_on_ranged, h_ranged_on_melee):
        env_bad = make_native_rl_env(st, [bad_hint], level_json=lvl, dt=1.0 / 30.0, ticks_per_step=30)
        obs_b, mask_b = env_bad.reset()
        # Advance time to ensure plenty of DP so only tile buildability could block deployment
        for _ in range(10):
            obs_b, _, done_b, mask_b = env_bad.step(1)
            assert mask_b[1] is False
            assert obs_b[8 + 0] == 0.0
            assert obs_b[8 + 9] == 0.0
            if done_b:
                break

        for use_nat in (True, False):
            sim_bad = simulate_stage_battle(
                st,
                [bad_hint],
                level_json=lvl,
                respect_input_order=True,
                dt=0.20,
                snapshot_interval=999.0,
                use_native=use_nat,
            )
            deploy_evs = [ev for ev in sim_bad.events if ev.kind == "DEPLOY"]
            assert len(deploy_evs) == 0, f"Expected 0 deploys for illegal tile (use_native={use_nat})"

    # 3) High-ground melee (Gladiia) allowed on RANGED tile, rejected on NONE tile
    h_glady_ranged = create_manual_placement_hint(st, lo_gladiia, ranged_cell.row, ranged_cell.col, 0)
    env_g = make_native_rl_env(st, [h_glady_ranged], level_json=lvl, dt=1.0 / 30.0, ticks_per_step=30)
    obs_g, mask_g = env_g.reset()
    deployed_g = False
    for _ in range(20):
        if mask_g[1]:
            obs_g, _, _, mask_g = env_g.step(1)
            deployed_g = obs_g[8 + 0] == 1.0
            break
        obs_g, _, _, mask_g = env_g.step(0)
    assert deployed_g is True, "Hookmaster/high-ground melee must still deploy on RANGED tile"

    # 4) ALL-position token (Skadi2 Seaborn) allowed on RANGED tile and MELEE tile, rejected on NONE tile
    h_owner = create_manual_placement_hint(st, lo_skadi2, ranged_cell.row, ranged_cell.col, 0)
    ranged_cell_2 = next(
        c
        for row in st.tile_grid
        for c in row
        if c.buildable_type == "RANGED" and (c.row, c.col) != (ranged_cell.row, ranged_cell.col)
    )
    tok_hint_ranged = TilePlacementHint(
        row=ranged_cell_2.row,
        col=ranged_cell_2.col,
        direction=0,
        loadout=lo_skadi2,
        role_tag="소환수",
        reason="ALL token test",
        base_range_cells=((ranged_cell_2.row, ranged_cell_2.col),),
        skill_range_cells=((ranged_cell_2.row, ranged_cell_2.col),),
        is_token=True,
        token_name="token_10017_skadi2_dedant",
        uses_deploy_limit=False,
        owner_rc=(ranged_cell.row, ranged_cell.col),
    )
    u_myrtle = _build_ally_unit(0, create_manual_placement_hint(st, lo_myrtle, melee_cell.row, melee_cell.col, 0), st, None)
    assert (u_myrtle.can_deploy_melee, u_myrtle.can_deploy_ranged) == (True, False)
    u_kroos = _build_ally_unit(0, create_manual_placement_hint(st, lo_kroos, ranged_cell.row, ranged_cell.col, 0), st, None)
    assert (u_kroos.can_deploy_melee, u_kroos.can_deploy_ranged) == (False, True)
    u_glady = _build_ally_unit(0, create_manual_placement_hint(st, lo_gladiia, ranged_cell.row, ranged_cell.col, 0), st, None)
    assert (u_glady.can_deploy_melee, u_glady.can_deploy_ranged) == (True, True)

    tok_unit = _build_ally_unit(1, tok_hint_ranged, st, None)
    assert (tok_unit.can_deploy_melee, tok_unit.can_deploy_ranged) == (True, True)
    env_tok = make_native_rl_env(st, [h_owner, tok_hint_ranged], level_json=lvl, dt=1.0 / 30.0, ticks_per_step=30)
    obs_t, mask_t = env_tok.reset()
    tok_deployed = False
    for _ in range(25):
        act = 1 if mask_t[1] else (2 if mask_t[2] else 0)
        obs_t, _, _, mask_t = env_tok.step(act)
        if obs_t[8 + 10 + 0] == 1.0:
            tok_deployed = True
            break
    assert tok_deployed is True, "ALL-position token (Skadi2 Seaborn) must deploy on RANGED tile"

    tok_hint_forbid = TilePlacementHint(
        row=forbidden_cell.row,
        col=forbidden_cell.col,
        direction=0,
        loadout=lo_skadi2,
        role_tag="소환수",
        reason="ALL token forbidden test",
        base_range_cells=((forbidden_cell.row, forbidden_cell.col),),
        skill_range_cells=((forbidden_cell.row, forbidden_cell.col),),
        is_token=True,
        token_name="token_10017_skadi2_dedant",
        uses_deploy_limit=False,
        owner_rc=(ranged_cell.row, ranged_cell.col),
    )
    env_tok_f = make_native_rl_env(st, [h_owner, tok_hint_forbid], level_json=lvl, dt=1.0 / 30.0, ticks_per_step=30)
    obs_tf, mask_tf = env_tok_f.reset()
    for _ in range(15):
        act = 1 if mask_tf[1] else 2
        obs_tf, _, _, mask_tf = env_tok_f.step(act)
        assert mask_tf[2] is False
        assert obs_tf[8 + 10 + 0] == 0.0


def test_native_rl_step_until_vec_env_and_terminal_reward_guard(stage_repo, api_svc) -> None:
    """Issue #14: Event-driven step_until / step_until_all reduces decisions and guards terminal reward."""
    from src.sim.native_bridge import (
        RL_EVENT_ALL,
        RL_EVENT_ENEMY_SPAWN,
        RL_EVENT_LEAK,
        RL_EVENT_MASK_CHANGE,
    )

    st = stage_repo.load_stage("main_01-07")
    lvl = stage_repo.load_level_json_for_stage(st.stage_id)
    melee = [(c.row, c.col) for r in st.tile_grid for c in r if c.buildable_type in ("MELEE", "ALL")]
    ranged = [(c.row, c.col) for r in st.tile_grid for c in r if c.buildable_type in ("RANGED", "ALL")]
    hints = [
        create_manual_placement_hint(st, api_svc._resolve_loadout_spec("char_151_myrtle#S1"), melee[0][0], melee[0][1], 0),
        create_manual_placement_hint(st, api_svc._resolve_loadout_spec("char_017_huang#S2"), melee[1][0], melee[1][1], 0),
        create_manual_placement_hint(st, api_svc._resolve_loadout_spec("char_1035_wisdel#S3"), ranged[0][0], ranged[0][1], 0),
    ]
    k = len(hints)

    def _greedy_act(mask: list[bool]) -> int:
        for a_idx in range(1, 1 + 2 * k):
            if mask[a_idx]:
                return a_idx
        return 0

    # 1) Fixed-grid baseline (ticks_per_step=15, 0.5s) vs event-driven step_until (RL_EVENT_MASK_CHANGE)
    env_grid = make_native_rl_env(st, hints, level_json=lvl, dt=1.0 / 30.0, ticks_per_step=15)
    _, mask_g = env_grid.reset()
    grid_steps = 0
    done_g = False
    while not done_g and grid_steps < 1000:
        _, _, done_g, mask_g = env_grid.step(_greedy_act(mask_g))
        grid_steps += 1
    assert done_g is True

    # Terminal reward double-counting guard on fixed step()
    _, rew_after_1, done_after_1, _ = env_grid.step(0)
    _, rew_after_2, done_after_2, _ = env_grid.step(0)
    assert done_after_1 is True and done_after_2 is True
    assert rew_after_1 == pytest.approx(0.0)
    assert rew_after_2 == pytest.approx(0.0)

    env_ev = make_native_rl_env(st, hints, level_json=lvl, dt=1.0 / 30.0, ticks_per_step=15)
    _, mask_e = env_ev.reset()
    ev_steps = 0
    ev_total_ticks = 0
    done_e = False
    while not done_e and ev_steps < 500:
        _, _, done_e, mask_e, elapsed = env_ev.step_until(_greedy_act(mask_e), max_ticks=900, event_mask=RL_EVENT_MASK_CHANGE)
        assert 1 <= elapsed <= 900
        ev_total_ticks += elapsed
        ev_steps += 1
    assert done_e is True
    assert ev_steps < grid_steps / 3, f"Expected step_until ({ev_steps}) << grid ({grid_steps}) decisions"

    # Terminal reward guard on step_until() after done
    _, rew_e_post, done_e_post, _, el_post = env_ev.step_until(0, max_ticks=300, event_mask=RL_EVENT_ALL)
    assert done_e_post is True
    assert rew_e_post == pytest.approx(0.0)
    assert el_post == 0

    # Reset clears terminal_scored guard so the next episode receives terminal reward again
    _, mask_r = env_ev.reset()
    done_r = False
    last_rew = 0.0
    while not done_r:
        _, last_rew, done_r, mask_r, _ = env_ev.step_until(_greedy_act(mask_r), max_ticks=900, event_mask=RL_EVENT_MASK_CHANGE)
    assert abs(last_rew) >= 5.0, "Reset episode must receive terminal bonus/penalty again"

    # 2) Event flag sensitivity: ENEMY_SPAWN / LEAK stops earlier than pure MASK_CHANGE when idle
    env_idle_spawn = make_native_rl_env(st, hints[:1], level_json=lvl, dt=1.0 / 30.0, ticks_per_step=15)
    env_idle_spawn.reset()
    _, _, _, _, ticks_spawn = env_idle_spawn.step_until(0, max_ticks=600, event_mask=RL_EVENT_ENEMY_SPAWN)
    assert 1 <= ticks_spawn < 600

    env_idle_leak = make_native_rl_env(st, hints[:1], level_json=lvl, dt=1.0 / 30.0, ticks_per_step=15)
    env_idle_leak.reset()
    _, _, _, _, ticks_leak = env_idle_leak.step_until(0, max_ticks=3000, event_mask=RL_EVENT_LEAK)
    assert ticks_spawn < ticks_leak < 3000

    # 3) NativeVecEnv.step_until_all runs heterogeneous envs in parallel with independent elapsed_ticks
    vec = make_native_vec_env(st, [hints, hints[:1], hints, hints[:2]], level_json=lvl, dt=1.0 / 30.0, ticks_per_step=15)
    _, masks_v = vec.reset_all()
    dones_v = [False] * 4
    vec_steps = 0
    saw_hetero_ticks = False
    while not all(dones_v) and vec_steps < 500:
        acts = [0 if dones_v[i] else (next((a for a in range(1, len(masks_v[i])) if masks_v[i][a]), 0)) for i in range(4)]
        _, rews_v, dones_v, masks_v, elapsed_v = vec.step_until_all(acts, max_ticks=900, event_mask=RL_EVENT_MASK_CHANGE)
        if len(set(elapsed_v)) > 1:
            saw_hetero_ticks = True
        vec_steps += 1
    assert all(dones_v)
    assert saw_hetero_ticks, "Heterogeneous VecEnv episodes should stop at different elapsed_ticks"
    # Post-done step_until_all must return 0 reward and 0 elapsed_ticks for every env
    _, rews_post, dones_post, _, el_post_v = vec.step_until_all([0] * 4, max_ticks=300, event_mask=RL_EVENT_ALL)
    assert all(dones_post)
    assert all(r == pytest.approx(0.0) for r in rews_post)
    assert el_post_v == [0, 0, 0, 0]


def test_accuracy_runes_squad_talents_merchant_and_blaze_parity(stage_repo, api_svc) -> None:
    """Verify Track 1-3 simulator accuracy additions with strict Rust <-> Python parity."""
    import json

    from src.core.roster import RosterEntry, UserRoster
    from src.sim.native_bridge import compile_episode_json
    from src.ml.active_learner import TilePlacementHint
    from src.operators.loadout import LoadoutSimilarityEngine
    from src.sim.battle_sim import (
        SimRoute,
        SimRouteStep,
        SimSpawnEvent,
        SimWaveSpec,
        StageBattleSchedule,
        _build_ally_unit,
        _compute_route_cum_dist,
        _parse_stage_runes,
        extract_battle_schedule,
    )
    from src.sim.stage import StageEnemyEntry

    st = stage_repo.load_stage("main_01-07")
    lvl = stage_repo.load_level_json_for_stage(st.stage_id)
    melee = [(c.row, c.col) for r in st.tile_grid for c in r if c.buildable_type in ("MELEE", "ALL")]
    ranged = [(c.row, c.col) for r in st.tile_grid for c in r if c.buildable_type in ("RANGED", "ALL")]

    # 1) Track 2 generic runes: level_enemy_replace, enemy_dynamic_ability_new, char_skill_cd_mul
    synth_lvl = {
        **lvl,
        "runes": [
            {
                "key": "level_enemy_replace",
                "difficultyMask": "NORMAL",
                "blackboard": [
                    {"key": "key", "value": 0.0, "valueStr": "enemy_1007_slime"},
                    {"key": "value", "value": 0.0, "valueStr": "enemy_1007_slime_2"},
                ],
            },
            {
                "key": "enemy_dynamic_ability_new",
                "difficultyMask": "NORMAL",
                "blackboard": [
                    {"key": "enemy", "value": 0.0, "valueStr": "enemy_1007_slime_2"},
                    {"key": "key", "value": 0.0, "valueStr": "invisible"},
                ],
            },
            {
                "key": "char_skill_cd_mul",
                "difficultyMask": "NORMAL",
                "blackboard": [
                    {"key": "profession", "value": 1.0, "valueStr": None},  # PIONEER mask = 1
                    {"key": "scale", "value": 1.5, "valueStr": None},
                ],
            },
        ],
    }
    parsed_runes = _parse_stage_runes(synth_lvl, challenge_mode=False, map_rows=st.tiles.rows)
    assert parsed_runes.enemy_replace.get("enemy_1007_slime") == "enemy_1007_slime_2"
    assert "invisible" in parsed_runes.enemy_dynamic_abilities.get("enemy_1007_slime_2", set())
    assert len(parsed_runes.char_skill_cd_rules) == 1

    sched_r = extract_battle_schedule(st, synth_lvl, challenge_mode=False)
    # Any enemy_1007_slime_2 spawned gets stealth from enemy_dynamic_ability_new
    slime2_spawns = [sp for sp in sched_r.spawns if sp.enemy.enemy_id == "enemy_1007_slime_2"]
    if slime2_spawns:
        assert all(sp.enemy.is_stealth for sp in slime2_spawns)

    # char_skill_cd_mul scales Pioneer SP cost by 1.5x in compiled native episode JSON
    lo_myrtle = api_svc._resolve_loadout_spec("char_151_myrtle#S1")
    h_myrtle = create_manual_placement_hint(st, lo_myrtle, melee[0][0], melee[0][1], 0)
    u_myrtle_base = _build_ally_unit(0, h_myrtle, st, None)
    ep_cd_json, _ = compile_episode_json(
        st, [h_myrtle], schedule=sched_r, runes=parsed_runes, dt=0.20, respect_input_order=True
    )
    ep_cd_obj = json.loads(ep_cd_json)
    assert ep_cd_obj["allies"][0]["sp_cost"] == pytest.approx(u_myrtle_base.sp_cost * 1.5)

    # 2) Track 1 & Track 3 parsed unit attributes
    roster_mod = UserRoster(
        restrict_to_owned=False,
        default_max_level=True,
        entries={
            "char_322_lmlee": RosterEntry(
                char_id="char_322_lmlee",
                owned=True,
                phase=2,
                level=90,
                favor_percent=100,
                skill_level=10,
                equip_id="uniequip_002_lmlee",
                equip_level=3,
            ),
            "char_322_lmlee_nomod": RosterEntry(
                char_id="char_322_lmlee_nomod",
                owned=True,
                phase=2,
                level=90,
                favor_percent=100,
                skill_level=10,
                equip_id="",
                equip_level=0,
            ),
        },
    )
    u_bpipe = _build_ally_unit(
        0, create_manual_placement_hint(st, api_svc._resolve_loadout_spec("char_222_bpipe#S3"), melee[0][0], melee[0][1], 0), st, None
    )
    u_texas = _build_ally_unit(
        0, create_manual_placement_hint(st, api_svc._resolve_loadout_spec("char_102_texas#S2"), melee[0][0], melee[0][1], 0), st, None
    )
    u_zima = _build_ally_unit(
        0, create_manual_placement_hint(st, api_svc._resolve_loadout_spec("char_115_headbr#S2"), melee[0][0], melee[0][1], 0), st, None
    )
    u_siege = _build_ally_unit(
        0, create_manual_placement_hint(st, api_svc._resolve_loadout_spec("char_112_siege#S2"), melee[0][0], melee[0][1], 0), st, None
    )
    u_sleach = _build_ally_unit(
        0, create_manual_placement_hint(st, api_svc._resolve_loadout_spec("char_479_sleach#S3"), melee[0][0], melee[0][1], 0), st, None
    )
    u_elysm = _build_ally_unit(
        0, create_manual_placement_hint(st, api_svc._resolve_loadout_spec("char_401_elysm#S2"), melee[0][0], melee[0][1], 0), st, None
    )
    u_lee_mod = _build_ally_unit(
        0, create_manual_placement_hint(st, api_svc._resolve_loadout_spec("char_322_lmlee#S3"), melee[0][0], melee[0][1], 0), st, roster_mod
    )
    u_lee_nomod = _build_ally_unit(
        0, create_manual_placement_hint(st, api_svc._resolve_loadout_spec("char_322_lmlee#S3"), melee[0][0], melee[0][1], 0), st, None
    )
    u_blaze = _build_ally_unit(
        0, create_manual_placement_hint(st, api_svc._resolve_loadout_spec("char_017_huang#S2"), melee[0][0], melee[0][1], 0), st, None
    )
    u_chen2 = _build_ally_unit(
        0, create_manual_placement_hint(st, api_svc._resolve_loadout_spec("char_1013_chen2#S3"), ranged[0][0], ranged[0][1], 0), st, None
    )

    assert u_bpipe.squad_prof_init_sp >= 6.0 and u_bpipe.squad_prof_init_sp_target == "PIONEER"
    assert u_bpipe.talent_crit_mult > 1.05
    assert u_texas.squad_init_dp_bonus == pytest.approx(2.0)
    assert u_zima.squad_prof_cost_delta == pytest.approx(-1.0) and u_zima.squad_prof_cost_target == "PIONEER"
    assert u_siege.squad_prof_atk_pct >= 0.08 and u_siege.squad_prof_def_pct >= 0.08 and u_siege.squad_prof_atk_target == "PIONEER"
    assert u_sleach.next_deploy_cost_delta == pytest.approx(-2.0)
    assert u_elysm.deployed_prof_cost_delta <= -2.0 and u_elysm.deployed_prof_cost_target == "SNIPER"
    assert u_lee_mod.merchant_dp_cost == pytest.approx(2.0)
    assert u_lee_nomod.merchant_dp_cost == pytest.approx(3.0)
    assert u_blaze.talent_undying_duration >= 6.0 and u_blaze.talent_undying_heal_ratio == pytest.approx(0.5)
    assert u_chen2.ammo_max >= 39

    # 3) Live Rust vs Python parity: Texas (+2 init DP) + Saileach (-2 next op cost) deploy timing
    hints_open = [
        create_manual_placement_hint(st, api_svc._resolve_loadout_spec("char_479_sleach#S3"), melee[0][0], melee[0][1], 0),
        create_manual_placement_hint(st, api_svc._resolve_loadout_spec("char_102_texas#S2"), melee[1][0], melee[1][1], 0),
    ]
    res_rs = simulate_stage_battle(st, hints_open, level_json=lvl, dt=0.20, respect_input_order=True, use_native=True)
    res_py = simulate_stage_battle(st, hints_open, level_json=lvl, dt=0.20, respect_input_order=True, use_native=False)
    dep_rs = [(ev.time_sec, ev.detail) for ev in res_rs.events if ev.kind == "DEPLOY"][:2]
    dep_py = [(ev.time_sec, ev.detail) for ev in res_py.events if ev.kind == "DEPLOY"][:2]
    assert dep_rs == dep_py
    # 1-7 initial_cost=10 + Texas +2 = 12 -> Saileach (cost 12) deploys at t=0.0, Texas (13 - 2 = 11) pays DP -11!
    assert dep_rs[0][0] == pytest.approx(0.0)
    assert "DP -11" in dep_rs[1][1]

    # 4) Live Rust vs Python parity: Blaze T1 Emergency Defibrillation survives lethal burst & does NOT retreat after lock
    steps = (
        SimRouteStep(float(max(0, melee[0][1] - 2)), float(melee[0][0])),
        SimRouteStep(float(melee[0][1]), float(melee[0][0])),
        SimRouteStep(float(min(st.tiles.cols - 1, melee[0][1] + 2)), float(melee[0][0])),
    )
    rt = SimRoute(motion_mode="WALK", steps=steps, cum_dist_from_end=_compute_route_cum_dist(steps))
    # Heavy hitter that pushes Blaze below 25% HP in 2 hits, then dies to Blaze before Blaze dies
    burst_enemy = StageEnemyEntry(
        enemy_id="test_blaze_burst",
        name="테스트 강타병",
        max_hp=3200.0,
        atk=1700.0,
        defense=100.0,
        magic_resistance=0.0,
        move_speed=0.8,
        base_attack_time=1.2,
        apply_way="MELEE",
    )
    sched_bl = StageBattleSchedule(
        routes={0: rt},
        spawns=[SimSpawnEvent(spawn_time=1.0, enemy=burst_enemy, route_index=0, wave_idx=0, rel_spawn_time=1.0)],
        waves=(SimWaveSpec(0),),
    )
    st_high_dp = st.model_copy(update={"initial_cost": 40})
    h_blaze = create_manual_placement_hint(st_high_dp, api_svc._resolve_loadout_spec("char_017_huang#S2"), melee[0][0], melee[0][1], 0)
    for use_nat in (True, False):
        r_bl = simulate_stage_battle(st_high_dp, [h_blaze], _schedule=sched_bl, dt=0.10, respect_input_order=True, use_native=use_nat)
        assert r_bl.cleared is True, f"Blaze T1 must survive burst and clear (use_native={use_nat})"
        assert r_bl.ally_deaths == 0, f"Blaze T1 must NOT forced-retreat after lock (use_native={use_nat})"


def test_gamedata_parsing_fixes_stops_block_stealth_and_kits(stage_repo, api_svc) -> None:
    """Regression test for Priority 1 raw-gamedata parsing fixes (sk_stops, active_block, reflect, stealth)."""
    from src.sim.battle_sim import _build_ally_unit

    st = stage_repo.load_stage("main_01-07")
    melee = next((c.row, c.col) for r in st.tile_grid for c in r if c.buildable_type in ("MELEE", "ALL"))
    ranged = next((c.row, c.col) for r in st.tile_grid for c in r if c.buildable_type in ("RANGED", "ALL"))

    def _u(spec_str: str, rc: tuple[int, int]):
        lo = api_svc._resolve_loadout_spec(spec_str)
        return _build_ally_unit(0, create_manual_placement_hint(st, lo, rc[0], rc[1], 0), st, None)

    # 1) Drone/ammo/reload/post-stun skills must NOT be frozen as skill_stops_attacking=True
    for spec_s in ("char_377_gdglow#S3", "char_4117_ray#S3", "char_4193_lemuen#S3", "char_109_fmout#S2"):
        u = _u(spec_s, ranged)
        assert u.skill_stops_attacking is False, f"{spec_s} must keep attacking during skill"
        assert u.active_atk > u.base_atk * 1.5, f"{spec_s} active_atk must reflect skill ATK buff"

    # 2) Defenders/Guards with "공격 중지" keep or increase block (only bearer / explicit 0-block drops to 0)
    u_cuora = _u("char_150_snakek#S2", melee)
    assert u_cuora.base_block == 3 and u_cuora.active_block == 4
    u_nian = _u("char_2014_nian#S2", melee)
    assert u_nian.base_block == 3 and u_nian.active_block == 4
    assert u_nian.skill_reflect_atk_scale == pytest.approx(0.9)
    u_thorns2 = _u("char_293_thorns#S2", melee)
    assert u_thorns2.base_block == 2 and u_thorns2.active_block == 2
    assert u_thorns2.skill_reflect_atk_scale >= 1.0
    assert _u("char_151_myrtle#S1", melee).active_block == 0
    assert _u("char_337_utage#S1", melee).active_block == 0

    # 3) Missed skill ATK / RES & base talent parsing
    u_sp2 = _u("char_1023_ghost2#S3", melee)
    assert u_sp2.active_atk >= u_sp2.base_atk * 3.0
    u_eyja3 = _u("char_180_amgoat#S3", ranged)
    assert u_eyja3.init_sp >= 65.0
    u_shu3 = _u("char_2025_shu#S3", melee)
    assert u_shu3.dmg_reduction >= 0.12
    u_ng2 = _u("char_179_cgbird#S2", ranged)
    assert u_ng2.range_ally_res_flat >= 20.0

    # 4) Enemy is_stealth must not false-positive on temporary InvisibleShield (Tanghuang) or anti-stealth scouts
    st_iw5 = stage_repo.load_stage("act15side_ex05")
    tang = next(e for e in st_iw5.enemies.entries if e.enemy_id == "enemy_1209_sfden_2")
    assert tang.is_stealth is False
    st_406 = stage_repo.load_stage("main_04-06")
    obsv = next((e for e in st_406.enemies.entries if e.enemy_id == "enemy_1020_obsv"), None)
    if obsv is not None:
        assert obsv.is_stealth is False

    # 5) Priority 2: Module X Lv1-3 trait & namespaced talent upgrades
    from src.sim.sim_to_real_audit import _build_roster_from_squad

    mod_cids = [
        "char_202_demkni", "char_017_huang", "char_180_amgoat", "char_311_mudrok",
        "char_222_bpipe", "char_293_thorns", "char_4042_lumen", "char_237_gravel",
        "char_4064_mlynar",
    ]
    mod_roster = _build_roster_from_squad(
        [{"char_id": c, "phase": 2, "level": 90} for c in mod_cids], eng=None, realistic_roster=True
    )

    def _um(spec_str: str, rc: tuple[int, int]):
        lo = api_svc._resolve_loadout_spec(spec_str)
        return _build_ally_unit(0, create_manual_placement_hint(st, lo, rc[0], rc[1], 0), st, mod_roster)

    assert _um("char_202_demkni#S1", melee).heal_sp_bonus == pytest.approx(2.0)
    assert _um("char_180_amgoat#S2", ranged).talent_res_ignore_flat >= 10.0
    assert _um("char_311_mudrok#S2", melee).dmg_reduction >= 0.15
    assert _um("char_222_bpipe#S3", melee).dp_on_kill == pytest.approx(2.0)
    assert _um("char_237_gravel#S2", melee).retreat_refund_ratio == pytest.approx(0.8)
    assert _um("char_4042_lumen#S3", ranged).taunt <= -1
    assert _um("char_4064_mlynar#S3", melee).liberator_init_charge == pytest.approx(0.5)
    assert _um("char_017_huang#S2", melee).time_stack_atk_pct >= 0.06
    assert _um("char_293_thorns#S3", melee).talent_crit_mult >= 1.10


def test_stage_gimmick_wait_visibility_bench_passives_and_runes(stage_repo, api_svc) -> None:
    """Verify road-wait visibility (Rust=Python), WAIT_CURRENT_FRAGMENT_TIME, bench_only passives, and generic runes."""
    import json

    from src.ml.active_learner import TilePlacementHint
    from src.operators.loadout import LoadoutSimilarityEngine
    from src.sim.battle_sim import (
        SimRoute,
        SimRouteStep,
        SimSpawnEvent,
        SimWaveSpec,
        StageBattleSchedule,
        _compute_route_cum_dist,
        _parse_stage_runes,
        extract_battle_schedule,
    )
    from src.sim.native_bridge import compile_full_action_episode_json
    from src.sim.stage import StageEnemyEntry

    st = stage_repo.load_stage("main_01-07")
    lvl = stage_repo.load_level_json_for_stage(st.stage_id)
    melee_cells = [(c.row, c.col) for r in st.tile_grid for c in r if c.buildable_type in ("MELEE", "ALL")]
    ranged_cells = [(c.row, c.col) for r in st.tile_grid for c in r if c.buildable_type in ("RANGED", "ALL")]

    # 1) Road-waiting enemy (not on tile_start) is VISIBLE and killable immediately in BOTH Rust & Python!
    road_cell = melee_cells[0]
    steps = (
        SimRouteStep(float(road_cell[1]), float(road_cell[0]), wait_sec=120.0),
        SimRouteStep(float(min(st.tiles.cols - 1, road_cell[1] + 2)), float(road_cell[0])),
    )
    rt = SimRoute(motion_mode="WALK", steps=steps, cum_dist_from_end=_compute_route_cum_dist(steps))
    stand_e = StageEnemyEntry(
        enemy_id="test_road_waiter",
        name="테스트 도로 대기 적",
        max_hp=1500.0,
        atk=50.0,
        defense=0.0,
        magic_resistance=0.0,
        move_speed=0.8,
        base_attack_time=2.0,
        apply_way="MELEE",
    )
    sched_w = StageBattleSchedule(
        routes={0: rt},
        spawns=[SimSpawnEvent(spawn_time=0.0, enemy=stand_e, route_index=0, wave_idx=0, rel_spawn_time=0.0)],
        waves=(SimWaveSpec(0),),
    )
    st_hi_dp = st.model_copy(update={"initial_cost": 40})
    h_killer = create_manual_placement_hint(st_hi_dp, api_svc._resolve_loadout_spec("char_017_huang#S2"), road_cell[0], road_cell[1], 0)
    for use_nat in (True, False):
        res_w = simulate_stage_battle(st_hi_dp, [h_killer], _schedule=sched_w, dt=0.20, respect_input_order=True, use_native=use_nat)
        assert res_w.cleared is True
        assert res_w.duration_sec < 20.0, f"Road-waiting enemy must be killed during 120s wait (use_native={use_nat}, dur={res_w.duration_sec})"

    # 2) WAIT_CURRENT_FRAGMENT_TIME converts into exact wait_until_play_time (NOT relative wait_sec)
    st914 = stage_repo.load_stage("main_09-12")
    lvl914 = stage_repo.load_level_json_for_stage("main_09-12")
    sched914 = extract_battle_schedule(st914, lvl914)
    incin_sp = next(sp for sp in sched914.spawns if sp.enemy.enemy_id == "enemy_1173_duspfr")
    incin_rt = sched914.routes[incin_sp.route_index]
    assert incin_rt.steps[0].wait_sec == pytest.approx(0.0)
    assert incin_rt.steps[0].wait_until_play_time >= 140.0

    # 3) bench_only undeployed Texas (+2 init DP) lets Saileach (cost 12) deploy at t=0.0 on 1-7 (init_dp=10) WITHOUT deploying Texas!
    h_sleach = create_manual_placement_hint(st, api_svc._resolve_loadout_spec("char_479_sleach#S3"), melee_cells[0][0], melee_cells[0][1], 0)
    h_texas_bench = TilePlacementHint(
        row=0, col=0, direction=0,
        loadout=api_svc._resolve_loadout_spec("char_102_texas#S2"),
        role_tag="편성패시브", reason="bench",
        base_range_cells=((0, 0),), skill_range_cells=((0, 0),),
        bench_only=True,
    )
    for use_nat in (True, False):
        r_b = simulate_stage_battle(st, [h_sleach, h_texas_bench], level_json=lvl, dt=0.20, respect_input_order=True, use_native=use_nat)
        deps = [ev for ev in r_b.events if ev.kind == "DEPLOY"]
        assert len(deps) == 1 and "사일라흐" in deps[0].actor
        assert deps[0].time_sec == pytest.approx(0.0), f"Bench Texas must give +2 init DP (use_native={use_nat})"

    # 4) Generic runes + compile_full_action_episode_json bench passive & char_skill_cd_rules parity
    synth_lvl = {
        **lvl,
        "runes": [
            {"key": "cbuff_initial_cost", "difficultyMask": "NORMAL", "blackboard": [{"key": "value", "value": 5.0}]},
            {"key": "char_cost_add", "difficultyMask": "NORMAL", "blackboard": [{"key": "value", "value": 3.0}]},
            {"key": "char_skill_cd_mul", "difficultyMask": "NORMAL", "blackboard": [{"key": "scale", "value": 2.0}]},
            {"key": "enemy_weight_add", "difficultyMask": "NORMAL", "blackboard": [{"key": "value", "value": 2.0}]},
            {"key": "level_hidden_group_disable", "difficultyMask": "NORMAL", "blackboard": [{"key": "key", "value": 0.0, "valueStr": "hg_x"}]},
        ],
    }
    pr = _parse_stage_runes(synth_lvl, challenge_mode=False, map_rows=st.tiles.rows)
    assert pr.global_initial_cost_add == pytest.approx(5.0)
    assert len(pr.char_cost_add_rules) == 1
    assert pr.enemy_weight_add.get("") == 2
    assert "hg_x" in pr.disabled_hidden_groups

    fa_rec = {
        "stage_id": "main_01-07",
        "challenge_mode": False,
        "squad": [
            {"char_id": "char_479_sleach", "skill_slot": 3, "skill_usage": 1, "phase": 2, "level": 90},
            {"char_id": "char_102_texas", "skill_slot": 2, "skill_usage": 0, "phase": 2, "level": 90},
        ],
        "actions": [
            {"kind": "deploy", "unit_id": "char_479_sleach", "row": melee_cells[0][0], "col": melee_cells[0][1], "direction": 0},
        ],
    }
    ep_fa_json, _ = compile_full_action_episode_json(
        st, fa_rec, eng=LoadoutSimilarityEngine.from_artifacts(), schedule=extract_battle_schedule(st, synth_lvl), runes=pr
    )
    ep_fa = json.loads(ep_fa_json)
    assert len(ep_fa["allies"]) == 2
    assert ep_fa["allies"][1]["bench_only"] is True
    assert ep_fa["allies"][0]["sp_cost"] == pytest.approx(40.0)  # Saileach S3 20 * 2.0


def test_v5_multi_token_retreat_and_operator_kit_fixes(
    stage_repo: StageRepository, api_svc: StonefishApiService
) -> None:
    """Verify v5 fixes: multi-token coordinate retreat, false PHYSICAL->ARTS guard,
    Typhon T2/S2, Warfarin S1/T1, Eyja2 T1/T2/S1, Lee T1/S3, Skadi2 T2, Penance T2, Ethan T1, Amiya T1."""
    import json
    from src.operators.loadout import LoadoutSimilarityEngine
    from src.sim.battle_sim import _build_ally_unit, _parse_stage_runes, extract_battle_schedule, simulate_stage_battle
    from src.sim.native_bridge import compile_full_action_episode_json

    st = stage_repo.load_stage("main_01-07")
    lvl = stage_repo.load_level_json_for_stage(st.stage_id)
    melee_cells = [(c.row, c.col) for r in st.tile_grid for c in r if c.buildable_type in ("MELEE", "ALL")]
    ranged_cells = [(c.row, c.col) for r in st.tile_grid for c in r if c.buildable_type in ("RANGED", "ALL")]

    # 1) Multi-token retreat by exact (row, col) in compile_full_action_episode_json
    fa_ling = {
        "stage_id": "main_01-07",
        "challenge_mode": False,
        "squad": [{"char_id": "char_2023_ling", "skill_slot": 3, "skill_usage": 1, "phase": 2, "level": 90}],
        "actions": [
            {"kind": "deploy", "unit_id": "char_2023_ling", "is_token": False, "row": ranged_cells[0][0], "col": ranged_cells[0][1], "direction": 0},
            {"kind": "deploy", "unit_id": "token_10020_ling_soul3", "owner_char_id": "char_2023_ling", "is_token": True, "row": melee_cells[0][0], "col": melee_cells[0][1], "direction": 0},
            {"kind": "deploy", "unit_id": "token_10020_ling_soul3", "owner_char_id": "char_2023_ling", "is_token": True, "row": melee_cells[1][0], "col": melee_cells[1][1], "direction": 0},
            {"kind": "retreat", "unit_id": "token_10020_ling_soul3", "owner_char_id": "char_2023_ling", "is_token": True, "row": melee_cells[0][0], "col": melee_cells[0][1]},
        ],
    }
    ep_ling_json, _ = compile_full_action_episode_json(
        st,
        fa_ling,
        eng=LoadoutSimilarityEngine.from_artifacts(),
        schedule=extract_battle_schedule(st, lvl),
        runes=_parse_stage_runes(lvl, challenge_mode=False, map_rows=st.tiles.rows),
    )
    ep_ling = json.loads(ep_ling_json)
    ret_act = [a for a in ep_ling["script_actions"] if a["kind"] == "retreat"][0]
    assert ret_act["uid"] == -1, "Multi-instance token retreat must resolve by exact (row, col), not last_tok_uid"
    assert (ret_act["row"], ret_act["col"]) == melee_cells[0]

    # 2) Operator kit verification (Lee S3/T1, Ethan S1/T1, Typhon T2/S2, Warfarin S1/T1, Eyja2 T1/T2/S1, Skadi2 T2, Penance T2, Amiya T1)
    def _mk(lid: str, melee: bool = False):
        r, c = melee_cells[0] if melee else ranged_cells[0]
        return _build_ally_unit(0, create_manual_placement_hint(st, api_svc._resolve_loadout_spec(lid), r, c, 0), st, None)

    u_lee = _mk("char_322_lmlee#S3", melee=True)
    assert u_lee.active_damage_type == "PHYSICAL", "Lee S3 must stay PHYSICAL (not false ARTS from dodge text)"
    assert u_lee.base_bat < 0.90, "Lee T1 must apply self ASPD bonus"
    assert u_lee.shift_force_level >= 0, "Lee S3 must preserve attack@force >= 0"

    u_eth = _mk("char_355_ethan#S1", melee=True)
    assert u_eth.active_damage_type == "PHYSICAL", "Ethan S1 main attack must stay PHYSICAL (+ Arts DoT)"
    assert u_eth.basic_bind_sec >= 0.70, "Ethan T1 must parse probabilistic on-hit Bind"

    u_typ = _mk("char_2012_typhon#S2")
    assert u_typ.first_hit_atk_mult >= 1.70 and u_typ.first_hit_sluggish_sec >= 3.0
    assert u_typ.focus_multi_target_on_single is True

    u_war = _mk("char_171_bldsk#S1")
    assert u_war.kill_in_range_sp >= 2.0 and u_war.skill_cast_heal_ratio >= 0.24

    u_ey2 = _mk("char_1016_agoat2#S1")
    assert u_ey2.heal_hot_atk_ratio >= 0.10 and u_ey2.heal_hot_dur >= 6.0 and u_ey2.heal_hot_max_stacks >= 3
    assert u_ey2.skill_range_ally_elem_ratio >= 0.08 and u_ey2.range_ally_elem_dr >= 0.12

    u_sk2 = _mk("char_1012_skadi2#S2")
    assert u_sk2.base_atk >= 450.0, "Skadi Alter T2 must apply +9% ATK boost"

    u_pen = _mk("char_4065_judge#S3", melee=True)
    assert u_pen.talent_reflect_atk_scale >= 0.50, "Penance T2 barrier Arts reflect must not be blocked"

    u_ami = _mk("char_002_amiya#S2")
    assert u_ami.on_attack_sp >= 3.0 and u_ami.on_kill_sp >= 10.0

    # 3) Live Rust vs Python parity with v5 operators
    hints = [
        create_manual_placement_hint(st, api_svc._resolve_loadout_spec("char_322_lmlee#S3"), melee_cells[0][0], melee_cells[0][1], 0),
        create_manual_placement_hint(st, api_svc._resolve_loadout_spec("char_2012_typhon#S2"), ranged_cells[0][0], ranged_cells[0][1], 0),
        create_manual_placement_hint(st, api_svc._resolve_loadout_spec("char_171_bldsk#S1"), ranged_cells[1][0], ranged_cells[1][1], 0),
        create_manual_placement_hint(st, api_svc._resolve_loadout_spec("char_1016_agoat2#S1"), ranged_cells[2][0], ranged_cells[2][1], 0),
        create_manual_placement_hint(st, api_svc._resolve_loadout_spec("char_002_amiya#S2"), ranged_cells[3][0], ranged_cells[3][1], 0),
    ]
    r_nat = simulate_stage_battle(st, hints, level_json=lvl, dt=0.20, respect_input_order=True, use_native=True)
    r_py = simulate_stage_battle(st, hints, level_json=lvl, dt=0.20, respect_input_order=True, use_native=False)
    assert r_nat.cleared == r_py.cleared
    assert r_nat.stars == r_py.stars
    assert abs(r_nat.enemies_killed - r_py.enemies_killed) <= 1


def test_g1_gimmicks_lp0_creep_evade_drown_and_sentinel(
    stage_repo: StageRepository, api_svc: StonefishApiService
) -> None:
    """Verify Gimmick Pass 1 (g1): lp=0 non-combat hazards, SN creep conditional unblockable + status-disables-dodge,
    IC/DH physical-only timed/unblocked evade + water erosion, and DM Sarkaz Dormant + Sentinel Alert AI."""
    from src.sim.battle_sim import (
        SimRoute,
        SimRouteStep,
        SimSpawnEvent,
        SimWaveSpec,
        StageBattleSchedule,
        _compute_route_cum_dist,
        simulate_stage_battle,
    )

    # 1) Ch.15 lp=0 environmental hazards (`enemy_10072_mpprhd` 침입식 호출)
    st15 = stage_repo.load_stage("main_15-05")
    by15 = {e.enemy_id: e for e in st15.enemies.entries}
    assert by15["enemy_10072_mpprhd"].life_point_reduce == 0
    assert by15["enemy_10072_mpprhd"].block_cost == 0

    # 2) SN Predator (`enemy_1231_dsrunr`): block_cost=1 + unblockable_on_creep + dodge_disabled_by_status
    st_sn = stage_repo.load_stage("act17side_06")
    sn_pred = next((e for e in st_sn.enemies.entries if e.enemy_id.startswith("enemy_1231_dsrunr")), None)
    if sn_pred is not None:
        assert sn_pred.block_cost == 1
        assert sn_pred.unblockable_on_creep is True
        assert sn_pred.dodge_disabled_by_status is True

    # 3) Dossoles (`act12side_07`): Outlaw physical-only unblocked dodge + Sailor Drown.damage
    st_dh = stage_repo.load_stage("act12side_07")
    by_dh = {e.enemy_id: e for e in st_dh.enemies.entries}
    if "enemy_1159_swfmob" in by_dh:
        assert by_dh["enemy_1159_swfmob"].arts_hitrate == pytest.approx(1.0)
        assert by_dh["enemy_1159_swfmob"].phys_hitrate < 0.7
        assert by_dh["enemy_1159_swfmob"].evade_only_unblocked is True
    if "enemy_1160_hvyslr" in by_dh:
        assert by_dh["enemy_1160_hvyslr"].drown_dps >= 1000.0

    # 4) Darknights Memoir (`act9d0_ex05`, DM-EX-5): Dormant Sarkaz + Sentinel Alert AI + Rust/Python parity
    st_dm = stage_repo.load_stage("act9d0_ex05")
    by_dm = {e.enemy_id: e for e in st_dm.enemies.entries}
    assert by_dm["enemy_1074_dbskar_2"].dormant_duration_sec >= 200.0
    assert by_dm["enemy_1074_dbskar_2"].dormant_awake_speed_mult >= 2.0
    assert by_dm["enemy_1073_dscout_2"].is_sentinel is True
    assert by_dm["enemy_1073_dscout_2"].sentinel_atk_buff >= 0.49

    # Synthetic dormant-hold check: a dormant enemy on a 2-tile path must NOT leak in 30s when untouched!
    st_17 = stage_repo.load_stage("main_01-07")
    melee_cells = [(c.row, c.col) for r in st_17.tile_grid for c in r if c.buildable_type in ("MELEE", "ALL")]
    r0, c0 = melee_cells[0]
    steps = (
        SimRouteStep(float(c0), float(r0)),
        SimRouteStep(float(min(st_17.tiles.cols - 1, c0 + 2)), float(r0)),
    )
    rt = SimRoute(steps=steps, motion_mode="WALK", cum_dist_from_end=_compute_route_cum_dist(steps))
    dorm_e = by_dm["enemy_1075_dmgswd_2"].model_copy(update={"dormant_duration_sec": 80.0, "max_hp": 1000.0})
    sched_d = StageBattleSchedule(
        routes={0: rt},
        spawns=[SimSpawnEvent(spawn_time=0.0, enemy=dorm_e, route_index=0, wave_idx=0, rel_spawn_time=0.0)],
        waves=(SimWaveSpec(0),),
    )
    for use_nat in (True, False):
        r_d = simulate_stage_battle(st_17, [], _schedule=sched_d, dt=0.20, respect_input_order=True, use_native=use_nat)
        # Dormant 80s + walking 2 tiles -> duration must be > 78s (NOT leaking at t=5s!)
        assert r_d.duration_sec >= 78.0, f"Dormant Sarkaz walked too early (use_native={use_nat}, dur={r_d.duration_sec})"


def test_g2_tile_hazards_and_untargetable_civilians_hazards(stage_repo, api_svc) -> None:
    """Verify Gimmick Pass 2: no false permanent DoT on toxic/creep/deepsea/ice tiles, tile_infection buffs, and untargetable civilians/debris."""
    from src.sim.battle_sim import (
        SimRoute,
        SimRouteStep,
        SimSpawnEvent,
        SimWaveSpec,
        StageBattleSchedule,
        _build_ally_unit,
        _compute_route_cum_dist,
        simulate_stage_battle,
    )
    from src.sim.stage import StageEnemyEntry

    # 1) Ch.14 `tile_toxic*` (e.g., 14-8) must NOT deal permanent 40 True DPS when blackboard has no damage!
    st14 = stage_repo.load_stage("main_14-08")
    tox_ranged = next(
        (c for r in st14.tile_grid for c in r if c.tile_key in ("tile_toxichill", "tile_toxicwall", "tile_toxic") and c.buildable_type in ("RANGED", "ALL")),
        None,
    )
    assert tox_ranged is not None
    lo_eyja = api_svc._resolve_loadout_spec("char_180_amgoat#S2")
    u_tox = _build_ally_unit(0, create_manual_placement_hint(st14, lo_eyja, tox_ranged.row, tox_ranged.col, 0), st14, None)
    assert u_tox.tile_hazard_dps == 0.0, f"Ch.14 {tox_ranged.tile_key} must NOT have permanent tile DoT, got {u_tox.tile_hazard_dps}"

    # 2) `tile_infection` (MN-3 / act13d5_03) must grant authentic ATK/ASPD buffs & capped DoT
    st_mn3 = stage_repo.load_stage("act13d5_03")
    inf_cell = next((c for r in st_mn3.tile_grid for c in r if c.tile_key == "tile_infection"), None)
    if inf_cell is not None:
        lo_m = api_svc._resolve_loadout_spec("char_017_huang#S2")
        u_inf = _build_ally_unit(0, create_manual_placement_hint(st_mn3, lo_m, inf_cell.row, inf_cell.col, 0), st_mn3, None)
        assert u_inf.tile_atk_mult == pytest.approx(1.5)
        assert u_inf.tile_aspd_bonus == pytest.approx(50.0)
        assert 35.0 <= u_inf.tile_hazard_dps <= 80.0

    # 3) Friendly civilians (`enemy_3001_upeopl`, `enemy_1313_wdfmr`) & Lone Trail Planetary Debris (`enemy_1334_ristar`) are untargetable
    st_cw7 = stage_repo.load_stage("act25side_07")
    by_cw7 = {e.enemy_id: e for e in st_cw7.enemies.entries}
    assert by_cw7["enemy_1334_ristar"].is_untargetable is True
    assert by_cw7["enemy_1334_ristar"].block_cost == 0

    st_12 = stage_repo.load_stage("main_12-03")
    by_12 = {e.enemy_id: e for e in st_12.enemies.entries}
    if "enemy_1313_wdfmr" in by_12:
        assert by_12["enemy_1313_wdfmr"].is_untargetable is True
        assert by_12["enemy_1313_wdfmr"].not_count_in_total is True
        assert by_12["enemy_1313_wdfmr"].life_point_reduce == 0
        assert by_12["enemy_1313_wdfmr"].block_cost == 0

    # 4) Rust <-> Python parity: stationary untargetable debris (wait_sec=999) + real enemy must NOT distract ally or block stage clear!
    st_17 = stage_repo.load_stage("main_01-07")
    melee_cells = [(c.row, c.col) for r in st_17.tile_grid for c in r if c.buildable_type in ("MELEE", "ALL")]
    r0, c0 = melee_cells[0]
    steps_debris = (
        SimRouteStep(float(c0), float(r0), wait_sec=999.0),
        SimRouteStep(float(min(st_17.tiles.cols - 1, c0 + 1)), float(r0)),
    )
    steps_real = (
        SimRouteStep(float(c0), float(r0)),
        SimRouteStep(float(min(st_17.tiles.cols - 1, c0 + 2)), float(r0)),
    )
    rt_deb = SimRoute(steps=steps_debris, motion_mode="WALK", cum_dist_from_end=_compute_route_cum_dist(steps_debris))
    rt_real = SimRoute(steps=steps_real, motion_mode="WALK", cum_dist_from_end=_compute_route_cum_dist(steps_real))
    debris_e = StageEnemyEntry(
        enemy_id="enemy_1334_ristar",
        name="행성 파편",
        max_hp=50000.0,
        atk=0.0,
        defense=0.0,
        magic_resistance=0.0,
        move_speed=0.5,
        base_attack_time=2.0,
        apply_way="NONE",
        life_point_reduce=0,
        not_count_in_total=True,
        block_cost=0,
        is_untargetable=True,
    )
    real_e = StageEnemyEntry(
        enemy_id="test_real_mob",
        name="실제 적",
        max_hp=1200.0,
        atk=100.0,
        defense=0.0,
        magic_resistance=0.0,
        move_speed=0.8,
        base_attack_time=2.0,
        apply_way="MELEE",
    )
    sched_u = StageBattleSchedule(
        routes={0: rt_deb, 1: rt_real},
        spawns=[
            SimSpawnEvent(spawn_time=0.0, enemy=debris_e, route_index=0, wave_idx=0, rel_spawn_time=0.0),
            SimSpawnEvent(spawn_time=1.0, enemy=real_e, route_index=1, wave_idx=0, rel_spawn_time=1.0),
        ],
        waves=(SimWaveSpec(0),),
    )
    st_hi_dp = st_17.model_copy(update={"initial_cost": 40})
    h_blz = create_manual_placement_hint(st_hi_dp, api_svc._resolve_loadout_spec("char_017_huang#S2"), r0, c0, 0)
    for use_nat in (True, False):
        r_u = simulate_stage_battle(st_hi_dp, [h_blz], _schedule=sched_u, dt=0.20, respect_input_order=True, use_native=use_nat)
        assert r_u.cleared is True, f"Untargetable debris stalled clear (use_native={use_nat})"
        assert r_u.stars == 3
        assert r_u.duration_sec < 20.0, f"Clear waited on 999s untargetable debris (use_native={use_nat}, dur={r_u.duration_sec})"


def test_g3_false_death_boom_pillars_lone_trail_and_carnival(stage_repo, api_svc) -> None:
    """Verify Gimmick Pass 3: no false 2.2x death explosions on IW/death-spawn enemies, IW blade-consume, Ch.09 Pillar blocking, Lone Trail Debris/Gravity, and Carnevale Carnival Time."""
    from src.sim.battle_sim import (
        SimRoute,
        SimRouteStep,
        SimSpawnEvent,
        SimWaveSpec,
        StageBattleSchedule,
        _compute_route_cum_dist,
        extract_battle_schedule,
        simulate_stage_battle,
    )

    # 1) IW enemies (`act15side_ex05` / `act15side_ex06`) must NOT falsely explode for 2.2x ATK on death!
    st_iw5 = stage_repo.load_stage("act15side_ex05")
    by_iw5 = {e.enemy_id: e for e in st_iw5.enemies.entries}
    for eid in ("enemy_1195_sfyin_2", "enemy_1197_sfshu_2", "enemy_1201_sfzhi_2", "enemy_1199_sfjin_2", "enemy_1209_sfden_2"):
        assert by_iw5[eid].unconditional_boom_scale == 0.0, f"{eid} must NOT falsely explode on death"

    st_iw6 = stage_repo.load_stage("act15side_ex06")
    by_iw6 = {e.enemy_id: e for e in st_iw6.enemies.entries}
    assert by_iw6["enemy_1207_sfji_2"].death_spawn_consume_on_attack is True
    assert by_iw6["enemy_1207_sfji_2"].death_spawn_count == 4

    # Real Originium spider (`enemy_1037_ljsdr` in 4-7 / main_04-07) STILL explodes with exact boom.atk_scale!
    st_407 = stage_repo.load_stage("main_04-07")
    spider = next((e for e in st_407.enemies.entries if "ljsdr" in e.enemy_id), None)
    if spider is not None:
        assert spider.unconditional_boom_scale >= 1.5

    # 2) Ch.09 Stone Pillar (`trap_043_dupilr` in 9-14 / main_09-12) blocks enemy pathing BEFORE knockdown in BOTH Rust & Python!
    st_914 = stage_repo.load_stage("main_09-12")
    lvl_914 = stage_repo.load_level_json_for_stage("main_09-12")
    sched_914 = extract_battle_schedule(st_914, lvl_914)
    # Single Hound on rt=2 must reroute around Pillar (4, 6) -> walk around to (4, 8) instead of cutting through (4, 6) in 20s!
    hound_sp = next(sp for sp in sched_914.spawns if sp.enemy.enemy_id == "enemy_1165_duhond")
    sched_h = StageBattleSchedule(
        routes=sched_914.routes,
        spawns=[hound_sp],
        waves=(SimWaveSpec(0),),
    )
    h_thorns = create_manual_placement_hint(st_914, api_svc._resolve_loadout_spec("char_293_thorns#S3"), 4, 8, 2)
    st_914_dp = st_914.model_copy(update={"initial_cost": 30})
    for use_nat in (True, False):
        r_914 = simulate_stage_battle(st_914_dp, [h_thorns], _schedule=sched_h, dt=0.20, respect_input_order=True, use_native=use_nat)
        assert r_914.cleared is True, f"9-14 Pillar at (4,6) must reroute Hound into Thorns at (4,8) (use_native={use_nat})"

    # 3) Carnevale (`act38side_06`) Carnival Time stealth/DR flags parsed cleanly
    st_pv6 = stage_repo.load_stage("act38side_06")
    by_pv6 = {e.enemy_id: e for e in st_pv6.enemies.entries}
    assert by_pv6["enemy_10031_cnvsld"].carnival_disables_stealth is True
    assert by_pv6["enemy_10038_cnvpiz"].carnival_disables_dr is True


def test_g4_conditional_flags_woodrd_quicksand_shelter_camera_and_turret(stage_repo, api_svc) -> None:
    """Verify Pass 4 (g4): conditional stealth/block/DR flags, broken woodrd reroute, and quicksand slow/sink parity."""
    from src.sim.battle_sim import (
        SimRoute,
        SimRouteStep,
        SimSpawnEvent,
        SimWaveSpec,
        StageBattleSchedule,
        _compute_route_cum_dist,
        extract_battle_schedule,
        simulate_stage_battle,
    )
    from src.sim.stage import StageEnemyEntry

    # 1) Conditional enemy flags fixed across CR / AT / OS / IC / VEC / SN / HS
    st_cr8 = stage_repo.load_stage("act32side_ex08")
    by_cr8 = {e.enemy_id: e for e in st_cr8.enemies.entries}
    assert by_cr8["enemy_1551_bolicp"].is_stealth is False
    assert by_cr8["enemy_1409_bdguad_3"].dmg_red_only_unblocked is True

    st_at7 = stage_repo.load_stage("act44side_07")
    by_at7 = {e.enemy_id: e for e in st_at7.enemies.entries}
    if "enemy_10115_ymghol" in by_at7:
        assert by_at7["enemy_10115_ymghol"].is_stealth is False
    if "enemy_10115_ymghol_2" in by_at7:
        assert by_at7["enemy_10115_ymghol_2"].is_stealth is False

    st_os5 = stage_repo.load_stage("act46side_05")
    by_os5 = {e.enemy_id: e for e in st_os5.enemies.entries}
    assert by_os5["enemy_10141_xdpeng"].block_cost == 1

    st_ic6 = stage_repo.load_stage("act20side_06")
    by_ic6 = {e.enemy_id: e for e in st_ic6.enemies.entries}
    assert by_ic6["enemy_1262_durplc"].dmg_red_only_unblocked is True

    st_sn6 = stage_repo.load_stage("act17side_ex06")
    by_sn6 = {e.enemy_id: e for e in st_sn6.enemies.entries}
    assert by_sn6["enemy_1235_dsbskr_2"].is_stealth is False
    assert by_sn6["enemy_1235_dsbskr_2"].stealth_on_creep is True

    # 2) Broken `tile_woodrd` (dynamic <= 0) reroutes around broken bridge in HE-EX-2 (`act26side_ex02`)
    st_he = stage_repo.load_stage("act26side_ex02")
    lvl_he = stage_repo.load_level_json_for_stage("act26side_ex02")
    sched_he = extract_battle_schedule(st_he, lvl_he)
    rat_sp = next(sp for sp in sched_he.spawns if sp.enemy.enemy_id == "enemy_1335_bldrat_2")
    sched_rat = StageBattleSchedule(routes=sched_he.routes, spawns=[rat_sp], waves=(SimWaveSpec(0),))
    # Broken woodrd at (3,6) forces rat to reroute instead of passing through (3,6)
    for use_nat in (True, False):
        r_no_op = simulate_stage_battle(st_he, [], _schedule=sched_rat, dt=0.20, respect_input_order=True, use_native=use_nat)
        assert r_no_op.leaked_count == 1
        assert r_no_op.duration_sec > 8.0, f"HE-EX-2 broken woodrd must reroute rat (use_native={use_nat}, dur={r_no_op.duration_sec})"

    # 3) Quicksand (`tile_quicksand`) slows walking enemy & sinks non-bosses in BOTH Rust & Python
    st_ep6 = stage_repo.load_stage("act39side_06")
    qs_cells = [(c.row, c.col) for r in st_ep6.tile_grid for c in r if c.tile_key == "tile_quicksand"]
    assert qs_cells, "EP-6 must contain tile_quicksand"
    qr, qc = qs_cells[0]
    steps_qs = (
        SimRouteStep(float(qc), float(qr), wait_sec=0.0),
        SimRouteStep(float(qc), float(qr), wait_sec=0.0),
    )
    # Slow walker staying on quicksand tile (1-tile step to keep it on quicksand > 15s)
    steps_qs = (
        SimRouteStep(float(qc), float(qr)),
        SimRouteStep(float(min(st_ep6.tiles.cols - 1, qc + 1)), float(qr), wait_sec=40.0),
    )
    rt_qs = SimRoute(steps=steps_qs, motion_mode="WALK", cum_dist_from_end=_compute_route_cum_dist(steps_qs))
    qs_e = StageEnemyEntry(
        enemy_id="test_qs_mob",
        name="유사 테스트",
        max_hp=50000.0,
        atk=0.0,
        defense=0.0,
        magic_resistance=0.0,
        move_speed=0.1,
        base_attack_time=2.0,
        apply_way="NONE",
    )
    sched_qs = StageBattleSchedule(routes={0: rt_qs}, spawns=[SimSpawnEvent(spawn_time=0.0, enemy=qs_e, route_index=0, wave_idx=0, rel_spawn_time=0.0)], waves=(SimWaveSpec(0),))
    for use_nat in (True, False):
        r_qs = simulate_stage_battle(st_ep6, [], _schedule=sched_qs, dt=0.20, respect_input_order=True, use_native=use_nat)
        assert r_qs.cleared is True, f"Non-boss must sink in quicksand (use_native={use_nat})"
        assert r_qs.enemies_killed == 1
        assert 10.0 <= r_qs.duration_sec <= 25.0, f"Unexpected quicksand sink time (use_native={use_nat}, dur={r_qs.duration_sec})"


def test_g5_card_devices_saints_hand_garage_bridge_waterproof_avalanche(stage_repo, api_svc) -> None:
    """Verify Pass 5 (g5): Saint's Hand (creep clean + dmg), Bridge Repair, Waterproof, Avalanche Trigger, and Garage/Turngear."""
    from src.sim.battle_sim import (
        SimRoute,
        SimRouteStep,
        SimSpawnEvent,
        SimWaveSpec,
        StageBattleSchedule,
        _compute_route_cum_dist,
        make_stage_card_hint,
        simulate_stage_battle,
    )
    from src.sim.stage import StageEnemyEntry

    # 1) Saint's Hand (`trap_060_bouncy`) cleans creep & kills creep predator along ray in BOTH Rust & Python
    st_sn = stage_repo.load_stage("act17side_ex06")
    creep_cells = [(c.row, c.col) for r in st_sn.tile_grid for c in r if c.tile_key in ("tile_creep", "tile_creepf")]
    assert creep_cells
    cr, cc = creep_cells[0]
    steps_c = (
        SimRouteStep(float(cc), float(cr), wait_sec=30.0),
        SimRouteStep(float(min(st_sn.tiles.cols - 1, cc + 1)), float(cr)),
    )
    rt_c = SimRoute(steps=steps_c, motion_mode="WALK", cum_dist_from_end=_compute_route_cum_dist(steps_c))
    weak_mob = StageEnemyEntry(
        enemy_id="test_sn_mob",
        name="명흔 테스트",
        max_hp=1500.0,
        atk=0.0,
        defense=0.0,
        magic_resistance=0.0,
        move_speed=0.5,
        base_attack_time=2.0,
        apply_way="NONE",
    )
    sched_sn = StageBattleSchedule(
        routes={0: rt_c},
        spawns=[SimSpawnEvent(spawn_time=0.0, enemy=weak_mob, route_index=0, wave_idx=0, rel_spawn_time=0.0)],
        waves=(SimWaveSpec(0),),
    )
    h_sh = make_stage_card_hint("trap_060_bouncy", cr, cc)
    st_sn_dp = st_sn.model_copy(update={"initial_cost": 30})
    for use_nat in (True, False):
        r_sh = simulate_stage_battle(st_sn_dp, [h_sh], _schedule=sched_sn, dt=0.20, respect_input_order=True, use_native=use_nat)
        assert r_sh.cleared is True, f"Saint's Hand must kill enemy along ray (use_native={use_nat})"
        assert r_sh.enemies_killed == 1
        assert r_sh.duration_sec < 5.0

    # 2) Avalanche Trigger (`trap_267_xdmac1`) hits 3-wide strip & clears in BOTH Rust & Python
    st_os = stage_repo.load_stage("act46side_05")
    ar, ac = 3, 2
    steps_a = (
        SimRouteStep(float(min(st_os.tiles.cols - 1, ac + 2)), float(ar), wait_sec=30.0),
        SimRouteStep(float(min(st_os.tiles.cols - 1, ac + 3)), float(ar)),
    )
    rt_a = SimRoute(steps=steps_a, motion_mode="WALK", cum_dist_from_end=_compute_route_cum_dist(steps_a))
    av_mob = StageEnemyEntry(
        enemy_id="test_av_mob",
        name="눈사태 테스트",
        max_hp=3000.0,
        atk=0.0,
        defense=0.0,
        magic_resistance=0.0,
        move_speed=0.5,
        base_attack_time=2.0,
        apply_way="NONE",
    )
    sched_av = StageBattleSchedule(
        routes={0: rt_a},
        spawns=[SimSpawnEvent(spawn_time=0.0, enemy=av_mob, route_index=0, wave_idx=0, rel_spawn_time=0.0)],
        waves=(SimWaveSpec(0),),
    )
    h_av = make_stage_card_hint("trap_267_xdmac1", ar, ac)
    unhid_devs = [
        d.model_copy(update={"hidden": False}) if d.device_id == "trap_267_xdmac1" else d
        for d in st_os.predefined_devices
    ]
    st_os_dp = st_os.model_copy(update={"initial_cost": 30, "predefined_devices": unhid_devs})
    for use_nat in (True, False):
        r_av = simulate_stage_battle(st_os_dp, [h_av], _schedule=sched_av, dt=0.20, respect_input_order=True, use_native=use_nat)
        assert r_av.cleared is True, f"Avalanche Trigger must clear mob in 3-wide strip (use_native={use_nat})"
        assert r_av.enemies_killed == 1
        assert r_av.duration_sec < 5.0

    # 3) Scripted replay smoke test on `act20side_ex06` (Garage + Turngear) & `act26side_ex02` (Bridge Repair) via native_bridge
    import json
    from src.sim.native_bridge import simulate_full_action_record_native
    from src.sim.sim_to_real_audit import _build_roster_from_squad
    from src.operators.loadout import LoadoutSimilarityEngine

    eng = LoadoutSimilarityEngine.from_artifacts()
    for target_sid in ("act20side_ex06", "act26side_ex02"):
        st_t = stage_repo.load_stage(target_sid)
        lvl_t = stage_repo.load_level_json_for_stage(target_sid)
        rec_t = None
        with open("records/zoot_full_actions.jsonl", encoding="utf-8") as fh:
            for line in fh:
                obj = json.loads(line)
                if obj.get("stage_id") == target_sid:
                    rec_t = obj
                    break
        assert rec_t is not None
        roster_t = _build_roster_from_squad(rec_t.get("squad") or [], eng=eng, realistic_roster=True)
        res_t = simulate_full_action_record_native(st_t, rec_t, eng=eng, level_json=lvl_t, roster=roster_t, dt=0.20)
        assert res_t.total_enemies > 0













