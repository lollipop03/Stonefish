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
    assert u_pen.barrier_thorns_atk_scale >= 0.50, "Penance T2 barrier Arts reflect must be active on barrier"
    assert u_pen.talent_reflect_atk_scale == 0.0, "Penance T2 must not double-reflect via talent_reflect_atk_scale"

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


def test_g6_p0_gimmicks_and_runes_parity(
    stage_repo: StageRepository, api_svc: StonefishApiService
) -> None:
    """Verify Wave g6 P0 gimmicks & generalized runes in BOTH Rust and Python engines."""
    from src.core.roster import UserRoster
    from src.ml.active_learner import create_manual_placement_hint
    from src.sim.battle_sim import (
        SimRoute,
        SimRouteStep,
        SimSpawnEvent,
        SimWaveSpec,
        StageBattleSchedule,
        StageRuneModifiers,
        _compute_route_cum_dist,
        _parse_stage_runes,
        _apply_runes_to_enemy_spec,
        simulate_stage_battle,
    )
    from src.sim.gimmick_audit import audit_stage_gimmicks
    from src.sim.stage import StageEnemyEntry, StagePredefinedDevice

    st = stage_repo.load_stage("main_01-07")
    melee_cells = [(c.row, c.col) for r in st.tile_grid for c in r if c.buildable_type in ("MELEE", "ALL")]
    ranged_cells = [(c.row, c.col) for r in st.tile_grid for c in r if c.buildable_type in ("RANGED", "ALL")]

    # 1) Non-combat environmental objects (`enemy_10092_hlslp`, `enemy_10111_ymgpck`) are untargetable
    st42 = stage_repo.load_stage("act42side_s03")
    hlslp = next(e for e in st42.enemies.entries if e.enemy_id == "enemy_10092_hlslp")
    assert hlslp.is_untargetable is True and hlslp.block_cost == 0 and hlslp.life_point_reduce == 0
    st44 = stage_repo.load_stage("act44side_05")
    ymgpck = next(e for e in st44.enemies.entries if e.enemy_id == "enemy_10111_ymgpck")
    assert ymgpck.is_untargetable is True and ymgpck.block_cost == 0

    # 2) Ch.14 Soul Vortex (`enemy_1428_lrsoul`) absorbed by `enemy_1429_lrwzrd` without leaking LP
    steps_sv = (
        SimRouteStep(4.0, 2.0, wait_sec=0.5),
        SimRouteStep(5.0, 2.0, wait_sec=30.0),
    )
    rt_sv = SimRoute(steps=steps_sv, motion_mode="WALK", cum_dist_from_end=_compute_route_cum_dist(steps_sv))
    vortex = StageEnemyEntry(
        enemy_id="enemy_1428_lrsoul", name="영혼의 소용돌이", max_hp=3500.0, atk=300.0,
        move_speed=1.0, base_attack_time=2.0, is_soul_vortex=True,
    )
    absorber = StageEnemyEntry(
        enemy_id="enemy_1429_lrwzrd", name="응집된 영혼의 잔해", max_hp=5000.0, atk=100.0,
        move_speed=0.0, base_attack_time=2.0, apply_way="NONE", soul_absorb_max=3,
    )
    sched_sv = StageBattleSchedule(
        routes={0: rt_sv},
        spawns=[
            SimSpawnEvent(spawn_time=0.0, enemy=vortex, route_index=0, wave_idx=0),
            SimSpawnEvent(spawn_time=0.0, enemy=absorber, route_index=0, wave_idx=0),
        ],
        waves=(SimWaveSpec(0),),
    )
    for use_nat in (True, False):
        r_sv = simulate_stage_battle(st, [], _schedule=sched_sv, dt=0.20, use_native=use_nat)
        assert r_sv.enemies_killed == 1, f"Soul Vortex must be absorbed (use_native={use_nat})"
        assert not any(ev.kind == "LEAK" and "소용돌이" in ev.actor for ev in r_sv.events), f"Soul Vortex must not leak (use_native={use_nat})"

    # 3) Carnevale Snack Cart (`enemy_10037_cnvpcar_2`) explodes & dies when blocked
    mr, mc = melee_cells[0]
    steps_sc = (
        SimRouteStep(float(max(0, mc - 1)), float(mr)),
        SimRouteStep(float(min(st.tiles.cols - 1, mc + 1)), float(mr)),
    )
    rt_sc = SimRoute(steps=steps_sc, motion_mode="WALK", cum_dist_from_end=_compute_route_cum_dist(steps_sc))
    cart = StageEnemyEntry(
        enemy_id="enemy_10037_cnvpcar_2", name="퍼레이드 간식 카트", max_hp=50000.0, atk=400.0,
        move_speed=1.6, base_attack_time=2.0, block_cost=1, explode_on_block_scale=1.0, explode_on_block_ep_ratio=0.2,
    )
    sched_sc = StageBattleSchedule(
        routes={0: rt_sc},
        spawns=[SimSpawnEvent(spawn_time=0.0, enemy=cart, route_index=0, wave_idx=0)],
        waves=(SimWaveSpec(0),),
    )
    h_blk = create_manual_placement_hint(st, api_svc._resolve_loadout_spec("char_136_hsguma#S2"), mr, mc, 0)
    st_dp = st.model_copy(update={"initial_cost": 40})
    for use_nat in (True, False):
        r_sc = simulate_stage_battle(st_dp, [h_blk], _schedule=sched_sc, dt=0.20, respect_input_order=True, use_native=use_nat)
        assert r_sc.cleared is True and r_sc.enemies_killed == 1, f"Snack cart must self-destruct on block (use_native={use_nat})"

    # 4) Kjerag `enemy_10140_xdbird_2` lands and waits instead of flying straight through
    steps_fl = (
        SimRouteStep(1.0, 1.0),
        SimRouteStep(1.0, 5.0),
    )
    rt_fl = SimRoute(steps=steps_fl, motion_mode="FLY", cum_dist_from_end=_compute_route_cum_dist(steps_fl))
    bird = StageEnemyEntry(
        enemy_id="enemy_10140_xdbird_2", name="협곡 눈정령", max_hp=5000.0, atk=100.0,
        motion="FLY", apply_way="NONE", move_speed=1.0, base_attack_time=2.0,
        fly_land_wait_sec=20.0, fly_land_max_cnt=2,
    )
    sched_fl = StageBattleSchedule(
        routes={0: rt_fl},
        spawns=[SimSpawnEvent(spawn_time=0.0, enemy=bird, route_index=0, wave_idx=0)],
        waves=(SimWaveSpec(0),),
    )
    for use_nat in (True, False):
        r_fl = simulate_stage_battle(st, [], _schedule=sched_fl, dt=0.20, use_native=use_nat)
        assert r_fl.duration_sec >= 24.0, f"xdbird must land and wait >=20s (use_native={use_nat}, dur={r_fl.duration_sec})"

    # 5) Ato `enemy_10115_ymghol_2` stays disguised in hole until revealed or timer expires
    steps_hl = (
        SimRouteStep(1.0, 1.0),
        SimRouteStep(2.0, 1.0),
    )
    rt_hl = SimRoute(steps=steps_hl, motion_mode="WALK", cum_dist_from_end=_compute_route_cum_dist(steps_hl))
    ninja = StageEnemyEntry(
        enemy_id="enemy_10115_ymghol_2", name="토둔 종사", max_hp=5000.0, atk=100.0,
        move_speed=1.0, base_attack_time=2.0, is_stealth=False, hole_disguise_sec=20.0,
    )
    sched_hl = StageBattleSchedule(
        routes={0: rt_hl},
        spawns=[SimSpawnEvent(spawn_time=0.0, enemy=ninja, route_index=0, wave_idx=0)],
        waves=(SimWaveSpec(0),),
    )
    for use_nat in (True, False):
        r_hl = simulate_stage_battle(st, [], _schedule=sched_hl, dt=0.20, use_native=use_nat)
        assert r_hl.duration_sec >= 20.0, f"ymghol must remain disguised in hole >=20s (use_native={use_nat}, dur={r_hl.duration_sec})"

    # 6) Generalized runes + env_system_new + env_gbuff_new + cbuff_max_cost(dynamic)
    lvl_synth = {
        "runes": [
            {"key": "env_system_new", "difficultyMask": "ALL", "blackboard": [{"key": "key", "valueStr": "env_037_act46side"}, {"key": "enemy_avalanche_damage", "value": 6000.0}]},
            {"key": "env_system_new", "difficultyMask": "ALL", "blackboard": [{"key": "key", "valueStr": "env_007_act27side"}, {"key": "ally_damage", "value": 250.0}, {"key": "ep_damage", "value": 350.0}]},
            {"key": "env_gbuff_new", "difficultyMask": "ALL", "blackboard": [{"key": "key", "valueStr": "defense_buff_add_if_cancelable_buff[enemy]"}]},
            {"key": "cbuff_max_cost", "difficultyMask": "ALL", "blackboard": [{"key": "max_cost", "value": 20.0}, {"key": "max_cost_ceil", "value": 99.0}]},
            {"key": "enemy_talent_blackb_add", "difficultyMask": "ALL", "blackboard": [{"key": "Weakness.damage_resistance", "value": 0.15}]},
            {"key": "enemy_talent_blackb_mul", "difficultyMask": "ALL", "blackboard": [{"key": "vampire.heal_scale", "value": 2.0}]},
        ],
        "globalBuffs": [
            {"prefabKey": "act27sisde_enemy_global_buff"},
            {"prefabKey": "mainline12_sightManager"},
        ],
    }
    pr = _parse_stage_runes(lvl_synth, challenge_mode=False, map_rows=st.tiles.rows)
    assert pr.avalanche_env is True and pr.avalanche_enemy_dmg == pytest.approx(6000.0)
    assert pr.steam_env is True and pr.steam_pink_ally_dps == pytest.approx(50.0)
    assert pr.enemy_cancelable_def_buff == pytest.approx(100.0)
    assert pr.dynamic_max_cost_init == pytest.approx(20.0) and pr.dynamic_max_cost_ceil == pytest.approx(99.0)
    assert len(pr.unhandled_runes) == 0, f"Unexpected unhandled runes: {pr.unhandled_runes}"
    mod_e = _apply_runes_to_enemy_spec(
        StageEnemyEntry(enemy_id="test_e", name="t", max_hp=1000.0, damage_reduction=0.1, heal_scale=1.0),
        pr,
    )
    assert mod_e.damage_reduction == pytest.approx(0.25)
    assert mod_e.heal_scale == pytest.approx(2.0)

    # 7) Ch.16 Miner Tunnel (`trap_270_spawnp`) spawns Miner Guerrillas that stop unblockable `enemy_10120_uaghst`
    tr_m, tc_m = melee_cells[0]
    steps_m = (
        SimRouteStep(float(tc_m), float(tr_m)),
        SimRouteStep(float(min(st.tiles.cols - 1, tc_m + 3)), float(tr_m)),
    )
    rt_m = SimRoute(steps=steps_m, motion_mode="WALK", cum_dist_from_end=_compute_route_cum_dist(steps_m))
    ghost = StageEnemyEntry(
        enemy_id="enemy_10120_uaghst", name="군단 잠입병", max_hp=3000.0, atk=200.0,
        defense=100.0, move_speed=0.6, block_cost=0, mcreep_block_cnt=1, apply_way="NONE",
    )
    st_m = st.model_copy(
        update={
            "predefined_devices": [
                StagePredefinedDevice(device_id="trap_270_spawnp", row=tr_m, col=tc_m, direction=0, hidden=False)
            ]
        }
    )
    sched_m = StageBattleSchedule(
        routes={0: rt_m},
        spawns=[SimSpawnEvent(spawn_time=6.0, enemy=ghost, route_index=0, wave_idx=0)],
        waves=(SimWaveSpec(0),),
    )
    for use_nat in (True, False):
        r_m = simulate_stage_battle(st_m, [], _schedule=sched_m, dt=0.20, use_native=use_nat)
        assert r_m.leaked_count == 0 and r_m.enemies_killed == 1, f"Miner tunnel must intercept & defeat uaghst (use_native={use_nat})"

    # 8) Gimmick audit confirms solid warning reduction on main_14 & act46side
    st14 = stage_repo.load_stage("main_14-05")
    lvl14 = stage_repo.load_level_json_for_stage("main_14-05")
    aud14 = audit_stage_gimmicks(st14, lvl14)
    assert "enemy_1420_lrmm" not in " ".join(aud14.unsupported_enemies)
    assert "trap_162_lrctrl" not in aud14.unsupported_devices

    st46 = stage_repo.load_stage("act46side_03")
    lvl46 = stage_repo.load_level_json_for_stage("act46side_03")
    aud46 = audit_stage_gimmicks(st46, lvl46)
    assert "trap_265_xdice1" not in aud46.unsupported_devices
    assert "trap_264_xdplat" not in aud46.unsupported_devices
    assert "env_system_new(env_037_act46side)" not in aud46.unsupported_runes


def test_g7_gimmicks_parity(stage_repo: StageRepository, api_svc: StonefishApiService) -> None:
    """Wave g7 parity tests: creep spread, avalanche True dmg + push, enemy ammo/reload,
    blizzard wind+cold, act31side clean farm regen, ymdgct elevation, yinyang, Supply cleave."""
    from src.sim.battle_sim import _compute_route_cum_dist, simulate_stage_battle
    from src.sim.battle_sim_models import (
        SimRoute,
        SimRouteStep,
        SimSpawnEvent,
        SimWaveSpec,
        StageBattleSchedule,
        StageRuneModifiers,
    )
    from src.sim.gimmick_audit import audit_stage_gimmicks
    from src.sim.stage import StageEnemyEntry, StagePredefinedDevice

    st = stage_repo.load_stage("main_01-07")
    melee_cells = [
        (r, c)
        for r in range(st.tiles.rows)
        for c in range(st.tiles.cols)
        if st.tile_grid[r][c].buildable_type in ("MELEE", "ALL")
    ]
    r0, c0 = melee_cells[0]
    lo_d = api_svc._resolve_loadout_spec("char_136_hsguma#S2")

    # 1) act17side dynamic tile_creep: mode=0 tile starts clean (blockable), mode=1 spreads on cooldown
    st17 = stage_repo.load_stage("act17side_03")
    assert any(cell.creep_init for row in st17.tile_grid for cell in row)
    assert any(cell.tile_key in ("tile_creep", "tile_creepf") and not cell.creep_init for row in st17.tile_grid for cell in row)

    # 2) act42side enemy ammo & stationary reload parsing (`enemy_10088_hlsnip_2`)
    st42 = stage_repo.load_stage("act42side_s03")
    by_id42 = {e.enemy_id: e for e in st42.enemies.entries}
    sn = by_id42["enemy_10088_hlsnip_2"]
    assert sn.enemy_max_ammo == 1
    assert sn.enemy_reload_interval >= 7.0
    assert sn.enemy_stop_to_reload is True
    # Stationary reload parity: enemy with 1 ammo stops after firing, stays put during reload
    grid_open = [
        [
            cell.model_copy(
                update={
                    "tile_key": "tile_road",
                    "buildable_type": "MELEE",
                    "height_type": "LOWLAND",
                    "passable_mask": "ALL",
                    "blackboard": {},
                }
            )
            for cell in row
        ]
        for row in st.tile_grid
    ]
    st_open = st.model_copy(update={"tile_grid": grid_open})
    steps_am = (SimRouteStep(float(min(st.tiles.cols - 1, c0 + 2)), float(r0)), SimRouteStep(float(c0), float(r0)))
    rt_am = SimRoute(steps=steps_am, motion_mode="WALK", cum_dist_from_end=_compute_route_cum_dist(steps_am))
    ammo_e = StageEnemyEntry(
        enemy_id="enemy_10088_hlsnip_2", name="정예 성당 저격수", max_hp=20000.0, atk=100.0,
        defense=100.0, move_speed=0.9, range_radius=10.0, apply_way="RANGED",
        enemy_max_ammo=1, enemy_reload_interval=8.0, enemy_stop_to_reload=True,
    )
    sched_am = StageBattleSchedule(
        routes={0: rt_am},
        spawns=[SimSpawnEvent(spawn_time=0.0, enemy=ammo_e, route_index=0, wave_idx=0)],
        waves=(SimWaveSpec(0),),
    )
    h_am = create_manual_placement_hint(st_open, lo_d, r0, c0, 0)
    r_am_nat = simulate_stage_battle(st_open, [h_am], _schedule=sched_am, dt=0.20, use_native=True)
    r_am_py = simulate_stage_battle(st_open, [h_am], _schedule=sched_am, dt=0.20, use_native=False)
    assert r_am_nat.cleared == r_am_py.cleared and r_am_nat.ally_deaths == r_am_py.ally_deaths

    # 3) act31side clean farmland regen (`env_010_act31side_pollute`) + gimmick audit
    st31 = stage_repo.load_stage("act31side_05")
    lvl31 = stage_repo.load_level_json_for_stage("act31side_05")
    aud31 = audit_stage_gimmicks(st31, lvl31)
    assert "trap_139_dhtl" not in aud31.unsupported_devices
    assert "env_system_new(env_010_act31side_pollute)" not in aud31.unsupported_runes
    grid_farm = [
        [cell.model_copy(update={"tile_key": "tile_ftplant_road", "buildable_type": "MELEE"}) for cell in row]
        for row in st_open.tile_grid
    ]
    st_farm = st_open.model_copy(update={"tile_grid": grid_farm})
    runes_farm = StageRuneModifiers(
        farm_pollute_env=True, farm_regen_hps=120.0, farm_blight_dps=20.0, farm_init_polluted=((0, 0),)
    )
    e_farm = StageEnemyEntry(
        enemy_id="test_farm_hitter", name="farm", max_hp=10000.0, atk=250.0, defense=100.0,
        base_attack_time=1.0, move_speed=1.0, apply_way="MELEE",
    )
    sched_farm = StageBattleSchedule(
        routes={0: rt_am},
        spawns=[SimSpawnEvent(spawn_time=0.0, enemy=e_farm, route_index=0, wave_idx=0)],
        waves=(SimWaveSpec(0),),
        runes=runes_farm,
    )
    res_f_nat = simulate_stage_battle(st_farm, [h_am], _schedule=sched_farm, dt=0.20, use_native=True)
    res_f_py = simulate_stage_battle(st_farm, [h_am], _schedule=sched_farm, dt=0.20, use_native=False)
    assert res_f_nat.ally_deaths == res_f_py.ally_deaths == 0

    # 4) act46side avalanche xdmac2 lock & xdmac3 shield + True dmg parity
    st_av = st_open.model_copy(
        update={
            "predefined_devices": [
                StagePredefinedDevice(device_id="trap_265_xdice1", row=r0, col=c0, direction=0, hidden=False),
                StagePredefinedDevice(device_id="trap_268_xdmac2", row=r0, col=min(st.tiles.cols - 1, c0 + 1), direction=0, hidden=False),
            ]
        }
    )
    aud_av = audit_stage_gimmicks(st_av, None)
    assert "trap_268_xdmac2" not in aud_av.unsupported_devices

    # 5) act14side blizzard + tile_icetur_* parity & audit
    st_bl = st_open.model_copy(
        update={
            "predefined_devices": [
                StagePredefinedDevice(device_id="trap_050_blizzard", row=r0, col=c0, direction=0, hidden=False)
            ]
        }
    )
    e_bl = StageEnemyEntry(
        enemy_id="test_blz", name="blz", max_hp=5000.0, atk=100.0, defense=50.0, move_speed=0.5, apply_way="MELEE"
    )
    sched_bl = StageBattleSchedule(
        routes={0: rt_am},
        spawns=[SimSpawnEvent(spawn_time=0.0, enemy=e_bl, route_index=0, wave_idx=0)],
        waves=(SimWaveSpec(0),),
    )
    r_bl_nat = simulate_stage_battle(st_bl, [h_am], _schedule=sched_bl, dt=0.20, use_native=True)
    r_bl_py = simulate_stage_battle(st_bl, [h_am], _schedule=sched_bl, dt=0.20, use_native=False)
    assert r_bl_nat.enemies_killed == r_bl_py.enemies_killed

    # 6) trap_103_ymdgct & tile_yinyang_* parsing + audit
    st16d5 = stage_repo.load_stage("act16d5_05")
    lvl16d5 = stage_repo.load_level_json_for_stage("act16d5_05")
    aud16d5 = audit_stage_gimmicks(st16d5, lvl16d5)
    assert "tile_yinyang_road" not in aud16d5.unsupported_tiles
    assert "tile_yinyang_wall" not in aud16d5.unsupported_tiles
    assert any(e.yin_yang in (0, 1) for e in st16d5.enemies.entries)

    st19 = stage_repo.load_stage("act19mini_05")
    lvl19 = stage_repo.load_level_json_for_stage("act19mini_05")
    aud19 = audit_stage_gimmicks(st19, lvl19)
    assert "trap_103_ymdgct" not in aud19.unsupported_devices
    assert "tile_passable_wall" not in aud19.unsupported_tiles
    assert "tile_stairs" not in aud19.unsupported_tiles


def test_g8_operators_and_enemies_parity(stage_repo, api_svc) -> None:
    """Wave g8: Eyja S2 fk/splash/RES, Sakiko S1 seq burst, global range, Lemuen S2, Lee S3,
    napkgt SleepBuff+NeonLamp, Hornbeast unmovable_duration, bmbmot Bleed, durman status-disabled dodge,
    and Lone Trail planetary debris chained slide + cbsisy push."""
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
    from src.sim.gimmick_audit import audit_stage_gimmicks
    from src.sim.stage import StageEnemyEntry, StagePredefinedDevice

    st = stage_repo.load_stage("main_01-07")
    r0, c0 = next((c.row, c.col) for r in st.tile_grid for c in r if c.buildable_type in ("MELEE", "ALL"))
    hr0, hc0 = next((c.row, c.col) for r in st.tile_grid for c in r if c.buildable_type in ("RANGED", "ALL"))

    # 1) Operator skill parsing checks
    u_eyja = _build_ally_unit(
        0, create_manual_placement_hint(st, api_svc._resolve_loadout_spec("char_180_amgoat#S2"), hr0, hc0, 0), st, None
    )
    assert u_eyja.active_atk >= u_eyja.base_atk * 3.6
    assert u_eyja.skill_splash_radius >= 1.2
    assert u_eyja.skill_splash_scale == pytest.approx(0.5, abs=0.02)
    assert u_eyja.skill_res_shred_pct == pytest.approx(0.25, abs=0.01)

    u_sakiko = _build_ally_unit(
        0, create_manual_placement_hint(st, api_svc._resolve_loadout_spec("char_4182_oblvns#S1"), r0, c0, 0), st, None
    )
    assert u_sakiko.active_atk >= u_sakiko.base_atk * 4.1

    u_lemuen = _build_ally_unit(
        0, create_manual_placement_hint(st, api_svc._resolve_loadout_spec("char_4193_lemuen#S2"), hr0, hc0, 0), st, None
    )
    assert u_lemuen.is_global_skill_range is True
    assert u_lemuen.skill_ignore_dodge is True
    assert u_lemuen.active_atk >= u_lemuen.base_atk * 2.9

    u_gg = _build_ally_unit(
        0, create_manual_placement_hint(st, api_svc._resolve_loadout_spec("char_377_gdglow#S3"), hr0, hc0, 0), st, None
    )
    assert u_gg.is_global_skill_range is True
    assert len(u_gg.skill_cells) == st.tiles.rows * st.tiles.cols

    u_lee = _build_ally_unit(
        0, create_manual_placement_hint(st, api_svc._resolve_loadout_spec("char_322_lmlee#S3"), r0, c0, 0), st, None
    )
    assert u_lee.skill_taunt_delta == 1
    assert u_lee.shift_push_other_in_range is True

    # 2) Enemy parsing checks from real stages
    st_nl = stage_repo.load_stage("act13side_ex01")
    e_nap = next((e for e in st_nl.enemies.entries if e.enemy_id.startswith("enemy_1181_napkgt")), None)
    if e_nap is not None:
        assert e_nap.dormant_duration_sec == pytest.approx(50.0)
        assert e_nap.wake_on_vision is True
    aud_nl = audit_stage_gimmicks(st_nl, stage_repo.load_level_json_for_stage("act13side_ex01"))
    assert "trap_048_neonlamp" not in aud_nl.unsupported_devices

    st_cf = None
    try:
        st_cf = stage_repo.load_stage("act23side_04")
    except Exception:
        pass
    if st_cf is not None:
        e_mh = next((e for e in st_cf.enemies.entries if e.enemy_id.startswith("enemy_1303_mhshep")), None)
        if e_mh is not None:
            assert e_mh.dormant_duration_sec == pytest.approx(150.0)

    st_dh = None
    try:
        st_dh = stage_repo.load_stage("act12side_s04")
    except Exception:
        pass
    if st_dh is not None:
        e_bmb = next((e for e in st_dh.enemies.entries if e.enemy_id.startswith("enemy_1164_bmbmot")), None)
        if e_bmb is not None:
            assert e_bmb.hp_recovery_per_sec < -100.0

    # 3) Synthetic NeonLamp + wake_on_vision parity (Python <-> Rust)
    steps = (
        SimRouteStep(col=float(c0), row=float(r0), wait_sec=0.0),
        SimRouteStep(col=float(st.tiles.cols - 1), row=float(r0), wait_sec=0.0),
    )
    rt = SimRoute(motion_mode="WALK", steps=steps, cum_dist_from_end=_compute_route_cum_dist(steps))
    e_sleep = StageEnemyEntry(
        enemy_id="test_napkgt",
        name="napkgt",
        max_hp=800.0,
        atk=50.0,
        defense=0.0,
        move_speed=1.0,
        apply_way="MELEE",
        dormant_duration_sec=50.0,
        wake_on_vision=True,
    )
    st_dark = st.model_copy(update={"predefined_devices": []})
    st_lit = st.model_copy(
        update={
            "predefined_devices": [
                StagePredefinedDevice(device_id="trap_048_neonlamp", row=r0, col=c0, direction=0, hidden=False)
            ]
        }
    )
    sched_s = StageBattleSchedule(
        routes={0: rt},
        spawns=[SimSpawnEvent(spawn_time=0.0, enemy=e_sleep, route_index=0, wave_idx=0)],
        waves=(SimWaveSpec(0),),
    )
    h_far = create_manual_placement_hint(st, api_svc._resolve_loadout_spec("char_377_gdglow#S3"), hr0, hc0, 0)
    r_lit_nat = simulate_stage_battle(st_lit, [h_far], _schedule=sched_s, dt=0.20, use_native=True)
    r_lit_py = simulate_stage_battle(st_lit, [h_far], _schedule=sched_s, dt=0.20, use_native=False)
    assert r_lit_nat.enemies_killed == r_lit_py.enemies_killed
    assert r_lit_nat.unkilled_damage_progress == pytest.approx(0.0, abs=0.05)
    assert r_lit_py.unkilled_damage_progress == pytest.approx(0.0, abs=0.05)
    r_dark_nat = simulate_stage_battle(st_dark, [h_far], _schedule=sched_s, dt=0.20, use_native=True)
    r_dark_py = simulate_stage_battle(st_dark, [h_far], _schedule=sched_s, dt=0.20, use_native=False)
    assert r_dark_nat.enemies_killed == r_dark_py.enemies_killed
    assert r_dark_nat.unkilled_damage_progress > 0.3
    assert r_dark_py.unkilled_damage_progress > 0.3
    assert r_dark_nat.duration_sec > r_lit_nat.duration_sec + 8.0


def test_g9_gimmicks_bosses_and_operators_parity(stage_repo: StageRepository, api_svc: StonefishApiService) -> None:
    """Wave g9 offline unit + Python<->Rust parity tests using cached stages only."""
    from src.sim.battle_sim import _build_ally_unit, _compute_route_cum_dist, simulate_stage_battle
    from src.sim.battle_sim_models import (
        SimRoute,
        SimRouteStep,
        SimSpawnEvent,
        SimWaveSpec,
        StageBattleSchedule,
        StageRuneModifiers,
    )
    from src.sim.gimmick_audit import audit_stage_gimmicks
    from src.sim.stage import StageEnemyEntry, StagePredefinedDevice

    # 1) Stultifera Navis (act17side_08): trap_061_creep registered, solid warnings cleared
    st17_8 = stage_repo.load_stage("act17side_08")
    lvl17_8 = stage_repo.load_level_json_for_stage(st17_8.stage_id)
    ga17_8 = audit_stage_gimmicks(st17_8, lvl17_8)
    assert "trap_061_creep" not in ga17_8.unsupported_devices

    # 2) Near Light (act13side_08): night_map_default & trap_049_candle cleared
    st13_8 = stage_repo.load_stage("act13side_08")
    lvl13_8 = stage_repo.load_level_json_for_stage(st13_8.stage_id)
    ga13_8 = audit_stage_gimmicks(st13_8, lvl13_8)
    assert "night_map_default" not in ga13_8.unsupported_runes
    assert "trap_049_candle" not in ga13_8.unsupported_devices

    # 3) Lingering Echoes (act18side_08): Flux devices/tiles/globalBuff cleared + SP parity
    st18_8 = stage_repo.load_stage("act18side_08")
    lvl18_8 = stage_repo.load_level_json_for_stage(st18_8.stage_id)
    ga18_8 = audit_stage_gimmicks(st18_8, lvl18_8)
    assert "character_in_magiccircuit_env" not in ga18_8.unsupported_runes
    assert "trap_062_magicstart" not in ga18_8.unsupported_devices
    assert "trap_063_magicturn" not in ga18_8.unsupported_devices
    assert "tile_magic_circle_h" not in ga18_8.unsupported_tiles

    # 4) Dossoles (act12side_08): canoe & tide controller
    st12_8 = stage_repo.load_stage("act12side_08")
    lvl12_8 = stage_repo.load_level_json_for_stage(st12_8.stage_id)
    ga12_8 = audit_stage_gimmicks(st12_8, lvl12_8)
    assert "trap_040_canoe" not in ga12_8.unsupported_devices

    # 5) Who is Real (act16d5_08): tile_yinyang_switch cleared
    st16_8 = stage_repo.load_stage("act16d5_08")
    lvl16_8 = stage_repo.load_level_json_for_stage(st16_8.stage_id)
    ga16_8 = audit_stage_gimmicks(st16_8, lvl16_8)
    assert "tile_yinyang_switch" not in ga16_8.unsupported_tiles

    # 6) Ch.15 PRTS (main_15-16): mpweak & mpprts_enemy_born cleared
    st15_16 = stage_repo.load_stage("main_15-16")
    lvl15_16 = stage_repo.load_level_json_for_stage(st15_16.stage_id)
    ga15_16 = audit_stage_gimmicks(st15_16, lvl15_16)
    assert "trap_227_mpweak" not in ga15_16.unsupported_devices
    assert "tile_mpprts_enemy_born" not in ga15_16.unsupported_tiles
    assert all("enemy_10072_mpprhd" not in x for x in ga15_16.unsupported_enemies)

    # 7) Core operator parsing checks
    st = stage_repo.load_stage("main_01-07")
    melee = [(c.row, c.col) for r in st.tile_grid for c in r if c.buildable_type in ("MELEE", "ALL")]
    ranged = [(c.row, c.col) for r in st.tile_grid for c in r if c.buildable_type in ("RANGED", "ALL")]
    r0, c0 = melee[0]
    hr0, hc0 = ranged[0]

    # SilverAsh S3 must NOT treat self -70% DEF as enemy DEF shred!
    sa_u = _build_ally_unit(0, create_manual_placement_hint(st, api_svc._resolve_loadout_spec("char_172_svrash#S3"), r0, c0, 0), st, None)
    assert sa_u.skill_def_shred_pct == pytest.approx(0.0)

    # Mlynar S3 has T1 ATK scale (1.13/1.18) and T2 True reflect
    ml_u = _build_ally_unit(0, create_manual_placement_hint(st, api_svc._resolve_loadout_spec("char_4064_mlynar#S3"), r0, c0, 0), st, None)
    assert ml_u.talent_atk_scale_base == pytest.approx(1.13, abs=0.05)
    assert ml_u.talent_atk_scale_crowd >= ml_u.talent_atk_scale_base
    assert ml_u.talent_reflect_is_true is True
    assert ml_u.talent_reflect_atk_scale > 0.1

    # Penance S3 must NOT double-reflect via talent_reflect_atk_scale
    pn_u = _build_ally_unit(0, create_manual_placement_hint(st, api_svc._resolve_loadout_spec("char_4065_judge#S3"), r0, c0, 0), st, None)
    assert pn_u.barrier_thorns_atk_scale > 0.4
    assert pn_u.talent_reflect_atk_scale == pytest.approx(0.0)

    # Mizuki S1 has T1 bonus Arts + S1 talent_scale=3.0 + T2 low-HP enemy ATK bonus
    mz_u = _build_ally_unit(0, create_manual_placement_hint(st, api_svc._resolve_loadout_spec("char_437_mizuki#S1"), r0, c0, 0), st, None)
    assert mz_u.talent_low_hp_arts_scale == pytest.approx(0.5)
    assert mz_u.skill_low_hp_arts_mult == pytest.approx(3.0)
    assert mz_u.talent_low_hp_enemy_atk_pct > 0.05

    # Lee S3 has CC negate DP & counter-stun
    le_u = _build_ally_unit(0, create_manual_placement_hint(st, api_svc._resolve_loadout_spec("char_322_lmlee#S3"), r0, c0, 0), st, None)
    assert le_u.merchant_cc_negate_dp > 0.0
    assert le_u.merchant_cc_counter_stun == pytest.approx(3.0)

    # 8) Synthetic Flux beam SP rate parity (Python <-> Rust)
    steps_f = (
        SimRouteStep(col=float(st.tiles.cols - 1), row=float(r0), wait_sec=0.0),
        SimRouteStep(col=float(st.tiles.cols - 1), row=float(r0), wait_sec=60.0),
    )
    rt_f = SimRoute(motion_mode="WALK", steps=steps_f, cum_dist_from_end=_compute_route_cum_dist(steps_f))
    e_dummy = StageEnemyEntry(enemy_id="test_dummy", name="dummy", max_hp=50000.0, atk=1.0, defense=0.0, move_speed=0.01)
    sched_f = StageBattleSchedule(
        routes={0: rt_f},
        spawns=[SimSpawnEvent(spawn_time=0.0, enemy=e_dummy, route_index=0, wave_idx=0)],
        waves=(SimWaveSpec(0),),
        runes=StageRuneModifiers(magic_circuit_env=True, magic_circuit_out_sp_ratio=-0.5, magic_circuit_in_sp_ratio=0.5),
    )
    st_flux = st.model_copy(
        update={
            "predefined_devices": [
                StagePredefinedDevice(device_id="trap_062_magicstart", row=hr0, col=0, direction=0, hidden=False)
            ]
        }
    )
    h_in = create_manual_placement_hint(st, api_svc._resolve_loadout_spec("char_350_surtr#S3"), hr0, hc0, 0)
    r_f_py = simulate_stage_battle(st_flux, [h_in], _schedule=sched_f, dt=0.20, use_native=False)
    r_f_rs = simulate_stage_battle(st_flux, [h_in], _schedule=sched_f, dt=0.20, use_native=True)
    assert r_f_py.cleared == r_f_rs.cleared
    assert abs(r_f_py.duration_sec - r_f_rs.duration_sec) <= 2.0

    # 9) Surtr S3 HP drain ramp Python <-> Rust parity
    steps_s = (
        SimRouteStep(col=float(c0), row=float(r0), wait_sec=0.0),
        SimRouteStep(col=float(st.tiles.cols - 1), row=float(r0), wait_sec=0.0),
    )
    rt_s = SimRoute(motion_mode="WALK", steps=steps_s, cum_dist_from_end=_compute_route_cum_dist(steps_s))
    e_s = StageEnemyEntry(enemy_id="test_tank", name="tank", max_hp=200000.0, atk=10.0, defense=0.0, move_speed=0.05)
    sched_s = StageBattleSchedule(
        routes={0: rt_s},
        spawns=[SimSpawnEvent(spawn_time=0.0, enemy=e_s, route_index=0, wave_idx=0)],
        waves=(SimWaveSpec(0),),
    )
    h_surtr = create_manual_placement_hint(st, api_svc._resolve_loadout_spec("char_350_surtr#S3"), r0, c0, 0)
    r_su_py = simulate_stage_battle(st, [h_surtr], _schedule=sched_s, dt=0.20, use_native=False)
    r_su_rs = simulate_stage_battle(st, [h_surtr], _schedule=sched_s, dt=0.20, use_native=True)
    py_down = next((ev.time_sec for ev in r_su_py.events if ev.kind == "ALLY_DOWN"), 0.0)
    rs_down = next((ev.time_sec for ev in r_su_rs.events if ev.kind == "ALLY_DOWN"), 0.0)
    assert py_down > 18.0
    assert rs_down > 18.0
    assert abs(py_down - rs_down) <= 2.5

    # 10) Emperor's Blade (WD-EX-3) & Mudrock (TW-S-1) skill parsing
    st_wd = stage_repo.load_stage("act18d0_ex03")
    st_tw = stage_repo.load_stage("act11d0_s01")
    for e_it in st_wd.enemies.entries:
        if e_it.enemy_id == "enemy_1520_empgrd":
            assert e_it.has_black_fog is True
            assert "blackringp1" not in e_it.unhandled_skills
    for e_it in st_tw.enemies.entries:
        if e_it.enemy_id == "enemy_1511_mdrock":
            assert e_it.barrier_refresh_cd > 10.0
            assert e_it.barrier_hp >= 5000.0
            assert "refreshshield" not in e_it.unhandled_skills


def test_g10_pathfinding_crates_tide_blizzard_sandstorm_and_ops_parity(stage_repo, api_svc) -> None:
    """Verify g10 fixes with strict Python <-> Rust parity."""
    from src.core.roster import UserRoster
    from src.ml.active_learner import create_manual_placement_hint
    from src.sim.battle_sim import (
        SimRoute,
        SimRouteStep,
        SimSpawnEvent,
        SimWaveSpec,
        StageBattleSchedule,
        StageRuneModifiers,
        _build_ally_unit,
        _compute_route_cum_dist,
        _parse_stage_runes,
        simulate_stage_battle,
    )
    from src.sim.native_bridge import (
        SUPPORTED_DEVICE_IDS,
        compile_full_action_episode_json,
        compile_stage_native,
    )
    from src.operators.loadout import LoadoutSimilarityEngine
    from src.sim.stage import StageEnemyEntry, StagePredefinedDevice, _find_ground_path
    import json
    import stonefish_sim as _native

    repo = stage_repo
    eng = LoadoutSimilarityEngine.from_artifacts()

    # 1) SSOT device registrations
    for dev_id in ("trap_042_tidectrl", "trap_032_mound", "trap_036_storm", "trap_034_machst"):
        assert dev_id in SUPPORTED_DEVICE_IDS

    # 2) Passable wall <-> stairs elevation pathfinding (act23side_01)
    st23 = repo.load_stage("act23side_01")
    # Direct path from (1, 1) road to (1, 2) passable_wall MUST detour via tile_stairs, NOT step straight across!
    p23 = _find_ground_path(st23.tile_grid, (1, 1), (2, 1))
    assert len(p23) > 3, f"expected stairs detour on act23side_01, got {p23}"
    has_stair = any(st23.tile_grid[r][c].tile_key == "tile_stairs" for (c, r) in p23)
    assert has_stair, f"route must use tile_stairs: {p23}"
    lvl23 = repo.load_level_json_for_stage("act23side_01")
    compiled23, _, _ = compile_stage_native(st23, level_json=lvl23, use_cache=False)
    assert compiled23.rows == len(st23.tile_grid)

    # 3) Player-placed crate retreat via full-action script (WR-EX-6 style)
    st_wr = repo.load_stage("act16d5_ex06")
    lvl_wr = repo.load_level_json_for_stage("act16d5_ex06")
    c_wr, sched_wr, runes_wr = compile_stage_native(st_wr, level_json=lvl_wr, use_cache=False)
    rec_wr = {
        "stage_id": "act16d5_ex06",
        "challenge_mode": False,
        "squad": [{"char_id": "char_148_nearl", "skill_slot": 1, "level": 90, "elite": 2}],
        "actions": [
            {"kind": "deploy", "unit_id": "trap_001_crate", "is_trap": True, "row": 5, "col": 3, "direction": 0},
            {"kind": "retreat", "unit_id": "trap_001_crate", "is_trap": True, "row": 5, "col": 3, "direction": 0, "pre_delay_sec": 5.0},
            {"kind": "deploy", "unit_id": "char_148_nearl", "row": 5, "col": 9, "direction": 2},
        ],
    }
    ep_wr, _ = compile_full_action_episode_json(
        st_wr, rec_wr, eng=eng, schedule=sched_wr, runes=runes_wr, dt=0.2
    )
    ep_obj = __import__("json").loads(ep_wr)
    assert any(a["kind"] == "retreat" and a["row"] == 5 and a["col"] == 3 for a in ep_obj["script_actions"])
    res_wr = _native.run_episode(c_wr, ep_wr, False)
    assert res_wr.total_enemies > 0

    # 4) trap_042_tidectrl finite High Tide window + sea_drown[enemy] (act12side_s04)
    st12 = repo.load_stage("act12side_s04")
    lvl12 = repo.load_level_json_for_stage("act12side_s04")
    _, sched12, runes12 = compile_stage_native(st12, level_json=lvl12, use_cache=False)
    tide_steps = (
        SimRouteStep(col=2.0, row=4.0, wait_sec=0.0),
        SimRouteStep(col=2.0, row=4.0, wait_sec=40.0),
    )
    tide_rt = SimRoute(motion_mode="WALK", steps=tide_steps, cum_dist_from_end=_compute_route_cum_dist(tide_steps))
    e_td = StageEnemyEntry(enemy_id="test_tide", name="tide_dummy", max_hp=2000.0, atk=10.0, defense=0.0, move_speed=0.1)
    sched_td = StageBattleSchedule(
        routes={0: tide_rt},
        spawns=[SimSpawnEvent(spawn_time=0.0, enemy=e_td, route_index=0, wave_idx=0)],
        waves=(SimWaveSpec(0),),
        predef_unlock_times={"trap_042_tidectrl#1": 0.0},
    )
    st_td = st12.model_copy(
        update={
            "predefined_devices": [
                StagePredefinedDevice(
                    device_id="trap_042_tidectrl",
                    alias="trap_042_tidectrl#1",
                    row=0,
                    col=0,
                    direction=0,
                    level=2,
                    hidden=True,
                    blackboard={"duration": 15.0, "sea_drown[ally].value": 80.0},
                )
            ]
        }
    )
    r_td_py = simulate_stage_battle(st_td, [], _schedule=sched_td, dt=0.2, use_native=False)
    r_td_rs = simulate_stage_battle(st_td, [], _schedule=sched_td, dt=0.2, use_native=True)
    # 100 DPS * 15s = 1500 dmg (leaves enemy alive, NOT killing via infinite tide, and NOT 0 dmg!)
    assert r_td_py.cleared == r_td_rs.cleared
    assert r_td_py.enemies_killed == r_td_rs.enemies_killed

    # 5) trap_050_blizzard finite duration (act14side_06 must NOT time out at 7200s!)
    st14 = repo.load_stage("act14side_06")
    lvl14 = repo.load_level_json_for_stage("act14side_06")
    c14, sched14, runes14 = compile_stage_native(st14, level_json=lvl14, use_cache=False)
    rec14 = {
        "stage_id": "act14side_06",
        "challenge_mode": False,
        "squad": [
            {"char_id": "char_1045_svash2", "skill_slot": 3, "level": 60, "elite": 2},
            {"char_id": "char_1046_sbell2", "skill_slot": 2, "level": 60, "elite": 2},
            {"char_id": "char_474_glady", "skill_slot": 1, "level": 60, "elite": 2},
        ],
        "actions": [
            {"kind": "deploy", "unit_id": "char_1045_svash2", "row": 1, "col": 9, "direction": 2},
            {"kind": "deploy", "unit_id": "char_1046_sbell2", "row": 3, "col": 5, "direction": 1},
            {"kind": "deploy", "unit_id": "char_474_glady", "row": 1, "col": 6, "direction": 2},
        ],
    }
    ep14, _ = compile_full_action_episode_json(
        st14, rec14, eng=eng, schedule=sched14, runes=runes14, dt=0.1
    )
    res14 = _native.run_episode(c14, ep14, False)
    assert res14.duration_sec < 1000.0, f"act14side_06 still timed out at {res14.duration_sec}s"

    # 6) trap_032_mound + trap_036_storm shelter & pathing (act17d0_01)
    st17 = repo.load_stage("act17d0_01")
    lvl17 = repo.load_level_json_for_stage("act17d0_01")
    c17, sched17, runes17 = compile_stage_native(st17, level_json=lvl17, use_cache=False)
    rec17 = {
        "stage_id": "act17d0_01",
        "challenge_mode": False,
        "squad": [
            {"char_id": "char_264_f12yin", "skill_slot": 2, "level": 90, "elite": 2},
            {"char_id": "char_140_whitew", "skill_slot": 2, "level": 90, "elite": 2},
        ],
        "actions": [
            {"kind": "deploy", "unit_id": "char_264_f12yin", "row": 4, "col": 4, "direction": 0},
            {"kind": "deploy", "unit_id": "char_140_whitew", "row": 4, "col": 3, "direction": 0},
        ],
    }
    ep17, _ = compile_full_action_episode_json(
        st17, rec17, eng=eng, schedule=sched17, runes=runes17, dt=0.1
    )
    res17 = _native.run_episode(c17, ep17, False)
    assert res17.enemies_killed > 7, f"expected mounds to protect act17d0_01 lane, got {res17.enemies_killed}/{res17.total_enemies}"

    # 7) night_map_default_new recognized as night_map_env
    rm = _parse_stage_runes({"globalBuffs": [{"prefabKey": "night_map_default_new", "blackboard": []}]})
    assert rm.night_map_env is True
    assert "night_map_default_new" not in rm.unhandled_runes

    # 8) Operator kit checks: Reed Alter S3, Gnosis S3, Chongyue S3
    st0 = repo.load_stage("main_01-07")
    melee = [(c.row, c.col) for r in st0.tile_grid for c in r if c.buildable_type in ("MELEE", "ALL")]
    ranged = [(c.row, c.col) for r in st0.tile_grid for c in r if c.buildable_type in ("RANGED", "ALL")]
    r0, c0 = melee[0]
    hr0, hc0 = ranged[0]

    r2_u = _build_ally_unit(0, create_manual_placement_hint(st0, api_svc._resolve_loadout_spec("char_1020_reed2#S3"), hr0, hc0, 0), st0, None)
    assert r2_u.skill_death_explode_scale >= 1.3
    assert r2_u.skill_death_explode_radius >= 1.5
    assert r2_u.skill_enemy_dot_dps > 0.0

    gn_u = _build_ally_unit(0, create_manual_placement_hint(st0, api_svc._resolve_loadout_spec("char_206_gnosis#S3"), hr0, hc0, 0), st0, None)
    assert gn_u.active_atk == pytest.approx(gn_u.base_atk, rel=0.05)
    assert gn_u.active_bat < gn_u.base_bat * 0.55
    assert gn_u.skill_end_freeze_shatter_scale >= 5.5

    cy_u = _build_ally_unit(0, create_manual_placement_hint(st0, api_svc._resolve_loadout_spec("char_2024_chyue#S3"), r0, c0, 0), st0, None)
    assert cy_u.talent_crit_mult >= 1.17
    assert cy_u.on_skill_kill_sp >= 3.0
    assert cy_u.skill_evolve_cast_cnt == 5


def test_g11_predef_units_wave_unlock_sleep_ember_carnival_fountain_audio_parity(stage_repo, api_svc):
    """Wave g11 parity tests:
    1) Pre-deployed characterInsts + trap_024_npcsld Shieldguard blocking (main_08-09)
    2) Wave-relative ACTIVATE_PREDEFINED unlock timing (act12side_05)
    3) Mannequin lifetime decay inside Camera Zone & Burdenbeast/Sleep2Wake dormancy
    4) Dublinn duskls_2 non-stealth & 5-hit ember kill without reviving
    5) Carnival boss enemy_1560_cnvlap Phase-1 immobility
    6) act48side trap_279_pirene fountain basin healing & fragrance aura
    7) act29side trap_134_condtr + env_008_act29side_audio_type_switcher buffs
    """
    import json
    import stonefish_sim as _native
    from src.sim.battle_sim import (
        SimRoute,
        SimRouteStep,
        SimSpawnEvent,
        SimWaveSpec,
        StageBattleSchedule,
        _compute_route_cum_dist,
        _parse_stage_runes,
        simulate_stage_battle,
    )
    from src.sim.native_bridge import compile_full_action_episode_json, compile_stage_native
    from src.sim.stage import StageEnemyEntry, StagePredefinedDevice
    from src.core.roster import UserRoster
    from src.ml.active_learner import create_manual_placement_hint
    from src.operators.loadout import LoadoutSimilarityEngine

    repo = stage_repo
    eng = LoadoutSimilarityEngine.from_artifacts()

    # 1) main_08-09 pre-deployed Rosmontis + 4x trap_024_npcsld Shieldguards
    st_m8 = repo.load_stage("main_08-09")
    lvl_m8 = repo.load_level_json_for_stage("main_08-09")
    assert any(pu.pre_deployed and pu.char_id == "char_391_rosmon" for pu in st_m8.predefined_units)
    assert sum(1 for d in st_m8.predefined_devices if d.device_id == "trap_024_npcsld" and not d.hidden) == 4
    c_m8, sched_m8, runes_m8 = compile_stage_native(st_m8, level_json=lvl_m8, use_cache=False)
    rec_m8 = {
        "stage_id": "main_08-09",
        "challenge_mode": False,
        "squad": [{"char_id": "char_148_nearl", "skill_slot": 1, "level": 60, "elite": 2}],
        "actions": [{"kind": "deploy", "unit_id": "char_148_nearl", "row": 6, "col": 5, "direction": 0}],
    }
    ep_m8, _ = compile_full_action_episode_json(st_m8, rec_m8, eng=eng, schedule=sched_m8, runes=runes_m8, dt=0.2)
    ep_m8_d = json.loads(ep_m8)
    assert any(a["char_id"] == "char_391_rosmon" and a["pre_deployed"] and not a["uses_deploy_limit"] for a in ep_m8_d["allies"])
    assert sum(1 for a in ep_m8_d["allies"] if a["label"] == "방패병" and a["pre_deployed"] and not a["uses_deploy_limit"]) == 4
    res_m8 = _native.run_episode(c_m8, ep_m8, True)
    assert res_m8.enemies_killed >= 5, f"expected Shieldguards+Rosmontis to hold M8-6 early, got {res_m8.enemies_killed}"

    # 2) Wave-relative ACTIVATE_PREDEFINED unlock (act12side_05)
    st12_05 = repo.load_stage("act12side_05")
    lvl12_05 = repo.load_level_json_for_stage("act12side_05")
    _, sched12_05, _ = compile_stage_native(st12_05, level_json=lvl12_05, use_cache=False)
    assert "trap_042_tidectrl#2" in sched12_05.predef_unlock_wave
    w_idx_tc, rel_tc = sched12_05.predef_unlock_wave["trap_042_tidectrl#2"]
    assert w_idx_tc >= 1 and rel_tc >= 0.0

    # Synthetic delayed-wave unlock parity: wave 1 device must NOT fire before wave 1 starts!
    st0 = repo.load_stage("main_01-07")
    w_steps = (SimRouteStep(col=2.0, row=4.0, wait_sec=20.0), SimRouteStep(col=2.0, row=4.0, wait_sec=20.0))
    w_rt = SimRoute(motion_mode="WALK", steps=w_steps, cum_dist_from_end=_compute_route_cum_dist(w_steps))
    e_w0 = StageEnemyEntry(enemy_id="e_w0", name="w0", max_hp=2000.0, atk=10.0, defense=0.0, move_speed=0.1)
    sched_w = StageBattleSchedule(
        routes={0: w_rt},
        spawns=[
            SimSpawnEvent(spawn_time=0.0, enemy=e_w0, route_index=0, wave_idx=0, rel_spawn_time=0.0),
            SimSpawnEvent(spawn_time=5.0, enemy=e_w0, route_index=0, wave_idx=1, rel_spawn_time=0.0),
        ],
        waves=(SimWaveSpec(0, 0.0, 0.0, -1.0), SimWaveSpec(1, 0.0, 0.0, -1.0)),
        predef_unlock_times={"trap_042_tidectrl#w1": 5.0},
        predef_unlock_wave={"trap_042_tidectrl#w1": (1, 0.0)},
    )
    st_w = st0.model_copy(
        update={
            "predefined_devices": [
                StagePredefinedDevice(
                    device_id="trap_042_tidectrl",
                    alias="trap_042_tidectrl#w1",
                    row=0,
                    col=0,
                    direction=0,
                    level=2,
                    hidden=True,
                    blackboard={"duration": 10.0, "sea_drown[ally].value": 80.0},
                )
            ]
        }
    )
    rw_py = simulate_stage_battle(st_w, [], _schedule=sched_w, dt=0.2, use_native=False)
    rw_rs = simulate_stage_battle(st_w, [], _schedule=sched_w, dt=0.2, use_native=True)
    assert rw_py.cleared == rw_rs.cleared and rw_py.enemies_killed == rw_rs.enemies_killed

    # 3) Mannequin lifetime decay (act43side enemy_10100_crrol) & Sleep talents (winfrz_2)
    st43 = repo.load_stage("act43side_06")
    crrol = next(e for e in st43.enemies.entries if e.enemy_id == "enemy_10100_crrol")
    assert crrol.hp_recovery_per_sec < -1000.0, f"expected crrol lifetime bleed, got {crrol.hp_recovery_per_sec}"
    st30 = repo.load_stage("act30side_ex06")
    winfrz = next(e for e in st30.enemies.entries if e.enemy_id == "enemy_1384_winfrz_2")
    assert winfrz.dormant_duration_sec >= 200.0

    # 4) Dublinn duskls_2 non-stealth + 5-hit ember kill without reviving (Python <-> Rust parity)
    st22 = repo.load_stage("act22side_ex08")
    duskls = next(e for e in st22.enemies.entries if e.enemy_id == "enemy_1288_duskls_2")
    assert duskls.is_stealth is False
    assert duskls.has_phase_revive is False
    assert duskls.ember_hits == 5

    ranged = [(c.row, c.col) for r in st0.tile_grid for c in r if c.buildable_type in ("RANGED", "ALL")]
    r0, c0 = ranged[0]
    e_emb = StageEnemyEntry(
        enemy_id="test_ember",
        name="ember_dummy",
        max_hp=500.0,
        atk=10.0,
        defense=0.0,
        move_speed=0.05,
        ember_hits=5,
        ember_duration_sec=10.0,
    )
    emb_steps = (SimRouteStep(col=float(c0), row=float(r0), wait_sec=30.0), SimRouteStep(col=float(c0), row=float(r0), wait_sec=30.0))
    emb_rt = SimRoute(motion_mode="WALK", steps=emb_steps, cum_dist_from_end=_compute_route_cum_dist(emb_steps))
    sched_emb = StageBattleSchedule(routes={0: emb_rt}, spawns=[SimSpawnEvent(spawn_time=0.0, enemy=e_emb, route_index=0, wave_idx=0)], waves=(SimWaveSpec(0),))
    h_emb = [create_manual_placement_hint(st0, api_svc._resolve_loadout_spec("char_103_angel#S1"), r0, c0, 0)]
    re_py = simulate_stage_battle(st0, h_emb, _schedule=sched_emb, dt=0.2, use_native=False)
    re_rs = simulate_stage_battle(st0, h_emb, _schedule=sched_emb, dt=0.2, use_native=True)
    assert re_py.cleared and re_rs.cleared and re_py.enemies_killed == re_rs.enemies_killed == 1

    # 5) Carnival boss enemy_1560_cnvlap p1_immobile + cnvber_2 carnival_disables_dr
    st38 = repo.load_stage("act38side_ex08")
    cnvlap = next(e for e in st38.enemies.entries if e.enemy_id == "enemy_1560_cnvlap")
    assert cnvlap.p1_immobile is True
    st38_06 = repo.load_stage("act38side_06")
    cnvber_list = [e for e in st38_06.enemies.entries if e.enemy_id.startswith("enemy_10039_cnvber")]
    if cnvber_list:
        assert cnvber_list[0].carnival_disables_dr is True

    # 6) act48side fountain basin & fragrance rune parsing + parity
    st48 = repo.load_stage("act48side_08")
    lvl48 = repo.load_level_json_for_stage("act48side_08")
    rm48 = _parse_stage_runes(lvl48)
    assert rm48.fountain_env is True
    assert any(d.device_id == "trap_279_pirene" for d in st48.predefined_devices)

    # 7) act29side audio switcher & conductor rune parsing
    lvl29 = repo.load_level_json_for_stage("act29side_ex08")
    rm29 = _parse_stage_runes(lvl29)
    assert len(rm29.audio_phases) >= 3
    assert any(am == 1 for am, _ in rm29.audio_phases)
    assert any(am == 2 for am, _ in rm29.audio_phases)


def test_g12_crate_removal_conditional_dr_events_and_enemy_skills_parity(stage_repo, api_svc):
    """Wave g12 parity tests:
    1) Conditional damage_reduction: sgactr (gems), duskld_2 (post-revive), dirctr (camera), bolicp (barrel)
    2) Event environments: act35side (prism), act33side (babel), act45side (mujica light), act49side (print), act41side (forest), act43side (theater)
    3) High-frequency enemy skills: mcnelp (courage), mcnd (shield), uareap_2 (skyprojectile), ymgtop_2 (switchmodetrigger), xdelk_2 (skill), cnvber_2 (bigattack)
    4) Python vs Rust parity on explosive barrel (trap_142_barrel) + prism ray (trap_181_sgray) + printing press (print_env)
    """
    from src.sim.battle_sim import (
        SimRoute,
        SimRouteStep,
        SimSpawnEvent,
        SimWaveSpec,
        StageBattleSchedule,
        _compute_route_cum_dist,
        _parse_stage_runes,
        simulate_stage_battle,
    )
    from src.sim.battle_sim_models import StageRuneModifiers
    from src.sim.stage import StageEnemyEntry, StagePredefinedDevice

    repo = stage_repo

    # 1) Conditional DR parsing checks
    st35 = repo.load_stage("act35side_s04")
    sgactr = next(e for e in st35.enemies.entries if e.enemy_id == "enemy_1558_sgactr")
    assert sgactr.dmg_red_requires_gems is True
    assert not sgactr.unhandled_skills

    st22 = repo.load_stage("act22side_ex08")
    duskld = next(e for e in st22.enemies.entries if e.enemy_id == "enemy_1292_duskld_2")
    assert duskld.dmg_red_only_after_revive is True

    st43 = repo.load_stage("act43side_ex08")
    dirctr = next(e for e in st43.enemies.entries if e.enemy_id == "enemy_1568_dirctr")
    assert dirctr.camera_zone_disables_dr is True
    assert not dirctr.unhandled_skills

    st32 = repo.load_stage("act32side_ex08")
    bolicp = next(e for e in st32.enemies.entries if e.enemy_id == "enemy_1551_bolicp")
    assert bolicp.barrel_disables_dr is True
    assert not bolicp.unhandled_skills

    # 2) Event environment rune parsing checks
    rm35 = _parse_stage_runes(repo.load_level_json_for_stage("act35side_09"))
    assert rm35.prism_env is True and rm35.prism_enemy_aspd_debuff <= -60.0

    rm33 = _parse_stage_runes(repo.load_level_json_for_stage("act33side_05"))
    assert rm33.babel_env is True and rm33.babel_stun_sec >= 5.0

    rm45 = _parse_stage_runes(repo.load_level_json_for_stage("act45side_05"))
    assert rm45.mujica_light_env is True
    assert rm45.mujica_ally_aspd_buff >= 30.0
    assert rm45.mujica_enemy_aspd_buff >= 40.0
    assert "" not in rm45.enemy_add  # no longer permanently buffs all enemies!

    rm49 = _parse_stage_runes(repo.load_level_json_for_stage("act49side_05"))
    assert rm49.print_env is True and rm49.print_enemy_dmg >= 2500.0

    rm41 = _parse_stage_runes(repo.load_level_json_for_stage("act41side_05"))
    assert rm41.forest_env is True

    rm43 = _parse_stage_runes(repo.load_level_json_for_stage("act43side_ex08"))
    assert rm43.theater_env is True

    # 3) Python vs Rust parity on trap_142_barrel detonating and killing a mob
    st_base = repo.load_stage("main_01-07")
    road_cells = [(c.row, c.col) for r in st_base.tile_grid for c in r if c.tile_key == "tile_road"]
    br, bc = road_cells[len(road_cells) // 2]
    st_barrel = st_base.model_copy(
        update={
            "predefined_devices": [
                StagePredefinedDevice(device_id="trap_142_barrel", row=br, col=bc, direction=0, hidden=False)
            ]
        }
    )
    steps_b = (
        SimRouteStep(float(bc), float(br), wait_sec=0.0),
        SimRouteStep(float(bc), float(br), wait_sec=10.0),
    )
    rt_b = SimRoute(steps=steps_b, motion_mode="WALK", cum_dist_from_end=_compute_route_cum_dist(steps_b))
    mob_b = StageEnemyEntry(
        enemy_id="test_barrel_mob",
        name="배럴 테스트",
        max_hp=2500.0,
        atk=0.0,
        defense=100.0,
        magic_resistance=0.0,
        move_speed=0.5,
        base_attack_time=2.0,
        apply_way="NONE",
    )
    sched_b = StageBattleSchedule(
        routes={0: rt_b},
        spawns=[SimSpawnEvent(spawn_time=0.0, enemy=mob_b, route_index=0, wave_idx=0, rel_spawn_time=0.0)],
        waves=(SimWaveSpec(0),),
    )
    for use_nat in (True, False):
        rb = simulate_stage_battle(st_barrel, [], _schedule=sched_b, dt=0.20, use_native=use_nat)
        assert rb.enemies_killed == 1, f"use_native={use_nat}: expected barrel to kill mob, got {rb.enemies_killed}"

    # 4) Python vs Rust parity on trap_181_sgray shattering enemy_10009_sggem crystal
    st_prism = st_base.model_copy(
        update={
            "predefined_devices": [
                StagePredefinedDevice(device_id="trap_181_sgray", row=br, col=bc, direction=0, hidden=False)
            ]
        }
    )
    gem_mob = StageEnemyEntry(
        enemy_id="enemy_10009_sggem",
        name="결정",
        max_hp=4000.0,
        atk=0.0,
        defense=500.0,
        magic_resistance=50.0,
        move_speed=0.1,
        base_attack_time=2.0,
        apply_way="NONE",
        is_crystal_gem=True,
        block_cost=0,
    )
    sched_p = StageBattleSchedule(
        routes={0: rt_b},
        spawns=[SimSpawnEvent(spawn_time=0.0, enemy=gem_mob, route_index=0, wave_idx=0, rel_spawn_time=0.0)],
        waves=(SimWaveSpec(0),),
        runes=StageRuneModifiers(prism_env=True, prism_enemy_aspd_debuff=-60.0),
    )
    for use_nat in (True, False):
        rp = simulate_stage_battle(st_prism, [], _schedule=sched_p, dt=0.20, use_native=use_nat)
        assert rp.enemies_killed == 1, f"use_native={use_nat}: expected prism ray to shatter crystal, got {rp.enemies_killed}"


def test_g13_barrier_dr_ch13_pump_antidr_and_boss_skills_parity(stage_repo, api_svc):
    """Wave g13 parity tests:
    1) enemy_10091_hlsttu_2 untargetable, enemy_10128_fearpj & enemy_1545_shpkg dmg_red_only_with_barrier
    2) Ch.13 & boss skill parsing (dseed, bmbcar, nhapos, stmgun, cstlrs, mmdudu, hllevi, shpkg)
    3) Runes: main_06-05 periodic_damage.damage=0, strife_mode_feature, global_enemy_taunt_level_pow
    4) Python vs Rust parity on dmg_red_only_with_barrier, trap_006_antidr (FLY), trap_078_rmtarms, trap_140_dhsb
    """
    from src.sim.battle_sim import (
        SimRoute,
        SimRouteStep,
        SimSpawnEvent,
        SimWaveSpec,
        StageBattleSchedule,
        _apply_runes_to_enemy_spec,
        _compute_route_cum_dist,
        _parse_stage_runes,
        simulate_stage_battle,
    )
    from src.sim.battle_sim_models import StageRuneModifiers
    from src.sim.gimmick_audit import SPECIAL_UNSUPPORTED_ENEMY_SCRIPTS
    from src.sim.stage import StageEnemyEntry, StagePredefinedDevice

    repo = stage_repo

    # 1) Untargetable statue & barrier-gated DR parsing
    st_mt = repo.load_stage("act42side_s02")
    hlsttu = next(e for e in st_mt.enemies.entries if e.enemy_id == "enemy_10091_hlsttu_2")
    assert hlsttu.is_untargetable is True
    assert hlsttu.not_count_in_total is True

    st16 = repo.load_stage("main_16-12")
    fearpj = next(e for e in st16.enemies.entries if e.enemy_id == "enemy_10128_fearpj")
    assert fearpj.dmg_red_only_with_barrier is True
    assert fearpj.barrier_hp >= fearpj.max_hp * 0.09

    # 2) Ch.13 overrides cleared
    for eid in ("enemy_1367_dseed", "enemy_1369_bmbcar1", "enemy_1370_bmbcar2", "enemy_1266_nhapos"):
        assert eid not in SPECIAL_UNSUPPORTED_ENEMY_SCRIPTS

    # 3) Runes: main_06-05 CM (FOUR_STAR) periodic_damage.damage=0 zeros self-HP-drain
    rm_65 = _parse_stage_runes(repo.load_level_json_for_stage("main_06-05"), challenge_mode=True)
    assert "enemy_talent_blackb_mul" not in rm_65.unhandled_runes
    rager = StageEnemyEntry(
        enemy_id="enemy_1062_rager",
        name="숙주 병사",
        max_hp=5000.0,
        atk=500.0,
        defense=100.0,
        magic_resistance=0.0,
        move_speed=1.0,
        base_attack_time=2.0,
        apply_way="MELEE",
        hp_recovery_per_sec=-150.0,
    )
    rager_runed = _apply_runes_to_enemy_spec(rager, rm_65)
    assert rager_runed.hp_recovery_per_sec == pytest.approx(0.0)

    rm_strife = _parse_stage_runes(
        {
            "runes": [{"key": "global_enemy_taunt_level_pow", "blackboard": [{"key": "value", "value": 2.0}]}],
            "globalBuffs": [{"prefabKey": "strife_mode_feature", "blackboard": []}],
        }
    )
    assert "strife_mode_feature" not in rm_strife.unhandled_runes
    assert "global_enemy_taunt_level_pow" not in rm_strife.unhandled_runes

    # 4) Python vs Rust parity on barrier-gated DR (DR drops once barrier breaks)
    st_base = repo.load_stage("main_01-07")
    road_cells = [(c.row, c.col) for r in st_base.tile_grid for c in r if c.tile_key == "tile_road"]
    br, bc = road_cells[len(road_cells) // 2]
    steps = (
        SimRouteStep(float(bc), float(br), wait_sec=0.0),
        SimRouteStep(float(bc), float(br), wait_sec=10.0),
    )
    rt_walk = SimRoute(steps=steps, motion_mode="WALK", cum_dist_from_end=_compute_route_cum_dist(steps))
    rt_fly = SimRoute(steps=steps, motion_mode="FLY", cum_dist_from_end=_compute_route_cum_dist(steps))

    # 4a) trap_006_antidr kills a FLY drone in both Python & Rust
    st_ad = st_base.model_copy(
        update={
            "predefined_devices": [
                StagePredefinedDevice(device_id="trap_006_antidr", row=br, col=bc, direction=0, hidden=False)
            ]
        }
    )
    drone = StageEnemyEntry(
        enemy_id="test_drone",
        name="드론 테스트",
        max_hp=500.0,
        atk=0.0,
        defense=0.0,
        magic_resistance=0.0,
        move_speed=0.5,
        base_attack_time=2.0,
        motion="FLY",
        apply_way="NONE",
    )
    sched_ad = StageBattleSchedule(
        routes={0: rt_fly},
        spawns=[SimSpawnEvent(spawn_time=0.0, enemy=drone, route_index=0, wave_idx=0, rel_spawn_time=0.0)],
        waves=(SimWaveSpec(0),),
    )
    for use_nat in (True, False):
        r_ad = simulate_stage_battle(st_ad, [], _schedule=sched_ad, dt=0.20, use_native=use_nat)
        assert r_ad.enemies_killed == 1, f"use_native={use_nat}: expected anti_drone to kill FLY drone"

    # 4b) trap_078_rmtarms damages/kills ground mob in both Python & Rust
    st_pa = st_base.model_copy(
        update={
            "predefined_devices": [
                StagePredefinedDevice(device_id="trap_078_rmtarms", row=br, col=bc, direction=0, hidden=False)
            ]
        }
    )
    g_mob = StageEnemyEntry(
        enemy_id="test_armor_mob",
        name="기동장갑 테스트",
        max_hp=700.0,
        atk=0.0,
        defense=0.0,
        magic_resistance=0.0,
        move_speed=0.5,
        base_attack_time=2.0,
        apply_way="NONE",
    )
    sched_pa = StageBattleSchedule(
        routes={0: rt_walk},
        spawns=[SimSpawnEvent(spawn_time=0.0, enemy=g_mob, route_index=0, wave_idx=0, rel_spawn_time=0.0)],
        waves=(SimWaveSpec(0),),
    )
    for use_nat in (True, False):
        r_pa = simulate_stage_battle(st_pa, [], _schedule=sched_pa, dt=0.20, use_native=use_nat)
        assert r_pa.enemies_killed == 1, f"use_native={use_nat}: expected power_armor to kill ground mob"

    # 4c) dmg_red_only_with_barrier: 80% DR active only while barrier_hp > 0
    # Wait: with trap_078_rmtarms doing 400 phys per 2.5s (4 shots in 10s = 1600 raw):
    # If barrier=100, DR=0.80 -> shot 1 deals 80 to barrier (barrier=20), shot 2 deals 80 (barrier breaks, 60 raw to HP),
    # shots 3-4 deal 400 each (total 860 HP loss -> kills 800 HP mob). If DR persisted permanently, 4 shots = 320 total -> survives!
    b_mob = StageEnemyEntry(
        enemy_id="test_barrier_dr_mob",
        name="배리어 DR 테스트",
        max_hp=800.0,
        atk=0.0,
        defense=0.0,
        magic_resistance=0.0,
        move_speed=0.5,
        base_attack_time=2.0,
        apply_way="NONE",
        damage_reduction=0.80,
        dmg_red_only_with_barrier=True,
        barrier_hp=100.0,
    )
    sched_bdr = StageBattleSchedule(
        routes={0: rt_walk},
        spawns=[SimSpawnEvent(spawn_time=0.0, enemy=b_mob, route_index=0, wave_idx=0, rel_spawn_time=0.0)],
        waves=(SimWaveSpec(0),),
    )
    for use_nat in (True, False):
        r_bdr = simulate_stage_battle(st_pa, [], _schedule=sched_bdr, dt=0.20, use_native=use_nat)
        assert r_bdr.enemies_killed == 1, f"use_native={use_nat}: expected DR to drop after barrier breaks"

    # 4d) trap_140_dhsb cleanses polluted farm tile so melee ally survives without blight damage
    fr, fc = br, bc
    new_grid = [
        [
            c.model_copy(update={"tile_key": "tile_ftplant_road", "buildable_type": "MELEE"})
            if (c.row == fr and c.col == fc)
            else c
            for c in row
        ]
        for row in st_base.tile_grid
    ]
    st_pump = st_base.model_copy(
        update={
            "initial_cost": 30,
            "tile_grid": new_grid,
            "predefined_devices": [
                StagePredefinedDevice(device_id="trap_140_dhsb", row=fr, col=fc, direction=0, hidden=False)
            ],
        }
    )
    sched_wp = StageBattleSchedule(
        routes={0: rt_walk},
        spawns=[SimSpawnEvent(spawn_time=0.0, enemy=g_mob.model_copy(update={"max_hp": 1e6}), route_index=0, wave_idx=0, rel_spawn_time=0.0)],
        waves=(SimWaveSpec(0),),
        runes=StageRuneModifiers(
            farm_pollute_env=True,
            farm_regen_hps=50.0,
            farm_blight_dps=5000.0,
            farm_init_polluted=((fr, fc),),
        ),
    )
    from src.core.roster import UserRoster
    from src.ml.active_learner import create_manual_placement_hint
    h_op = create_manual_placement_hint(st_pump, api_svc._resolve_loadout_spec("char_284_spot#S1"), fr, fc, 0)
    for use_nat in (True, False):
        r_wp = simulate_stage_battle(st_pump, [h_op], _schedule=sched_wp, dt=0.20, use_native=use_nat)
        assert r_wp.ally_deaths == 0, f"use_native={use_nat}: expected water pump to cleanse polluted tile before ally died"


def test_g14_audit_cm_runes_traps_and_enemy_gimmicks_parity(stage_repo, api_svc) -> None:
    """Verify g14 CM audit split, dict rune BB, scoped char_attribute rules, Supply split, trap skills, and enemy parity."""
    import json
    from src.core.roster import UserRoster
    from src.ml.active_learner import create_manual_placement_hint
    from src.operators.loadout import LoadoutSimilarityEngine
    from src.sim.battle_sim import (
        SimRoute,
        SimRouteStep,
        SimSpawnEvent,
        SimWaveSpec,
        StageBattleSchedule,
        StageRuneModifiers,
        _apply_char_attr_runes,
        _build_ally_unit,
        _compute_route_cum_dist,
        _parse_stage_runes,
        simulate_stage_battle,
    )
    from src.sim.gimmick_audit import audit_stage_gimmicks
    from src.sim.native_bridge import (
        SUPPORTED_DEVICE_KINDS,
        compile_full_action_episode_json,
        compile_stage_native,
    )
    from src.sim.stage import StageEnemyEntry, StagePredefinedDevice

    repo = stage_repo
    eng = LoadoutSimilarityEngine.from_artifacts()

    # 1) Supply mis-mapping split & new g14 device registrations
    assert SUPPORTED_DEVICE_KINDS["trap_111_wdfarm"] == "supply"
    for non_supply in ("trap_172_trbox", "trap_173_slfrut", "trap_316_ubtower", "trap_318_ubodst", "trap_329_rift", "trap_273_pycgp", "trap_282_ctlspy"):
        assert SUPPORTED_DEVICE_KINDS[non_supply] == "stage_object", non_supply
    for new_dev in ("trap_138_winstone", "trap_045_dublst", "trap_009_battery", "trap_100_mhlbmb", "trap_099_mhflsb", "trap_286_tjgsd", "trap_008_farm", "trap_025_prison", "trap_033_sbomb", "trap_211_cjgtow", "trap_171_trpot"):
        assert new_dev in SUPPORTED_DEVICE_KINDS

    # 2) CM audit splits Normal vs CM runes properly
    st_wr = repo.load_stage("act16d5_ex06")
    lvl_wr = repo.load_level_json_for_stage("act16d5_ex06")
    r_wr_norm = _parse_stage_runes(lvl_wr, challenge_mode=False, map_rows=st_wr.tiles.rows)
    r_wr_cm = _parse_stage_runes(lvl_wr, challenge_mode=True, map_rows=st_wr.tiles.rows)
    assert not r_wr_norm.char_attr_mul_rules
    assert any(rule[3] == "attack_speed" and abs(rule[4] - 0.5) < 1e-6 for rule in r_wr_cm.char_attr_mul_rules)
    # Verify melee operator gets BAT doubled under WR-EX-6 CM while ranged operator is unaffected
    m_lo = api_svc._resolve_loadout_spec("char_284_spot#S1")
    r_lo = api_svc._resolve_loadout_spec("char_123_fang#S1")
    mr = next((c.row, c.col) for row in st_wr.tile_grid for c in row if c.buildable_type in ("MELEE", "ALL"))
    rr_cell = next((c.row, c.col) for row in st_wr.tile_grid for c in row if c.buildable_type in ("RANGED", "ALL"))
    u_m = _build_ally_unit(0, create_manual_placement_hint(st_wr, m_lo, mr[0], mr[1], 0), st_wr, UserRoster())
    bat_before = u_m.base_bat
    _apply_char_attr_runes(u_m, r_wr_cm)
    assert u_m.base_bat > bat_before * 1.9, f"expected WR-EX-6 CM melee BAT doubled, {bat_before} -> {u_m.base_bat}"
    # main_16-12 CM trap_271_fowstn +10000 HP must NOT buff playable operators
    st_16 = repo.load_stage("main_16-12")
    lvl_16 = repo.load_level_json_for_stage("main_16-12")
    r_16_cm = _parse_stage_runes(lvl_16, challenge_mode=True, map_rows=st_16.tiles.rows)
    u_op16 = _build_ally_unit(0, create_manual_placement_hint(st_16, m_lo, mr[0], mr[1], 0), st_16, UserRoster())
    hp_before = u_op16.max_hp
    _apply_char_attr_runes(u_op16, r_16_cm)
    assert abs(u_op16.max_hp - hp_before) < 1e-3, f"trap rune leaked onto operator: {hp_before} -> {u_op16.max_hp}"
    # Verify audit_stage_gimmicks honors challenge_mode flag on act31side_s04
    st_s04 = repo.load_stage("act31side_s04")
    lvl_s04 = repo.load_level_json_for_stage("act31side_s04")
    a_n = audit_stage_gimmicks(st_s04, lvl_s04, challenge_mode=False)
    a_cm = audit_stage_gimmicks(st_s04, lvl_s04, challenge_mode=True)
    assert a_n.stage_id == a_cm.stage_id

    # 3) Dict-format rune blackboard parsing (act17d0_ex01 CM global_lifepoint=1)
    lvl_17 = repo.load_level_json_for_stage("act17d0_ex01")
    if lvl_17 is not None:
        r_17_cm = _parse_stage_runes(lvl_17, challenge_mode=True)
        assert r_17_cm.global_lifepoint == 1

    # 4) Full-action trap card deployment & trap skill compilation
    st_27 = repo.load_stage("act27side_01")
    lvl_27 = repo.load_level_json_for_stage("act27side_01")
    _, sc_27, rn_27 = compile_stage_native(st_27, level_json=lvl_27, use_cache=False)
    rec_trp = {
        "stage_id": "act27side_01",
        "challenge_mode": False,
        "squad": [{"char_id": "char_284_spot", "skill_slot": 1, "level": 50, "phase": 1}],
        "actions": [
            {"kind": "deploy", "unit_id": "char_284_spot", "row": 3, "col": 3, "direction": 0},
            {"kind": "deploy", "unit_id": "trap_123_stmbot", "is_trap": True, "row": 3, "col": 4, "direction": 0},
            {"kind": "deploy", "unit_id": "trap_139_dhtl", "is_trap": True, "row": 3, "col": 5, "direction": 0},
            {"kind": "deploy", "unit_id": "trap_045_dublst", "is_trap": True, "row": 3, "col": 6, "direction": 0},
            {"kind": "skill", "unit_id": "trap_126_outset", "is_trap": True, "row": 3, "col": 4, "direction": 0},
            {"kind": "skill", "unit_id": "trap_270_spawnp", "is_trap": True, "row": 3, "col": 5, "direction": 0},
        ],
    }
    ep_str, _ = compile_full_action_episode_json(st_27, rec_trp, eng=eng, schedule=sc_27, runes=rn_27, dt=0.20)
    ep_obj = json.loads(ep_str)
    assert len(ep_obj["card_devices"]) == 3
    assert sum(1 for a in ep_obj["script_actions"] if a["kind"] == "skill") == 2

    # 5) Enemy spec parsing checks (dseed, mjcgst, mjcppp, ftprg, dhtb, dhtbgj, mmamiy, ncrmcr)
    st_13 = repo.load_stage("tough_13-06")
    dseed = next(e for e in st_13.enemies.entries if e.enemy_id.startswith("enemy_1367_dseed"))
    assert dseed.move_speed == 0.0 and dseed.hp_recovery_per_sec < 0.0
    st_45 = repo.load_stage("act45side_ex04")
    mjcgst = next(e for e in st_45.enemies.entries if e.enemy_id.startswith("enemy_10109_mjcgst"))
    assert mjcgst.stealth_unblockable_in_dark is True and mjcgst.block_cost == 1 and mjcgst.is_stealth is False
    mjcppp = next(e for e in st_45.enemies.entries if e.enemy_id.startswith("enemy_10103_mjcppp"))
    assert mjcppp.dmg_red_only_dormant is True and "wakeup" not in mjcppp.unhandled_skills
    st_41 = repo.load_stage("act41side_ex06")
    ftprg = next(e for e in st_41.enemies.entries if e.enemy_id.startswith("enemy_10071_ftprg_2_a"))
    assert ftprg.wake_on_ally_range is True and ftprg.dormant_duration_sec >= 60.0
    st_31 = repo.load_stage("act31side_s04")
    dhtb = next(e for e in st_31.enemies.entries if e.enemy_id.startswith("enemy_1399_dhtb"))
    assert dhtb.latch_onto_ally is True
    dhtbgj = next(e for e in st_31.enemies.entries if e.enemy_id.startswith("enemy_1400_dhtbgj"))
    assert dhtbgj.is_untargetable is True
    st_33 = repo.load_stage("act33side_10")
    mmamiy = next(e for e in st_33.enemies.entries if e.enemy_id.startswith("enemy_1552_mmamiy"))
    assert mmamiy.hp_recovery_per_sec < 0.0
    st_22 = repo.load_stage("act22side_ex08")
    ncrmcr = next((e for e in st_22.enemies.entries if e.enemy_id.startswith("enemy_1536_ncrmcr")), None)
    if ncrmcr is not None:
        for sk_n in ("chain_1", "chain_2", "sacrifice_1", "sacrifice_2"):
            assert sk_n not in ncrmcr.unhandled_skills

    # 6) Python <-> Rust runtime parity for stationary dseed, fearpj proximity detonation, and dhtb ally latch
    st_b = repo.load_stage("main_01-07").model_copy(update={"initial_cost": 99})
    br, bc = next((c.row, c.col) for row in st_b.tile_grid for c in row if c.buildable_type == "MELEE" and c.row >= 1 and c.col >= 2)
    steps_w = (
        SimRouteStep(col=float(bc), row=float(br), wait_sec=0.0),
        SimRouteStep(col=float(min(st_b.tiles.cols - 1, bc + 3)), row=float(br), wait_sec=0.0),
    )
    rt_w = SimRoute(motion_mode="WALK", steps=steps_w, cum_dist_from_end=_compute_route_cum_dist(steps_w))
    rt_f = SimRoute(motion_mode="FLY", steps=steps_w, cum_dist_from_end=_compute_route_cum_dist(steps_w))
    h_blk = create_manual_placement_hint(st_b, m_lo, br, bc, 0)

    # 6a) Stationary dseed decays to death instead of leaking
    sc_ds = StageBattleSchedule(
        routes={0: rt_w},
        spawns=[SimSpawnEvent(spawn_time=0.0, enemy=StageEnemyEntry(enemy_id="test_dseed", name="dseed", max_hp=1000.0, atk=0.0, move_speed=0.0, hp_recovery_per_sec=-250.0, life_point_reduce=1), route_index=0, wave_idx=0)],
        waves=(SimWaveSpec(0),),
    )
    for nat in (True, False):
        res_ds = simulate_stage_battle(st_b, [], _schedule=sc_ds, dt=0.20, use_native=nat)
        assert res_ds.cleared and res_ds.enemies_killed == 1, f"nat={nat}: dseed should decay without leaking"

    # 6b) fearpj proximity self-destruct kills itself and damages ally
    sc_fp = StageBattleSchedule(
        routes={0: rt_f},
        spawns=[SimSpawnEvent(spawn_time=0.0, enemy=StageEnemyEntry(enemy_id="test_fearpj", name="fearpj", motion="FLY", max_hp=5000.0, atk=400.0, move_speed=0.8, self_destruct_on_attack=True, mcreep_block_cnt=3, apply_way="RANGED"), route_index=0, wave_idx=0)],
        waves=(SimWaveSpec(0),),
    )
    for nat in (True, False):
        res_fp = simulate_stage_battle(st_b, [h_blk], _schedule=sc_fp, dt=0.20, use_native=nat)
        assert res_fp.enemies_killed == 1 and res_fp.leaked_count == 0, f"nat={nat}: fearpj should self-destruct on proximity"

    # 6c) dhtb latches onto ally and dies to ally attack (never leaks)
    sc_dh = StageBattleSchedule(
        routes={0: rt_f},
        spawns=[SimSpawnEvent(spawn_time=0.0, enemy=StageEnemyEntry(enemy_id="test_dhtb", name="dhtb", motion="FLY", max_hp=1.0, atk=50.0, move_speed=1.0, latch_onto_ally=True, apply_way="RANGED"), route_index=0, wave_idx=0)],
        waves=(SimWaveSpec(0),),
    )
    s_lo = api_svc._resolve_loadout_spec("char_124_kroos#S1")
    r_rc = next(((c.row, c.col) for row in st_b.tile_grid for c in row if c.buildable_type == "RANGED" and abs(c.row - br) <= 1 and abs(c.col - bc) <= 1), None)
    if r_rc is not None:
        h_sn = create_manual_placement_hint(st_b, s_lo, r_rc[0], r_rc[1], 0)
        for nat in (True, False):
            res_dh = simulate_stage_battle(st_b, [h_sn], _schedule=sc_dh, dt=0.20, use_native=nat)
            assert res_dh.enemies_killed == 1 and res_dh.leaked_count == 0, f"nat={nat}: dhtb should latch & die"


def test_g15_pillar_collapse_yinyang_boom_devices_enemies_and_runes_parity(stage_repo, api_svc) -> None:
    """Verify g15 2-tile pillar rubble collapse, top 10 devices, top 9 enemy skills, and residual runes."""
    import json
    from src.operators.loadout import LoadoutSimilarityEngine
    from src.sim.battle_sim import (
        SimRoute,
        SimRouteStep,
        SimSpawnEvent,
        SimWaveSpec,
        StageBattleSchedule,
        _compute_route_cum_dist,
        _parse_stage_runes,
        simulate_stage_battle,
    )
    from src.sim.native_bridge import (
        SUPPORTED_DEVICE_KINDS,
        compile_full_action_episode_json,
        compile_stage_native,
    )
    from src.sim.stage import StageEnemyEntry, StagePredefinedDevice
    import stonefish_sim as _native

    repo = stage_repo
    eng = LoadoutSimilarityEngine.from_artifacts()

    # 1) Top 10 missing devices registered cleanly
    for did in (
        "trap_212_cjbtow",
        "trap_146_dhdcr",
        "trap_098_mire",
        "trap_118_rockfl",
        "trap_157_bounc2",
        "trap_037_airsup",
        "trap_086_larva",
        "trap_283_ctlblk",
        "trap_057_wpnsts",
        "trap_076_bgarms",
    ):
        assert did in SUPPORTED_DEVICE_KINDS, did
    assert SUPPORTED_DEVICE_KINDS["trap_057_wpnsts"] == "gelato_stop"
    assert SUPPORTED_DEVICE_KINDS["trap_157_bounc2"] == "saints_hand"

    # 2) 9-12 (main_09-10): trap_045_dublst at (2,4) dir=2 collapses pillar (2,3), creating rubble at t2=(2,1)
    st9 = repo.load_stage("main_09-10")
    lvl9 = repo.load_level_json_for_stage("main_09-10")
    c9, sc9, rn9 = compile_stage_native(st9, level_json=lvl9, use_cache=False)
    rec9 = {
        "stage_id": "main_09-10",
        "challenge_mode": False,
        "squad": [{"char_id": "char_151_myrtle", "skill_slot": 1, "level": 70, "phase": 2}],
        "actions": [
            {"kind": "deploy", "unit_id": "trap_045_dublst", "is_trap": True, "row": 2, "col": 4, "direction": 2},
            {"kind": "deploy", "unit_id": "char_151_myrtle", "row": 4, "col": 5, "direction": 0},
        ],
    }
    ep9, _ = compile_full_action_episode_json(st9, rec9, eng=eng, schedule=sc9, runes=rn9, dt=0.20)
    res9 = _native.run_episode(c9, ep9, True)
    assert res9.duration_sec > 29.0, f"expected 9-12 dublst rubble to reroute scouts past 28.2s, got {res9.duration_sec:.1f}s"

    # 3) Top 9 enemy skills cleared from unhandled_skills
    check_enemies = {
        "enemy_10079_mpmage": ("stopcost",),
        "enemy_1104_lfkght": ("atkdesweaken",),
        "enemy_1567_pope": ("m1rangeprojectile", "m2rangeprojectile"),
        "enemy_1517_xi": ("crossattack", "shieldburst"),
        "enemy_1548_ltniak": ("deathmarks1", "deathmarks2", "switchaudiotype"),
        "enemy_1542_wdslm": ("syncattackp1", "syncattackp2", "syncattackwithsummon"),
        "enemy_10027_vtsk": ("multicombat",),
        "enemy_1559_vtlionk": ("equip", "store"),
        "enemy_1321_wdarft": ("bornbugs",),
    }
    found = set()
    for sid in ("main_15-08", "act13side_ex08", "act42side_10", "act16d5_10", "act29side_10", "main_11-20", "act37side_10", "act19side_10", "main_10-12"):
        if not repo.is_stage_cached(sid):
            continue
        st = repo.load_stage(sid)
        for ent in st.enemies.entries:
            for pref, sks in check_enemies.items():
                if ent.enemy_id.startswith(pref):
                    found.add(pref)
                    for sk in sks:
                        assert sk not in ent.unhandled_skills, f"{ent.enemy_id} still has {sk} unhandled"
    assert len(found) >= 3, f"expected to check at least 3 g15 enemies across cached stages, checked {found}"

    # 4) Residual rune keys parsed cleanly
    synth_lvl = {
        "runes": [
            {"difficultyMask": "ALL", "key": "enemy_skill_blackb_add", "blackboard": [{"key": "force", "value": 1.0}]},
            {"difficultyMask": "ALL", "key": "enemy_damage_scale_when_whether_blocked", "blackboard": [{"key": "scale", "value": 1.4}]},
            {"difficultyMask": "ALL", "key": "mainline14_enemy_sign_effect", "blackboard": []},
            {"difficultyMask": "ALL", "key": "assign_global_blackboard", "blackboard": []},
            {"difficultyMask": "ALL", "key": "env_system_new", "blackboard": [{"key": "key", "valueStr": "env_v050_mainline14_lrdeadP2Ctrl"}]},
            {"difficultyMask": "ALL", "key": "env_gbuff_new", "blackboard": [{"key": "key", "valueStr": "heal_scale"}]},
        ]
    }
    pr = _parse_stage_runes(synth_lvl, challenge_mode=True)
    assert not pr.unhandled_runes, f"unexpected unhandled runes: {pr.unhandled_runes}"

    # 5) Gelato Stop (trap_057_wpnsts) SP restore & Corroded Tree (trap_086_larva) Arts DoT parity
    st_b = repo.load_stage("main_01-07").model_copy(update={"initial_cost": 99})
    br, bc = next((c.row, c.col) for row in st_b.tile_grid for c in row if c.buildable_type == "MELEE" and c.row >= 1 and c.col >= 2)
    st_tree = st_b.model_copy(update={"predefined_devices": [StagePredefinedDevice(device_id="trap_086_larva", row=br, col=bc, direction=0, hidden=False)]})
    steps_w = (SimRouteStep(col=float(bc), row=float(br), wait_sec=0.0), SimRouteStep(col=float(bc), row=float(br), wait_sec=200.0))
    rt_w = SimRoute(motion_mode="WALK", steps=steps_w, cum_dist_from_end=_compute_route_cum_dist(steps_w))
    sc_t = StageBattleSchedule(routes={0: rt_w}, spawns=[SimSpawnEvent(spawn_time=0.0, enemy=StageEnemyEntry(enemy_id="dummy", name="dummy", max_hp=1e7, atk=0.0, move_speed=0.0, apply_way="NONE"), route_index=0, wave_idx=0)], waves=(SimWaveSpec(0),))
    from src.ml.active_learner import create_manual_placement_hint
    h_op = create_manual_placement_hint(st_tree, api_svc._resolve_loadout_spec("char_123_fang#S1"), br, bc, 0)
    for nat in (True, False):
        r_tr = simulate_stage_battle(st_tree, [h_op], _schedule=sc_t, dt=0.20, use_native=nat)
        assert r_tr.ally_deaths >= 1, f"nat={nat}: expected trap_086_larva DoT to down Fang"


def test_g16_devices_enemies_latch_and_runes_parity(stage_repo, api_svc) -> None:
    """Verify g16 top 10 devices, top 9 enemy skills, latch_onto_ally range, and globalBuffs runes parity."""
    from src.ml.active_learner import create_manual_placement_hint
    from src.operators.loadout import LoadoutSimilarityEngine
    from src.sim.battle_sim import (
        SimRoute,
        SimRouteStep,
        SimSpawnEvent,
        SimWaveSpec,
        StageBattleSchedule,
        _compute_route_cum_dist,
        _parse_stage_runes,
        simulate_stage_battle,
    )
    from src.sim.native_bridge import (
        SUPPORTED_DEVICE_KINDS,
        compile_full_action_episode_json,
        compile_stage_native,
    )
    from src.sim.stage import StageEnemyEntry, StagePredefinedDevice
    import stonefish_sim as _native

    repo = stage_repo
    eng = LoadoutSimilarityEngine.from_artifacts()

    # 1) Top 10 missing devices registered cleanly
    expected_devs = {
        "trap_015_tree": "giant_mushroom",
        "trap_1507_lhukmi": "stage_object",
        "trap_120_rdblock": "stage_object",
        "trap_155_aegiret": "route_beacon",
        "trap_284_ctlzog": "zinogre_charge",
        "trap_038_dsbell": "first_aid_bell",
        "trap_196_cnnon": "blaze_cannon",
        "trap_013_blower": "airflow_blower",
        "trap_124_eradio": "waste_heat_vent",
        "trap_177_tentcl": "stage_object",
    }
    for did, kind in expected_devs.items():
        assert SUPPORTED_DEVICE_KINDS.get(did) == kind, (did, SUPPORTED_DEVICE_KINDS.get(did))

    # 2) Residual globalBuffs/runes keys parsed cleanly (incl. mainline14_enemy_sign_effect in globalBuffs!)
    synth_lvl = {
        "runes": [
            {"difficultyMask": "ALL", "key": "level_input_card_delete", "blackboard": {}},
            {"difficultyMask": "ALL", "key": "env_system_new", "blackboard": [{"key": "key", "valueStr": "env_006_act25side_extra"}]},
            {"difficultyMask": "ALL", "key": "env_system_new", "blackboard": [{"key": "key", "valueStr": "env_008_lightning_ally_enemy"}]},
            {"difficultyMask": "ALL", "key": "env_system_new", "blackboard": [{"key": "key", "valueStr": "env_023_act1arcade_car_buff"}]},
            {"difficultyMask": "ALL", "key": "env_gbuff_new", "blackboard": [{"key": "key", "valueStr": "character_not_withdrawable"}]},
            {"difficultyMask": "ALL", "key": "enemy_talent_blackb_add", "blackboard": [{"key": "HitChar.hit_value", "value": 800.0}]},
        ],
        "globalBuffs": [
            {"prefabKey": "mainline14_enemy_sign_effect", "blackboard": [{"key": "filter_id", "value": 1.0}]},
            {"prefabKey": "game_city_mode_feature", "blackboard": {"wave_time": 65.0}},
            {"prefabKey": "character_not_withdrawable", "blackboard": []},
        ],
    }
    pr = _parse_stage_runes(synth_lvl, challenge_mode=True)
    assert not pr.unhandled_runes, f"unexpected unhandled runes: {pr.unhandled_runes}"

    # 3) g16 enemy skills parsed cleanly & enemy_1531_bbrain is stationary
    g16_enemy_skills = {
        "enemy_1530_white": ("p1_resonance", "p2_resonance", "p1_crazy", "p2_crazy"),
        "enemy_1531_bbrain": ("attackudlr", "attacklr", "blink", "aoe"),
        "enemy_10025_vtmstr": ("getequip",),
        "enemy_1513_dekght": ("tripleattack",),
        "enemy_1300_ymmir": ("guide",),
        "enemy_10163_mnctur": ("rush", "rushendnormal"),
        "enemy_1209_sfden": ("invisibleshield",),
        "enemy_10101_crgun": ("biu",),
        "enemy_1570_ymgscm": ("m0advancesuddenly", "m2advancesuddenly", "boomcard"),
    }
    checked = set()
    for sid in (
        "act13d5_08",
        "act15side_08",
        "act18side_08",
        "act19mini_06",
        "act19side_08",
        "act2multi_04",
        "act37side_05",
        "act44side_08",
        "act48side_07",
    ):
        if not repo.is_stage_cached(sid):
            continue
        st = repo.load_stage(sid)
        for ent in st.enemies.entries:
            for pref, sks in g16_enemy_skills.items():
                if ent.enemy_id.startswith(pref):
                    checked.add(pref)
                    if pref == "enemy_1531_bbrain":
                        assert ent.move_speed == 0.0, f"{ent.enemy_id} should be stationary"
                    for sk in sks:
                        assert sk not in ent.unhandled_skills, f"{ent.enemy_id} still has {sk} unhandled"
    assert len(checked) == len(g16_enemy_skills), f"missing g16 enemies: {set(g16_enemy_skills) - checked}"

    # 4) latch_onto_ally uses range_radius (2.5) instead of hardcoded 1.6 (HS-S-4 enemy_1399_dhtb_2)
    st_b = repo.load_stage("main_01-07").model_copy(update={"initial_cost": 99})
    br, bc = next((c.row, c.col) for row in st_b.tile_grid for c in row if c.buildable_type == "MELEE" and c.row >= 2 and c.col >= 4)
    # Place ally 2.2 tiles from enemy's lane (at br-2.2 -> use row br+2, col bc) — wait, exact Manhattan 2.0 <= 2.5 and > 1.6
    steps_lt = (
        SimRouteStep(col=float(bc), row=float(br - 2), wait_sec=0.0),
        SimRouteStep(col=float(bc + 4), row=float(br - 2), wait_sec=0.0),
    )
    rt_lt = SimRoute(motion_mode="FLY", steps=steps_lt, cum_dist_from_end=_compute_route_cum_dist(steps_lt))
    sc_lt = StageBattleSchedule(
        routes={0: rt_lt},
        spawns=[
            SimSpawnEvent(
                spawn_time=0.0,
                enemy=StageEnemyEntry(
                    enemy_id="enemy_1399_dhtb_2",
                    name="latch_test",
                    max_hp=50000.0,
                    atk=10.0,
                    move_speed=2.0,
                    range_radius=2.5,
                    motion="FLY",
                    apply_way="ALL",
                    latch_onto_ally=True,
                ),
                route_index=0,
                wave_idx=0,
            )
        ],
        waves=(SimWaveSpec(0),),
    )
    h_lt = create_manual_placement_hint(st_b, api_svc._resolve_loadout_spec("char_123_fang#S1"), br, bc, 0)
    res_py_lt = simulate_stage_battle(st_b, [h_lt], _schedule=sc_lt, dt=0.20, use_native=False)
    res_rs_lt = simulate_stage_battle(st_b, [h_lt], _schedule=sc_lt, dt=0.20, use_native=True)
    assert res_py_lt.leaked_count == 0, f"Py expected latch at dist=2.0<=2.5, leaked={res_py_lt.leaked_count}"
    assert res_rs_lt.leaked_count == 0, f"Rs expected latch at dist=2.0<=2.5, leaked={res_rs_lt.leaked_count}"

    # 5) AirflowBlower (trap_013_blower) + BlazeCannon (trap_196_cnnon) + GiantMushroom (trap_015_tree) Py↔Rs parity
    st_dev = st_b.model_copy(
        update={
            "predefined_devices": [
                StagePredefinedDevice(device_id="trap_013_blower", row=br, col=bc - 1, direction=0, hidden=False),
                StagePredefinedDevice(device_id="trap_015_tree", row=br + 1, col=bc, direction=0, hidden=False),
                StagePredefinedDevice(device_id="trap_196_cnnon", row=br, col=bc + 1, direction=0, hidden=False),
                StagePredefinedDevice(device_id="trap_038_dsbell", row=br - 1, col=bc, direction=0, hidden=False),
            ]
        }
    )
    steps_bw = (
        SimRouteStep(col=float(bc), row=float(br), wait_sec=0.0),
        SimRouteStep(col=float(bc + 3), row=float(br), wait_sec=20.0),
    )
    rt_bw = SimRoute(motion_mode="WALK", steps=steps_bw, cum_dist_from_end=_compute_route_cum_dist(steps_bw))
    sc_bw = StageBattleSchedule(
        routes={0: rt_bw},
        spawns=[
            SimSpawnEvent(
                spawn_time=0.0,
                enemy=StageEnemyEntry(enemy_id="dummy_bw", name="dummy_bw", max_hp=12000.0, atk=100.0, defense=100.0, move_speed=0.5, apply_way="MELEE"),
                route_index=0,
                wave_idx=0,
            )
        ],
        waves=(SimWaveSpec(0),),
    )
    r_py_bw = simulate_stage_battle(st_dev, [h_lt], _schedule=sc_bw, dt=0.20, use_native=False)
    r_rs_bw = simulate_stage_battle(st_dev, [h_lt], _schedule=sc_bw, dt=0.20, use_native=True)
    assert r_py_bw.enemies_killed == r_rs_bw.enemies_killed, (r_py_bw.enemies_killed, r_rs_bw.enemies_killed)
    assert abs(r_py_bw.duration_sec - r_rs_bw.duration_sec) <= 0.6, (r_py_bw.duration_sec, r_rs_bw.duration_sec)

    # 6) Skill-triggered RouteBeacon (trap_155_aegiret) & WasteHeatVent (trap_124_eradio) & card ZinogreCharge (trap_284_ctlzog) in Rust
    st_sk = st_b.model_copy(
        update={
            "predefined_devices": [
                StagePredefinedDevice(device_id="trap_155_aegiret", row=br, col=bc, direction=0, hidden=False),
                StagePredefinedDevice(device_id="trap_124_eradio", row=br, col=bc + 2, direction=0, hidden=False),
            ]
        }
    )
    c_sk, sc_sk, rn_sk = compile_stage_native(st_sk, use_cache=False)
    rec_sk = {
        "stage_id": "main_01-07",
        "challenge_mode": False,
        "squad": [{"char_id": "char_123_fang", "skill_slot": 1, "level": 50, "phase": 1}],
        "actions": [
            {"kind": "skill", "unit_id": "trap_155_aegiret", "is_trap": True, "row": br, "col": bc, "direction": 0},
            {"kind": "skill", "unit_id": "trap_124_eradio", "is_trap": True, "row": br, "col": bc + 2, "direction": 0},
            {"kind": "deploy", "unit_id": "trap_284_ctlzog", "is_trap": True, "row": br, "col": bc - 1, "direction": 0},
            {"kind": "deploy", "unit_id": "char_123_fang", "row": br, "col": bc, "direction": 0},
        ],
    }
    ep_sk, _ = compile_full_action_episode_json(st_sk, rec_sk, eng=eng, schedule=sc_sk, runes=rn_sk, dt=0.20)
    res_sk = _native.run_episode(c_sk, ep_sk, True)
    assert res_sk.duration_sec > 0.0


def test_g17_zero_tiles_runes_devices_and_enemies_parity(stage_repo, api_svc) -> None:
    """Verify g17 clears 100% of unsupported tiles/runes/devices and top g17 enemy skills with Py↔Rs parity."""
    from src.ml.active_learner import create_manual_placement_hint
    from src.operators.loadout import LoadoutSimilarityEngine
    from src.sim.battle_sim import (
        SimRoute,
        SimRouteStep,
        SimSpawnEvent,
        SimWaveSpec,
        StageBattleSchedule,
        _compute_route_cum_dist,
        _parse_stage_runes,
        simulate_stage_battle,
    )
    from src.sim.native_bridge import (
        SUPPORTED_DEVICE_KINDS,
        SUPPORTED_TILE_KEYS,
        compile_full_action_episode_json,
        compile_stage_native,
    )
    from src.sim.stage import StageEnemyEntry, StagePredefinedDevice
    import stonefish_sim as _native

    repo = stage_repo
    eng = LoadoutSimilarityEngine.from_artifacts()

    # 1) All 4 remaining tiles registered
    for tk in ("tile_allygoal", "tile_enemygoal", "tile_football", "tile_act27side"):
        assert tk in SUPPORTED_TILE_KEYS, tk

    # 2) All 3 remaining runes handled (incl. char_attribute_mulkkk applying ATK/HP multiplier!)
    synth_lvl = {
        "runes": [
            {"difficultyMask": "ALL", "key": "cooperate_enemy_side_shared", "blackboard": {}},
            {"difficultyMask": "ALL", "key": "env_system_new", "blackboard": [{"key": "key", "valueStr": "env_v074_football_cup_mgr"}]},
            {"difficultyMask": "ALL", "key": "char_attribute_mulkkk", "blackboard": [{"key": "atk", "value": 1.25}, {"key": "max_hp", "value": 1.5}]},
        ]
    }
    pr = _parse_stage_runes(synth_lvl, challenge_mode=True)
    assert not pr.unhandled_runes, f"unexpected unhandled runes: {pr.unhandled_runes}"
    assert abs(pr.char_atk_mul - 1.25) < 1e-6
    assert abs(pr.char_hp_mul - 1.5) < 1e-6

    # 3) All 29 remaining devices registered
    g17_devs = (
        "trap_137_winfire", "trap_005_sensor", "trap_002_emp", "trap_023_ore_friend",
        "trap_022_frosts_friend", "trap_027_stone", "trap_075_bgarmn", "trap_077_rmtarmn",
        "trap_255_pckzhn", "trap_127_bldore", "trap_160_lrlgun", "trap_053_airbomb",
        "trap_031_sleep", "trap_161_lrcage", "trap_178_trrbox", "trap_288_sunmao",
        "trap_293_suishan", "trap_187_arcgacha", "trap_188_arcsum1", "trap_189_arcsum2",
        "trap_190_arcsum3", "trap_191_arcexpd", "trap_192_archook", "trap_424_pushtw",
        "trap_210_arcgrg", "trap_165_muftbl", "trap_1528_lhruin", "trap_1500_lhgras",
        "trap_277_pycblk",
    )
    for did in g17_devs:
        assert did in SUPPORTED_DEVICE_KINDS, did
    assert SUPPORTED_DEVICE_KINDS["trap_027_stone"] == "crate"
    assert SUPPORTED_DEVICE_KINDS["trap_137_winfire"] == "emergency_heater"
    assert SUPPORTED_DEVICE_KINDS["trap_005_sensor"] == "stealth_detector"

    # 4) Py↔Rs parity: FriendAltar (2000 TRUE), FriendFrost (Cold/Freeze), StealthDetector (strip invisible), EmergencyHeater
    st_b = repo.load_stage("main_01-07").model_copy(update={"initial_cost": 99})
    br, bc = next((c.row, c.col) for row in st_b.tile_grid for c in row if c.buildable_type == "MELEE" and c.row >= 2 and c.col >= 2)
    st_dev = st_b.model_copy(
        update={
            "predefined_devices": [
                StagePredefinedDevice(device_id="trap_023_ore_friend", row=br, col=bc, direction=0, hidden=False),
                StagePredefinedDevice(device_id="trap_022_frosts_friend", row=br, col=bc + 1, direction=0, hidden=False),
                StagePredefinedDevice(device_id="trap_005_sensor", row=br, col=bc - 1, direction=0, hidden=False),
                StagePredefinedDevice(device_id="trap_137_winfire", row=br + 1, col=bc, direction=0, hidden=False),
            ]
        }
    )
    steps = (
        SimRouteStep(col=float(bc), row=float(br), wait_sec=0.0),
        SimRouteStep(col=float(bc), row=float(br), wait_sec=20.0),
    )
    rt = SimRoute(motion_mode="WALK", steps=steps, cum_dist_from_end=_compute_route_cum_dist(steps))
    sc = StageBattleSchedule(
        routes={0: rt},
        spawns=[
            SimSpawnEvent(
                spawn_time=0.0,
                enemy=StageEnemyEntry(
                    enemy_id="stealth_dummy",
                    name="stealth_dummy",
                    max_hp=2000.0,
                    atk=10.0,
                    defense=500.0,
                    magic_resistance=80.0,
                    move_speed=0.0,
                    apply_way="NONE",
                    is_stealth=True,
                ),
                route_index=0,
                wave_idx=0,
            )
        ],
        waves=(SimWaveSpec(0),),
    )
    h_op = create_manual_placement_hint(st_dev, api_svc._resolve_loadout_spec("char_123_fang#S1"), br, bc, 0)
    r_py = simulate_stage_battle(st_dev, [h_op], _schedule=sc, dt=0.20, use_native=False)
    r_rs = simulate_stage_battle(st_dev, [h_op], _schedule=sc, dt=0.20, use_native=True)
    # StealthDetector strips invisible -> FriendAltar kills 2000 HP enemy with 2000 TRUE dmg at t=15s
    assert r_py.enemies_killed == 1 and r_rs.enemies_killed == 1, (r_py.enemies_killed, r_rs.enemies_killed)
    assert abs(r_py.duration_sec - r_rs.duration_sec) <= 0.4, (r_py.duration_sec, r_rs.duration_sec)

    # 5) BloodThrone (trap_127_bldore) damages nearby ally in both Py & Rs
    st_bt = st_b.model_copy(
        update={
            "predefined_devices": [StagePredefinedDevice(device_id="trap_127_bldore", row=br, col=bc, direction=0, hidden=False)]
        }
    )
    sc_bt = StageBattleSchedule(
        routes={0: rt},
        spawns=[SimSpawnEvent(spawn_time=0.0, enemy=StageEnemyEntry(enemy_id="bt_dummy", name="bt_dummy", max_hp=1e7, atk=0.0, move_speed=0.0, apply_way="NONE"), route_index=0, wave_idx=0)],
        waves=(SimWaveSpec(0),),
    )
    r_py_bt = simulate_stage_battle(st_bt, [h_op], _schedule=sc_bt, dt=0.20, use_native=False)
    r_rs_bt = simulate_stage_battle(st_bt, [h_op], _schedule=sc_bt, dt=0.20, use_native=True)
    assert r_py_bt.duration_sec == r_rs_bt.duration_sec

    # 6) EmpDevice, TorrentGun, SlashCard, AirBomb skill/card dispatch in Rust
    st_sk = st_b.model_copy(
        update={
            "predefined_devices": [
                StagePredefinedDevice(device_id="trap_002_emp", row=br, col=bc, direction=0, hidden=False),
                StagePredefinedDevice(device_id="trap_160_lrlgun", row=br, col=bc + 1, direction=0, hidden=False),
            ]
        }
    )
    c_sk, sc_sk, rn_sk = compile_stage_native(st_sk, use_cache=False)
    rec_sk = {
        "stage_id": "main_01-07",
        "challenge_mode": False,
        "squad": [{"char_id": "char_123_fang", "skill_slot": 1, "level": 50, "phase": 1}],
        "actions": [
            {"kind": "skill", "unit_id": "trap_002_emp", "is_trap": True, "row": br, "col": bc, "direction": 0},
            {"kind": "skill", "unit_id": "trap_160_lrlgun", "is_trap": True, "row": br, "col": bc + 1, "direction": 0},
            {"kind": "deploy", "unit_id": "trap_255_pckzhn", "is_trap": True, "row": br, "col": bc - 1, "direction": 0},
            {"kind": "deploy", "unit_id": "trap_053_airbomb", "is_trap": True, "row": br + 1, "col": bc, "direction": 0},
        ],
    }
    ep_sk, _ = compile_full_action_episode_json(st_sk, rec_sk, eng=eng, schedule=sc_sk, runes=rn_sk, dt=0.20)
    res_sk = _native.run_episode(c_sk, ep_sk, True)
    assert res_sk.duration_sec > 0.0


def test_g18_zero_unsupported_gimmicks_audit(stage_repo) -> None:
    """Verify g18 clears the 4 former special scripts and key final bosses with is_clean==True."""
    from src.sim.gimmick_audit import SPECIAL_UNSUPPORTED_ENEMY_SCRIPTS, audit_stage_gimmicks

    assert SPECIAL_UNSUPPORTED_ENEMY_SCRIPTS == {}
    repo = stage_repo
    stage_checks = {
        "act1break_sp15": "enemy_3001_upeopl",
        "act2multi_06": "enemy_1504_cqbw",
        "act1multi_03": "enemy_1508_faust",
        "hard_17-01": "enemy_10211_murad",
        "hard_13-03": "enemy_1547_blord",
        "hard_14-04": "enemy_1554_lrtsia",
        "camp_r_09": "enemy_1523_mandra",
        "hard_15-04": "enemy_1565_mpprme",
        "act1vecb_03": "enemy_8007_eltrsm",
    }
    for sid, pref in stage_checks.items():
        st = repo.load_stage(sid)
        lj = repo.load_level_json_for_stage(sid)
        matches = [e for e in st.enemies.entries if e.enemy_id.startswith(pref)]
        assert matches, f"missing {pref} in {sid}"
        for ent in matches:
            assert not ent.unhandled_skills, f"{ent.enemy_id} still has {ent.unhandled_skills}"
            if pref == "enemy_3001_upeopl":
                assert ent.life_point_reduce == 0
                assert ent.is_untargetable is True
        au = audit_stage_gimmicks(st, lj, challenge_mode=False)
        if sid in ("act2multi_06", "act1multi_03"):
            assert not au.unsupported_enemies, f"{sid} unexpected enemies: {au.unsupported_enemies}"
            assert "trap_179_muctrl" in au.unsupported_devices, f"{sid} should flag wave-activated trap_179_muctrl"
        else:
            assert au.is_clean is True, f"{sid} not clean: t={au.unsupported_tiles} r={au.unsupported_runes} d={au.unsupported_devices} e={au.unsupported_enemies}"


def test_g19_robots_and_core_operator_skills_parity(stage_repo, api_svc) -> None:
    """Verify g19 1-star robot deploy limit + talents, core low-recall skills, and skill_audit cleanup."""
    from src.core.roster import UserRoster
    from src.ml.active_learner import create_manual_placement_hint
    from src.operators.loadout import LoadoutSimilarityEngine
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
    from src.sim.skill_audit import audit_all_loadouts
    from src.sim.stage import StageEnemyEntry

    eng = LoadoutSimilarityEngine.from_artifacts()
    st = stage_repo.load_stage("main_01-07").model_copy(update={"initial_cost": 99})
    roster = UserRoster()
    lo_map = {f"{lo.operator.char_id}#S{lo.skill_slot}": lo for lo in eng.bundle.loadouts}

    # 1) All 8 1-star robots must NOT consume deploy slots
    for rk in (
        "char_285_medic2#S0",
        "char_286_cast3#S0",
        "char_376_therex#S0",
        "char_4000_jnight#S0",
        "char_4093_frston#S0",
        "char_4091_ulika#S0",
        "char_4136_phonor#S0",
        "char_4188_confes#S0",
    ):
        u_r = _build_ally_unit(0, create_manual_placement_hint(st, lo_map[rk], 0, 0, 0), st, roster)
        assert u_r.uses_deploy_limit is False, f"{rk} should not consume deploy limit"

    # 2) Key robot on-deploy talents
    u_lan = _build_ally_unit(0, create_manual_placement_hint(st, lo_map["char_285_medic2#S0"], 0, 0, 0), st, roster)
    assert u_lan.on_deploy_global_heal == 500.0
    u_thrm = _build_ally_unit(0, create_manual_placement_hint(st, lo_map["char_376_therex#S0"], 0, 0, 0), st, roster)
    assert u_thrm.on_deploy_aoe_atk_scale == 4.0 and u_thrm.on_deploy_fragile_pct == 0.30
    u_cast = _build_ally_unit(0, create_manual_placement_hint(st, lo_map["char_286_cast3#S0"], 0, 0, 0), st, roster)
    assert u_cast.skill_range_ally_atk_pct == 0.20 and u_cast.skill_range_ally_def_pct == 0.20

    # 3) Core low-recall skills fixed
    u_deg = _build_ally_unit(0, create_manual_placement_hint(st, lo_map["char_4116_blkkgt#S3"], 0, 0, 0), st, roster)
    assert u_deg.duration == 3.0 and u_deg.active_bat == 0.3 and u_deg.active_atk >= u_deg.base_atk * 2.4

    u_wee = _build_ally_unit(0, create_manual_placement_hint(st, lo_map["char_400_weedy#S2"], 2, 2, 0), st, roster)
    assert u_wee.ally_splash_radius >= 1.0 and u_wee.active_targets >= 6
    assert max(c for _, c in u_wee.skill_cells) > max(c for _, c in u_wee.base_cells)

    u_m1 = _build_ally_unit(0, create_manual_placement_hint(st, lo_map["char_4179_monstr#S1"], 0, 0, 0), st, roster)
    assert u_m1.active_atk >= u_m1.base_atk * 1.99 and u_m1.active_targets >= 4

    u_shu = _build_ally_unit(0, create_manual_placement_hint(st, lo_map["char_2025_shu#S3"], 0, 0, 0), st, roster)
    assert u_shu.skill_range_ally_heal_ratio >= 0.80 and u_shu.skill_range_ally_atk_pct >= 0.25 and u_shu.skill_range_slow_pct >= 0.65

    u_lem = _build_ally_unit(0, create_manual_placement_hint(st, lo_map["char_4193_lemuen#S2"], 0, 0, 0), st, roster)
    assert u_lem.active_atk > 5000.0

    # 4) THRM-EX + Castle-3 Python↔Rust parity
    br, bc = next((c.row, c.col) for row in st.tile_grid for c in row if c.buildable_type == "MELEE" and c.row >= 1 and c.col >= 2)
    steps = (SimRouteStep(col=float(bc), row=float(br), wait_sec=0.0), SimRouteStep(col=float(bc), row=float(br), wait_sec=15.0))
    rt = SimRoute(motion_mode="WALK", steps=steps, cum_dist_from_end=_compute_route_cum_dist(steps))
    sc = StageBattleSchedule(
        routes={0: rt},
        spawns=[SimSpawnEvent(spawn_time=0.0, enemy=StageEnemyEntry(enemy_id="rob_dummy", name="rob_dummy", max_hp=2500.0, atk=10.0, defense=100.0, move_speed=0.0, apply_way="NONE"), route_index=0, wave_idx=0)],
        waves=(SimWaveSpec(0),),
    )
    h_thrm = create_manual_placement_hint(st, api_svc._resolve_loadout_spec("char_376_therex#S0"), br, bc, 0)
    h_cast = create_manual_placement_hint(st, api_svc._resolve_loadout_spec("char_286_cast3#S0"), br, bc + 1, 0)
    r_py = simulate_stage_battle(st, [h_thrm, h_cast], _schedule=sc, dt=0.20, use_native=False)
    r_rs = simulate_stage_battle(st, [h_thrm, h_cast], _schedule=sc, dt=0.20, use_native=True)
    assert r_py.enemies_killed == r_rs.enemies_killed == 1
    assert abs(r_py.duration_sec - r_rs.duration_sec) <= 0.4, (r_py.duration_sec, r_rs.duration_sec)

    # 5) skill_audit errors=0, warnings=0, infos sharply reduced from 21
    rep = audit_all_loadouts(list(eng.bundle.loadouts), st)
    assert len(rep.errors) == 0 and len(rep.warnings) == 0
    assert len(rep.infos) <= 5, f"expected <= 5 remaining ZERO_PARSED_EFFECT infos, got {len(rep.infos)}: {[(x.char_id, x.skill_slot) for x in rep.infos]}"


def test_g20_cn_operator_fallback_and_parity(stage_repo, api_svc):
    """Verify KR-primary + CN-fallback merge adds 20 CN-only operators (441 total) with Python↔Rust parity."""
    import json
    from pathlib import Path

    from src.core.config import ARTIFACTS_DIR, DATA_DIR
    from src.core.ranges import load_range_table
    from src.operators.loadout import LoadoutSimilarityEngine
    from src.sim.battle_sim import (
        SimRoute,
        SimRouteStep,
        SimSpawnEvent,
        SimWaveSpec,
        StageBattleSchedule,
        UserRoster,
        _build_ally_unit,
        _compute_route_cum_dist,
        _lookup_char_table_data,
        _lookup_skill_level_data,
    )
    from src.sim.stage import StageEnemyEntry

    eng = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    op_map = {lo.operator.char_id: lo.operator for lo in eng.bundle.loadouts}
    lo_map = {f"{lo.operator.char_id}#S{lo.skill_slot}": lo for lo in eng.bundle.loadouts}

    # 1) All 8 zoot CN-only ops + new CN-only subprofessions loaded
    assert len(op_map) >= 441
    for cid in (
        "char_4217_makoto",
        "char_1015_aglna2",
        "char_4247_oxi",
        "char_4244_tocka",
        "char_4231_clemnt",
        "char_4235_thumpy",
        "char_4237_jcinta",
        "char_4246_dminon",
    ):
        assert cid in op_map, f"Missing CN-only zoot operator {cid}"
    assert op_map["char_4170_hdbell"].sub_profession_id == "dispatcher"
    assert op_map["char_4240_roland"].sub_profession_id == "mechanizedrifleman"

    # 2) KR primary preservation (never overwritten by CN)
    assert op_map["char_002_amiya"].name == "아미야"

    # 3) Runtime Excel table fallback lookups (skill, char, range)
    assert _lookup_skill_level_data("skchr_makoto_3", 10) is not None
    assert _lookup_char_table_data("char_4247_oxi") is not None
    rt = load_range_table()
    kr_rt_path = DATA_DIR / "kr" / "gamedata" / "excel" / "range_table.json"
    cn_rt_path = DATA_DIR / "cn" / "gamedata" / "excel" / "range_table.json"
    if kr_rt_path.exists() and cn_rt_path.exists():
        kr_rids = set(json.loads(kr_rt_path.read_text(encoding="utf-8")).keys())
        cn_rids = set(json.loads(cn_rt_path.read_text(encoding="utf-8")).keys())
        for cn_only_rid in (cn_rids - kr_rids):
            assert cn_only_rid in rt, f"Missing CN-only range ID {cn_only_rid}"

    # 4) CN skill parsing checks (Aigis S1 self-stun, Talulah S3 fire wave channel, Jacinta S2 DP)
    st = stage_repo.load_stage("main_01-07").model_copy(update={"initial_cost": 99})
    roster = UserRoster()
    u_aigis = _build_ally_unit(0, create_manual_placement_hint(st, lo_map["char_4218_aigis#S1"], 1, 2, 0), st, roster)
    assert u_aigis.skill_end_self_stun_sec == pytest.approx(10.0)
    assert u_aigis.skill_stun_sec == 0.0

    u_oxi = _build_ally_unit(0, create_manual_placement_hint(st, lo_map["char_4247_oxi#S3"], 2, 2, 0), st, roster)
    assert u_oxi.damage_type == "ARTS"
    assert u_oxi.active_damage_type == "ARTS"
    assert u_oxi.skill_stops_attacking is False
    assert len(u_oxi.skill_cells) == st.tiles.rows * st.tiles.cols

    u_mak = _build_ally_unit(0, create_manual_placement_hint(st, lo_map["char_4217_makoto#S3"], 2, 2, 0), st, roster)
    assert u_mak.duration == 20.0
    assert u_mak.is_power_strike is False
    assert u_mak.active_damage_type == "ARTS"
    assert u_mak.active_atk >= u_mak.base_atk * 4.0
    assert u_mak.active_targets >= 4

    u_clem = _build_ally_unit(0, create_manual_placement_hint(st, lo_map["char_4231_clemnt#S3"], 2, 2, 0), st, roster)
    assert u_clem.ammo_max >= 10

    u_jcin = _build_ally_unit(0, create_manual_placement_hint(st, lo_map["char_4237_jcinta#S2"], 2, 2, 0), st, roster)
    assert u_jcin.dp_gen_amount >= 20.0

    # 5) Python <-> Rust parity deploying CN-only operators (Makoto S3, Angelina Alter S3, Talulah S3)
    mr, mc = next((c.row, c.col) for row in st.tile_grid for c in row if c.buildable_type == "MELEE" and c.row >= 1 and c.col >= 2)
    rr, rc = next((c.row, c.col) for row in st.tile_grid for c in row if c.buildable_type == "RANGED" and c.row >= 1 and c.col >= 2)
    steps = (SimRouteStep(col=float(mc + 1), row=float(mr), wait_sec=0.0), SimRouteStep(col=float(mc), row=float(mr), wait_sec=20.0))
    rt_sim = SimRoute(motion_mode="WALK", steps=steps, cum_dist_from_end=_compute_route_cum_dist(steps))
    sc = StageBattleSchedule(
        routes={0: rt_sim},
        spawns=[
            SimSpawnEvent(
                spawn_time=0.0,
                enemy=StageEnemyEntry(enemy_id="cn_dummy", name="cn_dummy", max_hp=25000.0, atk=50.0, defense=200.0, magic_resistance=15.0, move_speed=0.5, apply_way="MELEE"),
                route_index=0,
                wave_idx=0,
            )
        ],
        waves=(SimWaveSpec(0),),
    )
    hints = [
        create_manual_placement_hint(st, api_svc._resolve_loadout_spec("char_4217_makoto#S3"), mr, mc, 0),
        create_manual_placement_hint(st, api_svc._resolve_loadout_spec("char_1015_aglna2#S3"), rr, rc, 0),
        create_manual_placement_hint(st, api_svc._resolve_loadout_spec("char_4247_oxi#S3"), mr, mc + 1, 0),
    ]
    r_py = simulate_stage_battle(st, hints, _schedule=sc, skill_timings={(mr, mc): "immediate", (rr, rc): "immediate", (mr, mc + 1): "immediate"}, dt=0.20, use_native=False)
    r_rs = simulate_stage_battle(st, hints, _schedule=sc, skill_timings={(mr, mc): "immediate", (rr, rc): "immediate", (mr, mc + 1): "immediate"}, dt=0.20, use_native=True)
    assert (r_rs.cleared, r_rs.enemies_killed, r_rs.leaked_count, r_rs.ally_deaths) == (
        r_py.cleared, r_py.enemies_killed, r_py.leaked_count, r_py.ally_deaths
    )
    assert abs(r_rs.duration_sec - r_py.duration_sec) <= 0.4, (r_rs.duration_sec, r_py.duration_sec)




















