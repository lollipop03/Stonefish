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

    # 2) WAIT_CURRENT_FRAGMENT_TIME is no longer truncated to 25s (6-11 Snow Casters wait 110s)
    st_6_11 = stage_repo.load_stage("main_06-10")
    lvl_6_11 = stage_repo.load_level_json_for_stage(st_6_11.stage_id)
    sched_6_11 = extract_battle_schedule(st_6_11, lvl_6_11)
    assert sched_6_11.routes[1].steps[0].wait_sec >= 100.0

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
            {"type": "Deploy", "name": "凯尔希", "location": [3, 2], "direction": "Down"},
            {"type": "Deploy", "name": "Mon3tr", "location": [3, 3], "direction": "Right"},
            {"type": "Deploy", "name": "阿米娅", "location": [2, 2], "direction": "Right"},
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

