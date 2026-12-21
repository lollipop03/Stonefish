"""Tests for C++17 native fast simulator (`src/sim/fast_sim.cpp` + `src/sim/fast_sim.py`)."""

from __future__ import annotations

import math
import shutil
from pathlib import Path

import pytest

from src.core.roster import UserRoster
from src.ml.active_learner import create_manual_placement_hint
from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.battle_sim import _build_ally_unit, simulate_stage_battle
from src.sim.battle_sim_optimizer import optimize_placements_with_simulator
from src.sim.fast_sim import (
    EXPECTED_ABI_VERSION,
    compile_fast_sim,
    explain_cpp_fallback,
    load_fast_sim_lib,
    make_cpp_rl_env,
    make_cpp_vec_env,
    reset_fast_sim_cache,
    simulate_batch_cpp,
)
from src.sim.stage import StageRepository
from src.sim.tactic_evolution import evolve_placements_with_simulator


@pytest.fixture(scope="module")
def stage_repo() -> StageRepository:
    return StageRepository()


@pytest.fixture(scope="module")
def eng() -> LoadoutSimilarityEngine:
    return LoadoutSimilarityEngine.from_artifacts()


def test_compile_and_abi_version() -> None:
    lib_path = compile_fast_sim()
    assert lib_path.exists()
    lib = load_fast_sim_lib(auto_build=False)
    assert lib is not None
    assert int(lib.fast_sim_abi_version()) == EXPECTED_ABI_VERSION


def test_missing_compiler_falls_back_to_python(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, stage_repo: StageRepository
) -> None:
    import src.sim.fast_sim as fast_sim_mod

    st = stage_repo.load_stage("main_01-07")
    lvl = stage_repo.load_level_json_for_stage(st.stage_id)

    missing_lib = tmp_path / "missing_libstonefish_sim.so"
    monkeypatch.setattr(fast_sim_mod, "FAST_SIM_LIB", missing_lib)
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    reset_fast_sim_cache()
    try:
        assert load_fast_sim_lib(auto_build=True) is None
        res_auto = simulate_stage_battle(
            st, [], level_json=lvl, snapshot_interval=9999.0, backend="auto"
        )
        assert res_auto.cleared is False
        assert res_auto.leaked_count > 0

        with pytest.raises(RuntimeError, match="backend='cpp'"):
            simulate_stage_battle(
                st, [], level_json=lvl, snapshot_interval=9999.0, backend="cpp"
            )
    finally:
        reset_fast_sim_cache()


def test_strict_auto_fallback_reasons(
    stage_repo: StageRepository, eng: LoadoutSimilarityEngine
) -> None:
    from src.sim.battle_sim import extract_battle_schedule

    st_0107 = stage_repo.load_stage("main_01-07")
    lvl_0107 = stage_repo.load_level_json_for_stage(st_0107.stage_id)
    sched_0107 = extract_battle_schedule(st_0107, lvl_0107)

    melee_rc = next(
        (c.row, c.col)
        for r in st_0107.tile_grid
        for c in r
        if c.buildable_type in ("MELEE", "ALL")
    )
    _, lo_fang = eng.resolve_loadout("팽", skill_slot=1)
    h_fang = create_manual_placement_hint(st_0107, lo_fang, melee_rc[0], melee_rc[1], 0)
    u_fang = _build_ally_unit(0, h_fang, st_0107, UserRoster())

    # 1) Frames requested -> natively handled in ABI=2 C++ (None)
    assert (
        explain_cpp_fallback(
            st_0107,
            [h_fang],
            schedule=sched_0107,
            runes=sched_0107.runes,
            snapshot_interval=0.6,
            level_json=lvl_0107,
            allies=[u_fang],
        )
        is None
    )

    # 2) Standard stage + standard operator + headless -> C++ (None)
    assert (
        explain_cpp_fallback(
            st_0107,
            [h_fang],
            schedule=sched_0107,
            runes=sched_0107.runes,
            snapshot_interval=9999.0,
            level_json=lvl_0107,
            allies=[u_fang],
        )
        is None
    )

    # 3) Stage with battlefield gimmick devices (7-18) -> Python
    st_718 = stage_repo.load_stage("7-18")
    lvl_718 = stage_repo.load_level_json_for_stage(st_718.stage_id)
    sched_718 = extract_battle_schedule(st_718, lvl_718)
    reason_718 = explain_cpp_fallback(
        st_718,
        [],
        schedule=sched_718,
        runes=sched_718.runes,
        snapshot_interval=9999.0,
        level_json=lvl_718,
        allies=[],
    )
    assert reason_718 is not None and reason_718.startswith("predefined_device:")

    # 4) Unsupported special operator (Ulpianus S3 anchor dash / on-damaged heal) -> Python
    _, lo_ulp = eng.resolve_loadout("울피아누스", skill_slot=3)
    h_ulp = create_manual_placement_hint(st_0107, lo_ulp, melee_rc[0], melee_rc[1], 0)
    u_ulp = _build_ally_unit(0, h_ulp, st_0107, UserRoster())
    reason_ulp = explain_cpp_fallback(
        st_0107,
        [h_ulp],
        schedule=sched_0107,
        runes=sched_0107.runes,
        snapshot_interval=9999.0,
        level_json=lvl_0107,
        allies=[u_ulp],
    )
    assert reason_ulp is not None and reason_ulp.startswith("ally_")


def test_parity_empty_clearing_and_leaking(
    stage_repo: StageRepository, eng: LoadoutSimilarityEngine
) -> None:
    # A) Empty placement parity on 0-1 (20 LP > 11 enemies => 2-star clear even empty)
    st_01 = stage_repo.load_stage("main_00-01")
    lvl_01 = stage_repo.load_level_json_for_stage(st_01.stage_id)
    r_py_empty = simulate_stage_battle(
        st_01, [], level_json=lvl_01, snapshot_interval=9999.0, backend="python"
    )
    r_cpp_empty = simulate_stage_battle(
        st_01, [], level_json=lvl_01, snapshot_interval=9999.0, backend="cpp"
    )
    assert r_cpp_empty.cleared == r_py_empty.cleared is True
    assert r_cpp_empty.stars == r_py_empty.stars == 2
    assert r_cpp_empty.leaked_count == r_py_empty.leaked_count == 11
    assert r_cpp_empty.life_points_left == r_py_empty.life_points_left == 9
    assert r_cpp_empty.total_enemies == r_py_empty.total_enemies
    assert r_cpp_empty.unkilled_damage_progress == pytest.approx(
        r_py_empty.unkilled_damage_progress, abs=1e-4
    )

    # Empty placement parity on 1-7 (10 LP < 41 enemies => defeat)
    st_17 = stage_repo.load_stage("main_01-07")
    lvl_17 = stage_repo.load_level_json_for_stage(st_17.stage_id)
    r_py_17_empty = simulate_stage_battle(
        st_17, [], level_json=lvl_17, snapshot_interval=9999.0, backend="python"
    )
    r_cpp_17_empty = simulate_stage_battle(
        st_17, [], level_json=lvl_17, snapshot_interval=9999.0, backend="cpp"
    )
    assert r_cpp_17_empty.cleared == r_py_17_empty.cleared is False
    assert r_cpp_17_empty.stars == r_py_17_empty.stars == 0
    assert r_cpp_17_empty.leaked_count == r_py_17_empty.leaked_count
    assert r_cpp_17_empty.unkilled_damage_progress == pytest.approx(
        r_py_17_empty.unkilled_damage_progress, abs=1e-4
    )

    # B) Clearing & partial-leak parity on 1-7
    m_tiles = [
        (c.row, c.col)
        for r in st_17.tile_grid
        for c in r
        if c.buildable_type in ("MELEE", "ALL")
    ]
    r_tiles = [
        (c.row, c.col)
        for r in st_17.tile_grid
        for c in r
        if c.buildable_type in ("RANGED", "ALL")
    ]

    lo_fang = eng.resolve_loadout("팽", skill_slot=1)[1]
    lo_mel = eng.resolve_loadout("멜란사", skill_slot=1)[1]
    lo_kroos = eng.resolve_loadout("크루스", skill_slot=1)[1]
    lo_ans = eng.resolve_loadout("안셀", skill_slot=1)[1]

    # Single vanguard partial leak check
    h_leak = [create_manual_placement_hint(st_17, lo_fang, m_tiles[0][0], m_tiles[0][1], 0)]
    r_py_lk = simulate_stage_battle(
        st_17, h_leak, level_json=lvl_17, roster=UserRoster(), snapshot_interval=9999.0, backend="python"
    )
    r_cpp_lk = simulate_stage_battle(
        st_17, h_leak, level_json=lvl_17, roster=UserRoster(), snapshot_interval=9999.0, backend="cpp"
    )
    assert r_cpp_lk.cleared == r_py_lk.cleared
    assert r_cpp_lk.stars == r_py_lk.stars
    assert r_cpp_lk.enemies_killed == r_py_lk.enemies_killed
    assert r_cpp_lk.leaked_count == r_py_lk.leaked_count
    assert r_cpp_lk.unkilled_damage_progress == pytest.approx(
        r_py_lk.unkilled_damage_progress, abs=0.05
    )
    assert r_cpp_lk.frames == []
    assert any(ev.kind == "DEPLOY" for ev in r_cpp_lk.events)

    # Full 4-op squad
    squad_hints = [
        create_manual_placement_hint(st_17, lo_fang, 3, 2, 0),
        create_manual_placement_hint(st_17, lo_mel, 3, 4, 2),
        create_manual_placement_hint(st_17, lo_kroos, r_tiles[0][0], r_tiles[0][1], 0),
        create_manual_placement_hint(st_17, lo_ans, r_tiles[min(1, len(r_tiles) - 1)][0], r_tiles[min(1, len(r_tiles) - 1)][1], 0),
    ]
    r_py_ok = simulate_stage_battle(
        st_17, squad_hints, level_json=lvl_17, roster=UserRoster(), snapshot_interval=9999.0, backend="python"
    )
    r_cpp_ok = simulate_stage_battle(
        st_17, squad_hints, level_json=lvl_17, roster=UserRoster(), snapshot_interval=9999.0, backend="cpp"
    )
    # Second call exercises _ALLY_TEMPLATE_CACHE + _RANGE_OFFSET_CACHE hit path with auto deploy order
    r_cpp_ok_hit = simulate_stage_battle(
        st_17, squad_hints, level_json=lvl_17, roster=UserRoster(), snapshot_interval=9999.0, backend="cpp"
    )
    assert r_cpp_ok_hit.cleared == r_cpp_ok.cleared
    assert r_cpp_ok_hit.enemies_killed == r_cpp_ok.enemies_killed
    assert r_cpp_ok_hit.duration_sec == r_cpp_ok.duration_sec
    assert r_cpp_ok.cleared == r_py_ok.cleared
    assert r_cpp_ok.stars == r_py_ok.stars
    assert r_cpp_ok.enemies_killed == r_py_ok.enemies_killed
    assert r_cpp_ok.leaked_count == r_py_ok.leaked_count
    assert abs(r_cpp_ok.duration_sec - r_py_ok.duration_sec) <= 5.0


def test_parity_tactical_options_redeploy_and_predeployed(
    stage_repo: StageRepository, eng: LoadoutSimilarityEngine
) -> None:
    st_17 = stage_repo.load_stage("main_01-07")
    lvl_17 = stage_repo.load_level_json_for_stage(st_17.stage_id)
    r_tiles = [
        (c.row, c.col)
        for r in st_17.tile_grid
        for c in r
        if c.buildable_type in ("RANGED", "ALL")
    ]

    _, lo_fang = eng.resolve_loadout("팽", skill_slot=1)
    _, lo_mel = eng.resolve_loadout("멜란사", skill_slot=1)
    _, lo_kroos = eng.resolve_loadout("크루스", skill_slot=1)
    _, lo_ans = eng.resolve_loadout("안셀", skill_slot=1)

    r_kroos, c_kroos = r_tiles[0]
    r_ans, c_ans = r_tiles[min(1, len(r_tiles) - 1)]
    h_fang = create_manual_placement_hint(st_17, lo_fang, 1, 4, 0)
    h_fang_redep = create_manual_placement_hint(st_17, lo_fang, 3, 4, 0)
    h_mel = create_manual_placement_hint(st_17, lo_mel, 3, 2, 2)
    h_kroos = create_manual_placement_hint(st_17, lo_kroos, r_kroos, c_kroos, 0)
    h_ans = create_manual_placement_hint(st_17, lo_ans, r_ans, c_ans, 0)

    kwargs = dict(
        level_json=lvl_17,
        roster=UserRoster(),
        respect_input_order=True,
        retreat_policies={(1, 4): "after_skill", (3, 2): "keep"},
        skill_timings={(1, 4): "immediate", (3, 2): "save_high_threat"},
        redeploy_targets={(1, 4): h_fang_redep},
        pre_deployed_rcs={(r_kroos, c_kroos)},
        snapshot_interval=9999.0,
    )
    r_py = simulate_stage_battle(st_17, [h_kroos, h_mel, h_ans, h_fang], backend="python", **kwargs)
    r_cpp = simulate_stage_battle(st_17, [h_kroos, h_mel, h_ans, h_fang], backend="cpp", **kwargs)

    assert r_cpp.cleared == r_py.cleared
    assert r_cpp.stars == r_py.stars
    assert r_cpp.leaked_count == r_py.leaked_count
    assert r_cpp.retreats == r_py.retreats
    assert any(ev.kind == "RETREAT" for ev in r_cpp.events)
    assert any(ev.kind == "REDEPLOY" and ev.pos == (4, 3) for ev in r_cpp.events)
    assert any(ev.kind == "DEPLOY" and ev.pos == (c_kroos, r_kroos) and "사전 배치" in ev.detail for ev in r_cpp.events)


def test_evolve_and_optimizer_with_cpp(
    stage_repo: StageRepository, eng: LoadoutSimilarityEngine
) -> None:
    st = stage_repo.load_stage("main_01-07")
    lvl = stage_repo.load_level_json_for_stage(st.stage_id)

    lo_fang = eng.resolve_loadout("팽", skill_slot=1)[1]
    lo_mel = eng.resolve_loadout("멜란사", skill_slot=1)[1]
    lo_kroos = eng.resolve_loadout("크루스", skill_slot=1)[1]
    lo_ans = eng.resolve_loadout("안셀", skill_slot=1)[1]

    evo_res = evolve_placements_with_simulator(
        st,
        [lo_fang, lo_mel, lo_kroos, lo_ans],
        level_json=lvl,
        roster=UserRoster(),
        population_size=12,
        elite_count=3,
        offspring_per_elite=3,
        max_generations=2,
        seed=7,
    )
    assert evo_res.total_evals > 0
    assert evo_res.sim_result.cleared is True
    assert evo_res.sim_result.frames  # Tier-2 Python replay produces 3D playback frames

    m_tiles = [(c.row, c.col) for r in st.tile_grid for c in r if c.buildable_type in ("MELEE", "ALL")]
    r_tiles = [(c.row, c.col) for r in st.tile_grid for c in r if c.buildable_type in ("RANGED", "ALL")]
    init_hints = [
        create_manual_placement_hint(st, lo_fang, m_tiles[0][0], m_tiles[0][1], 0),
        create_manual_placement_hint(st, lo_mel, m_tiles[min(1, len(m_tiles) - 1)][0], m_tiles[min(1, len(m_tiles) - 1)][1], 0),
        create_manual_placement_hint(st, lo_kroos, r_tiles[0][0], r_tiles[0][1], 0),
    ]
    opt_res = optimize_placements_with_simulator(
        st,
        init_hints,
        level_json=lvl,
        roster=UserRoster(),
        max_evals=10,
        use_placement_transformer=False,
    )
    assert opt_res.evals_used >= 1
    assert opt_res.sim_result.frames


def _build_main_0107_squad(stage_repo: StageRepository, eng: LoadoutSimilarityEngine):
    st_17 = stage_repo.load_stage("main_01-07")
    lvl_17 = stage_repo.load_level_json_for_stage(st_17.stage_id)
    r_tiles = [
        (c.row, c.col)
        for r in st_17.tile_grid
        for c in r
        if c.buildable_type in ("RANGED", "ALL")
    ]
    _, lo_fang = eng.resolve_loadout("팽", skill_slot=1)
    _, lo_mel = eng.resolve_loadout("멜란사", skill_slot=1)
    _, lo_kroos = eng.resolve_loadout("크루스", skill_slot=1)
    _, lo_ans = eng.resolve_loadout("안셀", skill_slot=1)
    r_kroos, c_kroos = r_tiles[0]
    r_ans, c_ans = r_tiles[min(1, len(r_tiles) - 1)]
    hints = [
        create_manual_placement_hint(st_17, lo_fang, 1, 4, 0),
        create_manual_placement_hint(st_17, lo_mel, 3, 2, 2),
        create_manual_placement_hint(st_17, lo_kroos, r_kroos, c_kroos, 0),
        create_manual_placement_hint(st_17, lo_ans, r_ans, c_ans, 0),
    ]
    return st_17, lvl_17, hints


def test_native_3d_frames_parity(
    stage_repo: StageRepository, eng: LoadoutSimilarityEngine
) -> None:
    st_17, lvl_17, hints = _build_main_0107_squad(stage_repo, eng)
    kwargs = dict(
        level_json=lvl_17,
        roster=UserRoster(),
        respect_input_order=True,
        dt=0.20,
        snapshot_interval=0.6,
    )
    r_py = simulate_stage_battle(st_17, hints, backend="python", **kwargs)
    r_cpp = simulate_stage_battle(st_17, hints, backend="cpp", **kwargs)

    assert len(r_cpp.frames) >= 20
    assert r_cpp.frames[0].time_sec == 0.0
    assert any(f.allies for f in r_cpp.frames)
    assert any(f.enemies for f in r_cpp.frames)
    assert any(f.danger_cells for f in r_cpp.frames)
    assert r_cpp.cleared == r_py.cleared
    assert r_cpp.stars == r_py.stars
    assert r_cpp.enemies_killed == r_py.enemies_killed
    assert r_cpp.leaked_count == r_py.leaked_count
    assert abs(len(r_cpp.frames) - len(r_py.frames)) <= 2


def test_batch_parallel_determinism(
    stage_repo: StageRepository, eng: LoadoutSimilarityEngine
) -> None:
    st_17, lvl_17, hints = _build_main_0107_squad(stage_repo, eng)
    roster = UserRoster()
    single = simulate_stage_battle(
        st_17,
        hints,
        level_json=lvl_17,
        roster=roster,
        respect_input_order=True,
        dt=0.20,
        snapshot_interval=9999.0,
        backend="cpp",
    )
    batch = simulate_batch_cpp(
        st_17,
        [(hints, None, None)] * 16,
        level_json=lvl_17,
        roster=roster,
        respect_input_order=True,
        dt=0.20,
        num_threads=4,
    )
    assert batch is not None
    assert len(batch) == 16
    expected_sig = (
        single.cleared,
        single.stars,
        single.enemies_killed,
        single.leaked_count,
        single.retreats,
        single.duration_sec,
    )
    for item in batch:
        assert (
            item.cleared,
            item.stars,
            item.enemies_killed,
            item.leaked_count,
            item.retreats,
            item.duration_sec,
        ) == expected_sig


def test_cpp_rl_env_and_vec_env_30hz(
    stage_repo: StageRepository, eng: LoadoutSimilarityEngine
) -> None:
    st_17, lvl_17, hints = _build_main_0107_squad(stage_repo, eng)
    roster = UserRoster()
    env = make_cpp_rl_env(
        st_17,
        hints,
        level_json=lvl_17,
        roster=roster,
        dt=1.0 / 30.0,
        ticks_per_step=15,
    )
    try:
        obs_size = env.obs_size()
        act_size = env.action_space_size()
        assert obs_size == 8 + len(hints) * 10 + 12 * 7
        assert act_size == 1 + 3 * len(hints)
        obs, mask = env.reset()
        assert len(obs) == obs_size
        assert len(mask) == act_size
        assert mask[0] is True
        prev_t = env.current_time()
        for _ in range(40):
            if env.is_done():
                break
            obs, rew, done, mask = env.step(0)
            assert len(obs) == obs_size
            assert len(mask) == act_size
            assert math.isfinite(rew)
            cur_t = env.current_time()
            assert cur_t > prev_t
            prev_t = cur_t
            if done:
                break
    finally:
        env.close()

    vec = make_cpp_vec_env(
        st_17,
        [hints] * 8,
        level_json=lvl_17,
        roster=roster,
        dt=1.0 / 30.0,
        ticks_per_step=15,
        num_threads=4,
    )
    try:
        assert vec.num_envs() == 8
        obs_list, mask_list = vec.reset_all()
        assert len(obs_list) == 8
        assert len(mask_list) == 8
        assert all(obs == obs_list[0] for obs in obs_list)
        assert all(mask == mask_list[0] for mask in mask_list)
        for _ in range(5):
            obs_list, rews, dones, mask_list = vec.step_all([0] * 8)
            assert len(obs_list) == 8
            assert all(math.isfinite(r) for r in rews)
            assert all(obs == obs_list[0] for obs in obs_list)
            assert all(r == rews[0] for r in rews)
            assert all(d == dones[0] for d in dones)
    finally:
        vec.close()

