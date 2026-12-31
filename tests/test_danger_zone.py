"""Unit tests for the Spatial Danger Zone ('위험 영역') system and placement adaptation."""

from __future__ import annotations

import numpy as np
import pytest

from src.ml.active_learner import RecommendedSquadMember, recommend_tile_placements
from src.sim.danger_zone import (
    StageDangerMap,
    compute_stage_danger_map,
    score_enemy_threat_weight,
)
from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.stage import StageRepository


def test_danger_map_computation_and_hotspots() -> None:
    repo = StageRepository()
    st718 = repo.load_stage("7-18")
    lvl718 = repo.load_level_json_for_stage("7-18")

    dmap = compute_stage_danger_map(st718, lvl718)
    assert dmap.rows == st718.tiles.rows
    assert dmap.cols == st718.tiles.cols
    assert float(dmap.enemy_threat.min()) >= 0.0
    assert float(dmap.enemy_threat.max()) <= 1.0 + 1e-6
    assert float(dmap.enemy_threat.max()) > 0.9
    assert float(dmap.tile_exposure.max()) > 0.9
    assert len(dmap.hotspots) >= 1
    assert dmap.hotspots[0].level_kr in ("극심", "높음", "보통")

    # Boss threat weight must strictly exceed normal mob threat weight
    patrt = next(e for e in st718.enemies.entries if e.enemy_id == "enemy_1506_patrt")
    normal_e = next(e for e in st718.enemies.entries if e.level_type == "NORMAL")
    assert score_enemy_threat_weight(patrt) > score_enemy_threat_weight(normal_e) * 3.0


def test_fragile_operators_avoid_extreme_exposure_danger_zone() -> None:
    repo = StageRepository()
    engine = LoadoutSimilarityEngine.from_artifacts()
    stage = repo.load_stage("1-7")

    _, lo_saria = engine.resolve_loadout("사리아", skill_slot=2)
    _, lo_exu = engine.resolve_loadout("엑시아", skill_slot=3)
    _, lo_pti = engine.resolve_loadout("프틸롭시스", skill_slot=2)

    members = [
        RecommendedSquadMember(
            loadout=lo_saria, phase=2, level=90, spec_cost=8.0,
            primary_gate_idx=0, primary_gate_name="저지", synergy_scale=1.0, role_tag="탱커",
        ),
        RecommendedSquadMember(
            loadout=lo_exu, phase=2, level=90, spec_cost=8.0,
            primary_gate_idx=0, primary_gate_name="화력", synergy_scale=1.0, role_tag="대공/원딜",
        ),
        RecommendedSquadMember(
            loadout=lo_pti, phase=2, level=80, spec_cost=6.0,
            primary_gate_idx=0, primary_gate_name="치유", synergy_scale=1.0, role_tag="힐러",
        ),
    ]

    # 1) Baseline placement with natural danger map
    base_dmap = compute_stage_danger_map(stage)
    pl_base = recommend_tile_placements(stage, members, danger_map=base_dmap)
    pti_base = next(p for p in pl_base if p.loadout.operator.char_id == lo_pti.operator.char_id)

    # 2) Mark Ptilopsis's baseline tile as an extreme exposure danger zone (exposure=1.0, others=0.0)
    custom_exp = np.zeros((stage.tiles.rows, stage.tiles.cols), dtype=np.float32)
    custom_exp[pti_base.row, pti_base.col] = 1.0
    forced_dmap = StageDangerMap(
        stage_id=stage.stage_id,
        rows=stage.tiles.rows,
        cols=stage.tiles.cols,
        enemy_threat=base_dmap.enemy_threat,
        tile_exposure=custom_exp,
        combined_danger=np.clip(0.6 * base_dmap.enemy_threat + 0.4 * custom_exp, 0.0, 1.0).astype(np.float32),
        hotspots=base_dmap.hotspots,
        peak_threat_raw=base_dmap.peak_threat_raw,
        peak_exposure_raw=10.0,
    )
    pl_avoid = recommend_tile_placements(stage, members, danger_map=forced_dmap)
    pti_avoid = next(p for p in pl_avoid if p.loadout.operator.char_id == lo_pti.operator.char_id)

    # Ptilopsis must relocate away from the extreme-exposure tile!
    assert (pti_avoid.row, pti_avoid.col) != (pti_base.row, pti_base.col)


def _ca5_danger_setup():
    from src.sim.battle_sim import simulate_stage_battle

    repo = StageRepository()
    engine = LoadoutSimilarityEngine.from_artifacts()
    st = repo.load_stage("CA-5")
    lvl = repo.load_level_json_for_stage("CA-5")

    # 1) Static DangerMap on CA-5 must highlight mid-map hover/wait spots, not only a single portal!
    dmap = compute_stage_danger_map(st, lvl)
    assert len(dmap.hotspots) >= 3
    # Non-portal cells must have high threat on CA-5 drone hover/flight paths
    portal_keys = {"tile_start", "tile_ftstart", "tile_flystart", "tile_end"}
    non_portal_hot = [
        h for h in dmap.hotspots if st.tile_grid[h.row][h.col].tile_key not in portal_keys
    ]
    assert len(non_portal_hot) >= 2

    # 2) Dynamic per-frame Danger Zone during CA-5 battle simulation
    _, lo_exu = engine.resolve_loadout("엑시아", skill_slot=3)
    m_exu = RecommendedSquadMember(
        loadout=lo_exu, phase=2, level=90, spec_cost=8.0,
        primary_gate_idx=0, primary_gate_name="대공", synergy_scale=1.0, role_tag="대공/원딜",
    )
    pl = recommend_tile_placements(st, [m_exu], danger_map=dmap)
    res = simulate_stage_battle(st, pl, level_json=lvl, respect_input_order=True)

    # t=0 has no live enemies -> empty dynamic danger_cells
    assert res.frames[0].danger_cells == ()
    active_frames = [fr for fr in res.frames if fr.danger_cells]
    assert len(active_frames) >= 10
    # Dynamic danger coordinates must actively change as the stage progresses!
    early_set = {(r, c) for r, c, _, _ in active_frames[0].danger_cells}
    late_set = {(r, c) for r, c, _, _ in active_frames[len(active_frames) // 2].danger_cells}
    assert early_set != late_set
    return st, dmap, pl, active_frames


def test_ca5_static_wait_zones_and_dynamic_per_frame_danger_zones() -> None:
    _ca5_danger_setup()


def test_classify_stage_danger_stance_and_dual_niche_evolution() -> None:
    from src.sim.danger_zone import classify_stage_danger_stance
    from src.sim.tactic_evolution import evolve_placements_with_simulator

    repo = StageRepository()
    st718 = repo.load_stage("7-18")
    lvl718 = repo.load_level_json_for_stage("7-18")

    stance = classify_stage_danger_stance(st718, level_json=lvl718)
    assert stance.recommended_stance in ("HOLD", "AVOID", "CONTESTED")
    assert len(stance.high_danger_tiles) >= 1
    assert len(stance.tile_stances) == len(stance.high_danger_tiles)

    # Verify Dual-Niche HOLD vs AVOID telemetry in evolution on 1-7
    eng = LoadoutSimilarityEngine.from_artifacts()
    st17 = repo.load_stage("1-7")
    lvl17 = repo.load_level_json_for_stage("1-7")
    _, lo_m = eng.resolve_loadout("마운틴", skill_slot=2)
    _, lo_r = eng.resolve_loadout("위셔델", skill_slot=3)

    evo = evolve_placements_with_simulator(
        st17,
        [lo_m, lo_r],
        level_json=lvl17,
        population_size=20,
        elite_count=4,
        offspring_per_elite=4,
        max_generations=3,
        maximize_clears=False,
        seed=7,
    )
    assert evo.sim_result.cleared is True
    assert evo.danger_stance_prior in ("HOLD", "AVOID", "CONTESTED", "NEUTRAL")
    assert evo.winning_danger_stance in ("HOLD", "AVOID", "NONE")
    assert evo.hold_vs_avoid_summary_kr


