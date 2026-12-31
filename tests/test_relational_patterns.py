"""Unit & integration tests for Track B (2/3/n-tile relational patterns),
Track C (global-range topology), and Operator Range/Geometry profiles.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.ml.clear_records import ClearPlacement, ClearRecord, ClearSquadMember
from src.ml.synergy_transformer import SynergyModelManager
from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.map_patterns import get_or_build_pattern_codebook
from src.sim.relational_patterns import (
    GLOBAL_TOPO_DIM,
    MAX_REL_PATTERN_TOKENS,
    OP_GEO_DIM,
    REL_GEO_MATCH_DIM,
    REL_PATTERN_TOKEN_DIM,
    build_global_topology_token,
    build_relational_pattern_tokens,
    compute_rel_geo_match,
    extract_operator_geo_profile,
    extract_stage_relational_summary,
)
from src.sim.stage import StageMapLayout, StageRepository, StageRoutePreview, StageTileCell


def _make_cell(row: int, col: int, key: str, bt: str, pm: str) -> StageTileCell:
    return StageTileCell(
        row=row,
        col=col,
        tile_key=key,
        buildable_type=bt,
        passable_mask=pm,
    )


def test_track_b_pit_pull_vs_push_and_water_separation():
    """Verify PIT (tile_hole) is separated from shallow water and pull (fwd=1) vs push (fwd=2) are distinct."""
    # 3x5 grid:
    # row 0: W  R  W  R  W
    # row 1: P  F  O  M  ~   (O=hole, ~=shallowwater)
    # row 2: W  M  M  M  W
    spec = [
        [("tile_wall", "NONE", "NONE"), ("tile_wall", "RANGED", "NONE"), ("tile_wall", "NONE", "NONE"), ("tile_wall", "RANGED", "NONE"), ("tile_wall", "NONE", "NONE")],
        [("tile_start", "NONE", "ALL"), ("tile_road", "MELEE", "ALL"), ("tile_hole", "NONE", "NONE"), ("tile_road", "MELEE", "ALL"), ("tile_shallowwater", "MELEE", "ALL")],
        [("tile_wall", "NONE", "NONE"), ("tile_road", "MELEE", "ALL"), ("tile_road", "MELEE", "ALL"), ("tile_road", "MELEE", "ALL"), ("tile_wall", "NONE", "NONE")],
    ]
    grid = [
        [_make_cell(r, c, k, bt, pm) for c, (k, bt, pm) in enumerate(row_spec)]
        for r, row_spec in enumerate(spec)
    ]
    layout = StageMapLayout(
        stage_id="synth_pit",
        code="SYN-PIT",
        name="Synthetic Pit",
        rows=3,
        cols=5,
        tile_grid=grid,
        routes_preview=[StageRoutePreview(motion_mode="WALK", points=[(0, 1), (1, 1), (1, 2), (3, 2)])],
    )
    summary = extract_stage_relational_summary(layout)
    assert "pit_pull_line" in summary.motifs
    assert "pit_push_line" in summary.motifs
    assert summary.global_topo.has_pit_barrier == 1.0
    assert summary.global_topo.water_barrier_ratio > 0.0

    # Verify token shapes and masks
    rel_tok, rel_mask = build_relational_pattern_tokens(summary)
    assert rel_tok.shape == (MAX_REL_PATTERN_TOKENS, REL_PATTERN_TOKEN_DIM)
    assert rel_mask.shape == (MAX_REL_PATTERN_TOKENS,)
    assert not bool(rel_mask[0])

    g_tok, g_mask = build_global_topology_token(summary)
    assert g_tok.shape == (1, GLOBAL_TOPO_DIM)
    assert g_mask.shape == (1,)
    assert not bool(g_mask[0])


def test_operator_geo_profiles_on_real_operators():
    """Verify global range, straight-line range, puller, and pusher profiles on real Arknights loadouts."""
    engine = LoadoutSimilarityEngine.from_artifacts()

    _, gg3 = engine.resolve_loadout("골든글로우", skill_slot=3)
    _, gg2 = engine.resolve_loadout("골든글로우", skill_slot=2)
    _, amb2 = engine.resolve_loadout("엠브리엘", skill_slot=2)
    _, ifrit2 = engine.resolve_loadout("이프리트", skill_slot=2)
    _, schwarz3 = engine.resolve_loadout("슈바르츠", skill_slot=3)
    _, rope1 = engine.resolve_loadout("로프", skill_slot=1)
    _, shaw1 = engine.resolve_loadout("쇼", skill_slot=1)
    _, eyja2 = engine.resolve_loadout("에이야퍄들라", skill_slot=2)

    p_gg3 = extract_operator_geo_profile(gg3)
    p_gg2 = extract_operator_geo_profile(gg2)
    p_amb2 = extract_operator_geo_profile(amb2)
    p_ifr2 = extract_operator_geo_profile(ifrit2)
    p_sch3 = extract_operator_geo_profile(schwarz3)
    p_rope1 = extract_operator_geo_profile(rope1)
    p_shaw1 = extract_operator_geo_profile(shaw1)
    p_eyja2 = extract_operator_geo_profile(eyja2)

    assert p_gg3.geo_vec.shape == (OP_GEO_DIM,)
    # Global range skills
    assert p_gg3.is_global_range == 1.0
    assert p_amb2.is_global_range == 1.0
    assert p_gg2.is_global_range == 0.0
    assert p_eyja2.is_global_range == 0.0

    # Straight-line ranged casters/snipers
    assert p_ifr2.straight_line_ratio >= 0.95
    assert p_ifr2.max_forward_reach >= 5.0
    assert p_sch3.straight_line_ratio >= 0.95
    assert p_sch3.max_forward_reach >= 4.0
    assert p_eyja2.straight_line_ratio < 0.6

    # Puller vs Pusher
    assert p_rope1.is_puller == 1.0 and p_rope1.is_pusher == 0.0
    assert p_shaw1.is_pusher == 1.0 and p_shaw1.is_puller == 0.0


def test_track_c_global_topology_distinguishes_split_front_stage():
    """M8-8 (main_08-08) should score markedly higher on Track C global favorability than 1-7."""
    repo = StageRepository()
    st_1_7 = repo.load_stage("1-7")
    st_m8_8 = repo.load_stage("main_08-08")

    sum_1_7 = extract_stage_relational_summary(st_1_7)
    sum_m8_8 = extract_stage_relational_summary(st_m8_8)

    assert sum_m8_8.global_topo.n_routes > sum_1_7.global_topo.n_routes
    assert sum_m8_8.global_topo.global_favorable_score > sum_1_7.global_topo.global_favorable_score

    engine = LoadoutSimilarityEngine.from_artifacts()
    _, gg3 = engine.resolve_loadout("골든글로우", skill_slot=3)
    g_gg3 = extract_operator_geo_profile(gg3)

    m_vec, reasons = compute_rel_geo_match(sum_m8_8, g_gg3)
    assert m_vec.shape == (REL_GEO_MATCH_DIM,)
    assert m_vec[2] > 0.45
    assert any("글로벌 사거리" in r for r in reasons)


def test_synergy_transformer_with_relational_tokens_train_and_reload(tmp_path: Path):
    """SynergyModelManager trains, saves, reloads, and runs inference with Track B/C + op geo."""
    engine = LoadoutSimilarityEngine.from_artifacts()
    repo = StageRepository()
    stage = repo.load_stage("main_08-08")
    cb = get_or_build_pattern_codebook(repo, force_rebuild=False)

    _, gg3 = engine.resolve_loadout("골든글로우", skill_slot=3)
    _, ifrit2 = engine.resolve_loadout("이프리트", skill_slot=2)
    _, shu1 = engine.resolve_loadout("슈", skill_slot=1)

    rec = ClearRecord(
        stage_id=stage.stage_id,
        stage_code=stage.code,
        squad=[
            ClearSquadMember(char_id=gg3.operator.char_id, skill_slot=3, phase=2, level=90),
            ClearSquadMember(char_id=ifrit2.operator.char_id, skill_slot=2, phase=2, level=90),
            ClearSquadMember(char_id=shu1.operator.char_id, skill_slot=1, phase=2, level=90),
        ],
        cleared=True,
        stars=3,
        placements=[
            ClearPlacement(char_id=gg3.operator.char_id, row=3, col=5, direction=0, order=0),
            ClearPlacement(char_id=ifrit2.operator.char_id, row=4, col=5, direction=0, order=1),
            ClearPlacement(char_id=shu1.operator.char_id, row=4, col=6, direction=2, order=2),
        ],
    )

    ckpt = tmp_path / "synergy_rel_test.pt"
    mgr = SynergyModelManager(engine, model_path=ckpt, use_relational_patterns=True)
    summary = mgr.train_from_records(
        [rec],
        {stage.stage_id: stage},
        codebook=cb,
        epochs=6,
        max_negatives=12,
        save=True,
    )
    assert summary.records_used == 1
    assert summary.masked_samples == 3
    assert ckpt.exists()

    mgr2 = SynergyModelManager(engine, model_path=ckpt, use_relational_patterns=True)
    suggs = mgr2.suggest_next_operators(stage, [shu1], codebook=cb, top_k=10)
    assert len(suggs) == 10
    assert all(np.isfinite(s.total_score) for s in suggs)
