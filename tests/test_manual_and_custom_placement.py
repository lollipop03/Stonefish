"""Tests for manual operator placement, custom-squad placement recommendation, and Active Learning auto-display."""

from __future__ import annotations

import os

import pytest

from src.ml.active_learner import (
    ActiveLearningController,
    can_place_loadout_on_cell,
    create_manual_placement_hint,
)
from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.stage import StageRepository


def test_manual_placement_validation_and_exact_ranges() -> None:
    repo = StageRepository()
    engine = LoadoutSimilarityEngine.from_artifacts()
    stage = repo.load_stage("1-7")

    _, melee_lo = engine.resolve_loadout("사리아", skill_slot=2)
    _, ranged_lo = engine.resolve_loadout("엑시아", skill_slot=3)

    melee_cell = next(
        c for row in stage.tile_grid for c in row if c.buildable_type == "MELEE"
    )
    ranged_cell = next(
        c for row in stage.tile_grid for c in row if c.buildable_type == "RANGED"
    )
    none_cell = next(
        c for row in stage.tile_grid for c in row if c.buildable_type == "NONE"
    )

    assert can_place_loadout_on_cell(melee_lo, melee_cell)[0] is True
    assert can_place_loadout_on_cell(melee_lo, ranged_cell)[0] is False
    assert can_place_loadout_on_cell(ranged_lo, ranged_cell)[0] is True
    assert can_place_loadout_on_cell(ranged_lo, melee_cell)[0] is False
    assert can_place_loadout_on_cell(melee_lo, none_cell)[0] is False

    hint0 = create_manual_placement_hint(stage, ranged_lo, ranged_cell.row, ranged_cell.col, 0)
    hint1 = create_manual_placement_hint(stage, ranged_lo, ranged_cell.row, ranged_cell.col, 1)
    assert hint0.row == ranged_cell.row and hint0.col == ranged_cell.col
    assert hint0.direction == 0
    assert hint1.direction == 1
    assert len(hint0.base_range_cells) > 0
    assert set(hint0.base_range_cells) != set(hint1.base_range_cells)


def test_recommend_placements_for_custom_loadouts() -> None:
    repo = StageRepository()
    engine = LoadoutSimilarityEngine.from_artifacts()
    ctrl = ActiveLearningController(engine, repo)
    stage = repo.load_stage("1-7")

    picks = [
        engine.resolve_loadout("사리아", skill_slot=2)[1],
        engine.resolve_loadout("엑시아", skill_slot=3)[1],
        engine.resolve_loadout("에이야퍄들라", skill_slot=2)[1],
    ]
    rec = ctrl.recommend_placements_for_loadouts(stage, picks)
    assert rec.stage_id == stage.stage_id
    assert len(rec.members) == 3
    op_placements = [p for p in rec.placements if not p.is_token]
    assert len(op_placements) == 3
    # Every recommended placement must sit on a legal tile for that operator
    for p in op_placements:
        cell = stage.tile_grid[p.row][p.col]
        ok, msg = can_place_loadout_on_cell(p.loadout, cell)
        assert ok, msg
        assert len(p.base_range_cells) > 0



