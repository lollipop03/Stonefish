"""RL adapter: limited-roster pool, per-map investment and legal deploy cells.

The pool numbers are pinned because they are what every lab gate was measured with: 155 loadouts
across 94 operators for the `<=4 stars` window. If a filter change moves them, every historical
number stops being comparable.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.core.config import ARTIFACTS_DIR, DATA_DIR
from src.sim.rl_adapter import (
    UnitSlot,
    legal_cells_by_slot,
    legal_deploy_cells,
    limited_roster_slots,
    loadouts_from_artifacts,
    spread_placements,
    stage_investment,
    unit_slot,
)

ARTIFACTS_READY = (ARTIFACTS_DIR / "operators.json").exists() and (ARTIFACTS_DIR / "loadouts.npz").exists()
DATA_READY = (DATA_DIR / "kr").exists()

requires_artifacts = pytest.mark.skipif(not ARTIFACTS_READY, reason="artifacts not built (run `python -m src.main build`)")
requires_data = pytest.mark.skipif(not DATA_READY, reason="game data not cached (run `python -m src.main sync`)")


# ------------------------------------------------------------------------------ pool enumeration
@requires_artifacts
def test_limited_roster_pool_matches_lab_regime() -> None:
    loadouts = loadouts_from_artifacts()
    assert len(loadouts) > 155  # every rarity is present in the artifact
    slots = limited_roster_slots(loadouts)
    assert len(slots) == 155
    assert len({slot.char_id for slot in slots}) == 94
    assert all(1 <= slot.rarity <= 4 for slot in slots)
    # Deterministic ordering: rarity, then operator, then skill slot.
    assert slots == sorted(slots, key=lambda s: (s.rarity, s.char_id, s.skill_slot))


@requires_artifacts
def test_pool_filters() -> None:
    loadouts = loadouts_from_artifacts()
    auto_only = limited_roster_slots(loadouts, auto_only=True)
    assert 0 < len(auto_only) < 155
    assert all(not slot.needs_manual_skill for slot in auto_only)
    one_per_op = limited_roster_slots(loadouts, one_skill_per_operator=True)
    assert len(one_per_op) == 94
    assert len({slot.char_id for slot in one_per_op}) == 94
    three_star = limited_roster_slots(loadouts, min_rarity=1, max_rarity=3)
    assert {slot.rarity for slot in three_star} == {1, 2, 3}
    pinned = limited_roster_slots(loadouts, char_ids=["char_285_medic2", "char_286_cast3"])
    assert {slot.char_id for slot in pinned} == {"char_285_medic2", "char_286_cast3"}


@requires_artifacts
def test_unit_slot_projects_loadout_fields() -> None:
    loadouts = loadouts_from_artifacts()
    slot = unit_slot(loadouts[0])
    assert isinstance(slot, UnitSlot)
    assert slot.loadout is loadouts[0]
    assert slot.loadout_id == loadouts[0].loadout_id
    assert slot.char_id == loadouts[0].operator.char_id
    assert slot.deploy_cost == loadouts[0].operator.cost
    assert slot.skill_slot == loadouts[0].skill_slot
    assert slot.needs_manual_skill == (slot.skill_type == "MANUAL")


def test_loadouts_from_artifacts_requires_built_artifacts(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        loadouts_from_artifacts(tmp_path)


# ---------------------------------------------------------------------------------- stage plumbing
@pytest.fixture(scope="module")
def stage_1_7():
    from src.sim.stage import StageRepository

    return StageRepository().load_stage("1-7")


@requires_artifacts
@requires_data
def test_stage_investment_follows_the_map_danger_level(stage_1_7) -> None:
    loadouts = loadouts_from_artifacts()
    slots = limited_roster_slots(loadouts, one_skill_per_operator=True)[:4]
    recommendation, roster = stage_investment(stage_1_7, [slot.char_id for slot in slots])
    assert recommendation == (0, int(stage_1_7.danger_level.removeprefix("LV.")))
    assert roster.default_max_level is False
    assert set(roster.entries) == {slot.char_id for slot in slots}
    for entry in roster.entries.values():
        assert entry.phase == recommendation[0]
        assert entry.level == recommendation[1]
        assert entry.skill_level == 7  # E0 -> SL7
    scaled = stage_investment(stage_1_7, ["char_285_medic2"], scale=2.0)[1]
    assert scaled.entries["char_285_medic2"].level == min(90, recommendation[1] * 2)


@requires_artifacts
@requires_data
def test_legal_deploy_cells_are_buildable(stage_1_7) -> None:
    from src.ml.active_learner import can_place_loadout_on_cell

    loadouts = loadouts_from_artifacts()
    slot = limited_roster_slots(loadouts, one_skill_per_operator=True)[0]
    cells = legal_deploy_cells(stage_1_7, slot.loadout)
    assert cells, "a 4-star operator must have somewhere to stand on 1-7"
    assert len(cells) == len(set(cells))
    for row, col in cells:
        ok, _reason = can_place_loadout_on_cell(slot.loadout, stage_1_7.tile_grid[row][col])
        assert ok
    # Ranged and melee operators must not share a disjoint-empty answer.
    by_slot = legal_cells_by_slot(stage_1_7, limited_roster_slots(loadouts, one_skill_per_operator=True)[:5])
    assert all(cells_by_slot for cells_by_slot in by_slot.values())


@requires_artifacts
@requires_data
def test_spread_placements_are_legal_unique_and_deterministic(stage_1_7) -> None:
    from src.ml.active_learner import can_place_loadout_on_cell

    loadouts = loadouts_from_artifacts()
    slots = limited_roster_slots(loadouts, one_skill_per_operator=True)[:6]
    _recommendation, roster = stage_investment(stage_1_7, [slot.char_id for slot in slots])
    hints = spread_placements(stage_1_7, slots, roster=roster)
    assert len(hints) == len(slots)
    cells = [(hint.row, hint.col) for hint in hints]
    assert len(cells) == len(set(cells))
    for hint in hints:
        ok, _reason = can_place_loadout_on_cell(hint.loadout, stage_1_7.tile_grid[hint.row][hint.col])
        assert ok
        assert 0 <= hint.direction < 4
    again = spread_placements(stage_1_7, slots, roster=roster)
    assert [(h.row, h.col, h.direction) for h in again] == [(h.row, h.col, h.direction) for h in hints]
