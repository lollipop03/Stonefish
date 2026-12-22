"""Bridge upstream world types to what an RL policy/environment needs.

The RL side (`src.ml.rl_model`, and the step environment that drives it) consumes a flat list of
**unit slots** (one `(operator, equipped skill)` per deployable slot), a per-map investment regime,
and the set of legal `(row, col)` deploy cells for each slot. Upstream computes all of that in three
different places (`src/operators/loadout.py`, `src/core/level_policy.py`,
`src/ml/active_learner.py`); this module is the single seam that assembles them.

Deliberately contains no simulation and no learning: it only enumerates, filters, resolves levels and
returns legal placements, so it can be unit-tested without the native kernel.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Sequence

from src.core.config import ARTIFACTS_DIR
from src.core.level_policy import recommendation_for_stage, roster_for_level
from src.core.roster import UserRoster

if TYPE_CHECKING:  # pragma: no cover - typing only, keeps torch/artifact loading out of import time
    from src.ml.active_learner import TilePlacementHint
    from src.operators.loadout import OperatorLoadout
    from src.sim.stage import StageProfile

SKILL_TYPE_AUTO = "AUTO"
SKILL_TYPE_PASSIVE = "PASSIVE"
SKILL_TYPE_MANUAL = "MANUAL"


@dataclass(frozen=True)
class UnitSlot:
    """One deployable slot: an operator plus the skill equipped in that slot."""

    loadout_id: str
    char_id: str
    operator_name: str
    skill_slot: int
    skill_type: str
    rarity: int
    profession: str
    is_ranged: bool
    deploy_cost: int
    respawn_time: float
    block_count: int
    loadout: "OperatorLoadout"

    @property
    def needs_manual_skill(self) -> bool:
        """True when the skill must be clicked (`MANUAL`); `AUTO`/`PASSIVE` cast themselves."""
        return self.skill_type == SKILL_TYPE_MANUAL


def loadouts_from_artifacts(artifacts_dir: Path = ARTIFACTS_DIR) -> list["OperatorLoadout"]:
    """Load every `(operator, skill)` loadout from the built artifacts (raises if not built yet)."""
    from src.operators.loadout import LoadoutSimilarityEngine

    engine = LoadoutSimilarityEngine.from_artifacts(artifacts_dir)
    return list(engine.bundle.loadouts)


def unit_slot(loadout: "OperatorLoadout") -> UnitSlot:
    """Project an `OperatorLoadout` onto the small record the RL side needs."""
    skill = loadout.skill
    skill_type = SKILL_TYPE_AUTO
    if skill is not None:
        raw = getattr(skill, "skill_type", None)
        skill_type = str(getattr(raw, "value", raw) or SKILL_TYPE_AUTO).upper()
    return UnitSlot(
        loadout_id=loadout.loadout_id,
        char_id=loadout.operator.char_id,
        operator_name=loadout.operator.name,
        skill_slot=int(loadout.skill_slot),
        skill_type=skill_type,
        rarity=int(loadout.operator.rarity),
        profession=str(getattr(loadout.operator.profession, "value", loadout.operator.profession)),
        is_ranged=float(loadout.features.get("is_ranged", 0.0)) >= 0.5,
        deploy_cost=int(loadout.operator.cost),
        respawn_time=float(getattr(loadout.operator, "respawn_time", 70.0) or 70.0),
        block_count=int(loadout.operator.block_cnt),
        loadout=loadout,
    )


def limited_roster_slots(
    loadouts: Sequence["OperatorLoadout"],
    *,
    min_rarity: int = 1,
    max_rarity: int = 4,
    auto_only: bool = False,
    char_ids: Iterable[str] | None = None,
    one_skill_per_operator: bool = False,
) -> list[UnitSlot]:
    """Filter loadouts into the RL unit pool.

    `max_rarity=4` is the lab's gate regime: a single policy has to cover every 1-4 star operator.
    `auto_only` drops manual-skill loadouts (the 0/1-click variants). `one_skill_per_operator` keeps
    the lowest skill slot per operator, which makes pool draws deterministic and comparable.
    """
    wanted = {str(c) for c in char_ids} if char_ids is not None else None
    chosen: list[UnitSlot] = []
    for loadout in loadouts:
        operator = loadout.operator
        if not (min_rarity <= int(operator.rarity) <= max_rarity):
            continue
        if wanted is not None and operator.char_id not in wanted:
            continue
        slot = unit_slot(loadout)
        if auto_only and slot.needs_manual_skill:
            continue
        chosen.append(slot)
    chosen.sort(key=lambda s: (s.rarity, s.char_id, s.skill_slot))
    if one_skill_per_operator:
        deduped: list[UnitSlot] = []
        seen: set[str] = set()
        for slot in chosen:
            if slot.char_id in seen:
                continue
            seen.add(slot.char_id)
            deduped.append(slot)
        return deduped
    return chosen


def stage_investment(
    stage: "StageProfile",
    char_ids: Iterable[str],
    *,
    scale: float = 1.0,
) -> tuple[tuple[int, int] | None, UserRoster]:
    """Resolve the map's recommended `(phase, level)` and the matching roster.

    The map recommends the regime (`stage_table.json` -> `dangerLevel`); the roster pins every
    operator to it, so a squad evaluated on a weak map is not silently maxed out.
    """
    recommendation = recommendation_for_stage(stage)
    return recommendation, roster_for_level(char_ids, recommendation, scale=scale)


def legal_deploy_cells(
    stage: "StageProfile",
    loadout: "OperatorLoadout",
) -> list[tuple[int, int]]:
    """Every `(row, col)` where this loadout may legally be deployed, in row-major order."""
    from src.ml.active_learner import can_place_loadout_on_cell

    cells: list[tuple[int, int]] = []
    for row, row_cells in enumerate(stage.tile_grid):
        for col, cell in enumerate(row_cells):
            ok, _reason = can_place_loadout_on_cell(loadout, cell)
            if ok:
                cells.append((row, col))
    return cells


def legal_cells_by_slot(stage: "StageProfile", slots: Sequence[UnitSlot]) -> dict[str, list[tuple[int, int]]]:
    """`loadout_id -> legal cells`, computed once per distinct operator (not per slot)."""
    cache: dict[str, list[tuple[int, int]]] = {}
    out: dict[str, list[tuple[int, int]]] = {}
    for slot in slots:
        if slot.char_id not in cache:
            cache[slot.char_id] = legal_deploy_cells(stage, slot.loadout)
        out[slot.loadout_id] = cache[slot.char_id]
    return out


def spread_placements(
    stage: "StageProfile",
    slots: Sequence[UnitSlot],
    *,
    roster: UserRoster | None = None,
    directions: Sequence[int] = (0, 2, 1, 3),
) -> list["TilePlacementHint"]:
    """Deterministic, legal, non-overlapping placements for `slots` (env construction helper).

    Picks cells round-robin across row-major legal cells so a squad is spread over the map instead of
    stacking on the first row; used to build an episode before any policy exists (smoke tests, replay
    baselines, and the trainer's first update).
    """
    from src.ml.active_learner import create_manual_placement_hint

    cells_by_slot = legal_cells_by_slot(stage, slots)
    used: set[tuple[int, int]] = set()
    hints: list["TilePlacementHint"] = []
    count = max(1, len(slots))
    for index, slot in enumerate(slots):
        cells = [cell for cell in cells_by_slot[slot.loadout_id] if cell not in used]
        if not cells:
            continue
        # Row-major legal cells with a stride -> consecutive slots land on different parts of the map.
        stride = max(1, len(cells) // count)
        row_c, col_c = cells[(index * stride) % len(cells)]
        used.add((row_c, col_c))
        hints.append(
            create_manual_placement_hint(
                stage,
                slot.loadout,
                row_c,
                col_c,
                int(directions[index % len(directions)]),
                roster=roster,
            )
        )
    return hints
