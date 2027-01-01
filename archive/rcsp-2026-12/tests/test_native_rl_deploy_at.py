"""`deploy_at` parity: a live tile choice must equal compiling that tile up front.

The Rust env originally could only deploy each operator to the tile burned into the episode. The port
adds `deploy_at(uid, row, col, dir, base_cells, skill_cells)`. That is only trustworthy if the outcome
is identical to building the episode with that placement in the first place, tick for tick — otherwise
the policy silently optimises a different game than the verifier replays.
"""

from __future__ import annotations

import math

import pytest

from src.core.config import ARTIFACTS_DIR, DATA_DIR
from src.core.roster import RosterEntry, UserRoster
from src.ml.active_learner import can_place_loadout_on_cell, create_manual_placement_hint
from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.stage import StageProfile, StageRepository

requires_artifacts = pytest.mark.skipif(
    not (ARTIFACTS_DIR / "operators.json").exists(), reason="artifacts not built"
)
requires_data = pytest.mark.skipif(not (DATA_DIR / "kr").exists(), reason="game data not cached")


def _native_ready() -> bool:
    try:
        from src.sim.native_rl_env import native_module

        native_module()
        return True
    except Exception:
        return False


requires_native = pytest.mark.skipif(not _native_ready(), reason="native stonefish_sim kernel not built")


def _legal_cells(stage: StageProfile, loadout) -> list[tuple[int, int]]:
    return [
        (row, col)
        for row, cells in enumerate(stage.tile_grid)
        for col, cell in enumerate(cells)
        if can_place_loadout_on_cell(loadout, cell)[0]
    ]


def _roster_for(stage: StageProfile, char_ids: list[str]) -> UserRoster:
    """Pin every operator to the map's recommended `dangerLevel` (kept local to this slice)."""
    import re

    match = re.match(r"^LV\.(\d+)$", stage.danger_level.strip())
    if match is None:
        return UserRoster(restrict_to_owned=False, default_max_level=False, entries={})
    level = int(match.group(1))
    entries = {
        char_id: RosterEntry(
            char_id=char_id,
            owned=True,
            phase=0,
            level=max(1, min(90, level)),
            favor_percent=100,
            skill_level=7,
        )
        for char_id in char_ids
    }
    return UserRoster(restrict_to_owned=False, default_max_level=False, entries=entries)


@pytest.fixture(scope="module")
def setup():
    stage = StageRepository().load_stage("1-7")
    loadouts = list(LoadoutSimilarityEngine.from_artifacts().bundle.loadouts)
    loadout = next(
        lo
        for lo in loadouts
        if lo.operator.rarity <= 4 and len(_legal_cells(stage, lo)) >= 4
    )
    cells = _legal_cells(stage, loadout)
    roster = _roster_for(stage, [loadout.operator.char_id])
    return {
        "stage": stage,
        "loadout": loadout,
        "roster": roster,
        "home": cells[0],
        "other": cells[len(cells) // 2],
    }


def _env(setup, rc: tuple[int, int], direction: int = 0):
    from src.sim.native_rl_env import NativeTacticalEnv

    stage, loadout, roster = setup["stage"], setup["loadout"], setup["roster"]
    hint = create_manual_placement_hint(stage, loadout, rc[0], rc[1], direction, roster=roster)
    env = NativeTacticalEnv(stage, [hint], roster=roster, dt=0.25, ticks_per_step=1)
    env.reset()
    return env


def _wait_until_deployable(env, max_steps: int = 400) -> int:
    """Tick until the deploy action (mask index 1 == slot 0) is legal; return ticks spent."""
    env.reset()
    for ticks in range(max_steps):
        _obs, _reward, done, mask = env.wait()
        if mask[1]:
            return ticks
        if done:  # pragma: no cover - the stage ended before any deploy
            break
    raise AssertionError("slot 0 never became deployable (DP economy)")


@requires_native
@requires_artifacts
@requires_data
def test_deploy_at_matches_compiled_placement(setup) -> None:
    direction = 0
    home, other = setup["home"], setup["other"]

    reference = _env(setup, other, direction)
    ticks_ref = _wait_until_deployable(reference)
    ref_obs, ref_reward, ref_done, ref_mask = reference.step(1)  # action 1 == deploy slot 0
    assert ref_mask[1] is False or ref_done  # the slot is now on the field (or the fight ended)

    live = _env(setup, home, direction)
    ticks_live = _wait_until_deployable(live)
    assert ticks_live == ticks_ref, "both episodes must reach the deploy window at the same tick"

    call = live.step_deploy(0, other[0], other[1], direction)
    assert call.ok, "deploy_at must accept a legal tile once it is affordable"

    assert [round(x, 6) for x in call.obs] == [round(x, 6) for x in ref_obs]
    assert call.reward == pytest.approx(ref_reward, abs=1e-5)
    assert call.done == ref_done


@requires_native
@requires_artifacts
@requires_data
def test_deploy_at_rejects_illegal_tile(setup) -> None:
    env = _env(setup, setup["home"])
    forbidden = [
        (row, col)
        for row, cells in enumerate(setup["stage"].tile_grid)
        for col, cell in enumerate(cells)
        if cell.buildable_type == "NONE"
    ]
    if not forbidden:
        pytest.skip("stage has no non-buildable tile")
    row, col = forbidden[0]
    call = env.step_deploy(0, row, col, 0)
    assert call.ok is False
    assert env.current_time() >= 0.0  # env still usable, not crashed


@requires_native
@requires_artifacts
@requires_data
def test_wait_advances_and_hold_finishes(setup) -> None:
    waited = _env(setup, setup["home"])
    for _ in range(4):
        waited.wait()
    assert waited.current_time() == pytest.approx(1.0, abs=0.3)

    held = _env(setup, setup["home"])
    _obs, reward, done, _mask = held.hold()
    assert done is True
    assert math.isfinite(reward)
    assert held.current_time() >= 1.0


@requires_native
@requires_artifacts
@requires_data
def test_hold_does_not_pay_the_terminal_bonus_twice(setup) -> None:
    env = _env(setup, setup["home"])
    env.hold()
    _obs, reward, done, _mask = env.hold()
    assert done is True
    assert reward == 0.0
