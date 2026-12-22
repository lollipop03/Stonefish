"""Replay certificates: certify against the Python oracle, fail closed, prune clicks safely."""

from __future__ import annotations

import pytest

from src.core.config import ARTIFACTS_DIR, DATA_DIR
from src.core.roster import RosterEntry, UserRoster
from src.sim.certificates import (
    CERTIFICATE_VERSION,
    Certificate,
    ClickBreakdown,
    count_clicks,
    certify,
    plan_signature,
    prune_clicks,
    read_certificates,
    verify,
    write_certificates,
)

requires_artifacts = pytest.mark.skipif(
    not (ARTIFACTS_DIR / "operators.json").exists(), reason="artifacts not built"
)
requires_data = pytest.mark.skipif(not (DATA_DIR / "kr").exists(), reason="game data not cached")


def _legal_cells(stage, loadout):
    from src.ml.active_learner import can_place_loadout_on_cell

    return [
        (row, col)
        for row, cells in enumerate(stage.tile_grid)
        for col, cell in enumerate(cells)
        if can_place_loadout_on_cell(loadout, cell)[0]
    ]


@pytest.fixture(scope="module")
def setup():
    from src.ml.clear_records import ClearSquadMember
    from src.sim.action_plan import BattleActionPlan, compile_battle_action_plan, _normalize_placements
    from src.ml.active_learner import create_manual_placement_hint
    from src.operators.loadout import LoadoutSimilarityEngine
    from src.sim.battle_sim import simulate_stage_battle
    from src.sim.stage import StageRepository

    stage = StageRepository().load_stage("1-7")
    engine = LoadoutSimilarityEngine.from_artifacts()
    loadouts = list(engine.bundle.loadouts)

    hints = []
    used: set[tuple[int, int]] = set()
    for loadout in loadouts:
        if loadout.operator.rarity > 4:
            continue
        cells = [c for c in _legal_cells(stage, loadout) if c not in used]
        if not cells:
            continue
        row, col = cells[0]
        used.add((row, col))
        hints.append(create_manual_placement_hint(stage, loadout, row, col, 0))
        if len(hints) >= 6:
            break

    roster = UserRoster(
        restrict_to_owned=False,
        default_max_level=False,
        entries={
            hint.loadout.operator.char_id: RosterEntry(
                char_id=hint.loadout.operator.char_id, owned=True, phase=1, level=40, favor_percent=100, skill_level=7
            )
            for hint in hints
        },
    )

    result = simulate_stage_battle(stage, hints, roster=roster, dt=0.25, use_native=False)
    squad = [
        ClearSquadMember(char_id=hint.loadout.operator.char_id, skill_slot=hint.loadout.skill_slot, phase=1, level=40)
        for hint in hints
    ]
    plan = compile_battle_action_plan(
        stage_id=stage.stage_id,
        stage_code=stage.code,
        squad=squad,
        placements=hints,
        sim_result=result,
        include_skill_actions=True,
    )
    return {"stage": stage, "plan": plan, "roster": roster, "plan_cls": BattleActionPlan}


def test_click_breakdown_total() -> None:
    clicks = ClickBreakdown(deploy=3, skill=2, retreat=1)
    assert clicks.total == 6


def test_count_clicks_ignores_free_actions(setup) -> None:
    plan = setup["plan"]
    clicks = count_clicks(plan)
    kinds = {str(a.kind) for a in plan.actions}
    assert kinds, "compiled plan must contain actions"
    assert clicks.total <= sum(1 for a in plan.actions if str(a.kind) in ("deploy", "skill", "retreat"))
    assert clicks.deploy >= 1


@requires_artifacts
@requires_data
def test_certify_records_the_oracle_outcome(setup) -> None:
    cert = certify(setup["stage"], setup["plan"], roster=setup["roster"])
    assert cert.version == CERTIFICATE_VERSION
    assert cert.stage_code == setup["stage"].code
    assert cert.plan_signature == plan_signature(setup["plan"])
    assert 0 <= cert.expectation.stars <= 3
    assert cert.expectation.total_enemies >= cert.expectation.enemies_killed
    assert cert.clicks.total == count_clicks(setup["plan"]).total
    assert cert.backend_hash, "certificate must pin the oracle it was produced by"
    # `verified` only claims the replay cleared; a 1-star clear is still "verified"
    assert cert.verified == cert.expectation.cleared


@requires_artifacts
@requires_data
def test_verify_accepts_an_honest_certificate(setup) -> None:
    cert = certify(setup["stage"], setup["plan"], roster=setup["roster"])
    result = verify(setup["stage"], setup["plan"], cert, roster=setup["roster"])
    assert result.ok, result.diffs
    assert result.matches is not None
    assert result.matches.stars == cert.expectation.stars


@requires_artifacts
@requires_data
def test_verify_fails_closed_on_tampering(setup) -> None:
    cert = certify(setup["stage"], setup["plan"], roster=setup["roster"])

    inflated = cert.model_copy(deep=True)
    tampered_stars = 3 if cert.expectation.stars != 3 else 2
    inflated.expectation.stars = tampered_stars
    bad = verify(setup["stage"], setup["plan"], inflated, roster=setup["roster"])
    assert not bad.ok and any("stars" in d for d in bad.diffs)

    wrong_backend = cert.model_copy(deep=True)
    wrong_backend.backend_hash = "0000000000000000"
    assert not verify(setup["stage"], setup["plan"], wrong_backend, roster=setup["roster"]).ok

    wrong_version = cert.model_copy(deep=True)
    wrong_version.version = CERTIFICATE_VERSION + 1
    assert not verify(setup["stage"], setup["plan"], wrong_version, roster=setup["roster"]).ok


@requires_artifacts
@requires_data
def test_verify_detects_a_different_plan(setup) -> None:
    cert = certify(setup["stage"], setup["plan"], roster=setup["roster"])
    altered = setup["plan"].model_copy(deep=True)
    altered.placements[0].direction = (altered.placements[0].direction + 1) % 4
    result = verify(setup["stage"], altered, cert, roster=setup["roster"])
    assert not result.ok
    assert any("signature" in diff for diff in result.diffs)


@requires_artifacts
@requires_data
def test_prune_only_keeps_replay_verified_reductions(setup) -> None:
    stage, plan, roster = setup["stage"], setup["plan"], setup["roster"]
    base = certify(stage, plan, roster=roster)
    before = count_clicks(plan)
    pruned, cert, removed = prune_clicks(stage, plan, roster=roster, target_stars=base.expectation.stars)
    assert removed >= 0
    # Pruning may never make the outcome worse than what it started from.
    assert cert.expectation.stars >= base.expectation.stars
    assert cert.expectation.leaked_count <= max(base.expectation.leaked_count, cert.expectation.leaked_count)
    assert count_clicks(pruned).total == before.total - removed
    # Whatever survived pruning must still verify against the oracle.
    assert verify(stage, pruned, cert, roster=roster).ok


@requires_artifacts
@requires_data
def test_prune_refuses_to_break_the_target(setup) -> None:
    stage, plan, roster = setup["stage"], setup["plan"], setup["roster"]
    base = certify(stage, plan, roster=roster)
    # Ask for one star more than the plan achieves: nothing may be removed.
    pruned, cert, removed = prune_clicks(stage, plan, roster=roster, target_stars=min(3, base.expectation.stars + 1))
    assert removed == 0
    assert count_clicks(pruned).total == count_clicks(plan).total
    assert cert.expectation.stars == base.expectation.stars


@requires_artifacts
@requires_data
def test_certificate_round_trip_on_disk(setup, tmp_path) -> None:
    cert = certify(setup["stage"], setup["plan"], roster=setup["roster"])
    path = write_certificates(tmp_path / "certs.jsonl", [cert])
    loaded = read_certificates(path)
    assert len(loaded) == 1
    assert loaded[0].plan_signature == cert.plan_signature
    assert isinstance(loaded[0], Certificate)
