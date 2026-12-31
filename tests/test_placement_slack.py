"""Unit & integration tests for Per-Operator Placement Slack Analyzer (`src/sim/placement_slack.py`)."""

from __future__ import annotations

from src.api.api_server import StonefishApiService
from src.core.roster import UserRoster
from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.placement_slack import analyze_placement_slack, classify_slack_grade
from src.sim.stage import StageRepository
from src.sim.tactic_evolution import evolve_placements_with_simulator


def test_classify_slack_grade_thresholds() -> None:
    assert classify_slack_grade(0.05)[0] == "PINPOINT"
    assert classify_slack_grade(0.35)[0] == "TIGHT"
    assert classify_slack_grade(0.65)[0] == "FLEXIBLE"
    assert classify_slack_grade(0.90)[0] == "FREE"


def test_analyze_placement_slack_on_evolved_clear_and_api() -> None:
    repo = StageRepository()
    eng = LoadoutSimilarityEngine.from_artifacts()
    st = repo.load_stage("main_01-07")
    lvl = repo.load_level_json_for_stage(st.stage_id)

    _, lo_m = eng.resolve_loadout("마운틴", skill_slot=2)
    _, lo_r = eng.resolve_loadout("위셔델", skill_slot=3)

    evo = evolve_placements_with_simulator(
        st,
        [lo_m, lo_r],
        level_json=lvl,
        roster=UserRoster(),
        population_size=20,
        elite_count=4,
        offspring_per_elite=4,
        max_generations=3,
        maximize_clears=False,
        seed=7,
    )
    assert evo.sim_result.cleared is True

    rep = analyze_placement_slack(
        st,
        evo.placements,
        level_json=lvl,
        roster=UserRoster(),
        max_local_tiles=6,
        max_global_tiles=6,
        seed=7,
    )
    assert rep.baseline_cleared is True
    assert rep.baseline_stars == 3
    assert len(rep.operators) == 2
    assert rep.total_evals > 10
    assert 0.0 <= rep.squad_min_slack <= rep.squad_mean_slack <= 1.0
    for op in rep.operators:
        assert op.grade in ("PINPOINT", "TIGHT", "FLEXIBLE", "FREE")
        assert 0.0 <= op.overall_slack <= 1.0
        assert op.tested_perturbations >= 3

    # Verify HTTP API service wrapper
    svc = StonefishApiService()
    api_resp = svc.analyze_battle_placement_slack(
        {
            "stage_id": st.stage_id,
            "placements": [
                {
                    "char_id": h.loadout.operator.char_id,
                    "skill_slot": h.loadout.skill_slot,
                    "row": h.row,
                    "col": h.col,
                    "direction": h.direction,
                }
                for h in evo.placements
                if not h.is_token
            ],
            "max_local_tiles": 4,
            "max_global_tiles": 4,
        }
    )
    assert api_resp["baseline_cleared"] is True
    assert len(api_resp["operators"]) == 2
    assert api_resp["summary_kr"]
