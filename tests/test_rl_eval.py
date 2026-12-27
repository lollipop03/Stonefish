"""Aggregation contract for the upstream-criteria report."""

from __future__ import annotations

from src.ml.rl_eval import Rollout, aggregate


def _row(cleared: bool, stars: int, killed: int, total: int, leaks: int = 0) -> Rollout:
    return Rollout(
        stage_code="0-1",
        seed=0,
        engineered="test",
        cleared=cleared,
        stars=stars,
        enemies_killed=killed,
        total_enemies=total,
        leaked_count=leaks,
        ally_deaths=0,
        duration_sec=30.0,
        steps=10,
    )


def test_aggregate_uses_upstream_sim_to_real_field_names() -> None:
    rows = [
        _row(True, 3, 10, 10, leaks=0),
        _row(True, 2, 10, 10, leaks=1),
        _row(False, 0, 5, 10, leaks=5),
        _row(False, 0, 0, 10, leaks=10),
    ]
    agg = aggregate(rows)
    assert set(agg) == {
        "count", "cleared", "star3", "clear_recall", "star3_recall",
        "avg_kill_ratio", "avg_leaks", "avg_deaths", "avg_duration_sec",
    }
    assert agg["count"] == 4
    assert agg["cleared"] == 2
    assert agg["star3"] == 1
    assert agg["clear_recall"] == 0.5
    assert agg["star3_recall"] == 0.25
    # kill ratios: 1.0, 1.0, 0.5, 0.0 -> mean 0.625
    assert agg["avg_kill_ratio"] == 0.625
    assert agg["avg_leaks"] == 4.0


def test_aggregate_empty_is_safe() -> None:
    assert aggregate([]) == {"count": 0}
