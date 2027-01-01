"""Tests for the paired-evaluation statistics used by every RCSP claim (report §13.1)."""

from __future__ import annotations

import pytest

from src.ml.rcsp.stats import (
    bootstrap_ci,
    format_paired,
    mcnemar_exact,
    paired_binary,
    paired_bootstrap_delta,
    stratified_rates,
)


def test_mcnemar_reference_values():
    assert mcnemar_exact(0, 0) == pytest.approx(1.0)
    assert mcnemar_exact(1, 1) == pytest.approx(1.0)
    # 2 * (C(6,0)/2^6) = 0.03125
    assert mcnemar_exact(0, 6) == pytest.approx(0.03125)
    # 2 * (C(8,0)+C(8,1))/2^8 = 18/256 = 0.0703125 (the head-to-head 7-vs-1 case)
    assert mcnemar_exact(7, 1) == pytest.approx(0.0703125)
    assert mcnemar_exact(20, 20) == pytest.approx(1.0)


def test_mcnemar_rejects_negative_counts():
    with pytest.raises(ValueError):
        mcnemar_exact(-1, 2)


def test_paired_binary_counts_and_rates():
    a = {"e1": True, "e2": True, "e3": False, "e4": False}
    b = {"e1": True, "e2": False, "e3": False, "e4": True}
    result = paired_binary(a, b, label_a="v2", label_b="main")
    assert (result.a_only, result.b_only, result.both, result.neither) == (1, 1, 1, 1)
    assert result.n_paired == 4
    assert result.rate_a == pytest.approx(0.5)
    assert result.rate_b == pytest.approx(0.5)
    assert result.delta == pytest.approx(0.0)
    assert result.p_value == pytest.approx(1.0)


def test_paired_binary_drops_unmatched_episodes():
    a = {"e1": True, "e2": True, "only_a": True}
    b = {"e1": True, "e2": False, "only_b": False}
    result = paired_binary(a, b)
    assert result.n_paired == 2, "episodes scored by only one policy must be dropped"
    assert result.a_only == 1 and result.b_only == 0


def test_paired_binary_requires_overlap():
    with pytest.raises(ValueError):
        paired_binary({"a": True}, {"b": True})


def test_format_paired_shows_n_and_discordance():
    result = paired_binary(
        {f"e{i}": i < 7 for i in range(10)}, {f"e{i}": i < 1 for i in range(10)}, label_a="human", label_b="model"
    )
    text = format_paired(result)
    assert "n=10" in text
    assert "a_only=6" in text
    assert "human=" in text and "model=" in text


def test_bootstrap_ci_brackets_the_mean_and_is_reproducible():
    values = [0.0] * 70 + [1.0] * 30
    lo, hi = bootstrap_ci(values, n_boot=500, seed=7)
    assert lo <= 0.30 <= hi
    assert (lo, hi) == bootstrap_ci(values, n_boot=500, seed=7)
    assert hi - lo < 0.25, "CI should not be absurdly wide for n=100"


def test_bootstrap_ci_edge_cases():
    with pytest.raises(ValueError):
        bootstrap_ci([])
    with pytest.raises(ValueError):
        bootstrap_ci([1.0], alpha=1.5)
    lo, hi = bootstrap_ci([1.0, 1.0, 1.0], n_boot=50)
    assert lo == pytest.approx(1.0) and hi == pytest.approx(1.0)


def test_paired_bootstrap_delta_sign_and_ci():
    a = {f"e{i}": True for i in range(40)}
    b = {f"e{i}": i < 5 for i in range(40)}
    lo, hi = paired_bootstrap_delta(a, b, n_boot=500, seed=1)
    assert lo > 0.0, "a strictly better than b must have a positive lower bound"
    lo2, hi2 = paired_bootstrap_delta(b, a, n_boot=500, seed=1)
    assert hi2 < 0.0


def test_stratified_rates():
    outcomes = {"e1": True, "e2": False, "e3": True, "e4": False}
    groups = {"e1": "6star", "e2": "6star", "e3": "4star", "e4": "4star"}
    rates = stratified_rates(outcomes, groups)
    assert rates["6star"] == {"n": 2, "rate": 0.5}
    assert rates["4star"] == {"n": 2, "rate": 0.5}
