"""Tests for critic-guided permutation-invariant squad selection (report §3.3, §4.3)."""

from __future__ import annotations

import random

import pytest

from src.ml.rcsp.set_selection import (
    SelectionConfig,
    ValueCache,
    canonical,
    greedy_select,
    select_squad,
    squad_size_from_roster,
    swap_search,
    top_k_by_per_operator_score,
)

# Weights chosen so the individually-best pair (x, y) is NOT the optimal set:
# a + b earns a synergy bonus that single-operator scores cannot see.
WEIGHTS = {"a": 3.0, "b": 3.0, "c": 4.0, "d": 4.0, "x": 5.0, "y": 5.0, "z": 1.0}


def synergy_value(squad):
    ids = set(squad)
    base = sum(WEIGHTS[i] for i in ids)
    bonus = 4.0 if {"a", "b"} <= ids else 0.0
    return base + bonus


def test_value_fn_always_receives_canonical_order():
    seen: list[tuple[str, ...]] = []

    def wrapper(squad):
        seen.append(tuple(squad))
        return synergy_value(squad)

    result = select_squad(wrapper, list(WEIGHTS), SelectionConfig(cardinality=3))
    assert seen, "value_fn was never called"
    for squad in seen:
        assert list(squad) == sorted(squad), f"non-canonical order {squad}"
    assert list(result.selected) == sorted(result.selected)


def test_candidate_order_does_not_affect_the_result():
    pool = list(WEIGHTS)
    reference = select_squad(synergy_value, pool, SelectionConfig(cardinality=3))
    rng = random.Random(7)
    for _ in range(5):
        shuffled = pool[:]
        rng.shuffle(shuffled)
        other = select_squad(synergy_value, shuffled, SelectionConfig(cardinality=3))
        assert other.selected == reference.selected
        assert other.score == pytest.approx(reference.score)
        assert other.evaluations == reference.evaluations


def test_one_swap_gets_trapped_but_restarts_escape():
    """Honest negative result: 1-swap cannot leave a synergy trap, restarts can.

    Greedy picks {d, x, y} = 14 (d and c tie at 4.0; the id tie-break takes 'd'). The optimum
    {a, b, x} = 15 needs BOTH d and y replaced, and every single-swap neighbour of {d, x, y} is
    worse, so a hill-climbing search stalls.
    That is exactly the non-submodularity the report warns about (§3.3), and why the design
    relies on random restarts / beam search rather than one greedy pass.
    """
    cfg = SelectionConfig(cardinality=3)
    cache = ValueCache(synergy_value)
    greedy = greedy_select(cache, sorted(WEIGHTS), cfg)
    assert set(greedy) == {"d", "x", "y"}, "greedy should be fooled by single-operator scores"

    stuck, rounds = swap_search(cache, greedy, sorted(WEIGHTS), cfg)
    assert stuck == greedy, "no single swap improves on the trap"
    assert rounds == 1, "search must stop after one non-improving round"

    # Random restarts do reach the synergy set for at least one seed.
    found = []
    for seed in range(12):
        result = select_squad(
            synergy_value, list(WEIGHTS), SelectionConfig(cardinality=3, restarts=3, seed=seed)
        )
        found.append(result.score)
        if {"a", "b"} <= set(result.selected):
            break
    assert max(found) > cache(greedy), "restarts must beat the greedy trap"


def test_swap_search_improves_when_one_swap_suffices():
    """On a submodular-ish value the 1-swap search does converge to the optimum."""

    def coverage_value(squad):
        # reward coverage of roles, not individual strength
        roles = {"a": "tank", "b": "tank", "c": "heal", "d": "heal", "x": "dps", "y": "dps", "z": "dps"}
        seen = {roles[i] for i in squad}
        return 10.0 * len(seen) + sum(WEIGHTS[i] for i in squad) * 0.1

    cfg = SelectionConfig(cardinality=3)
    cache = ValueCache(coverage_value)
    greedy = greedy_select(cache, sorted(WEIGHTS), cfg)
    swapped, rounds = swap_search(cache, greedy, sorted(WEIGHTS), cfg)
    assert rounds >= 1
    assert cache(swapped) >= cache(greedy)
    assert len({ {"a": "tank", "b": "tank", "c": "heal", "d": "heal", "x": "dps", "y": "dps", "z": "dps"}[i] for i in swapped }) == 3


def test_constraints_are_respected():
    cfg = SelectionConfig(cardinality=3, required=("z",), excluded=("x", "y"))
    result = select_squad(synergy_value, list(WEIGHTS), cfg)
    assert "z" in result.selected
    assert not ({"x", "y"} & set(result.selected))
    assert len(result.selected) == 3
    # z is frozen by `required`, so the swap must not remove it.
    for step in result.trace:
        assert step["out"] != "z"


def test_configuration_validation():
    with pytest.raises(ValueError):
        SelectionConfig(cardinality=0)
    with pytest.raises(ValueError):
        SelectionConfig(cardinality=2, required=("a", "b", "c"))
    with pytest.raises(ValueError):
        SelectionConfig(cardinality=2, required=("a",), excluded=("a",))
    with pytest.raises(ValueError):
        select_squad(synergy_value, ["a", "b"], SelectionConfig(cardinality=5))
    with pytest.raises(ValueError):
        select_squad(synergy_value, ["a", "b"], SelectionConfig(cardinality=1, required=("q",)))


def test_nan_value_is_rejected():
    def broken(_squad):
        return float("nan")

    with pytest.raises(ValueError, match="NaN"):
        select_squad(broken, ["a", "b", "c"], SelectionConfig(cardinality=2))


def test_cache_counts_and_reuse():
    cache = ValueCache(synergy_value)
    first = select_squad(cache, list(WEIGHTS), SelectionConfig(cardinality=2))
    second = select_squad(cache, list(WEIGHTS), SelectionConfig(cardinality=2))
    assert first.selected == second.selected
    assert second.evaluations == 0, "second run should be fully cached"
    assert second.cache_hits > 0
    assert cache.best_seen() is not None
    assert cache.calls == first.evaluations


def test_trace_scores_are_monotone_and_rounds_bounded():
    cfg = SelectionConfig(cardinality=3, max_rounds=2)
    result = select_squad(synergy_value, list(WEIGHTS), cfg)
    scores = [step["score"] for step in result.trace]
    assert scores == sorted(scores), "swap search must never accept a worse squad"
    assert len(scores) <= 2


def test_restarts_never_return_a_worse_squad():
    cfg_one = SelectionConfig(cardinality=3, restarts=1)
    best = select_squad(synergy_value, list(WEIGHTS), cfg_one).score
    for seed in range(6):
        cfg_many = SelectionConfig(cardinality=3, restarts=4, seed=seed)
        assert select_squad(synergy_value, list(WEIGHTS), cfg_many).score >= best - 1e-12


def test_determinism_across_runs():
    cfg = SelectionConfig(cardinality=3, restarts=3, seed=11)
    a = select_squad(synergy_value, list(WEIGHTS), cfg)
    b = select_squad(synergy_value, list(WEIGHTS), cfg)
    assert a == b


def test_per_operator_baseline_is_the_null_hypothesis():
    """The rank-by-single-score baseline must NOT find the synergy set (that's E7)."""
    baseline = top_k_by_per_operator_score(WEIGHTS, 3)
    assert set(baseline) == {"x", "y", "c"} or set(baseline) == {"x", "y", "d"}
    assert not {"a", "b"} <= set(baseline)
    assert synergy_value(baseline) < synergy_value(("a", "b", "x"))


def test_squad_size_from_roster():
    assert squad_size_from_roster(list("abcdefghijklmnop")) == 12
    assert squad_size_from_roster(["a", "b"]) == 2
    assert squad_size_from_roster([], min_size=1) == 1
