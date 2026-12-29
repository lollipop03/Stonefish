"""Tests for potential-based shaping (report §9.3)."""

from __future__ import annotations

import pytest

from src.ml.rcsp.reward import (
    OutcomeState,
    ShapingWeights,
    episode_shaped_return,
    potential,
    shaped_reward,
    terminal_reward,
)


def _state(**kw):
    base = dict(killed=0, total=10, lp=3, max_lp=3, boss_progress=0.0, deaths=0, death_limit=8)
    base.update(kw)
    return OutcomeState(**base)


def test_potential_is_bounded_and_monotone():
    start = _state()
    mid = _state(killed=5)
    end = _state(killed=10)
    for state in (start, mid, end):
        assert 0.0 <= potential(state) <= 1.0
    assert potential(mid) > potential(start)
    assert potential(end) > potential(mid)

    # A leak must lower the potential even with the same kills (3* gate).
    leaky = _state(killed=5, lp=2)
    assert potential(leaky) < potential(mid)

    # Deaths lower the potential too.
    assert potential(_state(killed=5, deaths=4)) < potential(_state(killed=5))


def test_lexicographic_weight_validation():
    ShapingWeights().validate()
    bad = ShapingWeights(cleared=0.10, three_star=0.10, boss=0.30, lp=0.10, deaths=0.10)
    with pytest.raises(ValueError, match="lexicographic"):
        bad.validate()
    with pytest.raises(ValueError):
        ShapingWeights(cleared=0.4, three_star=0.4, boss=0.1, lp=0.1, deaths=-0.1).validate()


def test_shaping_telescopes_with_zero_terminal_potential():
    """Absorbing terminal Φ=0 leaves only the policy-independent start-state constant."""
    states = [_state(killed=k, lp=3 if k < 6 else 3, deaths=k // 4) for k in range(0, 11)]
    dts = [0.5, 1.0, 0.25, 2.0, 1.0, 1.5, 0.5, 0.75, 1.0, 0.5]
    gamma_sec = 0.999
    weights = ShapingWeights()

    shaped = episode_shaped_return(states, gamma_sec=gamma_sec, dts_sec=dts, terminal=0.0, weights=weights)

    discount = 1.0
    for dt in dts:
        discount *= gamma_sec ** dt
    expected = -potential(states[0], weights)
    assert shaped == pytest.approx(expected, rel=1e-12, abs=1e-12)
    assert discount > 0.0  # total elapsed time still changes the underlying terminal return


def test_terminal_shaping_uses_absorbing_zero_potential():
    start = _state(killed=4)
    terminal_a = _state(killed=8, lp=3)
    terminal_b = _state(killed=10, lp=1)
    ra = shaped_reward(start, terminal_a, gamma_step=0.9, done=True)
    rb = shaped_reward(start, terminal_b, gamma_step=0.9, done=True)
    assert ra == pytest.approx(-potential(start))
    assert rb == pytest.approx(ra)


def test_shaping_does_not_change_relative_order_of_two_paths():
    """Potential-based shaping is policy-invariant: same start/end -> same shaped return."""
    start, end = _state(), _state(killed=10)
    path_fast = [start, _state(killed=9), end]
    path_slow = [start, _state(killed=1, deaths=3), end]
    dts = [1.0, 2.0]
    gamma_sec = 0.99
    r_fast = episode_shaped_return(path_fast, gamma_sec=gamma_sec, dts_sec=dts, terminal=0.0)
    r_slow = episode_shaped_return(path_slow, gamma_sec=gamma_sec, dts_sec=dts, terminal=0.0)
    assert r_fast == pytest.approx(r_slow, abs=1e-12)


def test_terminal_reward_schedule_matches_env():
    assert terminal_reward(True, 3) == pytest.approx(15.0)
    assert terminal_reward(True, 2) == pytest.approx(8.0)
    assert terminal_reward(False, 0) == pytest.approx(-10.0)
    with pytest.raises(ValueError):
        terminal_reward(True, 4)


def test_shaped_reward_validation():
    with pytest.raises(ValueError):
        shaped_reward(_state(), _state(), gamma_step=0.0)
    with pytest.raises(ValueError):
        shaped_reward(_state(), _state(), gamma_step=1.5)


def test_outcome_state_validation():
    with pytest.raises(ValueError):
        _state(max_lp=0)
    with pytest.raises(ValueError):
        _state(total=-1)
    with pytest.raises(ValueError):
        _state(death_limit=0)


def test_episode_shaped_return_validates_lengths():
    with pytest.raises(ValueError):
        episode_shaped_return([_state()], gamma_sec=0.99, dts_sec=[], terminal=0.0)
    with pytest.raises(ValueError):
        episode_shaped_return([_state(), _state()], gamma_sec=0.99, dts_sec=[1.0, 1.0], terminal=0.0)
