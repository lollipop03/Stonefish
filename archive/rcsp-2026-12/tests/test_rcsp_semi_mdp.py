"""Tests for the semi-MDP discounting / GAE utilities (report §8.3, §11)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.ml.rcsp.semi_mdp import (
    GaeResult,
    SemiMdpConfig,
    discounted_gae,
    effective_horizon_sec,
    sec_discount,
)


def test_sec_discount_matches_per_second_definition():
    assert sec_discount(0.99, 1.0) == pytest.approx(0.99)
    assert sec_discount(0.99, 0.5) == pytest.approx(math.sqrt(0.99))
    # Two half-second steps must compound to one one-second step.
    assert sec_discount(0.99, 0.5) ** 2 == pytest.approx(sec_discount(0.99, 1.0))


@pytest.mark.parametrize(
    "gamma,dt",
    [(0.0, 1.0), (1.5, 1.0), (0.99, 0.0), (0.99, -1.0)],
)
def test_sec_discount_rejects_invalid_inputs(gamma, dt):
    with pytest.raises(ValueError):
        sec_discount(gamma, dt)


def test_effective_horizon_is_one_over_one_minus_gamma():
    assert effective_horizon_sec(0.99) == pytest.approx(100.0)
    assert effective_horizon_sec(0.999) == pytest.approx(1000.0)
    with pytest.raises(ValueError):
        effective_horizon_sec(1.0)


def test_config_reports_step_values_from_seconds():
    cfg = SemiMdpConfig(gamma_sec=0.999, lam=0.95)
    desc = cfg.describe(1.0)
    assert desc["gamma_step"] == pytest.approx(0.999)
    assert desc["lam_step"] == pytest.approx(0.95)
    assert desc["horizon_sec"] == pytest.approx(1000.0)
    # Halving the decision interval halves the per-step discount's distance from 1
    half = cfg.describe(0.5)
    assert half["gamma_step"] ** 2 == pytest.approx(cfg.gamma_step(1.0))
    # With per_decision_lam=False, halving dt halves lam_step's distance from 1 too.
    cfg_sec = SemiMdpConfig(gamma_sec=0.999, lam=0.95, per_decision_lam=False)
    half_sec = cfg_sec.describe(0.5)
    assert half_sec["lam_step"] ** 2 == pytest.approx(cfg_sec.lam_step(1.0))


def test_gae_reduces_to_standard_gae_with_unit_dts():
    """Hand-computed reference: gamma=0.9, lam=1.0, one-second steps."""
    rewards = [1.0, 1.0]
    values = [0.5, 0.2]
    result = discounted_gae(
        rewards,
        values,
        [1.0, 1.0],
        config=SemiMdpConfig(gamma_sec=0.9, lam=1.0),
        dones=[False, True],
        last_value=0.0,
    )
    assert isinstance(result, GaeResult)
    # A_1 = r_1 - V_1 = 0.8 ; A_0 = (r_0 + g V_1 - V_0) + g A_1 = 0.68 + 0.72 = 1.4
    assert result.advantages[1] == pytest.approx(0.8)
    assert result.advantages[0] == pytest.approx(1.4)
    assert result.returns == pytest.approx(result.advantages + np.array(values))


def test_done_masks_the_bootstrap():
    rewards = [0.0, 5.0]
    values = [0.0, 0.0]
    result = discounted_gae(
        rewards, values, [1.0, 1.0], config=SemiMdpConfig(gamma_sec=0.9, lam=1.0), dones=[True, True]
    )
    # No bootstrapping across the boundary and no propagation through it.
    assert result.advantages[0] == pytest.approx(0.0)
    assert result.advantages[1] == pytest.approx(5.0)


def test_variable_dts_change_the_horizon_exactly_as_expected():
    """The same reward 10 s away must be discounted by gamma_sec**10 regardless of Δt."""
    one_shot = discounted_gae(
        [0.0, 1.0], [0.0, 0.0], [10.0, 1.0], config=SemiMdpConfig(gamma_sec=0.9, lam=1.0), dones=[False, True]
    )
    expected = 0.9 ** 10
    assert one_shot.advantages[1] == pytest.approx(1.0)
    assert one_shot.advantages[0] == pytest.approx(expected, rel=1e-9)


def test_vectorised_shapes_are_supported():
    rewards = np.ones((3, 4))
    values = np.zeros((3, 4))
    dts = np.full(3, 0.5)
    result = discounted_gae(rewards, values, dts, config=SemiMdpConfig(gamma_sec=0.99, lam=0.95))
    assert result.advantages.shape == (3, 4)
    assert result.returns.shape == (3, 4)
    # All envs identical -> identical columns.
    assert np.allclose(result.advantages, result.advantages[:, [0]])


def test_gae_validation():
    with pytest.raises(ValueError):
        discounted_gae([1.0, 2.0], [0.0], [1.0, 1.0])
    with pytest.raises(ValueError):
        discounted_gae([1.0], [0.0], [0.0])
    with pytest.raises(ValueError):
        discounted_gae([float("nan")], [0.0], [1.0])
    with pytest.raises(ValueError):
        discounted_gae([1.0, 2.0], [0.0, 0.0], np.ones((2, 3)))


def test_empty_trajectory_is_safe():
    result = discounted_gae([], [], [])
    assert result.advantages.size == 0
    assert result.normalised().advantages.size == 0


def test_normalised_is_zero_mean_unit_std_and_safe_when_constant():
    result = discounted_gae(
        [1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0], config=SemiMdpConfig(gamma_sec=0.9, lam=1.0)
    )
    norm = result.normalised()
    assert float(np.mean(norm.advantages)) == pytest.approx(0.0, abs=1e-9)
    assert float(np.std(norm.advantages)) == pytest.approx(1.0, rel=1e-6)
    constant = discounted_gae([0.0, 0.0], [0.0, 0.0], [1.0, 1.0]).normalised()
    assert np.all(constant.advantages == 0.0)
