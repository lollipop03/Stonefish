"""Tests for the v2 PPO plumbing (event-driven Δt, per-second discount, shaping)."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.ml.rcsp.reward import ShapingWeights, potential
from src.ml.rcsp.rl_v2 import (
    V2Config,
    Transition,
    gae_per_env,
    shaped_step_reward,
    state_from_obs,
    transitions_to_arrays,
    v1_config,
)


def _obs(*, lp=1.0, kill=0.0, boss_hp=0.0) -> list[float]:
    obs = [0.0] * 92  # 8 global + 10*K + 84 with K=... just needs >= 8 for these tests
    obs[2] = lp
    obs[3] = kill
    obs[7] = boss_hp
    return obs


def test_state_from_obs_matches_the_documented_layout():
    state = state_from_obs(_obs(lp=2 / 3, kill=0.5, boss_hp=0.25), boss_seen=True)
    assert state.max_lp == 3
    assert state.lp == 2
    assert state.killed == 50 and state.total == 100
    assert state.boss_progress == pytest.approx(0.75)
    # deaths are not in the observation: they stay 0 and contribute a constant to Φ
    assert state.deaths == 0


def test_boss_progress_does_not_invert_before_spawn():
    """Bug 5 regression: obs[7]=0 before spawn must be progress 0.0, and after defeat 1.0."""
    seq = [(0.0, False), (1.0, True), (0.5, True), (0.0, True)]
    got = [state_from_obs(_obs(boss_hp=hp), boss_seen=seen).boss_progress for hp, seen in seq]
    assert got == [pytest.approx(x) for x in (0.0, 0.0, 0.5, 1.0)]


def test_shaping_off_returns_the_scaled_env_reward():
    cfg = V2Config(shaping=False, reward_scale=0.1)
    assert shaped_step_reward(_obs(), _obs(kill=1.0), 5.0, dt_sec=1.0, cfg=cfg) == pytest.approx(0.5)


def test_shaping_on_adds_the_potential_difference():
    cfg = V2Config(shaping=True, reward_scale=0.0, gamma_sec=0.999)
    prev, nxt = _obs(kill=0.0), _obs(kill=1.0)
    reward = shaped_step_reward(prev, nxt, 0.0, dt_sec=1.0, cfg=cfg)
    gamma_step = 0.999 ** 1.0
    expected = gamma_step * potential(state_from_obs(nxt), cfg.shaping_weights) - potential(
        state_from_obs(prev), cfg.shaping_weights
    )
    assert reward == pytest.approx(expected, rel=1e-12)


def test_leaking_life_points_is_penalised_by_the_potential():
    cfg = V2Config(shaping=True, reward_scale=0.0)
    gain = shaped_step_reward(
        _obs(kill=1.0, lp=1.0),
        _obs(kill=1.0, lp=1.0),
        0.0,
        dt_sec=1.0,
        cfg=cfg,
        boss_seen_prev=True,
        boss_seen_next=True,
    )
    leak = shaped_step_reward(
        _obs(kill=1.0, lp=1.0),
        _obs(kill=1.0, lp=2 / 3),
        0.0,
        dt_sec=1.0,
        cfg=cfg,
        boss_seen_prev=True,
        boss_seen_next=True,
    )
    # Holding a perfect state loses only the gamma^dt shrinkage of Phi (=1.0 here).
    assert gain == pytest.approx(1.0 * (0.999 - 1.0), abs=1e-9)
    assert leak < gain
    assert leak < -0.1


def test_terminal_shaping_zeroes_next_potential():
    from src.ml.rcsp.reward import potential

    cfg = V2Config(shaping=True, reward_scale=0.0, gamma_sec=0.999)
    prev, terminal = _obs(kill=0.4), _obs(kill=1.0, lp=1.0)
    shaped = shaped_step_reward(prev, terminal, 0.0, dt_sec=2.0, cfg=cfg, done=True)
    assert shaped == pytest.approx(-potential(state_from_obs(prev), cfg.shaping_weights))


def test_discounted_shaping_telescopes_to_the_boundary_terms():
    """D_T·Φ_T − Φ_0 must equal the *discounted* sum of step shaping.

    The per-step term alone does not telescope (it needs the history discount D_t), which is
    exactly what GAE applies for us: `D_{t+1}Φ_{t+1} − D_t Φ_t`.
    """
    cfg = V2Config(shaping=True, reward_scale=0.0, gamma_sec=0.999)
    path = [_obs(kill=k / 20, lp=1.0 - 0.05 * (k // 5)) for k in range(21)]
    total = 0.0
    for i in range(len(path) - 1):
        total += shaped_step_reward(path[i], path[i + 1], 0.0, dt_sec=1.0, cfg=cfg) * (0.999 ** i)
    expected = (0.999 ** 20) * potential(state_from_obs(path[-1])) - potential(state_from_obs(path[0]))
    assert total == pytest.approx(expected, abs=1e-9)
    assert -1.0 <= expected <= 1.0


def _transition(env_id: int, reward: float, value: float, done: bool, dt: float, action: int = 0):
    return Transition(
        obs=_obs(),
        mask=[True] * 4,
        action=action,
        tile=0,
        direction=0,
        logprob=-1.0,
        value=value,
        reward=reward,
        done=done,
        star3=0.0,
        env_id=env_id,
        dt_sec=dt,
    )


def test_transitions_to_arrays_drops_label_rows_and_keeps_env_ids():
    label = Transition(
        obs=_obs(), mask=[True] * 4, action=-1, tile=0, direction=0, logprob=0.0, value=0.0,
        reward=0.0, done=True, star3=1.0, env_id=0, dt_sec=1.0, star3_known=True,
    )
    transitions = [
        _transition(0, 1.0, 0.5, False, 1.0),
        _transition(1, 2.0, 0.6, False, 1.0),
        _transition(0, 3.0, 0.7, True, 1.0),
        label,
    ]
    arrays = transitions_to_arrays(transitions)
    assert len(arrays["live"]) == 3
    assert arrays["env_ids"] == [0, 1, 0]
    assert list(arrays["rewards"].numpy()) == [1.0, 2.0, 3.0]
    # every live transition of env 0 carries that episode's 3★ label
    assert list(arrays["star3"].numpy()) == [1.0, 0.0, 1.0]
    assert list(arrays["star3_valid"].numpy()) == [True, False, True]


def test_gae_matches_the_per_environment_reference():
    """Interleaved buffers must equal GAE computed per environment (no cross-env bootstrap).

    Env 1 carries a 10x larger value head output, so any leakage would be obvious.
    """
    from src.ml.rcsp.semi_mdp import SemiMdpConfig, discounted_gae

    arrays = transitions_to_arrays(
        [
            _transition(0, 0.0, 10.0, False, 1.0),
            _transition(1, 0.0, 100.0, False, 1.0),
            _transition(0, 1.0, 10.0, False, 1.0),
            _transition(1, 0.0, 100.0, False, 1.0),
            _transition(0, 2.0, 10.0, True, 1.0),
            _transition(1, 0.0, 100.0, True, 1.0),
        ]
    )
    cfg = V2Config(gamma_sec=0.9, lam=0.95)
    adv, _ = gae_per_env(arrays, cfg)

    env0 = discounted_gae(
        [0.0, 1.0, 2.0], [10.0, 10.0, 10.0], [1.0, 1.0, 1.0],
        config=SemiMdpConfig(gamma_sec=0.9, lam=0.95), dones=[False, False, True],
    )
    env1 = discounted_gae(
        [0.0, 0.0, 0.0], [100.0, 100.0, 100.0], [1.0, 1.0, 1.0],
        config=SemiMdpConfig(gamma_sec=0.9, lam=0.95), dones=[False, False, True],
    )
    assert float(adv[0]) == pytest.approx(float(env0.advantages[0]), rel=1e-6)
    assert float(adv[2]) == pytest.approx(float(env0.advantages[1]), rel=1e-6)
    assert float(adv[4]) == pytest.approx(float(env0.advantages[2]), rel=1e-6)
    assert float(adv[1]) == pytest.approx(float(env1.advantages[0]), rel=1e-6)
    assert float(adv[5]) == pytest.approx(float(env1.advantages[2]), rel=1e-6)


def test_gae_per_decision_lam_preserves_credit_across_30s_event_gap():
    """Bug 4 regression: a 30s event gap must retain >0.90 of terminal advantage with gamma_sec=0.999, lam=0.95."""
    arrays = transitions_to_arrays(
        [_transition(0, 0.0, 0.0, False, 30.0), _transition(0, 1.0, 0.0, True, 1.0)]
    )
    cfg = V2Config(gamma_sec=0.999, lam=0.95)
    adv, _ = gae_per_env(arrays, cfg)
    assert float(adv[0]) == pytest.approx((0.999 ** 30) * 0.95, rel=1e-5)
    assert float(adv[0]) > 0.90


def test_truncated_episode_bootstraps_gae_and_does_not_fake_star3_label():
    transitions = [
        _transition(0, reward=1.0, value=2.0, done=False, dt=1.0),
        Transition(
            obs=_obs(), mask=[True] * 4, action=-1, tile=0, direction=0,
            logprob=0.0, value=5.0, reward=0.0, done=False, star3=0.0,
            env_id=0, dt_sec=1.0, star3_known=False, bootstrap_value=5.0,
        ),
    ]
    arrays = transitions_to_arrays(transitions)
    adv, _returns = gae_per_env(arrays, V2Config(gamma_sec=0.9, lam=0.95))
    # δ = reward + gamma * V(next) - V(now) = 1 + .9*5 - 2 = 3.5.
    assert float(adv[0]) == pytest.approx(3.5)
    assert not bool(arrays["star3_valid"][0])


def test_gae_uses_per_transition_dt():
    """A 4 s interval must discount ~4x as much as a 1 s interval."""
    short = transitions_to_arrays(
        [_transition(0, 0.0, 0.0, False, 1.0), _transition(0, 1.0, 0.0, True, 1.0)]
    )
    long = transitions_to_arrays(
        [_transition(0, 0.0, 0.0, False, 4.0), _transition(0, 1.0, 0.0, True, 4.0)]
    )
    cfg = V2Config(gamma_sec=0.9, lam=1.0)
    a_short, _ = gae_per_env(short, cfg)
    a_long, _ = gae_per_env(long, cfg)
    assert float(a_short[0]) == pytest.approx(0.9, rel=1e-6)
    assert float(a_long[0]) == pytest.approx(0.9 ** 4, rel=1e-6)


def test_v1_config_is_the_control_arm():
    cfg = v1_config(updates=3)
    assert cfg.event_mode is False
    assert cfg.shaping is False
    assert cfg.tile_aware is False
    assert cfg.gamma_sec == pytest.approx(0.99)
    # 1 s steps -> per-step factor equals the v1 trainer's gamma
    assert cfg.describe()["gamma_step"] == pytest.approx(0.99)


def test_config_describe_reports_both_step_and_second_view():
    desc = V2Config(gamma_sec=0.999, dt=0.25, ticks_per_step=4).describe()
    assert desc["dt_step_sec"] == pytest.approx(1.0)
    assert desc["gamma_step"] == pytest.approx(0.999)
    assert desc["semi"]["horizon_sec"] == pytest.approx(1000.0)
