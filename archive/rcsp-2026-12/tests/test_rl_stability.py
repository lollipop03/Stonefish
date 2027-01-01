"""Regression tests for the stabilized RL trainer math (per-env GAE)."""

from __future__ import annotations

import torch

from src.ml.rl_train import PpoConfig, compute_gae_per_env


def _independent_gae(rewards, values, dones, gamma: float, lam: float):
    n = len(rewards)
    adv = [0.0] * n
    running = 0.0
    for t in reversed(range(n)):
        done = bool(dones[t] > 0.5)
        next_value = 0.0 if done or t == n - 1 else float(values[t + 1])
        delta = float(rewards[t]) + gamma * next_value - float(values[t])
        running = delta + (0.0 if done else gamma * lam * running)
        adv[t] = running
    ret = [adv[i] + float(values[i]) for i in range(n)]
    return torch.tensor(adv), torch.tensor(ret)


def test_gae_per_env_does_not_bootstrap_across_env_boundaries() -> None:
    # Interleaved order: env0_t0, env1_t0, env0_t1, env1_t1.
    rewards = torch.tensor([1.0, 3.0, 2.0, -1.0])
    values = torch.tensor([0.5, 0.1, 0.2, 0.4])
    dones = torch.tensor([0.0, 0.0, 1.0, 1.0])
    env_ids = [0, 1, 0, 1]
    gamma, lam = 0.5, 1.0
    adv, ret = compute_gae_per_env(rewards, values, dones, env_ids, gamma=gamma, lam=lam)
    # Compute each environment independently and interleave back.
    a0, r0 = _independent_gae([1.0, 2.0], [0.5, 0.2], [0.0, 1.0], gamma, lam)
    a1, r1 = _independent_gae([3.0, -1.0], [0.1, 0.4], [0.0, 1.0], gamma, lam)
    expected_adv = torch.tensor([a0[0], a1[0], a0[1], a1[1]])
    expected_ret = torch.tensor([r0[0], r1[0], r0[1], r1[1]])
    assert torch.allclose(adv, expected_adv, atol=1e-6)
    assert torch.allclose(ret, expected_ret, atol=1e-6)


def test_reward_scale_config_default() -> None:
    cfg = PpoConfig()
    assert 0.0 < cfg.reward_scale < 1.0
