"""Per-second discounting and GAE for variable-length (event-driven) decisions.

Why this module exists
----------------------
The RL env in `rust/stonefish_sim/src/rl_env.rs` advances a fixed `ticks_per_step` per
`step`, and `step_until` stops at an event mask. Both mean **the amount of simulated time
between two decisions is not constant**, so a per-step discount silently changes the
effective horizon whenever `dt` or `ticks_per_step` changes:

    PpoConfig(dt=0.25, ticks_per_step=4)   -> Δt = 1.00 s / step, gamma=0.99  -> horizon ≈ 100 s
    NativeBattleEnv(dt=1/30, ticks_per_step=15) -> Δt = 0.50 s / step, same gamma -> horizon ≈ 50 s

(`src/ml/rl_train.py:PpoConfig`, `src/sim/native_bridge.py:make_native_rl_env`.)

The fix is to define the discount **per second** (`gamma_sec`) and derive the per-step
factor as `gamma_sec ** Δt`. With `gamma_step = gamma_sec ** Δt` and
`lambda_step = lambda ** Δt`, GAE on a variable-Δt trajectory is the standard semi-MDP
generalisation: `A_t = δ_t + (γλ)^{Δt_t} A_{t+1}`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np


def sec_discount(gamma_sec: float, dt_sec: float) -> float:
    """Discount factor for one step that lasts `dt_sec` seconds."""
    if not 0.0 < gamma_sec <= 1.0:
        raise ValueError(f"gamma_sec must be in (0, 1], got {gamma_sec!r}")
    if dt_sec <= 0.0:
        raise ValueError(f"dt_sec must be > 0, got {dt_sec!r}")
    return float(gamma_sec ** dt_sec)


def effective_horizon_sec(gamma_sec: float) -> float:
    """Mean lifetime of a reward under per-second discounting: 1 / (1 - gamma_sec)."""
    if not 0.0 < gamma_sec < 1.0:
        raise ValueError(f"gamma_sec must be in (0, 1), got {gamma_sec!r}")
    return float(1.0 / (1.0 - gamma_sec))


def _as_float_array(value: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


@dataclass(frozen=True)
class SemiMdpConfig:
    """Discount/time settings shared by rollout collection and PPO updates."""

    gamma_sec: float = 0.999
    lam: float = 0.95
    per_decision_lam: bool = True

    def __post_init__(self) -> None:
        if not 0.0 < self.gamma_sec <= 1.0:
            raise ValueError(f"gamma_sec must be in (0, 1], got {self.gamma_sec!r}")
        if not 0.0 < self.lam <= 1.0:
            raise ValueError(f"lam must be in (0, 1], got {self.lam!r}")

    def gamma_step(self, dt_sec: float) -> float:
        return sec_discount(self.gamma_sec, dt_sec)

    def lam_step(self, dt_sec: float) -> float:
        return float(self.lam) if self.per_decision_lam else float(self.lam ** dt_sec)

    def describe(self, dt_sec: float) -> dict[str, float]:
        """Human-readable summary, used in run logs to catch accidental Δt changes."""
        g_step = self.gamma_step(dt_sec)
        return {
            "dt_sec": float(dt_sec),
            "gamma_sec": self.gamma_sec,
            "gamma_step": g_step,
            "lam": self.lam,
            "lam_step": self.lam_step(dt_sec),
            "horizon_sec": effective_horizon_sec(self.gamma_sec) if self.gamma_sec < 1.0 else math.inf,
        }


@dataclass(frozen=True)
class GaeResult:
    advantages: np.ndarray
    returns: np.ndarray
    deltas: np.ndarray

    def normalised(self, eps: float = 1e-8) -> "GaeResult":
        adv = self.advantages
        if adv.size == 0:
            return self
        std = float(np.std(adv))
        if std < eps:
            return self
        return GaeResult((adv - adv.mean()) / (std + eps), self.returns, self.deltas)


def discounted_gae(
    rewards: Sequence[float] | np.ndarray,
    values: Sequence[float] | np.ndarray,
    dts_sec: Sequence[float] | np.ndarray,
    *,
    config: SemiMdpConfig | None = None,
    dones: Sequence[bool] | np.ndarray | None = None,
    last_value: float = 0.0,
) -> GaeResult:
    """GAE over decisions that are `dts_sec[t]` seconds apart.

    ``rewards[t]`` is the reward received **during** the interval that ends at decision
    ``t+1``; ``values[t]`` is ``V(s_t)``. ``dones[t]`` marks an episode boundary at
    decision ``t`` (the bootstrap to ``V(s_{t+1})`` is then dropped).

    Shapes: 1-D `(T,)` or 2-D `(T, N)` for vectorised envs. `dts_sec` may be `(T,)` (shared)
    or `(T, N)`.
    """
    cfg = config or SemiMdpConfig()
    r = _as_float_array(rewards, "rewards")
    v = _as_float_array(values, "values")
    dt = _as_float_array(dts_sec, "dts_sec")
    if r.shape != v.shape:
        raise ValueError(f"rewards {r.shape} and values {v.shape} must match")
    if dt.ndim == 2 and dt.shape != r.shape:
        raise ValueError(f"dts_sec {dt.shape} must be (T,) or match {r.shape}")
    if np.any(dt <= 0.0):
        raise ValueError("dts_sec must be strictly positive")

    T = r.shape[0]
    if T == 0:
        empty = np.zeros_like(r)
        return GaeResult(empty, empty, empty)

    done_arr = (
        np.zeros(r.shape, dtype=bool)
        if dones is None
        else np.asarray(dones, dtype=bool).reshape(r.shape)
    )

    # γ^{Δt} per transition; broadcast a (T,) dt over (T, N) rewards.
    gamma_dt = cfg.gamma_sec ** dt
    lam_dt = np.full_like(gamma_dt, cfg.lam) if cfg.per_decision_lam else (cfg.lam ** dt)
    if gamma_dt.ndim == 1 and r.ndim == 2:
        gamma_dt = gamma_dt[:, None]
        lam_dt = lam_dt[:, None]

    deltas = np.zeros_like(r)
    advantages = np.zeros_like(r)
    next_adv = np.zeros_like(r[0]) if r.ndim == 2 else np.zeros((), dtype=np.float64)
    next_value = np.full_like(r[0], float(last_value)) if r.ndim == 2 else np.array(float(last_value))

    for t in range(T - 1, -1, -1):
        alive = ~done_arr[t]
        if t == T - 1:
            bootstrap = next_value
        else:
            bootstrap = v[t + 1]
        delta = r[t] + gamma_dt[t] * np.where(alive, bootstrap, 0.0) - v[t]
        deltas[t] = delta
        advantages[t] = delta + lam_dt[t] * gamma_dt[t] * np.where(alive, next_adv, 0.0)
        next_adv = advantages[t]

    returns = advantages + v
    return GaeResult(advantages, returns, deltas)
