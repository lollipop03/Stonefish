"""Potential-based reward shaping for the lexicographic clear objective (report §9.3).

The simulator scores a battle with an 8-tuple (`battle_sim_models._sim_objective`):
`cleared -> stars -> -leaks -> LP -> boss_progress -> eff_kills -> -deaths -> speed`.
Turning that into a scalar reward by an arbitrary weighted sum can trade a 3★ clear away
for kills, so the scalarisation has to be explicit and auditable.

Two rules are enforced here:

1. Dense shaping is **potential-based** (Ng, Harada & Russell, ICML 1999):
   `r'(s,a,s') = gamma^{Δt} * Phi(s') - Phi(s)`. The shaped return equals the true return
   plus a telescoping boundary term, so the optimal policy is unchanged. That is what keeps
   "kill more" from ever outranking "clear".
2. The scalar weights must respect the lexicographic order — checked by
   `ShapingWeights.validate()`, which refuses weights whose secondary terms can outweigh a
   star tier.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class OutcomeState:
    """The part of a live battle state that the potential looks at."""

    killed: int = 0
    total: int = 0
    lp: int = 0
    max_lp: int = 3
    boss_progress: float = 0.0
    deaths: int = 0
    death_limit: int = 8

    def __post_init__(self) -> None:
        if self.total < 0 or self.killed < 0:
            raise ValueError("killed/total must be non-negative")
        if self.max_lp <= 0:
            raise ValueError("max_lp must be positive")
        if self.lp < 0:
            raise ValueError("lp must be non-negative")
        if self.death_limit <= 0:
            raise ValueError("death_limit must be positive")

    @property
    def kill_ratio(self) -> float:
        return float(self.killed) / float(self.total) if self.total else 0.0

    @property
    def lp_ratio(self) -> float:
        return min(1.0, max(0.0, float(self.lp) / float(self.max_lp)))

    @property
    def death_ratio(self) -> float:
        return min(1.0, max(0.0, float(self.deaths) / float(self.death_limit)))


@dataclass(frozen=True)
class ShapingWeights:
    """Potential weights. `three_star` and `cleared` must dominate every other term."""

    cleared: float = 0.40
    three_star: float = 0.40
    boss: float = 0.12
    lp: float = 0.05
    deaths: float = 0.03

    def validate(self) -> None:
        for name in ("cleared", "three_star", "boss", "lp", "deaths"):
            value = float(getattr(self, name))
            if value < 0.0:
                raise ValueError(f"weight {name} must be >= 0, got {value}")
        secondary = self.boss + self.lp + self.deaths
        if secondary >= self.cleared or secondary >= self.three_star:
            raise ValueError(
                "lexicographic weights violated: boss+lp+deaths="
                f"{secondary:.3f} must stay below both cleared={self.cleared:.3f} "
                f"and three_star={self.three_star:.3f}, otherwise kill/LP terms can "
                "outweigh preserving a 3* clear"
            )


def potential(state: OutcomeState, weights: ShapingWeights | None = None) -> float:
    """Φ(s) ∈ [0, 1]: how close the battle is to a clean 3★ finish."""
    w = weights or ShapingWeights()
    w.validate()
    clean = 1.0 if state.total > 0 and state.killed >= state.total else 0.0
    # The 3★ gate is LP-full; multiplying by lp_ratio keeps Φ continuous instead of
    # introducing a cliff at the first leak, which would make shaping non-Markov in effect.
    three_star_term = state.kill_ratio * state.lp_ratio
    return float(
        w.cleared * clean
        + w.three_star * three_star_term
        + w.boss * min(1.0, max(0.0, state.boss_progress))
        + w.lp * state.lp_ratio
        + w.deaths * (1.0 - state.death_ratio)
    )


def shaped_reward(
    prev: OutcomeState,
    nxt: OutcomeState,
    *,
    gamma_step: float,
    weights: ShapingWeights | None = None,
    done: bool = False,
) -> float:
    """Potential shaping `γ^Δt Φ(s') − Φ(s)`, with absorbing terminal Φ=0.

    Setting terminal potential to zero is required for the policy-invariance guarantee when
    terminal outcomes have different state potentials (Ng et al. 1999).
    """
    if not 0.0 < gamma_step <= 1.0:
        raise ValueError(f"gamma_step must be in (0, 1], got {gamma_step!r}")
    phi_next = 0.0 if done else potential(nxt, weights)
    return float(gamma_step * phi_next - potential(prev, weights))


def terminal_reward(cleared: bool, stars: int, *, clean_bonus: float = 15.0, clear_bonus: float = 8.0, fail_penalty: float = -10.0) -> float:
    """Episode-end reward, matching the env's `+15/+8/-10` schedule (`rl_env.rs:298-316`)."""
    if stars < 0 or stars > 3:
        raise ValueError(f"stars must be in 0..3, got {stars!r}")
    if not cleared:
        return float(fail_penalty)
    return float(clean_bonus if stars >= 3 else clear_bonus)


def episode_shaped_return(
    states: list[OutcomeState],
    *,
    gamma_sec: float,
    dts_sec: list[float],
    terminal: float,
    weights: ShapingWeights | None = None,
) -> float:
    """Helper used by tests and offline evaluation: sum of shaped rewards + terminal."""
    if len(states) < 2:
        raise ValueError("need at least two states")
    if len(dts_sec) != len(states) - 1:
        raise ValueError("dts_sec must have len(states) - 1 entries")
    total = 0.0
    discount = 1.0
    for index, dt in enumerate(dts_sec):
        gamma_step = gamma_sec ** dt
        is_terminal = index == len(dts_sec) - 1
        total += discount * shaped_reward(
            states[index],
            states[index + 1],
            gamma_step=gamma_step,
            weights=weights,
            done=is_terminal,
        )
        discount *= gamma_step
    return float(total + discount * terminal)
