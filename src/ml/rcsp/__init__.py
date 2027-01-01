"""RCSP core helpers (torch-free).

* `semi_mdp` — per-second discounting + GAE for event-driven (variable Δt) decisions
* `reward`   — potential-based shaping Φ(s) with lexicographic-safe weights
* `stats`    — paired evaluation (exact McNemar, bootstrap CI)
"""

from __future__ import annotations

from .reward import OutcomeState, ShapingWeights, potential, shaped_reward, terminal_reward
from .semi_mdp import (
    SemiMdpConfig,
    discounted_gae,
    effective_horizon_sec,
    sec_discount,
)
from .stats import bootstrap_ci, mcnemar_exact, paired_binary

__all__ = [
    "OutcomeState",
    "SemiMdpConfig",
    "ShapingWeights",
    "bootstrap_ci",
    "discounted_gae",
    "effective_horizon_sec",
    "mcnemar_exact",
    "paired_binary",
    "potential",
    "sec_discount",
    "shaped_reward",
    "terminal_reward",
]
