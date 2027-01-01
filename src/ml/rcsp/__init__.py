"""RCSP core (Roster-Conditioned Semi-MDP Policy) — first slice.

Implements the torch-free half of the design in `auto-clear-agent-design.md`:

* `semi_mdp`  — per-second discounting + GAE for event-driven (variable Δt) decisions (§8.3, §11)
* `reward`    — potential-based shaping Φ(s) with lexicographic-safe weights (§9.3)
* `set_selection` — permutation-invariant squad selection by critic-guided greedy + k-exchange (§3.3, §4.3)
* `roster`    — roster-conditioned summary features, dropout / leave-one-out augmentation (§12)
* `stats`     — paired evaluation (exact McNemar, bootstrap CI) (§13.1)

Deliberately no torch import here: these pieces are the parts that must be provably
correct and cheap to test. The torch side (Set Transformer encoder, tile pointer) plugs into
`set_selection.value_fn` and `reward.potential` as callables.
"""

from __future__ import annotations

from .reward import OutcomeState, ShapingWeights, potential, shaped_reward, terminal_reward
from .roster import (
    DEFAULT_ROLES,
    RosterEntry,
    RosterSummary,
    counterfactual_rosters,
    leave_one_out,
    roster_dropout,
    roster_summary,
)
from .semi_mdp import (
    SemiMdpConfig,
    discounted_gae,
    effective_horizon_sec,
    sec_discount,
)
from .set_selection import (
    SelectionConfig,
    SelectionResult,
    ValueCache,
    greedy_select,
    select_squad,
    squad_size_from_roster,
    swap_search,
    top_k_by_per_operator_score,
)
from .stats import bootstrap_ci, mcnemar_exact, paired_binary

__all__ = [
    "DEFAULT_ROLES",
    "OutcomeState",
    "RosterEntry",
    "RosterSummary",
    "SelectionConfig",
    "SelectionResult",
    "SemiMdpConfig",
    "ShapingWeights",
    "ValueCache",
    "bootstrap_ci",
    "counterfactual_rosters",
    "discounted_gae",
    "effective_horizon_sec",
    "greedy_select",
    "leave_one_out",
    "mcnemar_exact",
    "paired_binary",
    "potential",
    "roster_dropout",
    "roster_summary",
    "sec_discount",
    "select_squad",
    "shaped_reward",
    "squad_size_from_roster",
    "top_k_by_per_operator_score",
    "swap_search",
    "terminal_reward",
]
