"""Roster representation, conditioning features, and roster-generalisation augmentation.

Report §4.2/§12: an operator must never be scored by an absolute tier. What matters is
its **conditional utility given the roster, the map and the rest of the squad**, which is why
the selected model is roster-conditioned and why evaluation is stratified by roster.

This module provides the torch-free pieces:

* `roster_summary`  — a fixed-width vector describing what a roster *can* do (role coverage by
  rarity tier), injected as a global token so the critic can compare rosters.
* `roster_dropout`  — random tier masking during training (E3).
* `leave_one_out` / `counterfactual_rosters` — the E-LOO / E4 stress suites, reusing the
  repository's counterfactual-removal idea (issue #13: 43.3 % of deployed operators are
  removable without losing the clear, so "removable" is a genuine label, not a guess).
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Sequence

import numpy as np

#: Default role vocabulary. The repository's `_classify_unit_role` output
#: (`src/ml/active_learner.py:246`) maps onto these buckets; pass your own tuple to
#: `roster_summary`/`RoleCounts` if you prefer the Korean tags.
DEFAULT_ROLES: tuple[str, ...] = (
    "vanguard",
    "guard",
    "defender",
    "medic",
    "supporter",
    "specialist",
    "caster",
)

#: Rarity tiers tracked separately (6★ / 5★ / 4★ 및 이하).
DEFAULT_TIERS: tuple[int, ...] = (6, 5, 4)


@dataclass(frozen=True)
class RosterEntry:
    """Minimal operator view needed for conditioning and augmentation."""

    char_id: str
    role: str
    rarity: int
    phase: int = 2
    level: int = 90

    def __post_init__(self) -> None:
        if not self.char_id:
            raise ValueError("char_id must be non-empty")
        if not 0 <= self.rarity <= 6:
            raise ValueError(f"rarity must be in 0..6, got {self.rarity}")
        if not 0 <= self.phase <= 2:
            raise ValueError(f"phase must be in 0..2, got {self.phase}")
        if not 1 <= self.level <= 90:
            raise ValueError(f"level must be in 1..90, got {self.level}")


@dataclass(frozen=True)
class RosterSummary:
    """Fixed-width roster descriptor; `vector` is what the model consumes."""

    roles: tuple[str, ...]
    tiers: tuple[int, ...]
    role_counts: np.ndarray       # (n_roles,)
    tier_counts: np.ndarray       # (n_tiers,)
    role_tier: np.ndarray         # (n_roles, n_tiers)
    vector: np.ndarray            # flattened, L2-normalised conditioning token

    @property
    def dim(self) -> int:
        return int(self.vector.shape[0])

    def as_list(self) -> list[float]:
        return [float(x) for x in self.vector]


def roster_summary(
    entries: Sequence[RosterEntry],
    *,
    roles: Sequence[str] = DEFAULT_ROLES,
    tiers: Sequence[int] = DEFAULT_TIERS,
) -> RosterSummary:
    """Count operators per (role, rarity tier) — the roster's conditional-utility prior."""
    if not entries:
        raise ValueError("roster is empty")
    role_list = tuple(roles)
    tier_list = tuple(tiers)
    role_index = {r: i for i, r in enumerate(role_list)}
    tier_index = {t: i for i, t in enumerate(tier_list)}

    role_counts = np.zeros(len(role_list), dtype=np.float64)
    tier_counts = np.zeros(len(tier_list), dtype=np.float64)
    role_tier = np.zeros((len(role_list), len(tier_list)), dtype=np.float64)

    for entry in entries:
        if entry.role in role_index:
            role_counts[role_index[entry.role]] += 1.0
        if entry.rarity in tier_index:
            tier_counts[tier_index[entry.rarity]] += 1.0
            if entry.role in role_index:
                role_tier[role_index[entry.role], tier_index[entry.rarity]] += 1.0

    total = float(len(entries))
    # Scale each summary statistic into [0, 1] before the L2 normalisation; an unscaled
    # `level ≈ 90` term dominated the norm and drowned the role/tier signal entirely.
    extra = np.array(
        [
            min(total, 12.0) / 12.0,
            float(np.mean([e.rarity for e in entries])) / 6.0,
            float(np.mean([e.level for e in entries])) / 90.0,
            (float(np.std([e.rarity for e in entries])) / 3.0) if len(entries) > 1 else 0.0,
        ],
        dtype=np.float64,
    )
    raw = np.concatenate(
        [role_counts / total, tier_counts / total, role_tier.reshape(-1) / total, extra]
    )
    norm = float(np.linalg.norm(raw))
    vector = raw / norm if norm > 0 else raw
    return RosterSummary(
        roles=role_list,
        tiers=tier_list,
        role_counts=role_counts,
        tier_counts=tier_counts,
        role_tier=role_tier,
        vector=vector.astype(np.float64),
    )


def roster_dropout(
    entries: Sequence[RosterEntry],
    p: float,
    *,
    seed: int = 0,
    drop_tiers: Sequence[int] = (6, 5),
    min_size: int = 1,
) -> list[RosterEntry]:
    """Drop each high-tier operator independently with probability `p` (E3).

    The point is not to punish strong operators — it is to force the policy to learn a
    competent plan for rosters that do not have them, which is the actual deployment
    distribution (report §4.4).
    """
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"p must be in [0, 1], got {p!r}")
    if p == 0.0:
        return list(entries)
    rng = random.Random(seed)
    tiers = set(drop_tiers)
    kept = [e for e in entries if not (e.rarity in tiers and rng.random() < p)]
    if len(kept) < min_size:
        # Keep the highest-rarity members so a dropout never empties the roster.
        ordered = sorted(entries, key=lambda e: (-e.rarity, e.char_id))
        kept = ordered[:min_size]
    return kept


def leave_one_out(
    entries: Sequence[RosterEntry], *, by: str = "char_id"
) -> list[tuple[str, list[RosterEntry]]]:
    """Every "remove exactly one operator" roster (E-LOO stress test)."""
    if by not in {"char_id", "role", "rarity"}:
        raise ValueError("by must be one of char_id/role/rarity")
    seen: set[object] = set()
    out: list[tuple[str, list[RosterEntry]]] = []
    for entry in entries:
        key = getattr(entry, by)
        if key in seen:
            continue
        seen.add(key)
        kept = [e for e in entries if getattr(e, by) != key]
        if kept:
            out.append((str(key), kept))
    return out


def counterfactual_rosters(
    entries: Sequence[RosterEntry], removal_sets: Sequence[Sequence[str]]
) -> list[tuple[tuple[str, ...], list[RosterEntry]]]:
    """Rosters with an explicit set of char_ids removed (E4).

    `removal_sets` should come from verified counterfactual labels (issue #13's
    "removable without losing the clear"), not from intuition.
    """
    ids = {e.char_id for e in entries}
    out: list[tuple[tuple[str, ...], list[RosterEntry]]] = []
    for removal in removal_sets:
        removal_tuple = tuple(sorted(set(removal)))
        unknown = set(removal_tuple) - ids
        if unknown:
            raise ValueError(f"removal set contains unknown char_ids: {sorted(unknown)}")
        kept = [e for e in entries if e.char_id not in set(removal_tuple)]
        if not kept:
            raise ValueError("removal would empty the roster")
        out.append((removal_tuple, kept))
    return out
