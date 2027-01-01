"""Tests for roster conditioning / generalisation utilities (report §4.4, §12)."""

from __future__ import annotations

import numpy as np
import pytest

from src.ml.rcsp.roster import (
    DEFAULT_ROLES,
    DEFAULT_TIERS,
    RosterEntry,
    counterfactual_rosters,
    leave_one_out,
    roster_dropout,
    roster_summary,
)


def _roster():
    return [
        RosterEntry("c_guard6", "guard", 6),
        RosterEntry("c_guard5", "guard", 5),
        RosterEntry("c_vang4", "vanguard", 4),
        RosterEntry("c_medic6", "medic", 6),
        RosterEntry("c_caster5", "caster", 5),
        RosterEntry("c_supp4", "supporter", 4),
    ]


def test_summary_shape_and_normalisation():
    summary = roster_summary(_roster())
    expected_dim = len(DEFAULT_ROLES) + len(DEFAULT_TIERS) + len(DEFAULT_ROLES) * len(DEFAULT_TIERS) + 4
    assert summary.dim == expected_dim
    assert summary.vector.shape == (expected_dim,)
    assert float(np.linalg.norm(summary.vector)) == pytest.approx(1.0)
    assert summary.as_list() == [float(x) for x in summary.vector]


def test_summary_counts_roles_and_tiers():
    summary = roster_summary(_roster())
    role_counts = dict(zip(summary.roles, summary.role_counts))
    tier_counts = dict(zip(summary.tiers, summary.tier_counts))
    assert role_counts["guard"] == 2
    assert role_counts["medic"] == 1
    assert role_counts["defender"] == 0
    assert tier_counts[6] == 2
    assert tier_counts[5] == 2
    assert tier_counts[4] == 2
    assert summary.role_tier[summary.roles.index("guard"), summary.tiers.index(6)] == 1


def test_summary_differentiates_rosters():
    """The conditioning vector must actually separate a 6★-heavy roster from a weak one."""
    strong = roster_summary([RosterEntry(f"s{i}", "guard", 6) for i in range(4)])
    weak = roster_summary([RosterEntry(f"w{i}", "guard", 4) for i in range(4)])
    assert not np.allclose(strong.vector, weak.vector)
    assert float(np.linalg.norm(strong.vector - weak.vector)) > 0.1


def test_summary_rejects_empty_roster():
    with pytest.raises(ValueError):
        roster_summary([])


def test_roster_entry_validation():
    with pytest.raises(ValueError):
        RosterEntry("", "guard", 6)
    with pytest.raises(ValueError):
        RosterEntry("x", "guard", 7)
    with pytest.raises(ValueError):
        RosterEntry("x", "guard", 6, phase=3)
    with pytest.raises(ValueError):
        RosterEntry("x", "guard", 6, level=0)


def test_dropout_is_deterministic_and_statistically_correct():
    entries = _roster()
    a = roster_dropout(entries, 0.5, seed=3)
    b = roster_dropout(entries, 0.5, seed=3)
    assert a == b, "same seed must give the same roster"
    assert roster_dropout(entries, 0.0) == entries

    # Over seeds, ~50% of the three high-tier members survive.
    survived = 0
    total = 0
    for seed in range(400):
        kept = roster_dropout(entries, 0.5, seed=seed)
        high = [e for e in entries if e.rarity in (5, 6)]
        survived += sum(1 for e in kept if e.rarity in (5, 6))
        total += len(high)
    rate = survived / total
    assert 0.40 < rate < 0.60, f"dropout rate {rate:.3f} far from 0.5"


def test_dropout_respects_min_size_and_leaves_low_tiers():
    entries = [RosterEntry(f"h{i}", "guard", 6) for i in range(3)]
    for seed in range(50):
        kept = roster_dropout(entries, 1.0, seed=seed, min_size=2)
        assert len(kept) == 2, "min_size must be enforced"
    mixed = _roster()
    kept = roster_dropout(mixed, 1.0, seed=0)
    assert all(e.rarity <= 4 for e in kept), "only tier>=5 operators may be dropped"


def test_dropout_rejects_bad_probability():
    with pytest.raises(ValueError):
        roster_dropout(_roster(), 1.5)
    with pytest.raises(ValueError):
        roster_dropout(_roster(), -0.1)


def test_leave_one_out_covers_every_operator():
    entries = _roster()
    loo = leave_one_out(entries)
    assert len(loo) == len(entries)
    for removed_id, kept in loo:
        assert removed_id not in {e.char_id for e in kept}
        assert len(kept) == len(entries) - 1
    # Grouping by role removes every operator of that role at once.
    by_role = leave_one_out(entries, by="role")
    assert len(by_role) == len({e.role for e in entries})
    for role, kept in by_role:
        assert all(e.role != role for e in kept)


def test_leave_one_out_validates_grouping():
    with pytest.raises(ValueError):
        leave_one_out(_roster(), by="nickname")


def test_counterfactual_rosters():
    entries = _roster()
    pairs = counterfactual_rosters(entries, [["c_guard6"], ["c_guard6", "c_medic6"]])
    assert len(pairs) == 2
    removal, kept = pairs[1]
    assert removal == ("c_guard6", "c_medic6")
    assert {e.char_id for e in kept} == {e.char_id for e in entries} - set(removal)


def test_counterfactual_rosters_validation():
    entries = _roster()
    with pytest.raises(ValueError, match="unknown char_ids"):
        counterfactual_rosters(entries, [["nope"]])
    with pytest.raises(ValueError, match="empty"):
        counterfactual_rosters(entries, [[e.char_id for e in entries]])


def test_every_loo_roster_is_scoreable_by_the_summary():
    for _removed, kept in leave_one_out(_roster()):
        summary = roster_summary(kept)
        assert summary.vector.shape[0] == roster_summary(_roster()).vector.shape[0]
