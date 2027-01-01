"""Paired evaluation statistics for policy comparisons on the same records.

Report §13.1: every claim has to be a **paired** comparison on identical episodes, reported
together with the number of discordant pairs. Two policies that clear 7 % vs 5 % of 300
records are not different if they disagree on one record each — that is exactly what the
`McNemar` test below showed for the v2 placement stack vs `main` (1 vs 1, p = 1.0).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np


def mcnemar_exact(a_only: int, b_only: int) -> float:
    """Exact two-sided McNemar p-value from discordant pair counts."""
    if a_only < 0 or b_only < 0:
        raise ValueError("discordant counts must be non-negative")
    n = a_only + b_only
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(a_only, b_only) + 1)) / (2 ** n)
    return float(min(1.0, 2.0 * tail))


@dataclass(frozen=True)
class PairedResult:
    """Outcome of a paired binary comparison over the same episodes."""

    label_a: str
    label_b: str
    metric: str
    n_paired: int
    a_only: int
    b_only: int
    both: int
    neither: int
    rate_a: float
    rate_b: float
    p_value: float
    delta: float

    @property
    def ci_label(self) -> str:
        return f"{self.label_a} - {self.label_b}"


def paired_binary(
    outcomes_a: Mapping[str, bool],
    outcomes_b: Mapping[str, bool],
    *,
    label_a: str = "a",
    label_b: str = "b",
    metric: str = "cleared",
) -> PairedResult:
    """Exact McNemar over episodes present in both mappings.

    Keys must be episode ids (record id + stage); episodes scored by only one policy are
    dropped rather than imputed, and the drop is visible in `n_paired`.
    """
    keys = sorted(set(outcomes_a) & set(outcomes_b))
    if not keys:
        raise ValueError("no overlapping episodes between the two outcome sets")
    a_only = b_only = both = neither = 0
    for key in keys:
        a = bool(outcomes_a[key])
        b = bool(outcomes_b[key])
        if a and b:
            both += 1
        elif a:
            a_only += 1
        elif b:
            b_only += 1
        else:
            neither += 1
    n = len(keys)
    rate_a = (a_only + both) / n
    rate_b = (b_only + both) / n
    return PairedResult(
        label_a=label_a,
        label_b=label_b,
        metric=metric,
        n_paired=n,
        a_only=a_only,
        b_only=b_only,
        both=both,
        neither=neither,
        rate_a=rate_a,
        rate_b=rate_b,
        p_value=mcnemar_exact(a_only, b_only),
        delta=rate_a - rate_b,
    )


def bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    *,
    statistic: str = "mean",
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean (or median) of `values`."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("values is empty")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    reducer = np.mean if statistic == "mean" else np.median
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, arr.size, size=(n_boot, arr.size))
    stats = reducer(arr[draws], axis=1)
    lo, hi = np.quantile(stats, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(lo), float(hi)


def paired_bootstrap_delta(
    outcomes_a: Mapping[str, bool],
    outcomes_b: Mapping[str, bool],
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Bootstrap CI of the paired rate difference (resampling episodes, not outcomes)."""
    keys = sorted(set(outcomes_a) & set(outcomes_b))
    if not keys:
        raise ValueError("no overlapping episodes")
    a = np.array([1.0 if outcomes_a[k] else 0.0 for k in keys])
    b = np.array([1.0 if outcomes_b[k] else 0.0 for k in keys])
    diffs = a - b
    return bootstrap_ci(diffs, n_boot=n_boot, alpha=alpha, seed=seed)


def stratified_rates(
    outcomes: Mapping[str, bool], groups: Mapping[str, str]
) -> dict[str, dict[str, float]]:
    """Rate per stratum (e.g. roster bucket, stage chapter) with counts."""
    per: dict[str, list[bool]] = {}
    for key, value in outcomes.items():
        group = groups.get(key, "unknown")
        per.setdefault(group, []).append(bool(value))
    return {
        group: {"n": len(values), "rate": float(sum(values)) / len(values)}
        for group, values in sorted(per.items())
    }


def format_paired(result: PairedResult) -> str:
    """One-line report used by the tools; keeps n and discordance next to the p-value."""
    return (
        f"{result.metric}: {result.label_a}={result.rate_a:.3f} vs {result.label_b}={result.rate_b:.3f} "
        f"(n={result.n_paired}, a_only={result.a_only}, b_only={result.b_only}, "
        f"both={result.both}, p={result.p_value:.4f})"
    )
