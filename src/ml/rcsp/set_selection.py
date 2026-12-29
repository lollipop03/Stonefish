"""Critic-guided squad selection: greedy + k-exchange over a set-value function.

Report §3.3: choosing 12 of ~300 owned operators is `C(300,12) ≈ 8.9e20`, so the design
cannot be "train a ranker and take the top 12" (that is a per-operator score, and it loses the
synergy/coverage terms). Instead this module treats selection as a search over a **set value
function** `V(S)` — in practice the placement/execution critic, or in the null hypothesis the
simulator itself — with:

* permutation-invariant scoring: `value_fn` is always called with a **canonically sorted**
  tuple, so candidate order can never leak into the score, and a memo key is stable;
* greedy seeding, then 1-swap (k-exchange) local search until no improvement;
* hard constraints: cardinality, required members, excluded members.

Everything here is deterministic given a seed, so an experiment is reproducible.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping, Sequence

Squad = tuple[str, ...]
ValueFn = Callable[[Squad], float]


def canonical(ids: Iterable[str]) -> Squad:
    """Canonical (sorted) representation used for both memo keys and value calls."""
    return tuple(sorted(dict.fromkeys(ids)))


@dataclass
class ValueCache:
    """Memoises `value_fn` on canonical sets and counts real evaluations."""

    value_fn: ValueFn
    _memo: dict[Squad, float] = field(default_factory=dict)
    calls: int = 0
    hits: int = 0

    def __call__(self, ids: Iterable[str]) -> float:
        key = canonical(ids)
        if key in self._memo:
            self.hits += 1
            return self._memo[key]
        self.calls += 1
        value = float(self.value_fn(key))
        if value != value:  # NaN guard: a broken critic must not silently win a swap
            raise ValueError(f"value_fn returned NaN for {key!r}")
        self._memo[key] = value
        return value

    def best_seen(self) -> tuple[Squad, float] | None:
        if not self._memo:
            return None
        key = max(self._memo, key=lambda k: (self._memo[k], k))
        return key, self._memo[key]


@dataclass(frozen=True)
class SelectionConfig:
    cardinality: int = 12
    required: tuple[str, ...] = ()
    excluded: tuple[str, ...] = ()
    max_rounds: int = 32
    restarts: int = 1
    seed: int = 0
    tol: float = 0.0

    def __post_init__(self) -> None:
        if self.cardinality <= 0:
            raise ValueError("cardinality must be positive")
        if len(set(self.required)) > self.cardinality:
            raise ValueError("required members exceed cardinality")
        overlap = set(self.required) & set(self.excluded)
        if overlap:
            raise ValueError(f"members both required and excluded: {sorted(overlap)}")


@dataclass(frozen=True)
class SelectionResult:
    selected: Squad
    score: float
    evaluations: int
    cache_hits: int
    rounds: int
    trace: tuple[dict[str, object], ...] = ()

    def summary(self) -> dict[str, object]:
        return {
            "selected": list(self.selected),
            "score": round(self.score, 6),
            "evaluations": self.evaluations,
            "cache_hits": self.cache_hits,
            "rounds": self.rounds,
        }


def _eligible_pool(candidates: Sequence[str], cfg: SelectionConfig) -> list[str]:
    pool = sorted({c for c in candidates} - set(cfg.excluded))
    missing = set(cfg.required) - set(pool)
    if missing:
        raise ValueError(f"required members not in candidate pool: {sorted(missing)}")
    if len(pool) < cfg.cardinality:
        raise ValueError(
            f"pool of {len(pool)} is smaller than cardinality {cfg.cardinality}"
        )
    return pool


def greedy_select(cache: ValueCache, pool: Sequence[str], cfg: SelectionConfig) -> Squad:
    """Add the member that most increases V(S) until `cardinality` is reached."""
    chosen: list[str] = list(cfg.required)
    remaining = [c for c in pool if c not in set(chosen)]
    while len(chosen) < cfg.cardinality:
        # Ties fall back to the id so the result never depends on input order.
        best = max(remaining, key=lambda c: (cache([*chosen, c]), c))
        chosen.append(best)
        remaining.remove(best)
    return canonical(chosen)


def swap_search(
    cache: ValueCache,
    selection: Sequence[str],
    pool: Sequence[str],
    cfg: SelectionConfig,
    *,
    trace: list[dict[str, object]] | None = None,
) -> tuple[Squad, int]:
    """Best-improvement 1-swap local search; returns (selection, rounds_used)."""
    current = canonical(selection)
    frozen = set(cfg.required)
    current_value = cache(current)
    rounds = 0
    for _ in range(cfg.max_rounds):
        rounds += 1
        inside = [c for c in current if c not in frozen]
        outside = [c for c in pool if c not in set(current)]
        if not inside or not outside:
            break
        best_value = current_value
        best_swap: tuple[str, str] | None = None
        for out in inside:
            for inc in outside:
                trial = canonical([c for c in current if c != out] + [inc])
                value = cache(trial)
                if value > best_value + cfg.tol:
                    best_value = value
                    best_swap = (out, inc)
        if best_swap is None:
            break
        out, inc = best_swap
        current = canonical([c for c in current if c != out] + [inc])
        current_value = best_value
        if trace is not None:
            trace.append({"round": rounds, "out": out, "in": inc, "score": current_value})
    return current, rounds


def select_squad(
    value_fn: ValueFn | ValueCache,
    candidates: Sequence[str],
    config: SelectionConfig | None = None,
) -> SelectionResult:
    """Greedy seed + swap refinement over a set value function.

    With ``config.restarts > 1`` the search also tries random seeds (same budget per
    restart) and keeps the best — useful when `V` is non-submodular, which squad synergy is.
    """
    cfg = config or SelectionConfig()
    pool = _eligible_pool(candidates, cfg)
    cache = value_fn if isinstance(value_fn, ValueCache) else ValueCache(value_fn)
    calls_before = cache.calls
    hits_before = cache.hits

    trace: list[dict[str, object]] = []
    best_selection = swap_search(cache, greedy_select(cache, pool, cfg), pool, cfg, trace=trace)[0]
    best_score = cache(best_selection)

    if cfg.restarts > 1:
        rng = random.Random(cfg.seed)
        for _ in range(cfg.restarts - 1):
            seed_members = list(cfg.required)
            free = [c for c in pool if c not in set(seed_members)]
            rng.shuffle(free)
            seed_members += free[: cfg.cardinality - len(seed_members)]
            candidate, _ = swap_search(cache, seed_members, pool, cfg, trace=None)
            score = cache(candidate)
            if score > best_score:
                best_selection, best_score = candidate, score

    rounds = int(trace[-1]["round"]) if trace else 0
    return SelectionResult(
        selected=best_selection,
        score=float(best_score),
        evaluations=cache.calls - calls_before,
        cache_hits=cache.hits - hits_before,
        rounds=rounds,
        trace=tuple(trace),
    )


def squad_size_from_roster(
    roster: Sequence[str], *, max_size: int = 12, min_size: int = 1
) -> int:
    """Deployable squad size for a roster (12 for real stages, fewer for tiny rosters)."""
    return max(min_size, min(max_size, len(set(roster))))


def top_k_by_per_operator_score(
    scores: Mapping[str, float], k: int
) -> Squad:
    """Baseline used as the null hypothesis in E7: pick by individual score only.

    Kept here so experiments compare against it explicitly rather than implicitly.
    """
    ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return canonical(name for name, _ in ordered[:k])
