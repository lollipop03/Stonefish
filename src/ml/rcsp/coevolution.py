"""Track 1+2 K=12 Co-Evolution: Map-Union+Noise Pool, Dynamic Auto-Ban, GA+Critic Selection, and KL-PPO.

All episodes use upstream-identical operator progression (`UserRoster(default_max_level=True)`:
max phase/level, M3/Lv7 skills, 100% trust, Pot 0, Module 0) and fixed squad size K=12
(or max legal unique operators when a tiny stage has fewer than 12 legal ops).
"""

from __future__ import annotations

import copy
import math
import random
from bisect import bisect_right
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import torch
import torch.nn.functional as F

from src.core.roster import UserRoster
from src.ml.active_learner import _classify_unit_role
from src.ml.rcsp.bc_rest_em import _critic_parameters, _get_loadout, _initial_hints, _k3_kl
from src.ml.rcsp.rl_v2 import (
    V2Config,
    _collate_tile_aware_batch,
    collect_rollout,
    gae_per_env,
    transitions_to_arrays,
)
from src.ml.rcsp.tile_observation import (
    GRID_H,
    GRID_W,
    MAX_TILE_TOKENS,
    ROLE_TO_IDX,
    TileAwareObservationBuilder,
)
from src.ml.rl_model import (
    ENEMY_DIM,
    META_DIM,
    TILE_DIM,
    UNIT_DIM,
    UNIT_STATIC_DIM,
    TacticalTransformer,
)
from src.ml.rl_train import NUM_ENEMY_SPECS
from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.native_rl_env import NativeTacticalEnv
from src.sim.stage import StageRepository

ALL_PROFESSIONS: tuple[str, ...] = (
    "PIONEER",
    "TANK",
    "WARRIOR",
    "MEDIC",
    "SNIPER",
    "CASTER",
    "SPECIAL",
    "SUPPORT",
)
SquadKey = tuple[tuple[str, int], ...]


def _canonical_squad(squad: Sequence[tuple[str, int]]) -> SquadKey:
    return tuple(sorted((str(c), int(s)) for c, s in squad))


def _squad_to_dicts(
    squad: Sequence[tuple[str, int]],
    eng: LoadoutSimilarityEngine,
    *,
    shuffle_rng: random.Random | None = None,
) -> list[dict[str, Any]]:
    items = list(squad)
    if shuffle_rng is not None:
        shuffle_rng.shuffle(items)
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for cid, slot in items:
        if cid in seen:
            continue
        lo = _get_loadout(eng, cid, int(slot))
        if lo is None:
            continue
        seen.add(cid)
        out.append(
            {
                "char_id": cid,
                "skill_slot": int(lo.skill_slot),
                "phase": int(lo.operator.max_phase),
                "level": int(lo.operator.max_level),
            }
        )
    return out


def _roc_auc(labels: Sequence[float], scores: Sequence[float]) -> float:
    pairs = [(float(s), float(y)) for s, y in zip(scores, labels)]
    n_pos = sum(1 for _, y in pairs if y >= 0.5)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    pairs.sort(key=lambda x: x[0])
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i + 1
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        for k in range(i, j):
            if pairs[k][1] >= 0.5:
                rank_sum += avg_rank
        i = j
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _brier(labels: Sequence[float], probs: Sequence[float]) -> float:
    if not labels:
        return 0.0
    return sum((float(p) - float(y)) ** 2 for y, p in zip(labels, probs)) / len(labels)


@dataclass
class CoevolutionConfig:
    """Hyperparameters for Track 1+2 K=12 co-evolution."""

    squad_size: int = 12
    pool_size: int = 28
    human_pool_cap: int = 14
    ga_candidates: int = 24
    elite_cap: int = 6
    updates: int = 120
    envs: int = 16
    exploit_envs: int = 8
    explore_envs: int = 4
    negative_envs: int = 4
    steps_per_env: int = 160
    max_units: int = 24
    dt: float = 0.20
    ticks_per_step: int = 1
    max_ticks: int = 300
    lr: float = 6e-5
    lr_end_ratio: float = 0.20
    critic_t0_lr: float = 1e-4
    critic_t0_steps: int = 2
    critic_t0_batch: int = 64
    critic_buffer_size: int = 2048
    ppo_epochs: int = 3
    minibatch: int = 128
    clip: float = 0.15
    kl_coef: float = 0.10
    kl_floor: float = 0.02
    target_kl: float = 0.15
    entropy_coef: float = 0.012
    entropy_end_coef: float = 0.004
    star3_bonus: float = 0.60
    leak_terminal_penalty: float = 0.25
    star_budget_bonus: float = 0.20  # medium efficiency bonus on 3* clears
    alpha_star: float = 0.08  # medium Track-1 selection penalty on star_sum / 72
    ga_star_penalty: float = 0.015  # medium GA elite fitness tie-breaker per star
    ban_threshold: float = 0.14
    unban_ratio: float = 0.70
    ban_window: int = 250
    min_unbanned_pool: int = 18
    seed: int = 42


class DynamicOpBanTracker:
    """Rolling overused-operator auto-ban with hysteresis so no op monopolizes GA/PPO."""

    def __init__(
        self,
        *,
        ban_threshold: float = 0.14,
        unban_ratio: float = 0.70,
        window: int = 250,
        initial_banned: Sequence[str] = (),
    ) -> None:
        self.ban_threshold = float(ban_threshold)
        self.unban_threshold = float(ban_threshold) * float(unban_ratio)
        self.window = max(20, int(window))
        self._history: deque[frozenset[str]] = deque(maxlen=self.window)
        self._counts: Counter[str] = Counter()
        self._banned: set[str] = set(initial_banned)

    def seed_from_unions(self, stage_unions: dict[str, list[tuple[str, int]]]) -> None:
        """Warm-start rolling ban set from human union dominance across stages."""
        if not stage_unions:
            return
        n_st = len(stage_unions)
        cnt: Counter[str] = Counter()
        for items in stage_unions.values():
            for cid in {c for c, _ in items}:
                cnt[cid] += 1
        for cid, c in cnt.items():
            if c / n_st >= max(0.35, self.ban_threshold * 2.5):
                self._banned.add(cid)

    def record_squad(self, squad: Sequence[tuple[str, int]]) -> None:
        chars = frozenset(str(c) for c, _ in squad)
        if len(self._history) == self.window:
            old = self._history.popleft()
            for cid in old:
                self._counts[cid] -= 1
                if self._counts[cid] <= 0:
                    del self._counts[cid]
        self._history.append(chars)
        for cid in chars:
            self._counts[cid] += 1

    def refresh_bans(self) -> frozenset[str]:
        n = len(self._history)
        if n < 24:
            return frozenset(self._banned)
        for cid, cnt in list(self._counts.items()):
            freq = cnt / n
            if freq >= self.ban_threshold:
                self._banned.add(cid)
        for cid in list(self._banned):
            freq = self._counts.get(cid, 0) / n
            if freq < self.unban_threshold:
                self._banned.discard(cid)
        return frozenset(self._banned)

    @property
    def banned_ops(self) -> frozenset[str]:
        return frozenset(self._banned)

    def frequency(self, char_id: str) -> float:
        n = len(self._history)
        return (self._counts.get(char_id, 0) / n) if n > 0 else 0.0

    def top_ops(self, k: int = 10) -> list[tuple[str, float]]:
        n = max(1, len(self._history))
        return [(cid, round(cnt / n, 3)) for cid, cnt in self._counts.most_common(k)]


@dataclass
class _LoadoutMeta:
    char_id: str
    skill_slot: int
    rarity: int
    profession: str
    is_ranged: bool
    is_high_ground_melee: bool
    is_heal: bool
    is_manual: bool
    cost: float
    unit_static: torch.Tensor  # (UNIT_STATIC_DIM,)


@dataclass
class _StageT0Ctx:
    stage_id: str
    rows: int
    cols: int
    initial_cost: float
    n_tactical: int
    has_melee: bool
    has_ranged: bool
    tiles_t0: torch.Tensor  # (MAX_TILE_TOKENS, TILE_DIM)
    tile_valid: torch.Tensor  # (MAX_TILE_TOKENS,) bool


class StageT0CriticCache:
    """Fast batched `t=0` encoder inputs matching `NativeTacticalEnv` + `TileAwareObservationBuilder`."""

    def __init__(self, eng: LoadoutSimilarityEngine, *, max_units: int = 24, tile_packing: str = "fixed192") -> None:
        self.eng = eng
        self.max_units = int(max_units)
        self.tile_packing = str(tile_packing)
        self._loadouts: dict[tuple[str, int], _LoadoutMeta] = {}
        self._by_prof: dict[str, list[tuple[str, int]]] = defaultdict(list)
        self._stages: dict[str, _StageT0Ctx] = {}
        self._index_catalog()

    def _index_catalog(self) -> None:
        for lo in self.eng.bundle.loadouts:
            cid = str(lo.operator.char_id)
            slot = int(lo.skill_slot)
            key = (cid, slot)
            if key in self._loadouts:
                continue
            feat = lo.features
            role = str(_classify_unit_role(lo))
            vec = torch.zeros((UNIT_STATIC_DIM,), dtype=torch.float32)
            role_idx = ROLE_TO_IDX.get(role)
            if role_idx is not None:
                vec[role_idx] = 1.0
            is_ranged = float(feat.get("is_ranged", 0.0)) >= 0.5
            vec[7] = float(not is_ranged)
            vec[8] = float(is_ranged)
            vec[9] = float(feat.get("active_is_heal", 0.0))
            vec[10] = float(feat.get("high_ground_melee", 0.0))
            vec[11] = float(feat.get("cap_shift", 0.0))
            vec[12] = float(feat.get("active_block", 0.0) >= 3.0)
            vec[13] = float(feat.get("has_combat_summon", 0.0))
            vec[14] = min(1.5, float(feat.get("cost", 0.0)) / 40.0)
            vec[15] = float(feat.get("cap_dp_gen", 0.0))
            vec[16] = min(1.5, float(feat.get("active_block", 0.0)) / 4.0)
            vec[17] = min(1.5, float(feat.get("active_range_tiles", 0.0)) / 16.0)
            vec[18] = min(1.5, max(0.0, float(feat.get("range_expansion", 0.0)) / 12.0))
            vec[19] = min(2.0, float(feat.get("combined_cycle_dps", 0.0)) / 2500.0)
            vec[20] = float(feat.get("is_infinite", 0.0))
            vec[21] = float(feat.get("is_manual", 0.0))
            vec[22] = min(1.5, float(feat.get("sp_cost", 0.0)) / 100.0)
            vec[23] = min(1.5, float(feat.get("dp_refund_ratio", 0.0)))
            prof = str(getattr(lo.operator, "profession", "") or "WARRIOR").upper()
            meta = _LoadoutMeta(
                char_id=cid,
                skill_slot=slot,
                rarity=int(getattr(lo.operator, "rarity", 4)),
                profession=prof,
                is_ranged=is_ranged,
                is_high_ground_melee=float(feat.get("high_ground_melee", 0.0)) >= 0.5,
                is_heal=(role == "힐러" or float(feat.get("active_is_heal", 0.0)) >= 0.5),
                is_manual=float(feat.get("is_manual", 0.0)) >= 0.5,
                cost=float(getattr(lo.operator, "cost", feat.get("cost", 12.0))),
                unit_static=vec,
            )
            self._loadouts[key] = meta
            self._by_prof[prof].append(key)

    def get_meta(self, key: tuple[str, int]) -> _LoadoutMeta | None:
        return self._loadouts.get((str(key[0]), int(key[1])))

    def star_sum(self, squad: Sequence[tuple[str, int]]) -> int:
        tot = 0
        for k in squad:
            m = self.get_meta(k)
            tot += m.rarity if m is not None else 4
        return tot

    def get_stage_ctx(self, stage: Any, level_json: dict[str, Any] | None) -> _StageT0Ctx:
        sid = str(stage.stage_id)
        if sid in self._stages:
            return self._stages[sid]
        b = TileAwareObservationBuilder(
            stage, [], max_units=self.max_units, level_json=level_json, tile_packing=self.tile_packing
        )
        tiles_t0 = b.tiles_static.clone()
        if b._spawn_times:
            lo = bisect_right(b._spawn_times, 0.0)
            hi = bisect_right(b._spawn_times, 15.0)
            for st, w, cells in b._upcoming_spawns[lo:hi]:
                decay = max(0.0, 1.0 - st / 15.0)
                inc = 0.25 * w * decay
                for pidx in cells:
                    tiles_t0[pidx, 15] = min(1.0, float(tiles_t0[pidx, 15]) + inc)
        has_melee = any(
            str(getattr(cell, "buildable_type", "NONE")) in ("MELEE", "ALL")
            for row in stage.tile_grid
            for cell in row
        )
        has_ranged = any(
            str(getattr(cell, "buildable_type", "NONE")) in ("RANGED", "ALL")
            for row in stage.tile_grid
            for cell in row
        )
        ctx = _StageT0Ctx(
            stage_id=sid,
            rows=b.rows,
            cols=b.cols,
            initial_cost=float(getattr(stage, "initial_cost", 10)),
            n_tactical=len(b.map_ctx.tactical_tiles),
            has_melee=has_melee,
            has_ranged=has_ranged,
            tiles_t0=tiles_t0,
            tile_valid=b.tile_valid.clone(),
        )
        self._stages[sid] = ctx
        return ctx

    def is_legal_on_stage(self, key: tuple[str, int], ctx: _StageT0Ctx) -> bool:
        m = self.get_meta(key)
        if m is None:
            return False
        if m.is_ranged:
            return ctx.has_ranged
        if m.is_high_ground_melee:
            return ctx.has_melee or ctx.has_ranged
        return ctx.has_melee

    def build_t0_batch(
        self,
        items: Sequence[tuple[_StageT0Ctx, Sequence[tuple[str, int]]]],
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        bsz = len(items)
        max_nt = max((int(ctx.tiles_t0.shape[0]) for ctx, _ in items), default=MAX_TILE_TOKENS)
        meta = torch.zeros((bsz, META_DIM), dtype=torch.float32)
        tiles = torch.zeros((bsz, max_nt, TILE_DIM), dtype=torch.float32)
        tile_valid = torch.zeros((bsz, max_nt), dtype=torch.bool)
        units = torch.zeros((bsz, self.max_units, UNIT_DIM), dtype=torch.float32)
        unit_valid = torch.zeros((bsz, self.max_units), dtype=torch.bool)
        enemies = torch.zeros((bsz, NUM_ENEMY_SPECS, ENEMY_DIM), dtype=torch.float32)
        enemy_valid = torch.zeros((bsz, NUM_ENEMY_SPECS), dtype=torch.bool)

        dyn = UNIT_STATIC_DIM
        for bi, (ctx, squad) in enumerate(items):
            k = min(len(squad), self.max_units)
            meta[bi, 1] = ctx.initial_cost / 99.0
            meta[bi, 2] = 1.0  # full LP ratio at t=0
            meta[bi, 8] = ctx.rows / GRID_H
            meta[bi, 9] = ctx.cols / GRID_W
            meta[bi, 10] = min(1.0, ctx.n_tactical / MAX_TILE_TOKENS)
            meta[bi, 11] = min(1.0, k / max(1, self.max_units))
            nt_i = int(ctx.tiles_t0.shape[0])
            tiles[bi, :nt_i] = ctx.tiles_t0
            tile_valid[bi, :nt_i] = ctx.tile_valid
            for u in range(k):
                m = self.get_meta(squad[u])
                if m is None:
                    continue
                unit_valid[bi, u] = True
                units[bi, u, :UNIT_STATIC_DIM] = m.unit_static
                units[bi, u, dyn + 0] = float(m.cost <= ctx.initial_cost)
                units[bi, u, dyn + 5] = m.cost / 40.0
        return {
            "meta": meta.to(device),
            "tiles": tiles.to(device),
            "tile_valid": tile_valid.to(device),
            "units": units.to(device),
            "unit_valid": unit_valid.to(device),
            "enemies": enemies.to(device),
            "enemy_valid": enemy_valid.to(device),
        }

    @torch.inference_mode()
    def score_candidates_t0(
        self,
        model: TacticalTransformer,
        ctx: _StageT0Ctx,
        squads: Sequence[Sequence[tuple[str, int]]],
        device: torch.device,
        *,
        alpha_star: float = 0.08,
    ) -> list[dict[str, float]]:
        if not squads:
            return []
        was_train = model.training
        model.eval()
        try:
            batch = self.build_t0_batch([(ctx, sq) for sq in squads], device)
            _hc, _ht, _hu, _ctx, val, s3_logit = model.encode(
                batch["meta"],
                batch["tiles"],
                batch["tile_valid"],
                batch["units"],
                batch["unit_valid"],
                batch["enemies"],
                batch["enemy_valid"],
            )
            probs = torch.sigmoid(s3_logit).detach().cpu().tolist()
            vals = val.detach().cpu().tolist()
        finally:
            if was_train:
                model.train()
        out: list[dict[str, float]] = []
        for sq, p, v in zip(squads, probs, vals):
            ss = self.star_sum(sq)
            out.append(
                {
                    "star3_prob": float(p),
                    "value": float(v),
                    "star_sum": float(ss),
                    "score": float(p) - float(alpha_star) * (ss / 72.0),
                }
            )
        return out


class StagePoolBuilder:
    """Build per-stage restricted pools combining HumanUnion(stage) + diverse noise ops."""

    def __init__(
        self,
        critic_cache: StageT0CriticCache,
        human_unions: dict[str, list[tuple[str, int]]],
        *,
        human_pool_cap: int = 14,
        pool_size: int = 28,
        min_unbanned_pool: int = 18,
    ) -> None:
        self.cache = critic_cache
        self.human_unions = human_unions
        self.human_pool_cap = int(human_pool_cap)
        self.pool_size = int(pool_size)
        self.min_unbanned_pool = int(min_unbanned_pool)
        self._legal_by_stage_prof: dict[str, dict[str, list[tuple[str, int]]]] = {}

    def _stage_prof_catalog(self, ctx: _StageT0Ctx) -> dict[str, list[tuple[str, int]]]:
        if ctx.stage_id in self._legal_by_stage_prof:
            return self._legal_by_stage_prof[ctx.stage_id]
        by_p: dict[str, list[tuple[str, int]]] = {}
        for prof in ALL_PROFESSIONS:
            by_p[prof] = [k for k in self.cache._by_prof.get(prof, []) if self.cache.is_legal_on_stage(k, ctx)]
        self._legal_by_stage_prof[ctx.stage_id] = by_p
        return by_p

    def sample_restricted_pool(
        self,
        ctx: _StageT0Ctx,
        banned_ops: frozenset[str],
        rng: random.Random,
        *,
        pool_size: int | None = None,
        ban_tracker: DynamicOpBanTracker | None = None,
    ) -> list[tuple[str, int]]:
        target = int(pool_size or self.pool_size)
        by_p = self._stage_prof_catalog(ctx)
        all_legal = [k for lst in by_p.values() for k in lst]

        eff_banned = set(banned_ops)
        unbanned_chars = {c for c, _ in all_legal if c not in eff_banned}
        if len(unbanned_chars) < self.min_unbanned_pool and eff_banned:
            # Release least-frequent banned ops until pool safety floor is met.
            ranked_banned = sorted(
                eff_banned,
                key=lambda c: ban_tracker.frequency(c) if ban_tracker is not None else 0.0,
            )
            for c in ranked_banned:
                eff_banned.discard(c)
                if len({ch for ch, _ in all_legal if ch not in eff_banned}) >= self.min_unbanned_pool:
                    break

        pool: list[tuple[str, int]] = []
        used_chars: set[str] = set()

        # 1) HumanUnion(stage) unbanned loadouts (capped at human_pool_cap)
        hu = [
            (str(c), int(s))
            for c, s in self.human_unions.get(ctx.stage_id, [])
            if str(c) not in eff_banned and self.cache.is_legal_on_stage((str(c), int(s)), ctx)
        ]
        rng.shuffle(hu)
        for cid, slot in hu:
            if len(pool) >= self.human_pool_cap or len(pool) >= target:
                break
            if cid in used_chars:
                continue
            used_chars.add(cid)
            pool.append((cid, slot))

        # 2) Role-stratified noise loadouts across all 8 professions (ensuring SPECIAL/SUPPORT/MANUAL!)
        prof_order = list(ALL_PROFESSIONS)
        rng.shuffle(prof_order)
        round_guard = 0
        while len(pool) < target and round_guard < 8:
            round_guard += 1
            progressed = False
            for prof in prof_order:
                if len(pool) >= target:
                    break
                cands = [k for k in by_p.get(prof, []) if k[0] not in used_chars and k[0] not in eff_banned]
                if not cands:
                    continue
                # Slight preference (60%) for MANUAL skills when sampling noise so policy masters MANUAL kits
                manuals = [k for k in cands if (m := self.cache.get_meta(k)) is not None and m.is_manual]
                if manuals and rng.random() < 0.60:
                    pick = rng.choice(manuals)
                else:
                    pick = rng.choice(cands)
                used_chars.add(pick[0])
                pool.append(pick)
                progressed = True
            if not progressed:
                break

        # 3) Fallback fill from any legal unbanned loadouts if still short
        if len(pool) < target:
            rest = [k for k in all_legal if k[0] not in used_chars and k[0] not in eff_banned]
            rng.shuffle(rest)
            for k in rest:
                if len(pool) >= target:
                    break
                if k[0] in used_chars:
                    continue
                used_chars.add(k[0])
                pool.append(k)
        return pool


@dataclass
class _EliteEntry:
    squad: SquadKey
    cleared: bool
    stars: int
    leaks: int
    star_sum: int
    fitness: float


class EvolutionarySquadArchive:
    """Per-stage GA elite archive + crossover, mutation, and negative squad generator."""

    def __init__(
        self,
        critic_cache: StageT0CriticCache,
        *,
        squad_size: int = 12,
        elite_cap: int = 6,
        ga_star_penalty: float = 0.015,
    ) -> None:
        self.cache = critic_cache
        self.squad_size = int(squad_size)
        self.elite_cap = int(elite_cap)
        self.ga_star_penalty = float(ga_star_penalty)
        self.elites: dict[str, list[_EliteEntry]] = defaultdict(list)

    def compute_fitness(
        self,
        stage_id: str,
        squad: SquadKey,
        *,
        cleared: bool,
        stars: int,
        leaks: int,
    ) -> float:
        star_sum = self.cache.star_sum(squad)
        # Novelty bonus against existing elites on this stage
        existing = self.elites.get(stage_id, [])
        if existing:
            sq_set = {c for c, _ in squad}
            min_jaccard = min(
                len(sq_set & {c for c, _ in e.squad}) / max(1, len(sq_set | {c for c, _ in e.squad}))
                for e in existing
            )
            novelty = 0.15 * (1.0 - min_jaccard)
        else:
            novelty = 0.0
        s3 = bool(cleared and stars >= 3)
        return (
            (2.0 if s3 else 0.0)
            + (1.0 if cleared else 0.0)
            - 0.15 * min(5, max(0, int(leaks)))
            - self.ga_star_penalty * float(star_sum)
            + novelty
        )

    def update(
        self,
        stage_id: str,
        squad: Sequence[tuple[str, int]],
        *,
        cleared: bool,
        stars: int,
        leaks: int,
    ) -> None:
        key = _canonical_squad(squad)
        fit = self.compute_fitness(stage_id, key, cleared=cleared, stars=stars, leaks=leaks)
        entry = _EliteEntry(
            squad=key,
            cleared=bool(cleared),
            stars=int(stars),
            leaks=int(leaks),
            star_sum=self.cache.star_sum(key),
            fitness=fit,
        )
        cur = [e for e in self.elites[stage_id] if e.squad != key]
        cur.append(entry)
        cur.sort(key=lambda e: e.fitness, reverse=True)
        self.elites[stage_id] = cur[: self.elite_cap]

    def seed_stage(self, stage_id: str, seed_squads: Sequence[Sequence[tuple[str, int]]]) -> None:
        for sq in seed_squads:
            key = _canonical_squad(sq)
            if len(key) < 1:
                continue
            # Neutral initial fitness until actually evaluated by current policy
            self.elites[stage_id].append(
                _EliteEntry(
                    squad=key,
                    cleared=False,
                    stars=0,
                    leaks=3,
                    star_sum=self.cache.star_sum(key),
                    fitness=-0.015 * self.cache.star_sum(key),
                )
            )
        self.elites[stage_id] = self.elites[stage_id][: self.elite_cap]

    def _complete_squad(
        self,
        base: Sequence[tuple[str, int]],
        pool: Sequence[tuple[str, int]],
        banned_ops: frozenset[str],
        rng: random.Random,
        *,
        prefer_lower_star: bool = False,
    ) -> SquadKey:
        k = min(self.squad_size, len(pool))
        out: list[tuple[str, int]] = []
        used: set[str] = set()
        for cid, slot in base:
            if cid in used or cid in banned_ops:
                continue
            used.add(cid)
            out.append((cid, slot))
            if len(out) >= k:
                break
        if len(out) < k:
            avail = [x for x in pool if x[0] not in used]
            if prefer_lower_star and avail:
                avail.sort(key=lambda x: (self.cache.get_meta(x).rarity if self.cache.get_meta(x) else 5) + rng.uniform(0, 2.5))
            else:
                rng.shuffle(avail)
            for cid, slot in avail:
                if cid in used:
                    continue
                used.add(cid)
                out.append((cid, slot))
                if len(out) >= k:
                    break
        return _canonical_squad(out)

    def _role_balanced_draw(self, pool: Sequence[tuple[str, int]], rng: random.Random) -> SquadKey:
        k = min(self.squad_size, len(pool))
        by_p: dict[str, list[tuple[str, int]]] = defaultdict(list)
        for item in pool:
            m = self.cache.get_meta(item)
            by_p[m.profession if m else "WARRIOR"].append(item)
        out: list[tuple[str, int]] = []
        used: set[str] = set()
        # Pick 1 from each available core role first (Vanguard, Tank, Medic, DPS)
        for prof in ("PIONEER", "TANK", "MEDIC", "WARRIOR", "SNIPER", "CASTER", "SPECIAL", "SUPPORT"):
            cands = [x for x in by_p.get(prof, []) if x[0] not in used]
            if cands and len(out) < k:
                pick = rng.choice(cands)
                used.add(pick[0])
                out.append(pick)
        return self._complete_squad(out, pool, frozenset(), rng)

    def propose_candidates(
        self,
        stage_id: str,
        pool: Sequence[tuple[str, int]],
        banned_ops: frozenset[str],
        *,
        n_candidates: int = 24,
        rng: random.Random,
    ) -> list[SquadKey]:
        if not pool:
            return []
        elites = self.elites.get(stage_id, [])
        seen: set[SquadKey] = set()
        out: list[SquadKey] = []

        def _add(sq: SquadKey) -> None:
            if sq and sq not in seen:
                seen.add(sq)
                out.append(sq)

        # 1) Crossover among elites
        if len(elites) >= 2:
            for _ in range(n_candidates // 3):
                p1, p2 = rng.sample(elites, 2)
                n1 = min(len(p1.squad), max(1, self.squad_size // 2))
                n2 = min(len(p2.squad), max(0, self.squad_size - n1))
                child_base = list(rng.sample(p1.squad, n1)) + (list(rng.sample(p2.squad, n2)) if n2 > 0 else [])
                _add(self._complete_squad(child_base, pool, banned_ops, rng))

        # 2) Mutation from elites (swap 1..3 ops, biasing 50% toward lower-star replacements)
        if elites:
            for _ in range(n_candidates // 2):
                parent = rng.choice(elites)
                base = list(parent.squad)
                n_drop = min(len(base), rng.randint(1, 3))
                for _d in range(n_drop):
                    base.pop(rng.randrange(len(base)))
                _add(
                    self._complete_squad(
                        base, pool, banned_ops, rng, prefer_lower_star=(rng.random() < 0.50)
                    )
                )

        # 3) Fresh role-balanced + random draws from restricted pool
        attempts = 0
        while len(out) < n_candidates and attempts < n_candidates * 3:
            attempts += 1
            if attempts % 2 == 0:
                _add(self._role_balanced_draw(pool, rng))
            else:
                sample_k = min(self.squad_size, len(pool))
                _add(_canonical_squad(rng.sample(list(pool), sample_k)))
        return out[:n_candidates]

    def build_negative_squad(
        self,
        pool: Sequence[tuple[str, int]],
        rng: random.Random,
    ) -> SquadKey:
        """Deliberately imbalanced or low-rarity K=12 squad so Critic sees real 0*/2* failures."""
        k = min(self.squad_size, len(pool))
        mode = rng.randrange(3)
        if mode == 0:
            # Drop healers/medics & tanks
            filtered = [
                x for x in pool
                if (m := self.cache.get_meta(x)) is not None and (not m.is_heal) and m.profession != "TANK"
            ]
        elif mode == 1:
            # Drop ranged / anti-air or drop melee blockers
            drop_ranged = rng.random() < 0.5
            filtered = [
                x for x in pool
                if (m := self.cache.get_meta(x)) is not None and (m.is_ranged != drop_ranged)
            ]
        else:
            # Lowest-rarity bias from pool
            filtered = sorted(
                pool,
                key=lambda x: (self.cache.get_meta(x).rarity if self.cache.get_meta(x) else 5) + rng.uniform(0, 1.5),
            )[: max(k, len(pool) // 2)]
        if len(filtered) >= k:
            return _canonical_squad(rng.sample(list(filtered), k))
        return self._complete_squad(filtered, pool, frozenset(), rng, prefer_lower_star=True)


def select_squad_track1_ga(
    model: TacticalTransformer,
    ctx: _StageT0Ctx,
    pool: Sequence[tuple[str, int]],
    critic_cache: StageT0CriticCache,
    device: torch.device,
    *,
    squad_size: int = 12,
    alpha_star: float = 0.08,
    rounds: int = 3,
    pop_size: int = 32,
    seed: int = 0,
) -> tuple[SquadKey, dict[str, float]]:
    """Fast zero-simulator Track 1 squad selection via latent-Critic GA on a restricted pool."""
    rng = random.Random(seed)
    tmp_arch = EvolutionarySquadArchive(critic_cache, squad_size=squad_size, elite_cap=8)
    best_sq: SquadKey = ()
    best_info: dict[str, float] = {"star3_prob": 0.0, "value": 0.0, "star_sum": 0.0, "score": -1e9}

    for r_idx in range(max(1, int(rounds))):
        cands = tmp_arch.propose_candidates(ctx.stage_id, pool, frozenset(), n_candidates=pop_size, rng=rng)
        if not cands:
            break
        scores = critic_cache.score_candidates_t0(model, ctx, cands, device, alpha_star=alpha_star)
        ranked = sorted(zip(cands, scores), key=lambda x: x[1]["score"], reverse=True)
        if ranked[0][1]["score"] > best_info["score"]:
            best_sq, best_info = ranked[0]
        # Seed next GA round with top-8 Critic picks
        tmp_arch.elites[ctx.stage_id] = [
            _EliteEntry(
                squad=sq,
                cleared=False,
                stars=0,
                leaks=0,
                star_sum=int(info["star_sum"]),
                fitness=float(info["score"]),
            )
            for sq, info in ranked[:8]
        ]
        if r_idx + 1 == rounds:
            break
    return best_sq, best_info


def _build_k12_env(
    stage: Any,
    level_json: dict[str, Any] | None,
    squad: Sequence[tuple[str, int]],
    repo: StageRepository,
    eng: LoadoutSimilarityEngine,
    roster: UserRoster,
    *,
    dt: float,
    ticks_per_step: int,
    max_units: int,
    shuffle_rng: random.Random | None = None,
) -> tuple[NativeTacticalEnv, TileAwareObservationBuilder] | None:
    sq_dicts = _squad_to_dicts(squad, eng, shuffle_rng=shuffle_rng)
    if not sq_dicts:
        return None
    hints = _initial_hints(stage, sq_dicts, eng, roster)
    if not (1 <= len(hints) <= max_units):
        return None
    env = NativeTacticalEnv(
        stage,
        hints,
        roster=roster,
        level_json=level_json,
        stage_repo=repo,
        challenge_mode=False,
        dt=dt,
        ticks_per_step=ticks_per_step,
    )
    builder = TileAwareObservationBuilder(stage, hints, max_units=max_units, level_json=level_json)
    env.tile_observation_builder = builder
    return env, builder


def run_coevolution_train(
    model: TacticalTransformer,
    ref_model: TacticalTransformer,
    *,
    train_stage_ids: Sequence[str],
    human_unions: dict[str, list[tuple[str, int]]],
    seed_squads_by_stage: dict[str, list[SquadKey]],
    repo: StageRepository,
    eng: LoadoutSimilarityEngine,
    cfg: CoevolutionConfig,
    device: torch.device,
    eval_every: int = 30,
    eval_callback: Callable[[int, TacticalTransformer, StageT0CriticCache], dict[str, Any]] | None = None,
    log_prefix: str = "COEV",
) -> tuple[list[dict[str, Any]], DynamicOpBanTracker, StageT0CriticCache]:
    """Joint Track 1 (GA + t=0 Critic BCE) + Track 2 (K=12 KL-PPO) co-evolution loop."""
    model.to(device)
    ref_model.to(device).eval()
    roster = UserRoster()  # Upstream-identical max phase/level, M3/Lv7 skills
    rng = random.Random(cfg.seed)

    critic_cache = StageT0CriticCache(eng, max_units=cfg.max_units)
    ban_tracker = DynamicOpBanTracker(
        ban_threshold=cfg.ban_threshold,
        unban_ratio=cfg.unban_ratio,
        window=cfg.ban_window,
    )
    ban_tracker.seed_from_unions(human_unions)
    pool_builder = StagePoolBuilder(
        critic_cache,
        human_unions,
        human_pool_cap=cfg.human_pool_cap,
        pool_size=cfg.pool_size,
        min_unbanned_pool=cfg.min_unbanned_pool,
    )
    archive = EvolutionarySquadArchive(
        critic_cache,
        squad_size=cfg.squad_size,
        elite_cap=cfg.elite_cap,
        ga_star_penalty=cfg.ga_star_penalty,
    )

    stage_objs: dict[str, Any] = {}
    level_jsons: dict[str, dict[str, Any] | None] = {}
    valid_stages: list[str] = []
    for sid in train_stage_ids:
        try:
            st = repo.load_stage(sid)
            rows_g = len(st.tile_grid)
            cols_g = len(st.tile_grid[0]) if rows_g else 0
            if not (0 < rows_g <= GRID_H and 0 < cols_g <= GRID_W):
                continue
            lj = repo.load_level_json_for_stage(st.stage_id)
            if lj is None:
                continue
            stage_objs[sid] = st
            level_jsons[sid] = lj
            critic_cache.get_stage_ctx(st, lj)
            if sid in seed_squads_by_stage:
                archive.seed_stage(sid, seed_squads_by_stage[sid])
            valid_stages.append(sid)
        except Exception:
            continue
    if not valid_stages:
        raise RuntimeError("No valid <=12x16 stages available for co-evolution")
    print(
        f"[{log_prefix}] valid_stages={len(valid_stages)} | initial_banned={len(ban_tracker.banned_ops)} "
        f"({sorted(ban_tracker.banned_ops)[:8]})",
        flush=True,
    )

    # Parity sanity check on t=0 Critic batch vs real NativeTacticalEnv step 0
    st0 = stage_objs[valid_stages[0]]
    ctx0 = critic_cache.get_stage_ctx(st0, level_jsons[valid_stages[0]])
    p0 = pool_builder.sample_restricted_pool(ctx0, ban_tracker.banned_ops, rng, ban_tracker=ban_tracker)
    sq0 = _canonical_squad(p0[: min(cfg.squad_size, len(p0))])
    built0 = _build_k12_env(
        st0, level_jsons[valid_stages[0]], sq0, repo, eng, roster,
        dt=cfg.dt, ticks_per_step=cfg.ticks_per_step, max_units=cfg.max_units,
    )
    if built0 is not None:
        env0, b0 = built0
        obs0, mask0 = env0.reset()
        tok0 = b0.build(
            obs0,
            mask0,
            deploy_ready_mask=env0.deploy_ready_mask(),
            legal_deploy_tile_masks=[env0.legal_deploy_tile_mask(u) for u in range(len(b0.hints))],
            current_time=0.0,
        )
        fast0 = critic_cache.build_t0_batch([(ctx0, sq0)], torch.device("cpu"))
        meta_diff = float((fast0["meta"][0] - tok0.meta).abs().max().item())
        tile_diff = float((fast0["tiles"][0] - tok0.tiles).abs().max().item())
        unit_diff = float((fast0["units"][0, : len(sq0), :UNIT_STATIC_DIM] - tok0.units[: len(sq0), :UNIT_STATIC_DIM]).abs().max().item())
        dyn = UNIT_STATIC_DIM
        dyn_cols = [dyn + 0, dyn + 5]
        unit_dyn_diff = float((fast0["units"][0, : len(sq0), dyn_cols] - tok0.units[: len(sq0), dyn_cols]).abs().max().item())
        print(
            f"[{log_prefix}-PARITY] t=0 fast vs native max_abs_diff: "
            f"meta={meta_diff:.5f} tiles={tile_diff:.5f} unit_static={unit_diff:.5f} unit_dyn={unit_dyn_diff:.5f}",
            flush=True,
        )

    v2_cfg = V2Config(
        updates=cfg.updates,
        envs=cfg.envs,
        steps_per_env=cfg.steps_per_env,
        squad_size=cfg.squad_size,
        max_units=cfg.max_units,
        dt=cfg.dt,
        ticks_per_step=cfg.ticks_per_step,
        max_ticks=cfg.max_ticks,
        event_mode=True,
        shaping=True,
        tile_aware=True,
        epochs=cfg.ppo_epochs,
        minibatch=cfg.minibatch,
        lr=cfg.lr,
        clip=cfg.clip,
        entropy_coef=cfg.entropy_coef,
        star3_bonus=cfg.star3_bonus,
        leak_terminal_penalty=cfg.leak_terminal_penalty,
        seed=cfg.seed,
    )

    ppo_opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    critic_params = _critic_parameters(model)
    critic_t0_opt = torch.optim.AdamW(critic_params, lr=cfg.critic_t0_lr, weight_decay=1e-4)
    critic_buf: deque[tuple[_StageT0Ctx, SquadKey, float, float]] = deque(maxlen=cfg.critic_buffer_size)

    cur_kl_coef = float(cfg.kl_coef)
    history: list[dict[str, Any]] = []
    stage_order = list(valid_stages)
    rng.shuffle(stage_order)
    cursor = 0

    for upd in range(1, cfg.updates + 1):
        prog = min(1.0, max(0.0, (upd - 1) / max(1, cfg.updates - 1)))
        cur_lr = cfg.lr * (cfg.lr_end_ratio + 0.5 * (1.0 - cfg.lr_end_ratio) * (1.0 + math.cos(math.pi * prog)))
        for pg_opt in ppo_opt.param_groups:
            pg_opt["lr"] = cur_lr
        cur_ent = cfg.entropy_coef + (cfg.entropy_end_coef - cfg.entropy_coef) * prog

        banned = ban_tracker.refresh_bans()

        # Sample envs: exploit + explore + negative K=12 squads across diverse stages
        if cfg.exploit_envs + cfg.explore_envs + cfg.negative_envs == cfg.envs:
            n_exp_s, n_mut_s, n_neg_s = cfg.exploit_envs, cfg.explore_envs, cfg.negative_envs
        else:
            n_neg_s = max(1, cfg.envs // 4)
            n_mut_s = max(1, cfg.envs // 4)
            n_exp_s = max(1, cfg.envs - n_mut_s - n_neg_s)
        role_plan = ["exploit"] * n_exp_s + ["explore"] * n_mut_s + ["negative"] * n_neg_s
        envs: list[NativeTacticalEnv] = []
        ep_meta: list[tuple[str, _StageT0Ctx, SquadKey, str, float]] = []

        for slot_kind in role_plan:
            for _try in range(8):
                sid = stage_order[cursor % len(stage_order)]
                cursor += 1
                if cursor % len(stage_order) == 0:
                    rng.shuffle(stage_order)
                st = stage_objs[sid]
                lj = level_jsons[sid]
                ctx = critic_cache.get_stage_ctx(st, lj)
                pool = pool_builder.sample_restricted_pool(ctx, banned, rng, ban_tracker=ban_tracker)
                if len(pool) < 4:
                    continue

                if slot_kind == "negative":
                    chosen_sq = archive.build_negative_squad(pool, rng)
                    pred_p = critic_cache.score_candidates_t0(
                        model, ctx, [chosen_sq], device, alpha_star=cfg.alpha_star
                    )[0]["star3_prob"]
                else:
                    cands = archive.propose_candidates(sid, pool, banned, n_candidates=cfg.ga_candidates, rng=rng)
                    if not cands:
                        continue
                    scores = critic_cache.score_candidates_t0(model, ctx, cands, device, alpha_star=cfg.alpha_star)
                    ranked = sorted(zip(cands, scores), key=lambda x: x[1]["score"], reverse=True)
                    if slot_kind == "exploit":
                        chosen_sq, c_info = ranked[0]
                    else:
                        # Softmax sample over top half for evolutionary exploration
                        top_half = ranked[: max(2, len(ranked) // 2)]
                        weights = [math.exp(4.0 * (info["score"] - top_half[0][1]["score"])) for _, info in top_half]
                        chosen_sq, c_info = rng.choices(top_half, weights=weights, k=1)[0]
                    pred_p = float(c_info["star3_prob"])

                built = _build_k12_env(
                    st, lj, chosen_sq, repo, eng, roster,
                    dt=cfg.dt, ticks_per_step=cfg.ticks_per_step, max_units=cfg.max_units,
                    shuffle_rng=rng,
                )
                if built is not None:
                    envs.append(built[0])
                    ep_meta.append((sid, ctx, chosen_sq, slot_kind, pred_p))
                    break

        if not envs:
            raise RuntimeError("No valid K=12 co-evolution envs built")

        # 1) Track 2 rollout
        model.eval()
        transitions = collect_rollout(model, envs, v2_cfg, update_index=upd)

        # Record real outcomes, apply medium star-budget bonus on 3* terminal transitions, update archive & bans
        ep_outcomes: list[tuple[bool, int, int, int]] = []  # cleared, stars, leaks, star_sum
        last_live_idx: dict[int, int] = {}
        for ti, tr in enumerate(transitions):
            if tr.action >= 0:
                last_live_idx[int(tr.env_id)] = ti

        exploit_s3 = explore_s3 = neg_s3 = 0
        exploit_n = explore_n = neg_n = 0
        pred_probs: list[float] = []
        true_s3s: list[float] = []

        for eid, (env, (sid, ctx, sq, kind, pred_p)) in enumerate(zip(envs, ep_meta)):
            is_done = bool(env.raw.is_done())
            res = env.raw.result()
            clr = bool(is_done and res.cleared)
            stars = int(res.stars) if is_done else 0
            leaks = int(res.leaked_count)
            s3 = bool(clr and stars >= 3)
            ss = critic_cache.star_sum(sq)
            ep_outcomes.append((clr, stars, leaks, ss))
            if is_done:
                pred_probs.append(pred_p)
                true_s3s.append(1.0 if s3 else 0.0)

            if kind == "exploit":
                exploit_n += 1
                exploit_s3 += int(s3)
            elif kind == "explore":
                explore_n += 1
                explore_s3 += int(s3)
            else:
                neg_n += 1
                neg_s3 += int(s3)

            # Medium star-sum efficiency bonus ONLY on 3* clear
            if s3 and cfg.star_budget_bonus > 0.0 and eid in last_live_idx:
                eff_bonus = cfg.star_budget_bonus * max(0.0, (72.0 - ss) / 24.0)
                transitions[last_live_idx[eid]].reward += eff_bonus

            if is_done:
                critic_buf.append((ctx, sq, 1.0 if s3 else 0.0, 1.0 if clr else 0.0))
                if kind != "negative":
                    archive.update(sid, sq, cleared=clr, stars=stars, leaks=leaks)
            if kind != "negative":
                ban_tracker.record_squad(sq)

        # 2) Track 2 KL-PPO update
        arrays = transitions_to_arrays(transitions)
        n = len(arrays["live"])
        adv, returns = gae_per_env(arrays, v2_cfg)
        if n > 1:
            adv = (adv - adv.mean()) / (adv.std() + 1e-6)
        batch = {k: v.to(device) for k, v in _collate_tile_aware_batch(arrays).items()}
        adv = adv.to(device)
        returns = returns.to(device)
        star3_target = arrays["star3"].to(device)
        star3_valid = arrays["star3_valid"].to(device)
        policy_valid = arrays["policy_valid"].to(device)
        old_logprobs = arrays["logprobs"].to(device)
        old_values = arrays["values"].to(device)

        with torch.no_grad():
            ref_chunks = []
            for r_start in range(0, n, 256):
                r_end = min(n, r_start + 256)
                r_sub = {k: v[r_start:r_end] for k, v in batch.items()}
                r_lp_c, _, _ = ref_model.evaluate_actions(r_sub)
                ref_chunks.append(r_lp_c)
            ref_lp_all = torch.cat(ref_chunks, dim=0)

        model.train()
        tot_pg = tot_v = tot_kl_ref = tot_kl_old = tot_ent = 0.0
        tot_mb = 0
        kl_stopped = False
        for _ep in range(v2_cfg.epochs):
            ep_kl_old = 0.0
            ep_mb = 0
            perm = torch.randperm(n)
            for start in range(0, n, v2_cfg.minibatch):
                mb = perm[start : start + v2_cfg.minibatch]
                mb_batch = {k: v[mb] for k, v in batch.items()}
                lp, ent, val, s3_logit = model.evaluate_actions(mb_batch, return_star3_logit=True)
                vp = policy_valid[mb].float()
                vc = vp.sum().clamp_min(1.0)
                ratio = torch.exp(torch.clamp(lp - old_logprobs[mb], -20.0, 20.0))
                pg = (
                    -torch.minimum(
                        ratio * adv[mb],
                        torch.clamp(ratio, 1.0 - v2_cfg.clip, 1.0 + v2_cfg.clip) * adv[mb],
                    )
                    * vp
                ).sum() / vc
                ent_mean = (ent * vp).sum() / vc
                kl_ref = _k3_kl(ref_lp_all[mb], lp)
                kl_old = _k3_kl(old_logprobs[mb], lp)
                v_clip = old_values[mb] + (val - old_values[mb]).clamp(-v2_cfg.clip, v2_cfg.clip)
                v_loss = 0.5 * torch.max((val - returns[mb]).pow(2), (v_clip - returns[mb]).pow(2)).mean()
                s3_m = star3_valid[mb].float()
                s3_c = s3_m.sum()
                s3_loss = (
                    (F.binary_cross_entropy_with_logits(s3_logit, star3_target[mb], reduction="none") * s3_m).sum()
                    / s3_c
                    if bool(s3_c.item() > 0)
                    else torch.zeros((), dtype=s3_logit.dtype, device=device)
                )
                loss = pg + v2_cfg.value_coef * v_loss + v2_cfg.aux_s3_coef * s3_loss + cur_kl_coef * kl_ref - cur_ent * ent_mean
                if not torch.isfinite(loss):
                    continue
                ppo_opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), v2_cfg.max_grad_norm)
                ppo_opt.step()
                tot_pg += float(pg.item())
                tot_v += float(v_loss.item())
                tot_kl_ref += float(kl_ref.item())
                tot_kl_old += float(kl_old.item())
                tot_ent += float(ent_mean.item())
                tot_mb += 1
                ep_kl_old += float(kl_old.item())
                ep_mb += 1
            if ep_mb > 0 and (ep_kl_old / ep_mb) > 1.5 * cfg.target_kl:
                kl_stopped = True
                break

        mean_kl_ref = tot_kl_ref / max(1, tot_mb)
        mean_kl_old = tot_kl_old / max(1, tot_mb)
        if mean_kl_ref > 1.5 * cfg.target_kl:
            cur_kl_coef = min(2.0, cur_kl_coef * 1.35)
        elif mean_kl_ref < 0.5 * cfg.target_kl:
            cur_kl_coef = max(cfg.kl_floor, cur_kl_coef * 0.90)

        # 3) Track 1 t=0 Critic calibration update on replay buffer (critic head only -> zero actor drift!)
        t0_bce_sum = 0.0
        t0_steps_done = 0
        if len(critic_buf) >= 16:
            buf_list = list(critic_buf)
            model.train()
            for _cs in range(cfg.critic_t0_steps):
                sample = rng.sample(buf_list, min(cfg.critic_t0_batch, len(buf_list)))
                t0_batch = critic_cache.build_t0_batch([(x[0], x[1]) for x in sample], device)
                y_s3 = torch.tensor([x[2] for x in sample], dtype=torch.float32, device=device)
                _hc, _ht, _hu, _ctx, _val, s3_logit = model.encode(
                    t0_batch["meta"],
                    t0_batch["tiles"],
                    t0_batch["tile_valid"],
                    t0_batch["units"],
                    t0_batch["unit_valid"],
                    t0_batch["enemies"],
                    t0_batch["enemy_valid"],
                )
                c_loss = F.binary_cross_entropy_with_logits(s3_logit, y_s3)
                if torch.isfinite(c_loss):
                    critic_t0_opt.zero_grad()
                    c_loss.backward()
                    torch.nn.utils.clip_grad_norm_(critic_params, 1.0)
                    critic_t0_opt.step()
                    t0_bce_sum += float(c_loss.item())
                    t0_steps_done += 1

        inv_cnt = sum(1 for t in transitions if t.action >= 0 and t.action < cfg.max_units and not t.deploy_valid)
        avg_ss = sum(o[3] for o in ep_outcomes) / max(1, len(ep_outcomes))
        batch_auc = _roc_auc(true_s3s, pred_probs)
        row: dict[str, Any] = {
            "update": upd,
            "transitions": n,
            "exploit_3star": exploit_s3,
            "exploit_n": exploit_n,
            "explore_3star": explore_s3,
            "explore_n": explore_n,
            "neg_3star": neg_s3,
            "neg_n": neg_n,
            "avg_star_sum": round(avg_ss, 2),
            "avg_rarity": round(avg_ss / max(1, cfg.squad_size), 2),
            "banned_count": len(banned),
            "invalid_deploys": inv_cnt,
            "pg": round(tot_pg / max(1, tot_mb), 4),
            "v_loss": round(tot_v / max(1, tot_mb), 4),
            "t0_bce": round(t0_bce_sum / max(1, t0_steps_done), 4),
            "batch_auc": round(batch_auc, 3),
            "kl_ref": round(mean_kl_ref, 4),
            "kl_old": round(mean_kl_old, 4),
            "kl_coef": round(cur_kl_coef, 4),
            "kl_stopped": kl_stopped,
            "ent": round(tot_ent / max(1, tot_mb), 4),
            "lr": round(cur_lr, 8),
        }

        if upd == 1 or upd % 5 == 0 or upd == cfg.updates:
            print(
                f"[{log_prefix}] upd {upd:3d}/{cfg.updates} | exp={exploit_s3}/{exploit_n} mut={explore_s3}/{explore_n} "
                f"neg={neg_s3}/{neg_n} | avg★={row['avg_rarity']:.2f} ban={row['banned_count']:2d} | "
                f"t0_bce={row['t0_bce']:.3f} auc={row['batch_auc']:.2f} | kl={row['kl_ref']:.4f} "
                f"ent={row['ent']:.3f} inv={inv_cnt}",
                flush=True,
            )

        if eval_callback is not None and eval_every > 0 and (upd % eval_every == 0 or upd == cfg.updates):
            ev = eval_callback(upd, model, critic_cache)
            row["eval"] = ev
        history.append(row)

    return history, ban_tracker, critic_cache
