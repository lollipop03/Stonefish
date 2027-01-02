"""Clean skill-audited operator catalog, zero-shot op holdout, role-cluster pool sampler,
400-op stage-aware blind retriever, and exact paired McNemar evaluation utilities.
"""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch

from src.ml.rcsp.coevolution import ALL_PROFESSIONS, DynamicOpBanTracker, StageT0CriticCache, _StageT0Ctx
from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.battle_sim import extract_battle_schedule
from src.sim.skill_audit import audit_all_loadouts


def paired_mcnemar(a_pass: Sequence[bool], b_pass: Sequence[bool]) -> dict[str, Any]:
    """Exact two-sided paired McNemar test comparing binary pass arrays A vs B."""
    assert len(a_pass) == len(b_pass), f"length mismatch: {len(a_pass)} vs {len(b_pass)}"
    n = len(a_pass)
    both_pass = sum(1 for a, b in zip(a_pass, b_pass) if a and b)
    a_only = sum(1 for a, b in zip(a_pass, b_pass) if a and not b)
    b_only = sum(1 for a, b in zip(a_pass, b_pass) if (not a) and b)
    both_fail = n - both_pass - a_only - b_only
    disc = a_only + b_only
    if disc == 0:
        p_val = 1.0
    else:
        k = min(a_only, b_only)
        tail = sum(math.comb(disc, i) for i in range(0, k + 1)) / (2.0 ** disc)
        p_val = min(1.0, 2.0 * tail)
    rate_a = sum(1 for a in a_pass if a) / max(1, n)
    rate_b = sum(1 for b in b_pass if b) / max(1, n)
    return {
        "n": n,
        "rate_a": round(rate_a, 4),
        "rate_b": round(rate_b, 4),
        "delta_b_minus_a": round(rate_b - rate_a, 4),
        "both_pass": both_pass,
        "a_only": a_only,
        "b_only": b_only,
        "both_fail": both_fail,
        "p_value": round(p_val, 5),
    }


@dataclass
class CleanCatalogSplit:
    clean_keys: list[tuple[str, int]]
    clean_ops: list[str]
    train_ops: frozenset[str]
    zero_shot_ops: frozenset[str]
    excluded_error_keys: frozenset[tuple[str, int]]
    audit_summary: dict[str, Any]


def build_clean_catalog_and_zero_shot_split(
    eng: LoadoutSimilarityEngine,
    critic_cache: StageT0CriticCache,
    audit_stage: Any,
    *,
    min_rarity: int = 3,
    exclude_error_skills: bool = True,
    zero_shot_frac: float = 0.16,
    seed: int = 2026,
) -> CleanCatalogSplit:
    """Audit skills with `skill_audit.py`, filter broken-physics error loadouts & <min_rarity,
    and stratify operators into `(train_ops, zero_shot_ops)` across `(profession, rarity)`.
    """
    err_keys: set[tuple[str, int]] = set()
    err_codes: Counter[str] = Counter()
    warn_count = 0
    if exclude_error_skills:
        rep = audit_all_loadouts(eng.bundle.loadouts, audit_stage)
        for iss in rep.errors:
            err_keys.add((str(iss.char_id), int(iss.skill_slot)))
            err_codes[str(iss.code)] += 1
        warn_count = len(rep.warnings)

    clean_keys: list[tuple[str, int]] = []
    op_meta: dict[str, tuple[str, int]] = {}
    for key, m in critic_cache._loadouts.items():
        if m.rarity < min_rarity:
            continue
        if key in err_keys:
            continue
        clean_keys.append(key)
        op_meta[m.char_id] = (m.profession, m.rarity)

    # Stratified zero-shot operator holdout by (profession, rarity)
    rng = random.Random(seed)
    strata: dict[tuple[str, int], list[str]] = defaultdict(list)
    for cid, (prof, rar) in sorted(op_meta.items()):
        strata[(prof, rar)].append(cid)

    zero_shot: set[str] = set()
    train: set[str] = set()
    for (_prof, _rar), cids in sorted(strata.items()):
        cids_shuf = list(cids)
        rng.shuffle(cids_shuf)
        n_hold = int(round(len(cids_shuf) * zero_shot_frac)) if len(cids_shuf) >= 4 else (1 if len(cids_shuf) == 3 else 0)
        for cid in cids_shuf[:n_hold]:
            zero_shot.add(cid)
        for cid in cids_shuf[n_hold:]:
            train.add(cid)

    return CleanCatalogSplit(
        clean_keys=sorted(clean_keys),
        clean_ops=sorted(op_meta.keys()),
        train_ops=frozenset(train),
        zero_shot_ops=frozenset(zero_shot),
        excluded_error_keys=frozenset(err_keys),
        audit_summary={
            "total_catalog_loadouts": len(critic_cache._loadouts),
            "excluded_error_loadouts": len(err_keys),
            "error_codes": dict(err_codes),
            "warning_count": warn_count,
            "clean_loadouts": len(clean_keys),
            "clean_ops": len(op_meta),
            "train_ops": len(train),
            "zero_shot_ops": len(zero_shot),
        },
    )


def _kmeans_pp(x: np.ndarray, k: int, rng: random.Random, iters: int = 20) -> list[int]:
    n = x.shape[0]
    if n <= k:
        return list(range(n))
    centers = [x[rng.randrange(n)].copy()]
    for _ in range(1, k):
        dists = np.min(
            np.stack([np.sum((x - c) ** 2, axis=1) for c in centers], axis=1),
            axis=1,
        )
        total = float(dists.sum())
        if total <= 1e-12:
            centers.append(x[rng.randrange(n)].copy())
        else:
            probs = (dists / total).tolist()
            pick = rng.choices(range(n), weights=probs, k=1)[0]
            centers.append(x[pick].copy())
    c_arr = np.stack(centers, axis=0)
    labels = np.zeros(n, dtype=np.int64)
    for _ in range(iters):
        dmat = np.sum((x[:, None, :] - c_arr[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(dmat, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for ci in range(k):
            pts = x[labels == ci]
            if len(pts) > 0:
                c_arr[ci] = pts.mean(axis=0)
    return labels.tolist()


class RoleClusterPoolBuilder:
    """Operator-first stratified pool sampler supporting three ablation modes:
      - `op_uniform`: HumanUnion (capped) + operator-first profession-uniform sampling
      - `role_cluster`: HumanUnion (capped) + per-profession behavioral cluster sampling
      - `legacy`: reproduces original loadout-first StagePoolBuilder (for apples-to-apples A/B)
    Strictly respects `allowed_ops` (excluding zero-shot held-out ops) & `excluded_keys` (skill_audit).
    """

    def __init__(
        self,
        critic_cache: StageT0CriticCache,
        human_unions: dict[str, list[tuple[str, int]]],
        *,
        allowed_ops: frozenset[str] | None = None,
        excluded_keys: frozenset[tuple[str, int]] = frozenset(),
        mode: str = "role_cluster",
        human_pool_cap: int = 8,
        pool_size: int = 28,
        min_unbanned_pool: int = 18,
        seed: int = 2026,
    ) -> None:
        self.cache = critic_cache
        self.human_unions = human_unions
        self.allowed_ops = allowed_ops
        self.excluded_keys = excluded_keys
        self.mode = str(mode)
        self.human_pool_cap = int(human_pool_cap)
        self.pool_size = int(pool_size)
        self.min_unbanned_pool = int(min_unbanned_pool)

        # Index allowed clean loadouts per operator and per profession
        self._op_loadouts: dict[str, list[tuple[str, int]]] = defaultdict(list)
        self._prof_ops: dict[str, list[str]] = defaultdict(list)
        for key, m in sorted(critic_cache._loadouts.items()):
            if key in excluded_keys:
                continue
            if allowed_ops is not None and m.char_id not in allowed_ops:
                continue
            self._op_loadouts[m.char_id].append(key)
        for cid in sorted(self._op_loadouts.keys()):
            m0 = critic_cache.get_meta(self._op_loadouts[cid][0])
            if m0 is not None:
                self._prof_ops[m0.profession].append(cid)

        # Build behavioral clusters per profession using averaged operator physical features
        rng = random.Random(seed)
        self.clusters: list[list[str]] = []
        self.cluster_weights: list[float] = []
        for prof in ALL_PROFESSIONS:
            ops = self._prof_ops.get(prof, [])
            if not ops:
                continue
            vecs = []
            for cid in ops:
                los = self._op_loadouts[cid]
                mat = np.stack([critic_cache.get_meta(k).unit_static.numpy() for k in los], axis=0)
                v = mat.mean(axis=0)
                # Append rarity/6 so low-star and high-star variants can form balanced clusters
                r = float(critic_cache.get_meta(los[0]).rarity) / 6.0
                vecs.append(np.concatenate([v, [r]]))
            x = np.stack(vecs, axis=0)
            std = x.std(axis=0)
            std[std < 1e-6] = 1.0
            x_norm = (x - x.mean(axis=0)) / std
            k_cl = max(3, min(14, max(1, len(ops) // 4)))
            labels = _kmeans_pp(x_norm, k_cl, rng)
            by_cl: dict[int, list[str]] = defaultdict(list)
            for cid, lb in zip(ops, labels):
                by_cl[lb].append(cid)
            for cl_ops in by_cl.values():
                self.clusters.append(cl_ops)
                # Weight by sqrt(size): balances coverage of small niche clusters without over-sampling them
                self.cluster_weights.append(math.sqrt(len(cl_ops)))

        self._stage_legal_ops: dict[str, set[str]] = {}

    def _legal_ops_for_stage(self, ctx: _StageT0Ctx) -> set[str]:
        if ctx.stage_id in self._stage_legal_ops:
            return self._stage_legal_ops[ctx.stage_id]
        legal = set()
        for cid, los in self._op_loadouts.items():
            if any(self.cache.is_legal_on_stage(k, ctx) for k in los):
                legal.add(cid)
        self._stage_legal_ops[ctx.stage_id] = legal
        return legal

    def _pick_skill(self, cid: str, ctx: _StageT0Ctx, rng: random.Random) -> tuple[str, int] | None:
        los = [k for k in self._op_loadouts.get(cid, []) if self.cache.is_legal_on_stage(k, ctx)]
        if not los:
            return None
        return rng.choice(los)

    def sample_restricted_pool(
        self,
        ctx: _StageT0Ctx,
        banned_ops: frozenset[str],
        rng: random.Random,
        *,
        pool_size: int | None = None,
        ban_tracker: DynamicOpBanTracker | None = None,
        zero_human_union: bool = False,
    ) -> list[tuple[str, int]]:
        target = int(pool_size or self.pool_size)
        legal_ops = self._legal_ops_for_stage(ctx)

        eff_banned = set(banned_ops)
        unbanned_ops = legal_ops - eff_banned
        if len(unbanned_ops) < self.min_unbanned_pool and eff_banned:
            ranked_banned = sorted(
                eff_banned,
                key=lambda c: ban_tracker.frequency(c) if ban_tracker is not None else 0.0,
            )
            for c in ranked_banned:
                eff_banned.discard(c)
                if len(legal_ops - eff_banned) >= self.min_unbanned_pool:
                    break

        pool: list[tuple[str, int]] = []
        used_chars: set[str] = set()

        # 1) HumanUnion (SKIPPED completely when zero_human_union=True or cap==0!)
        hu_cap = 0 if zero_human_union else self.human_pool_cap
        if hu_cap > 0:
            hu_raw = [
                (str(c), int(s))
                for c, s in self.human_unions.get(ctx.stage_id, [])
                if str(c) in legal_ops
                and str(c) not in eff_banned
                and (str(c), int(s)) not in self.excluded_keys
                and self.cache.is_legal_on_stage((str(c), int(s)), ctx)
            ]
            # Operator-first deduplication before shuffling so 3-skill ops aren't 3x overrepresented
            hu_by_op: dict[str, list[tuple[str, int]]] = defaultdict(list)
            for cid, slot in hu_raw:
                hu_by_op[cid].append((cid, slot))
            hu_ops = list(hu_by_op.keys())
            rng.shuffle(hu_ops)
            for cid in hu_ops:
                if len(pool) >= hu_cap or len(pool) >= target:
                    break
                pick = rng.choice(hu_by_op[cid])
                used_chars.add(cid)
                pool.append(pick)

        # 2) Fill remaining slots according to sampler mode
        if self.mode == "role_cluster":
            # Sample distinct clusters proportional to cluster_weights (without replacement per round)
            avail_cl_idxs = list(range(len(self.clusters)))
            round_guard = 0
            while len(pool) < target and round_guard < 4:
                round_guard += 1
                # Weighted permutation via Efraimidis-Spirakis keys
                order = sorted(
                    avail_cl_idxs,
                    key=lambda i: -math.log(max(1e-12, rng.random())) / max(1e-6, self.cluster_weights[i]),
                )
                progressed = False
                for ci in order:
                    if len(pool) >= target:
                        break
                    cands = [
                        cid for cid in self.clusters[ci]
                        if cid in legal_ops and cid not in used_chars and cid not in eff_banned
                    ]
                    if not cands:
                        continue
                    cid = rng.choice(cands)
                    pick = self._pick_skill(cid, ctx, rng)
                    if pick is not None:
                        used_chars.add(cid)
                        pool.append(pick)
                        progressed = True
                if not progressed:
                    break
        elif self.mode == "op_uniform":
            prof_order = list(ALL_PROFESSIONS)
            rng.shuffle(prof_order)
            round_guard = 0
            while len(pool) < target and round_guard < 8:
                round_guard += 1
                progressed = False
                for prof in prof_order:
                    if len(pool) >= target:
                        break
                    cands = [
                        cid for cid in self._prof_ops.get(prof, [])
                        if cid in legal_ops and cid not in used_chars and cid not in eff_banned
                    ]
                    if not cands:
                        continue
                    cid = rng.choice(cands)
                    pick = self._pick_skill(cid, ctx, rng)
                    if pick is not None:
                        used_chars.add(cid)
                        pool.append(pick)
                        progressed = True
                if not progressed:
                    break
        else:  # "legacy": loadout-first + 60% manual bias
            prof_order = list(ALL_PROFESSIONS)
            rng.shuffle(prof_order)
            round_guard = 0
            while len(pool) < target and round_guard < 8:
                round_guard += 1
                progressed = False
                for prof in prof_order:
                    if len(pool) >= target:
                        break
                    cands = [
                        k for cid in self._prof_ops.get(prof, [])
                        if cid in legal_ops and cid not in used_chars and cid not in eff_banned
                        for k in self._op_loadouts[cid]
                        if self.cache.is_legal_on_stage(k, ctx)
                    ]
                    if not cands:
                        continue
                    manuals = [k for k in cands if (m := self.cache.get_meta(k)) is not None and m.is_manual]
                    pick = rng.choice(manuals) if (manuals and rng.random() < 0.60) else rng.choice(cands)
                    used_chars.add(pick[0])
                    pool.append(pick)
                    progressed = True
                if not progressed:
                    break

        # 3) Fallback fill
        if len(pool) < target:
            rest = [cid for cid in legal_ops if cid not in used_chars and cid not in eff_banned]
            rng.shuffle(rest)
            for cid in rest:
                if len(pool) >= target:
                    break
                pick = self._pick_skill(cid, ctx, rng)
                if pick is not None:
                    used_chars.add(cid)
                    pool.append(pick)
        return pool


@dataclass
class StageEnemyProfile:
    stage_id: str
    total_enemies: int
    fly_ratio: float
    high_def_ratio: float
    high_res_ratio: float
    early_rush_30s: float
    avg_def: float
    avg_res: float
    max_enemy_atk: float
    has_boss: bool
    melee_tiles: int
    ranged_tiles: int
    initial_cost: float


class StageOpRetriever:
    """Zero-HumanUnion fast 400 -> K stage-aware operator retriever.

    Combines vectorized physical stage-operator compatibility (top-K_fit) with
    role-stratified budget alternatives (K_budget <= 4*/5*) covering DP, Block, Heal,
    Anti-Air, Arts, and Melee/Special DPS so low-star solutions are never pruned away.
    Optionally accepts a learned `(stage_vec, op_vec) -> score` neural scorer!
    """

    def __init__(
        self,
        eng: LoadoutSimilarityEngine,
        critic_cache: StageT0CriticCache,
        *,
        allowed_ops: frozenset[str] | None = None,
        excluded_keys: frozenset[tuple[str, int]] = frozenset(),
    ) -> None:
        self.eng = eng
        self.cache = critic_cache
        self.allowed_ops = allowed_ops
        self.excluded_keys = excluded_keys
        self._stage_profiles: dict[str, StageEnemyProfile] = {}

        # Precompute compact per-loadout physical attributes for O(400) millisecond scoring
        self._entries: list[dict[str, Any]] = []
        self._by_char: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for lo in eng.bundle.loadouts:
            cid = str(lo.operator.char_id)
            slot = int(lo.skill_slot)
            key = (cid, slot)
            if key in excluded_keys:
                continue
            if allowed_ops is not None and cid not in allowed_ops:
                continue
            m = critic_cache.get_meta(key)
            if m is None:
                continue
            f = lo.features
            ent = {
                "key": key,
                "char_id": cid,
                "skill_slot": slot,
                "rarity": int(m.rarity),
                "profession": m.profession,
                "is_ranged": bool(m.is_ranged),
                "is_hg_melee": bool(m.is_high_ground_melee),
                "is_heal": bool(m.is_heal),
                "is_manual": bool(m.is_manual),
                "is_arts": float(f.get("active_is_arts", 0.0)) >= 0.5 or float(f.get("cap_arts_damage", 0.0)) >= 0.5 or m.profession == "CASTER",
                "is_true": float(f.get("active_is_true", 0.0)) >= 0.5 or float(f.get("cap_true_damage", 0.0)) >= 0.5,
                "can_hit_air": float(f.get("ground_only_attack", 0.0)) < 0.5 or float(f.get("air_priority", 0.0)) >= 0.5,
                "is_aoe": float(f.get("max_targets", 1.0)) >= 2.0 or float(f.get("cap_aoe", 0.0)) >= 0.5,
                "dp_gen": float(f.get("cap_dp_gen", 0.0)),
                "block": float(f.get("active_block", 1.0)),
                "cost": float(m.cost),
                "dps": float(f.get("combined_cycle_dps", 300.0)),
                "range_tiles": float(f.get("active_range_tiles", 4.0)),
                "atk": float(getattr(lo.operator, "atk", 400.0)),
                "def": float(getattr(lo.operator, "defense", 200.0)),
                "hp": float(getattr(lo.operator, "max_hp", 1500.0)),
                "unit_static": m.unit_static,
            }
            self._entries.append(ent)
            self._by_char[cid].append(ent)

    def get_stage_profile(self, stage: Any, level_json: dict[str, Any] | None) -> StageEnemyProfile:
        sid = str(stage.stage_id)
        if sid in self._stage_profiles:
            return self._stage_profiles[sid]
        melee_t = sum(
            1 for row in stage.tile_grid for c in row
            if str(getattr(c, "buildable_type", "NONE")) in ("MELEE", "ALL")
        )
        ranged_t = sum(
            1 for row in stage.tile_grid for c in row
            if str(getattr(c, "buildable_type", "NONE")) in ("RANGED", "ALL")
        )
        tot = 0
        fly = hi_def = hi_res = early = 0
        defs: list[float] = []
        ress: list[float] = []
        max_atk = 300.0
        has_boss = False
        if level_json is not None:
            sched = extract_battle_schedule(stage, level_json)
            for ev in sched.spawns:
                tot += 1
                en = ev.enemy
                if str(getattr(en, "motion", "WALK")).upper() == "FLY":
                    fly += 1
                d_val = float(getattr(en, "defense", 100.0) or 100.0)
                r_val = float(getattr(en, "magic_res", 0.0) or 0.0)
                a_val = float(getattr(en, "atk", 200.0) or 200.0)
                defs.append(d_val)
                ress.append(r_val)
                if d_val >= 500.0:
                    hi_def += 1
                if r_val >= 40.0:
                    hi_res += 1
                if float(ev.spawn_time) <= 30.0:
                    early += 1
                max_atk = max(max_atk, a_val)
                if str(getattr(en, "level_type", "NORMAL")).upper() == "BOSS":
                    has_boss = True
        denom = max(1, tot)
        prof = StageEnemyProfile(
            stage_id=sid,
            total_enemies=tot,
            fly_ratio=fly / denom,
            high_def_ratio=hi_def / denom,
            high_res_ratio=hi_res / denom,
            early_rush_30s=min(1.0, early / 12.0),
            avg_def=(sum(defs) / len(defs)) if defs else 150.0,
            avg_res=(sum(ress) / len(ress)) if ress else 10.0,
            max_enemy_atk=max_atk,
            has_boss=has_boss,
            melee_tiles=melee_t,
            ranged_tiles=ranged_t,
            initial_cost=float(getattr(stage, "initial_cost", 10.0)),
        )
        self._stage_profiles[sid] = prof
        return prof

    def stage_feature_vec(self, prof: StageEnemyProfile) -> torch.Tensor:
        return torch.tensor(
            [
                min(2.0, prof.total_enemies / 60.0),
                prof.fly_ratio,
                prof.high_def_ratio,
                prof.high_res_ratio,
                prof.early_rush_30s,
                min(2.0, prof.avg_def / 600.0),
                min(1.5, prof.avg_res / 50.0),
                min(2.0, prof.max_enemy_atk / 1200.0),
                1.0 if prof.has_boss else 0.0,
                min(1.5, prof.melee_tiles / 20.0),
                min(1.5, prof.ranged_tiles / 20.0),
                min(1.5, prof.initial_cost / 20.0),
            ],
            dtype=torch.float32,
        )

    def _physics_score(self, ent: dict[str, Any], prof: StageEnemyProfile) -> float:
        # Effective DPS against stage average DEF / RES
        raw_dps = min(3000.0, ent["dps"]) / 1000.0
        if ent["is_true"]:
            eff_dps = raw_dps * 1.15
        elif ent["is_arts"]:
            eff_dps = raw_dps * max(0.25, 1.0 - prof.avg_res / 100.0) * (1.0 + 0.8 * prof.high_def_ratio)
        else:
            mit = max(0.15, 1.0 - 0.55 * prof.avg_def / max(250.0, ent["atk"] * 1.2))
            eff_dps = raw_dps * mit * (1.0 + 0.5 * prof.high_res_ratio)

        score = 1.0 * eff_dps
        # Anti-air bonus when stage has flyers
        if prof.fly_ratio > 0.05 and ent["can_hit_air"]:
            score += (1.2 if ent["profession"] == "SNIPER" else 0.6) * min(1.0, prof.fly_ratio * 3.0)
        # Early DP / low-cost opener bonus
        if ent["dp_gen"] > 0.0:
            score += 0.75 + 0.6 * prof.early_rush_30s + (0.4 if prof.initial_cost <= 12.0 else 0.0)
        elif ent["cost"] <= 14.0 and prof.early_rush_30s > 0.3:
            score += 0.35
        # Healing / sustain bonus
        if ent["is_heal"]:
            score += 0.9 + 0.5 * min(1.5, prof.max_enemy_atk / 800.0)
        # Block / frontline durability bonus
        if not ent["is_ranged"] and ent["block"] >= 2.0:
            surv = min(1.5, (ent["hp"] + ent["def"] * 2.5) / 3000.0)
            score += 0.55 * surv * (1.0 + 0.25 * (ent["block"] >= 3.0))
        # AoE bonus for dense waves
        if ent["is_aoe"] and prof.total_enemies >= 30:
            score += 0.35
        # Range coverage bonus
        score += 0.15 * min(1.5, ent["range_tiles"] / 10.0)
        # Tile balance penalty if stage severely lacks melee or ranged tiles
        if ent["is_ranged"] and prof.ranged_tiles < 3:
            score -= 0.8
        if (not ent["is_ranged"]) and (not ent["is_hg_melee"]) and prof.melee_tiles < 3:
            score -= 0.8
        return float(score)

    def retrieve(
        self,
        stage: Any,
        level_json: dict[str, Any] | None,
        *,
        k_total: int = 48,
        k_budget: int = 16,
        scorer_fn: Any = None,
        allowed_override: frozenset[str] | None = None,
    ) -> list[tuple[str, int]]:
        """Retrieve `k_total` unique operators (`k_fit` top stage-fit + `k_budget` low-star role coverage)."""
        ctx = self.cache.get_stage_ctx(stage, level_json)
        prof = self.get_stage_profile(stage, level_json)
        st_vec = self.stage_feature_vec(prof) if scorer_fn is not None else None

        # Score best loadout per unique legal operator
        best_per_op: dict[str, tuple[float, dict[str, Any]]] = {}
        legal_ents = [
            e for e in self._entries
            if self.cache.is_legal_on_stage(e["key"], ctx)
            and (allowed_override is None or e["char_id"] in allowed_override)
        ]
        learned_scores: list[float] | None = None
        if scorer_fn is not None and legal_ents:
            learned_scores = scorer_fn(st_vec, legal_ents)

        for idx, ent in enumerate(legal_ents):
            sc = self._physics_score(ent, prof)
            if learned_scores is not None:
                sc = 0.35 * sc + 0.65 * float(learned_scores[idx])
            cid = ent["char_id"]
            prev = best_per_op.get(cid)
            if prev is None or sc > prev[0]:
                best_per_op[cid] = (sc, ent)

        ranked_all = sorted(best_per_op.values(), key=lambda x: x[0], reverse=True)
        selected: list[tuple[str, int]] = []
        used: set[str] = set()

        # 1) Budget role-coverage quota (k_budget ops from <=4* first, fallback <=5*)
        role_buckets: list[tuple[str, Any, int]] = [
            ("dp", lambda e: e["dp_gen"] > 0.0 or e["profession"] == "PIONEER", 3),
            ("heal", lambda e: e["is_heal"] or e["profession"] == "MEDIC", 3),
            ("block", lambda e: (not e["is_ranged"]) and e["block"] >= 2.0 and e["profession"] in ("TANK", "WARRIOR"), 3),
            ("antiair", lambda e: e["can_hit_air"] and e["profession"] == "SNIPER", 3),
            ("arts", lambda e: e["is_arts"] or e["profession"] == "CASTER", 2),
            ("flex", lambda e: e["profession"] in ("WARRIOR", "SPECIAL", "SUPPORT"), 2),
        ]
        budget_selected: list[tuple[str, int]] = []
        for _rname, pred, quota in role_buckets:
            got = 0
            for max_r in (4, 5):
                for _sc, ent in ranked_all:
                    if got >= quota or len(budget_selected) >= k_budget:
                        break
                    cid = ent["char_id"]
                    if cid in used or ent["rarity"] > max_r:
                        continue
                    if pred(ent):
                        used.add(cid)
                        budget_selected.append(ent["key"])
                        got += 1
                if got >= quota:
                    break

        # 2) Top stage-fit ops across all rarities
        k_fit = max(0, k_total - len(budget_selected))
        for _sc, ent in ranked_all:
            if len(selected) >= k_fit:
                break
            cid = ent["char_id"]
            if cid in used:
                continue
            used.add(cid)
            selected.append(ent["key"])

        selected.extend(budget_selected)
        # Fill any shortfall
        if len(selected) < k_total:
            for _sc, ent in ranked_all:
                if len(selected) >= k_total:
                    break
                cid = ent["char_id"]
                if cid not in used:
                    used.add(cid)
                    selected.append(ent["key"])
        return selected[:k_total]


def candidate_recall_at_k(
    retrieved_pool: Sequence[tuple[str, int]],
    reference_squads: Sequence[Sequence[tuple[str, int]]],
) -> dict[str, float]:
    """Offline diagnostic: fraction of human reference squad ops covered by retrieved pool."""
    pool_cids = {c for c, _ in retrieved_pool}
    if not reference_squads:
        return {"mean_recall": 0.0, "best_squad_recall": 0.0, "full_cover_any": 0.0}
    recalls = []
    for sq in reference_squads:
        cids = {c for c, _ in sq}
        if not cids:
            continue
        recalls.append(len(cids & pool_cids) / len(cids))
    if not recalls:
        return {"mean_recall": 0.0, "best_squad_recall": 0.0, "full_cover_any": 0.0}
    return {
        "mean_recall": round(sum(recalls) / len(recalls), 4),
        "best_squad_recall": round(max(recalls), 4),
        "full_cover_any": 1.0 if max(recalls) >= 0.9999 else 0.0,
    }
