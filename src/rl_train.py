"""Vectorized Real-Time CPU PPO + BC Warm-Start + Elite-3★ SIL + ExIt Trainer (v3).

Designed for low-RAM single-core/dual-thread hosts (default `threads=1`, `batch_envs=12`):
  - Steps `batch_envs` stateful C++17 `SimSession` environments simultaneously via `model.act_batch`.
  - Strictly **3★-dominant** checkpoint selection (`20 * star3_rate + reward + 2 * clear_rate`),
    optionally averaged across canonical + randomized limited-roster pools.
  - **General Interactive Tactical Heuristic** (`run_greedy_danger_episode`): vectorized deploy/redeploy,
    manual skill timing when targets/injured allies are in range, DP skill triggering, vanguard swap-out,
    and emergency low-HP death-saving retreat (zero per-map hardcoding).
  - **Optional Behavior-Cloning (BC) Warm-Start** on heuristic 3★ clears across randomized pools.
  - **Per-Stage Elite 3★ Self-Imitation Learning (SIL)** in a compact `float16` ring buffer (`<12 MB` RAM),
    retaining breakthrough 3★ clears across diverse randomized operator rosters.
  - **Auxiliary `P(3★ | s)` BCE loss** sharpening encoder representations around zero-leak/zero-death survival.
  - **Optional Expert Iteration (ExIt)** discovering new 3★ clears on hard training maps only.
  - **Optional Test-Time Search (`search_k > 1`)** picking the best lowest-complexity 3★ rollout in C++.
"""

from __future__ import annotations

import json
import os
import resource
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import CHECKPOINTS_DIR
from src.fast_sim import TRIGGER_AUTO_OR_PASSIVE, TRIGGER_MANUAL_INFINITE
from src.rl_env import EpisodeOutcome, SimBackend, TacticalDeploymentEnv, render_ascii_map
from src.rl_model import (
    TacticalTransformer,
    TransformerConfig,
    UNIT_COL_DP_GEN,
    UNIT_COL_ENEMIES_IN_RNG,
    UNIT_COL_HP_IN_RNG,
    UNIT_COL_HP_RATIO,
    UNIT_COL_INJURED_IN_RNG,
    UNIT_COL_IS_DEPLOYED,
    UNIT_COL_IS_INF,
    UNIT_COL_RECENT_DMG,
    UNIT_COL_REFUND_RATIO,
    UNIT_COL_TIME_ON_FIELD,
)


def current_rss_mb() -> float:
    try:
        with open("/proc/self/statm", "r", encoding="utf-8") as fh:
            pages = int(fh.read().split()[1])
        return (pages * os.sysconf("SC_PAGE_SIZE")) / (1024.0 * 1024.0)
    except Exception:
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


@dataclass
class PPOConfig:
    updates: int = 80
    episodes_per_update: int = 24
    batch_envs: int = 12
    ppo_epochs: int = 3
    minibatch_size: int = 64
    lr: float = 2.0e-3
    lr_min_ratio: float = 0.08
    weight_decay: float = 1e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.20
    vf_coef: float = 0.50
    aux_s3_coef: float = 0.25
    ent_coef_start: float = 0.016
    ent_coef_end: float = 0.002
    max_grad_norm: float = 1.0
    # Exploration / consolidation
    randomize_pool: bool = True
    curriculum: bool = True
    bc_trials_per_stage: int = 0       # >0 seeds Elite 3★ buffer + BC warm-start with general heuristic
    bc_epochs: int = 0
    bc_lr: float = 3.0e-3
    sil_coef: float = 0.20             # 0 disables online Elite 3★ Self-Imitation Learning
    sil_batch_size: int = 64
    sil_steps_per_epoch: int = 2
    sil_max_per_stage: int = 5
    sil_max_total_eps: int = 240
    sil_min_stars: int = 3
    bc_hard_extra_trials: int = 12     # extra jittered C++ trials on train stages with 0 seeded 3★
    exit_every: int = 0                # >0 runs hard-stage stochastic search every N updates
    exit_num_stages: int = 6
    exit_samples: int = 6
    exit_temp: float = 1.10
    # Evaluation & IO
    eval_every: int = 10
    val_pool_seeds: tuple[int, ...] = (0,)  # e.g. (0, 101, 202) blends canonical + random rosters
    seed: int = 42
    threads: int = 1
    checkpoint_dir: Path = CHECKPOINTS_DIR
    run_name: str = "tactical_v3"
    log_every: int = 5


@dataclass(frozen=True)
class UpdateMetrics:
    update: int
    total_episodes: int
    mean_reward: float
    mean_stars: float
    star3_rate: float
    clear_rate: float
    mean_kill_rate: float
    mean_units: float
    mean_clicks: float
    mean_retreats: float
    mean_redeploys: float
    mean_saves: float
    mean_steps: float
    mean_auto_ratio: float
    mean_complexity: float
    mean_rarity: float
    sil_eps: int
    sil_stages_covered: int
    policy_loss: float
    value_loss: float
    sil_loss: float
    aux_loss: float
    entropy: float
    lr: float
    eps_per_sec: float
    rss_mb: float
    eval_reward: float | None = None
    eval_stars: float | None = None
    eval_star3_rate: float | None = None
    eval_clear_rate: float | None = None
    eval_units: float | None = None
    eval_clicks: float | None = None
    eval_retreats: float | None = None
    eval_complexity: float | None = None
    val_reward: float | None = None
    val_star3_rate: float | None = None
    val_clear_rate: float | None = None
    val_units: float | None = None
    val_clicks: float | None = None
    val_retreats: float | None = None
    val_complexity: float | None = None


@dataclass(frozen=True)
class EvalSummary:
    label: str
    backend: str
    mean_reward: float
    mean_stars: float
    star3_rate: float
    clear_rate: float
    mean_kill_rate: float
    mean_units: float
    mean_clicks: float
    mean_retreats: float
    mean_redeploys: float
    mean_saves: float
    mean_steps: float
    mean_auto_ratio: float
    mean_rarity: float
    mean_min_hp: float
    mean_complexity: float
    outcomes: tuple[EpisodeOutcome, ...]


# Compact transition tuple stored in CPU memory
_RawTrans = tuple[
    dict[str, torch.Tensor],  # obs
    torch.Tensor,             # tile_action_mask[safe_u] (Nt,) bool
    torch.Tensor,             # tile_pair_feats (Nt, Fp) float32
    torch.Tensor,             # dir_feats (4, Fd) float32
    int,                      # act_id
    int,                      # t_idx
    int,                      # d_idx
    float,                    # old_lp
    float,                    # old_val
    float,                    # step_reward
]


class _CompactEpisode:
    """Memory-frugal (`float16` features) stored 3★ trajectory for Self-Imitation Learning."""

    __slots__ = ("stage_idx", "pool_sig", "stars", "reward", "length", "tensors")

    def __init__(
        self,
        stage_idx: int,
        pool_sig: tuple[int, ...],
        stars: int,
        reward: float,
        transitions: list[_RawTrans],
        gamma: float,
    ) -> None:
        self.stage_idx = int(stage_idx)
        self.pool_sig = pool_sig
        self.stars = int(stars)
        self.reward = float(reward)
        self.length = len(transitions)

        # Compute exact discounted returns for value critic supervision
        rets = np.zeros(self.length, dtype=np.float32)
        g = 0.0
        for t in range(self.length - 1, -1, -1):
            g = float(transitions[t][9]) + gamma * g
            rets[t] = g

        self.tensors: dict[str, torch.Tensor] = {
            "meta": torch.stack([tr[0]["meta"] for tr in transitions]).to(torch.float16),
            "tiles": torch.stack([tr[0]["tiles"] for tr in transitions]).to(torch.float16),
            "tile_valid": torch.stack([tr[0]["tile_valid"] for tr in transitions]),
            "units": torch.stack([tr[0]["units"] for tr in transitions]).to(torch.float16),
            "unit_valid": torch.stack([tr[0]["unit_valid"] for tr in transitions]),
            "enemies": torch.stack([tr[0]["enemies"] for tr in transitions]).to(torch.float16),
            "enemy_valid": torch.stack([tr[0]["enemy_valid"] for tr in transitions]),
            "action_mask": torch.stack([tr[0]["action_mask"] for tr in transitions]),
            "tile_action_mask": torch.stack([tr[1] for tr in transitions]),
            "tile_pair_feats": torch.stack([tr[2] for tr in transitions]).to(torch.float16),
            "dir_feats": torch.stack([tr[3] for tr in transitions]).to(torch.float16),
            "act_id": torch.tensor([tr[4] for tr in transitions], dtype=torch.int16),
            "t_act": torch.tensor([tr[5] for tr in transitions], dtype=torch.int16),
            "d_act": torch.tensor([tr[6] for tr in transitions], dtype=torch.int8),
            "ret": torch.from_numpy(rets),
            "is_s3": torch.full((self.length,), 1.0 if stars == 3 else 0.0, dtype=torch.float32),
        }


class EliteStar3Buffer:
    """Per-stage capped elite 3★ replay buffer preserving operator-roster diversity."""

    def __init__(self, *, max_per_stage: int = 4, max_total_eps: int = 160, gamma: float = 0.99) -> None:
        self.max_per_stage = max(1, int(max_per_stage))
        self.max_total_eps = max(4, int(max_total_eps))
        self.gamma = float(gamma)
        self.by_stage: dict[int, list[_CompactEpisode]] = {}

    @property
    def num_episodes(self) -> int:
        return sum(len(v) for v in self.by_stage.values())

    @property
    def num_stages_covered(self) -> int:
        return sum(1 for v in self.by_stage.values() if any(ep.stars == 3 for ep in v))

    def add(
        self,
        stage_idx: int,
        pool_indices: Sequence[int],
        outcome: EpisodeOutcome,
        transitions: list[_RawTrans],
        *,
        min_stars: int = 3,
    ) -> bool:
        if not transitions or not outcome.cleared or outcome.stars < min_stars:
            return False
        sig = tuple(sorted(int(x) for x in pool_indices))
        bucket = self.by_stage.setdefault(stage_idx, [])
        key_new = (outcome.stars, outcome.reward)

        # If same pool signature exists, replace only if strictly better (e.g., lower complexity 3★!)
        for k, old in enumerate(bucket):
            if old.pool_sig == sig:
                if (outcome.stars > old.stars) or (
                    outcome.stars == old.stars and outcome.reward > old.reward + 1e-4
                ):
                    bucket[k] = _CompactEpisode(stage_idx, sig, outcome.stars, outcome.reward, transitions, self.gamma)
                    bucket.sort(key=lambda e: (e.stars, e.reward), reverse=True)
                    return True
                return False

        if len(bucket) < self.max_per_stage:
            bucket.append(_CompactEpisode(stage_idx, sig, outcome.stars, outcome.reward, transitions, self.gamma))
            bucket.sort(key=lambda e: (e.stars, e.reward), reverse=True)
            self._enforce_global_cap()
            return True

        worst = bucket[-1]
        if key_new > (worst.stars, worst.reward):
            bucket[-1] = _CompactEpisode(stage_idx, sig, outcome.stars, outcome.reward, transitions, self.gamma)
            bucket.sort(key=lambda e: (e.stars, e.reward), reverse=True)
            self._enforce_global_cap()
            return True
        return False

    def _enforce_global_cap(self) -> None:
        while self.num_episodes > self.max_total_eps:
            # Drop the lowest-reward extra episode from the fullest stage bucket (never empty a covered stage!)
            cands = [(len(v), si) for si, v in self.by_stage.items() if len(v) > 1]
            if not cands:
                break
            cands.sort(reverse=True)
            self.by_stage[cands[0][1]].pop()

    def sample_batch(
        self,
        batch_size: int,
        rng: np.random.Generator,
        stage_weights: np.ndarray | None = None,
    ) -> dict[str, torch.Tensor] | None:
        stages = [si for si, v in self.by_stage.items() if v]
        if not stages:
            return None
        if stage_weights is not None:
            sw = np.array([max(0.1, float(stage_weights[si])) for si in stages], dtype=np.float64)
            sw /= sw.sum()
        else:
            sw = np.full(len(stages), 1.0 / len(stages), dtype=np.float64)

        chosen_stages = rng.choice(stages, size=batch_size, p=sw)
        picks: list[tuple[_CompactEpisode, int]] = []
        for si in chosen_stages:
            bucket = self.by_stage[int(si)]
            ep = bucket[int(rng.integers(0, len(bucket)))]
            ti = int(rng.integers(0, ep.length))
            picks.append((ep, ti))

        def _cat_f32(key: str) -> torch.Tensor:
            return torch.stack([ep.tensors[key][ti] for ep, ti in picks]).to(torch.float32)

        def _cat_raw(key: str, dtype: torch.dtype | None = None) -> torch.Tensor:
            t = torch.stack([ep.tensors[key][ti] for ep, ti in picks])
            return t if dtype is None else t.to(dtype)

        return {
            "meta": _cat_f32("meta"),
            "tiles": _cat_f32("tiles"),
            "tile_valid": _cat_raw("tile_valid"),
            "units": _cat_f32("units"),
            "unit_valid": _cat_raw("unit_valid"),
            "enemies": _cat_f32("enemies"),
            "enemy_valid": _cat_raw("enemy_valid"),
            "action_mask": _cat_raw("action_mask"),
            "tile_action_mask": _cat_raw("tile_action_mask"),
            "tile_pair_feats": _cat_f32("tile_pair_feats"),
            "dir_feats": _cat_f32("dir_feats"),
            "act_id": _cat_raw("act_id", torch.long),
            "t_act": _cat_raw("t_act", torch.long),
            "d_act": _cat_raw("d_act", torch.long),
            "ret": _cat_raw("ret", torch.float32),
            "is_s3": _cat_raw("is_s3", torch.float32),
        }

    def iter_all_minibatches(
        self, batch_size: int, rng: np.random.Generator
    ) -> list[dict[str, torch.Tensor]]:
        all_eps = [ep for v in self.by_stage.values() for ep in v]
        if not all_eps:
            return []
        keys_f16 = ("meta", "tiles", "units", "enemies", "tile_pair_feats", "dir_feats")
        keys_bool = ("tile_valid", "unit_valid", "enemy_valid", "action_mask", "tile_action_mask")
        merged: dict[str, torch.Tensor] = {}
        for k in keys_f16:
            merged[k] = torch.cat([ep.tensors[k] for ep in all_eps], dim=0).to(torch.float32)
        for k in keys_bool:
            merged[k] = torch.cat([ep.tensors[k] for ep in all_eps], dim=0)
        merged["act_id"] = torch.cat([ep.tensors["act_id"] for ep in all_eps], dim=0).to(torch.long)
        merged["t_act"] = torch.cat([ep.tensors["t_act"] for ep in all_eps], dim=0).to(torch.long)
        merged["d_act"] = torch.cat([ep.tensors["d_act"] for ep in all_eps], dim=0).to(torch.long)
        merged["ret"] = torch.cat([ep.tensors["ret"] for ep in all_eps], dim=0).to(torch.float32)
        merged["is_s3"] = torch.cat([ep.tensors["is_s3"] for ep in all_eps], dim=0).to(torch.float32)

        n = merged["act_id"].size(0)
        perm = torch.from_numpy(rng.permutation(n))
        batches: list[dict[str, torch.Tensor]] = []
        mb = max(8, int(batch_size))
        for start in range(0, n, mb):
            idx = perm[start : start + mb]
            batches.append({k: v[idx] for k, v in merged.items()})
        return batches


# ------------------------------------------------------------------ Baselines & General Interactive Teacher
def run_random_episode(
    env: TacticalDeploymentEnv,
    stage_idx: int,
    rng: np.random.Generator,
    *,
    pool_indices: Sequence[int] | None = None,
    hold_prob: float = 0.08,
) -> EpisodeOutcome:
    obs = env.reset(stage_idx, pool_indices=pool_indices)
    nu = env.num_active_units
    sk_off = env.act_skill_offset
    ret_off = env.act_retreat_offset
    wait_id = env.act_wait_id
    hold_id = env.act_hold_id
    while True:
        am = obs["action_mask"].numpy()
        dep_u = np.flatnonzero(am[:nu])
        sk_u = np.flatnonzero(am[sk_off : sk_off + nu])
        ret_u = np.flatnonzero(am[ret_off : ret_off + nu])
        if am[hold_id] and len(dep_u) == 0 and rng.random() < hold_prob:
            act_id, t_i, d_i = hold_id, 0, 0
        elif len(dep_u) > 0 and rng.random() < 0.72:
            u_i = int(rng.choice(dep_u))
            lt = np.flatnonzero(obs["tile_action_mask"][u_i].numpy())
            act_id, t_i, d_i = u_i, int(rng.choice(lt)), int(rng.integers(0, 4))
        elif len(sk_u) > 0 and rng.random() < 0.50:
            act_id, t_i, d_i = sk_off + int(rng.choice(sk_u)), 0, 0
        elif len(ret_u) > 0 and rng.random() < 0.05:
            act_id, t_i, d_i = ret_off + int(rng.choice(ret_u)), 0, 0
        else:
            act_id, t_i, d_i = wait_id, 0, 0
        obs, _, done, outcome = env.step(act_id, t_i, d_i)
        if done:
            assert outcome is not None
            return outcome


def _choose_heuristic_action(
    env: TacticalDeploymentEnv,
    obs: dict[str, torch.Tensor],
    *,
    rng: np.random.Generator | None = None,
    noise: float = 0.0,
) -> tuple[int, int, int]:
    """Fast vectorized general interactive Arknights heuristic (deploy/redeploy/skill/retreat/wait/hold)."""
    am = obs["action_mask"].numpy()
    units = obs["units"].numpy()
    meta = obs["meta"].numpy()
    nu = env.num_active_units
    sk_off = env.act_skill_offset
    ret_off = env.act_retreat_offset
    wait_id = env.act_wait_id
    hold_id = env.act_hold_id
    cur = env.current_stage
    cat = env.catalog
    pool = env.active_pool_indices
    nt = cur.num_tiles
    t_now = env.current_time
    dp_now = env.current_dp

    # 1) Emergency save-retreat to prevent ally deaths and protect 3★!
    ret_thresh = 0.25 if noise <= 0.0 else float(np.clip(0.26 + (rng.normal(0, 0.04) if rng is not None else 0.0), 0.16, 0.36))
    for u_i in range(nu):
        if not am[ret_off + u_i]:
            continue
        hpr = float(units[u_i, UNIT_COL_HP_RATIO])
        rdmg = float(units[u_i, UNIT_COL_RECENT_DMG])
        if hpr < ret_thresh and rdmg > 0.07:
            return ret_off + u_i, 0, 0

    # 2) Smart manual skill timing (only when useful!)
    best_sk = -1
    best_sk_sc = 0.0
    for u_i in range(nu):
        if not am[sk_off + u_i]:
            continue
        c_idx = pool[u_i]
        tpl = cat.templates[c_idx]
        e_in = float(units[u_i, UNIT_COL_ENEMIES_IN_RNG]) * 4.0
        hp_in = float(units[u_i, UNIT_COL_HP_IN_RNG])
        inj = float(units[u_i, UNIT_COL_INJURED_IN_RNG])
        hpr = float(units[u_i, UNIT_COL_HP_RATIO])
        rdmg = float(units[u_i, UNIT_COL_RECENT_DMG])
        sc = 0.0
        if tpl.skill_dp_gain > 0.0:
            sc = 3.0 + tpl.skill_dp_gain * 0.1
        elif tpl.skill_trigger == TRIGGER_MANUAL_INFINITE and (e_in >= 1.0 or t_now >= 12.0):
            sc = 2.6
        elif tpl.skill_is_heal != 0 and inj >= 0.15:
            sc = 2.2 + inj * 2.0
        elif (not cat.is_ranged[c_idx]) and tpl.skill_defense > tpl.defense * 1.15 and tpl.skill_atk <= tpl.base_atk * 1.15:
            if hpr < 0.68 or rdmg > 0.12 or e_in >= 2.0:
                sc = 2.0 + (1.0 - hpr) * 1.5
        elif e_in >= 1.0:
            if e_in >= 2.0 or hp_in >= 0.72 or hpr < 0.65 or meta[12 + 9] >= 0.25:
                sc = 1.4 + 0.35 * e_in + 0.8 * hp_in
            elif meta[12 + 8] <= 0.30:  # late wave cleanup
                sc = 1.1
        if sc > best_sk_sc:
            best_sk_sc = sc
            best_sk = u_i
    if best_sk >= 0:
        return sk_off + best_sk, 0, 0

    # 3) Vectorized deploy / redeploy selection
    dep_u = np.flatnonzero(am[:nu])
    if dep_u.size > 0:
        active_cnt = int((units[:nu, UNIT_COL_IS_DEPLOYED] > 0.5).sum())
        has_heal_dep = any(units[u, UNIT_COL_IS_DEPLOYED] > 0.5 and cat.is_healer[pool[u]] for u in range(nu))
        has_air_dep = any(units[u, UNIT_COL_IS_DEPLOYED] > 0.5 and cat.templates[pool[u]].air_priority for u in range(nu))
        has_arts_dep = any(
            units[u, UNIT_COL_IS_DEPLOYED] > 0.5 and (cat.templates[pool[u]].base_dmg_type == 1 or cat.templates[pool[u]].skill_dmg_type == 1)
            for u in range(nu)
        )
        melee_dep = sum(1 for u in range(nu) if units[u, UNIT_COL_IS_DEPLOYED] > 0.5 and not cat.is_ranged[pool[u]])
        min_ally_hp = float(meta[12 + 10])
        stage_air = float(cur.stage_meta_static[6])
        stage_high_def = float(cur.stage_meta_static[10])  # p90_def / 1500
        heal_cov = float(meta[25])

        # Wait briefly if only a fragile medic/expensive niche unit is ready while a cheap blocker is 1-4 DP away
        if active_cnt == 0 and t_now < 12.0:
            ready_blockers = [
                u for u in range(nu)
                if units[u, 24] > 0.5 and cat.templates[pool[u]].block_cnt >= 2 and not cat.is_ranged[pool[u]]
            ]
            if ready_blockers:
                cheapest_blk = min(cat.templates[pool[u]].cost for u in ready_blockers)
                any_blk_now = any(cat.templates[pool[int(u)]].block_cnt >= 2 and not cat.is_ranged[pool[int(u)]] for u in dep_u)
                if not any_blk_now and cheapest_blk <= dp_now + 6.0 and meta[12 + 7] < 0.15:
                    return wait_id, 0, 0

        unc_threat_buf = cur.threat_pad * np.maximum(0.0, 1.0 - 0.5 * env._dmg_cov_pad)
        unc_heal_buf = np.where(env._heal_cov_pad < 0.5, env._ally_cells_pad, 0.0)
        inv_tot = 1.0 / cur.total_threat
        unblk_near = env._tile_dyn[:nt, 8]
        d_goal = cur.tile_static_feats[:, 10]
        choke = cur.tile_static_feats[:, 12]
        t_buff = env._tile_dyn[:nt, 10]

        best_sc = -1e9
        best_act = (wait_id, 0, 0)
        tam = obs["tile_action_mask"].numpy()
        for u_raw in dep_u:
            u_i = int(u_raw)
            c_idx = pool[u_i]
            tpl = cat.templates[c_idx]
            role = cat.roles[c_idx]
            is_heal = bool(cat.is_healer[c_idx])
            if is_heal and active_cnt == 0:
                continue  # never drop a Medic with 0 allies on field!
            lt = np.flatnonzero(tam[u_i, :nt])
            if lt.size == 0:
                continue

            proj = cur.get_range_proj(cat.base_shapes[c_idx])
            if proj.idx_pad.shape[2] == 0:
                continue
            sub = proj.idx_pad[lt]  # (M, 4, K)
            dps_w = float(cat.static_feats[c_idx, 13]) + 0.5 * float(cat.static_feats[c_idx, 14])
            role_bonus = 0.0
            if active_cnt < 2 and role == "vanguard" and tpl.block_cnt >= 2:
                role_bonus += 0.75
            if melee_dep < 2 and (not cat.is_ranged[c_idx]) and tpl.block_cnt >= 2:
                role_bonus += 0.55
            if is_heal:
                if min_ally_hp < 0.72:
                    role_bonus += 1.15
                elif active_cnt >= 2 and (not has_heal_dep or heal_cov < 0.45):
                    role_bonus += 0.60
                else:
                    role_bonus -= 0.45
            if stage_air >= 0.12 and tpl.air_priority and not has_air_dep and active_cnt >= 1:
                role_bonus += 0.55
            if stage_high_def >= 0.28 and (tpl.base_dmg_type == 1 or tpl.skill_dmg_type == 1) and not has_arts_dep and active_cnt >= 2:
                role_bonus += 0.45
            if tpl.skill_trigger == TRIGGER_AUTO_OR_PASSIVE:
                role_bonus += 0.14
            elif tpl.skill_trigger == TRIGGER_MANUAL_INFINITE:
                role_bonus += 0.08
            if tpl.is_fast_redeploy and meta[12 + 9] < 0.15 and active_cnt < 3:
                role_bonus -= 0.35

            if is_heal:
                ally_c = np.minimum(1.0, env._ally_cells_pad[sub].sum(axis=2) * (1.0 / 3.0))
                unc_h = np.minimum(1.0, unc_heal_buf[sub].sum(axis=2) * (1.0 / 3.0))
                if float(ally_c.max()) <= 0.0:
                    continue
                scores = 2.0 * unc_h + 0.8 * ally_c - 0.55 * cur.tile_exposure[lt, None] + 0.15 * t_buff[lt, None] + role_bonus
            else:
                new_dng = unc_threat_buf[sub].sum(axis=2) * inv_tot
                st_dng = proj.static_danger[lt]
                st_rt = proj.static_route[lt]
                live_c = env._live_enemy_pad[sub].sum(axis=2)
                up_c = env._upcoming_enemy_pad[sub].sum(axis=2)
                cov = 1.9 * new_dng + 0.55 * st_dng + 0.25 * st_rt + 1.35 * live_c + 0.85 * up_c
                scores = cov * (0.55 + dps_w) + role_bonus + 0.20 * t_buff[lt, None] - 0.30 * cur.tile_exposure[lt, None]
                if not cat.is_ranged[c_idx]:
                    # Ground blockers prefer chokepoints / route tiles moderately close to goal & unblocked runners!
                    grd = cur.tile_ground_route[lt, None]
                    blk_b = (0.45 if tpl.block_cnt >= 2 else 0.15) * grd
                    blk_b += 0.22 * choke[lt, None] + 0.18 * (1.0 - d_goal[lt, None]) * grd
                    blk_b += 0.45 * unblk_near[lt, None] * grd
                    scores = scores + blk_b

            if noise > 0.0 and rng is not None:
                scores = scores + rng.normal(0.0, noise, size=scores.shape).astype(np.float32)

            flat_best = int(np.argmax(scores))
            sc_val = float(scores.reshape(-1)[flat_best])
            if sc_val > best_sc:
                mi = flat_best // 4
                di = flat_best % 4
                best_sc = sc_val
                best_act = (u_i, int(lt[mi]), int(di))

        if best_act[0] != wait_id and best_sc > -0.25:
            return best_act

    # 4) Tactical Vanguard swap-out when deploy limit is full and a stronger 3-block defender/medic/DPS is waiting
    active_full = float(meta[12 + 6]) >= 0.99
    if active_full and t_now >= 28.0:
        waiting_strong = [
            u for u in range(nu)
            if units[u, 24] > 0.5
            and (
                cat.templates[pool[u]].block_cnt >= 3
                or (cat.is_healer[pool[u]] and float(meta[12 + 10]) < 0.72)
                or float(cat.static_feats[pool[u], 13]) > 0.76
            )
        ]
        if waiting_strong:
            min_w_cost = min(cat.templates[pool[u]].cost for u in waiting_strong)
            for u_i in range(nu):
                if not am[ret_off + u_i]:
                    continue
                c_idx = pool[u_i]
                if cat.roles[c_idx] != "vanguard":
                    continue
                tof = float(units[u_i, UNIT_COL_TIME_ON_FIELD]) * 40.0
                blk_used = float(units[u_i, 24 + 11])
                e_in_v = float(units[u_i, UNIT_COL_ENEMIES_IN_RNG])
                refund = cat.templates[c_idx].cost * float(units[u_i, UNIT_COL_REFUND_RATIO])
                if tof >= 26.0 and blk_used <= 0.01 and e_in_v <= 0.01 and dp_now + refund >= min_w_cost:
                    return ret_off + u_i, 0, 0

    # 5) HOLD (AFK finish) when squad is healthy & well-established (also supports compact low-unit jitter during seeding!)
    if am[hold_id]:
        any_manual_dep = any(
            units[u, UNIT_COL_IS_DEPLOYED] > 0.5 and cat.templates[pool[u]].skill_trigger != TRIGGER_AUTO_OR_PASSIVE
            for u in range(nu)
        )
        if active_full and (not any_manual_dep) and float(meta[12 + 10]) > 0.80 and t_now >= 45.0:
            return hold_id, 0, 0
        if (
            noise > 0.0
            and rng is not None
            and (not any_manual_dep)
            and float(meta[12 + 10]) > 0.88
            and float(meta[24]) >= 0.48
            and t_now >= 26.0
            and int((units[:nu, UNIT_COL_IS_DEPLOYED] > 0.5).sum()) >= 3
            and rng.random() < 0.14
        ):
            return hold_id, 0, 0

    return wait_id, 0, 0


def run_greedy_danger_episode(
    env: TacticalDeploymentEnv,
    stage_idx: int,
    *,
    pool_indices: Sequence[int] | None = None,
    rng: np.random.Generator | None = None,
    noise: float = 0.0,
    record_transitions: bool = False,
) -> EpisodeOutcome | tuple[EpisodeOutcome, list[_RawTrans]]:
    """Run the general interactive tactical heuristic on `stage_idx`."""
    obs = env.reset(stage_idx, pool_indices=pool_indices)
    nu = env.max_units
    nt = env.max_tiles
    zero_pf = torch.zeros((nt, 8), dtype=torch.float32)
    zero_df = torch.zeros((4, 6), dtype=torch.float32)
    trs: list[_RawTrans] = []
    while True:
        act_id, t_i, d_i = _choose_heuristic_action(env, obs, rng=rng, noise=noise)
        if record_transitions:
            is_dep = act_id < nu
            safe_u = min(act_id, nu - 1)
            pf = env.tile_pair_features(act_id) if is_dep else zero_pf
            df = env.dir_features(act_id, t_i) if is_dep else zero_df
            next_obs, r, done, outcome = env.step(act_id, t_i, d_i)
            trs.append((obs, obs["tile_action_mask"][safe_u], pf, df, act_id, t_i, d_i, 0.0, 0.0, r))
            obs = next_obs
        else:
            obs, _, done, outcome = env.step(act_id, t_i, d_i)
        if done:
            assert outcome is not None
            return (outcome, trs) if record_transitions else outcome


def _summarize(label: str, outcomes: Sequence[EpisodeOutcome]) -> EvalSummary:
    be = outcomes[0].backend if outcomes else "none"
    if not outcomes:
        return EvalSummary(label, be, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ())
    return EvalSummary(
        label=label,
        backend=be,
        mean_reward=float(np.mean([o.reward for o in outcomes])),
        mean_stars=float(np.mean([o.stars for o in outcomes])),
        star3_rate=float(np.mean([1.0 if o.stars == 3 else 0.0 for o in outcomes])),
        clear_rate=float(np.mean([1.0 if o.cleared else 0.0 for o in outcomes])),
        mean_kill_rate=float(np.mean([o.enemies_killed / max(1, o.total_enemies) for o in outcomes])),
        mean_units=float(np.mean([o.num_deployed for o in outcomes])),
        mean_clicks=float(np.mean([o.manual_skill_casts for o in outcomes])),
        mean_retreats=float(np.mean([o.retreat_count for o in outcomes])),
        mean_redeploys=float(np.mean([o.redeploy_count for o in outcomes])),
        mean_saves=float(np.mean([o.save_retreat_count for o in outcomes])),
        mean_steps=float(np.mean([o.decision_steps for o in outcomes])),
        mean_auto_ratio=float(np.mean([o.auto_unit_ratio for o in outcomes])),
        mean_rarity=float(np.mean([o.avg_rarity for o in outcomes])),
        mean_min_hp=float(np.mean([o.min_ally_hp_ratio for o in outcomes])),
        mean_complexity=float(np.mean([o.complexity_score for o in outcomes])),
        outcomes=tuple(outcomes),
    )


def evaluate_random_baseline(
    env: TacticalDeploymentEnv,
    trials_per_stage: int = 3,
    seed: int = 0,
    pool_seeds: Sequence[int] | None = None,
) -> EvalSummary:
    rng = np.random.default_rng(seed)
    outs: list[EpisodeOutcome] = []
    if pool_seeds:
        for ps in pool_seeds:
            pool = (
                list(env.default_pool)
                if ps == 0
                else env.catalog.sample_pool(env.pool_size, rng=np.random.default_rng(ps))
            )
            for si in range(len(env.stages)):
                outs.append(run_random_episode(env, si, rng, pool_indices=pool))
        return _summarize(f"random(x{len(pool_seeds)})", outs)
    for si in range(len(env.stages)):
        for _ in range(trials_per_stage):
            outs.append(run_random_episode(env, si, rng))
    return _summarize(f"random(x{trials_per_stage})", outs)


def evaluate_greedy_baseline(
    env: TacticalDeploymentEnv,
    *,
    label: str = "greedy",
    pool_seeds: Sequence[int] | None = None,
    verify_backend: SimBackend | None = None,
) -> EvalSummary:
    outs: list[EpisodeOutcome] = []
    seeds = list(pool_seeds) if pool_seeds else [0]
    for ps in seeds:
        pool = (
            list(env.default_pool)
            if ps == 0
            else env.catalog.sample_pool(env.pool_size, rng=np.random.default_rng(ps))
        )
        for si in range(len(env.stages)):
            o = run_greedy_danger_episode(env, si, pool_indices=pool)
            assert isinstance(o, EpisodeOutcome)
            if verify_backend is not None and verify_backend != env.backend:
                o = env.evaluate_current(backend=verify_backend)
            outs.append(o)
    return _summarize(label, outs)


def evaluate_policy(
    model: TacticalTransformer,
    env: TacticalDeploymentEnv,
    *,
    pool_seeds: Sequence[int] | None = None,
    deterministic: bool = True,
    verify_backend: SimBackend | None = None,
    label: str = "policy",
    batch_size: int = 12,
    search_k: int = 1,
    search_temp: float = 0.85,
    search_seed: int = 0,
) -> EvalSummary:
    """Batched evaluation supporting canonical, multi-seed random rosters & optional `K`-rollout search."""
    model.eval()
    tasks: list[tuple[int, list[int] | None]] = []
    if pool_seeds:
        for s in pool_seeds:
            pool = (
                list(env.default_pool)
                if s == 0
                else env.catalog.sample_pool(env.pool_size, rng=np.random.default_rng(s))
            )
            for si in range(len(env.stages)):
                tasks.append((si, pool))
    else:
        for si in range(len(env.stages)):
            tasks.append((si, None))

    k_runs = max(1, int(search_k))
    if k_runs == 1:
        outcomes = _run_batched_eval_tasks(
            model, env, tasks, deterministic=deterministic, temperature=1.0,
            verify_backend=verify_backend, batch_size=batch_size,
        )
        return _summarize(label, outcomes)

    # K-rollout test-time search: 1 deterministic + (K-1) sampled -> pick highest (stars, reward)
    torch_state = torch.random.get_rng_state()
    torch.manual_seed(search_seed)
    try:
        all_candidates: list[list[tuple[EpisodeOutcome, TacticalDeploymentEnv | None]]] = [[] for _ in tasks]
        det_outs = _run_batched_eval_tasks(
            model, env, tasks, deterministic=True, temperature=1.0,
            verify_backend=None, batch_size=batch_size,
        )
        for ti, o in enumerate(det_outs):
            all_candidates[ti].append((o, None))

        # Only spend extra K-1 samples on tasks that did NOT already achieve a clean low-complexity 3★?
        # Even cleaner: expand all tasks so complexity also improves on easy stages!
        sample_tasks = [(ti, tasks[ti][0], tasks[ti][1]) for ti in range(len(tasks)) for _ in range(k_runs - 1)]
        bsz = max(1, min(batch_size, len(sample_tasks)))
        workers = [env.clone_shared() for _ in range(bsz)]
        try:
            for start in range(0, len(sample_tasks), bsz):
                chunk = sample_tasks[start : start + bsz]
                active = list(range(len(chunk)))
                obs_cur = [workers[k].reset(chunk[k][1], pool_indices=chunk[k][2]) for k in active]
                while active:
                    acts = model.act_batch(
                        [obs_cur[k] for k in active],
                        [workers[k].tile_pair_features for k in active],
                        [workers[k].dir_features for k in active],
                        deterministic=False,
                        temperature=search_temp,
                    )
                    nxt_active: list[int] = []
                    for pos, k in enumerate(active):
                        a_i, t_i, d_i, _, _, _, _ = acts[pos]
                        n_obs, _, done, out = workers[k].step(a_i, t_i, d_i)
                        if done:
                            assert out is not None
                            all_candidates[chunk[k][0]].append((out, None))
                        else:
                            obs_cur[k] = n_obs
                            nxt_active.append(k)
                    active = nxt_active
        finally:
            for w in workers:
                w.close()

        best_outs: list[EpisodeOutcome] = []
        for ti, cands in enumerate(all_candidates):
            best_o = max((o for o, _ in cands), key=lambda o: (o.stars, o.reward))
            if verify_backend is not None and verify_backend != env.backend:
                best_o = _replay_outcome_in_python(env, tasks[ti][0], tasks[ti][1], best_o)
            best_outs.append(best_o)
        return _summarize(label, best_outs)
    finally:
        torch.random.set_rng_state(torch_state)


def _replay_outcome_in_python(
    env: TacticalDeploymentEnv,
    stage_idx: int,
    pool_indices: Sequence[int] | None,
    cpp_outcome: EpisodeOutcome,
) -> EpisodeOutcome:
    env.reset(stage_idx, pool_indices=pool_indices)
    env._timeline = list(cpp_outcome.timeline)
    env._first_order = []
    env._first_hints = {}
    env._ever_deployed_u = set()
    for ev in cpp_outcome.timeline:
        if ev.kind == "DEPLOY" and ev.hint is not None and ev.pool_u_idx not in env._ever_deployed_u:
            env._ever_deployed_u.add(ev.pool_u_idx)
            env._first_order.append(ev.pool_u_idx)
            env._first_hints[ev.pool_u_idx] = ev.hint
    env._step_count = cpp_outcome.decision_steps
    return env.evaluate_current(backend="python")


def _run_batched_eval_tasks(
    model: TacticalTransformer,
    env: TacticalDeploymentEnv,
    tasks: list[tuple[int, list[int] | None]],
    *,
    deterministic: bool,
    temperature: float,
    verify_backend: SimBackend | None,
    batch_size: int,
) -> list[EpisodeOutcome]:
    bsz = max(1, min(batch_size, len(tasks)))
    workers = [env.clone_shared() for _ in range(bsz)]
    outcomes: list[EpisodeOutcome | None] = [None] * len(tasks)
    try:
        for start in range(0, len(tasks), bsz):
            chunk = tasks[start : start + bsz]
            active = list(range(len(chunk)))
            obs_cur = [workers[k].reset(chunk[k][0], pool_indices=chunk[k][1]) for k in active]
            while active:
                acts = model.act_batch(
                    [obs_cur[k] for k in active],
                    [workers[k].tile_pair_features for k in active],
                    [workers[k].dir_features for k in active],
                    deterministic=deterministic,
                    temperature=temperature,
                )
                nxt_active: list[int] = []
                for pos, k in enumerate(active):
                    a_i, t_i, d_i, _, _, _, _ = acts[pos]
                    n_obs, _, done, out = workers[k].step(a_i, t_i, d_i)
                    if done:
                        assert out is not None
                        if verify_backend is not None and verify_backend != workers[k].backend:
                            out = workers[k].evaluate_current(backend=verify_backend)
                        outcomes[start + k] = out
                    else:
                        obs_cur[k] = n_obs
                        nxt_active.append(k)
                active = nxt_active
    finally:
        for w in workers:
            w.close()
    return [o for o in outcomes if o is not None]


def _selection_score(ev: EvalSummary) -> float:
    """Strongly 3★-dominant model selection score (`3★ >> clear`, tie-broken by low-complexity reward)."""
    return 20.0 * ev.star3_rate + 2.0 * ev.clear_rate + ev.mean_reward


def format_eval_report(
    summary: EvalSummary,
    *,
    show_maps: bool = False,
    show_timelines: bool = False,
    show_per_stage: bool = True,
    env: TacticalDeploymentEnv | None = None,
) -> str:
    lines = [
        f"[{summary.label} | {summary.backend}] "
        f"3★={summary.star3_rate*100:5.1f}%  clr={summary.clear_rate*100:5.1f}%  "
        f"stars={summary.mean_stars:.2f}/3  kills={summary.mean_kill_rate*100:5.1f}%  "
        f"rew={summary.mean_reward:+.3f}  u={summary.mean_units:.1f}  "
        f"clk={summary.mean_clicks:.1f}  ret={summary.mean_retreats:.1f}(sav={summary.mean_saves:.1f})  "
        f"rdp={summary.mean_redeploys:.1f}  st={summary.mean_steps:.1f}  "
        f"auto={summary.mean_auto_ratio*100:3.0f}%  rar={summary.mean_rarity:.2f}★  "
        f"hp={summary.mean_min_hp*100:3.0f}%  cplx={summary.mean_complexity:.3f}"
    ]
    if show_per_stage:
        stage_map = {ps.stage.code: ps.stage for ps in env.stages} if env is not None else {}
        for o in summary.outcomes:
            tag = "CLEAR" if o.cleared else "FAIL "
            lines.append(
                f"  - {o.stage_code:<7s} {tag} {o.stars}★  kills={o.enemies_killed:2d}/{o.total_enemies:<2d} "
                f"lk={o.leaked_count} dth={o.ally_deaths}  u={o.num_deployed:<2d} clk={o.manual_skill_casts:2d} "
                f"ret={o.retreat_count}(s{o.save_retreat_count}) rdp={o.redeploy_count} st={o.decision_steps:2d} "
                f"auto={o.auto_unit_ratio*100:3.0f}% hp={o.min_ally_hp_ratio*100:3.0f}% "
                f"cplx={o.complexity_score:.2f} rew={o.reward:+.2f}"
            )
            if (show_maps or show_timelines) and o.stage_code in stage_map:
                lines.append(
                    render_ascii_map(
                        stage_map[o.stage_code],
                        o.placements,
                        timeline=o.timeline if (show_timelines or show_maps) else (),
                    )
                )
    return "\n".join(lines)


# ------------------------------------------------------------------ Vectorized BC + PPO + SIL + ExIt
def _seed_heuristic_buffer(
    env: TacticalDeploymentEnv,
    buf: EliteStar3Buffer,
    trials_per_stage: int,
    hard_extra_trials: int,
    randomize_pool: bool,
    rng: np.random.Generator,
    max_neg_eps: int = 60,
) -> tuple[int, int, int, list[_CompactEpisode]]:
    """Collect general interactive heuristic 3★ clears + balanced non-3★ critic calibration episodes."""
    worker = env.clone_shared()
    total_runs = 0
    s3_runs = 0
    neg_eps: list[_CompactEpisode] = []
    try:
        for si in range(len(env.stages)):
            got_s3 = False
            for tr in range(trials_per_stage):
                if (not randomize_pool) or tr == 0 or (trials_per_stage >= 6 and tr == 1):
                    pool = list(env.default_pool)
                    noise = 0.0 if tr == 0 else 0.14
                else:
                    pool = env.catalog.sample_pool(env.pool_size, rng=rng)
                    noise = 0.0 if tr == 2 else 0.16
                out, trs = run_greedy_danger_episode(
                    worker, si, pool_indices=pool, rng=rng, noise=noise, record_transitions=True
                )
                assert isinstance(out, EpisodeOutcome)
                total_runs += 1
                if out.stars == 3:
                    s3_runs += 1
                    got_s3 = True
                    buf.add(si, pool, out, trs, min_stars=3)
                elif len(neg_eps) < max_neg_eps and trs and rng.random() < 0.35:
                    sig = tuple(sorted(int(x) for x in pool))
                    neg_eps.append(_CompactEpisode(si, sig, out.stars, out.reward, trs, buf.gamma))
            # Spend extra fast jittered C++ trials on hard training stages still lacking a 3★ seed
            if not got_s3 and hard_extra_trials > 0:
                for et in range(hard_extra_trials):
                    use_canon = (not randomize_pool) or (et % 2 == 0)
                    pool = list(env.default_pool) if use_canon else env.catalog.sample_pool(env.pool_size, rng=rng)
                    noise = 0.16 + 0.015 * min(10, et)
                    out, trs = run_greedy_danger_episode(
                        worker, si, pool_indices=pool, rng=rng, noise=noise, record_transitions=True
                    )
                    assert isinstance(out, EpisodeOutcome)
                    total_runs += 1
                    if out.stars == 3:
                        s3_runs += 1
                        buf.add(si, pool, out, trs, min_stars=3)
                        if len(buf.by_stage.get(si, ())) >= 2:
                            break
                    elif len(neg_eps) < max_neg_eps and trs and et == 0:
                        sig = tuple(sorted(int(x) for x in pool))
                        neg_eps.append(_CompactEpisode(si, sig, out.stars, out.reward, trs, buf.gamma))
    finally:
        worker.close()
    return total_runs, s3_runs, buf.num_stages_covered, neg_eps


def _merge_compact_batches(
    episodes: Sequence[_CompactEpisode], batch_size: int, rng: np.random.Generator
) -> list[dict[str, torch.Tensor]]:
    if not episodes:
        return []
    keys_f16 = ("meta", "tiles", "units", "enemies", "tile_pair_feats", "dir_feats")
    keys_bool = ("tile_valid", "unit_valid", "enemy_valid", "action_mask", "tile_action_mask")
    merged: dict[str, torch.Tensor] = {}
    for k in keys_f16:
        merged[k] = torch.cat([ep.tensors[k] for ep in episodes], dim=0).to(torch.float32)
    for k in keys_bool:
        merged[k] = torch.cat([ep.tensors[k] for ep in episodes], dim=0)
    merged["act_id"] = torch.cat([ep.tensors["act_id"] for ep in episodes], dim=0).to(torch.long)
    merged["t_act"] = torch.cat([ep.tensors["t_act"] for ep in episodes], dim=0).to(torch.long)
    merged["d_act"] = torch.cat([ep.tensors["d_act"] for ep in episodes], dim=0).to(torch.long)
    merged["ret"] = torch.cat([ep.tensors["ret"] for ep in episodes], dim=0).to(torch.float32)
    merged["is_s3"] = torch.cat([ep.tensors["is_s3"] for ep in episodes], dim=0).to(torch.float32)
    n = merged["act_id"].size(0)
    perm = torch.from_numpy(rng.permutation(n))
    mb = max(8, int(batch_size))
    return [{k: v[perm[s : s + mb]] for k, v in merged.items()} for s in range(0, n, mb)]


def _run_bc_warmstart(
    model: TacticalTransformer,
    buf: EliteStar3Buffer,
    neg_eps: Sequence[_CompactEpisode],
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    aux_s3_coef: float,
    rng: np.random.Generator,
) -> tuple[float, int]:
    """Supervised BC on 3★ demonstrations + balanced critic/P(3★) calibration on non-3★ episodes."""
    if epochs <= 0 or buf.num_episodes == 0:
        return 0.0, 0
    pos_eps = [ep for v in buf.by_stage.values() for ep in v]
    all_eps = list(pos_eps) + list(neg_eps)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.25)
    model.train()
    last_loss = 0.0
    total_steps = 0
    for _ in range(epochs):
        losses: list[float] = []
        for mb in _merge_compact_batches(all_eps, batch_size, rng):
            lp, _, val, s3_logit = model.evaluate_actions(mb, return_star3_logit=True)
            is_pos = mb["is_s3"] > 0.5
            # Policy cross-entropy ONLY on genuine 3★ clears; critic & P(3★) learn from BOTH 3★ and non-3★!
            bc_loss = (-lp[is_pos]).mean() if bool(is_pos.any().item()) else (lp.sum() * 0.0)
            v_loss = 0.25 * F.smooth_l1_loss(val, mb["ret"], beta=2.0)
            aux_loss = max(0.25, aux_s3_coef) * F.binary_cross_entropy_with_logits(s3_logit, mb["is_s3"])
            loss = bc_loss + v_loss + aux_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if bool(is_pos.any().item()):
                losses.append(float(bc_loss.item()))
            total_steps += int(mb["act_id"].size(0))
        sched.step()
        if losses:
            last_loss = float(np.mean(losses))
    return last_loss, total_steps


def _run_exit_discovery(
    model: TacticalTransformer,
    workers: list[TacticalDeploymentEnv],
    env: TacticalDeploymentEnv,
    buf: EliteStar3Buffer,
    stage_ema_s3: np.ndarray,
    *,
    num_stages: int,
    samples_per_stage: int,
    temperature: float,
    randomize_pool: bool,
    rng: np.random.Generator,
) -> int:
    """Expert Iteration: sample stochastic policy rollouts on hardest *training* maps to find new 3★ clears."""
    n_st = len(env.stages)
    order = np.argsort(stage_ema_s3)
    hard = [int(si) for si in order if stage_ema_s3[si] < 0.85][: max(1, min(num_stages, n_st))]
    if not hard:
        return 0
    jobs: list[tuple[int, list[int]]] = []
    for si in hard:
        for k in range(samples_per_stage):
            if (not randomize_pool) or k == 0:
                pool = list(env.default_pool)
            else:
                pool = env.catalog.sample_pool(env.pool_size, rng=rng)
            jobs.append((si, pool))

    model.eval()
    nu = env.max_units
    added = 0
    bsz = len(workers)
    for start in range(0, len(jobs), bsz):
        chunk = jobs[start : start + bsz]
        active = list(range(len(chunk)))
        obs_cur = [workers[k].reset(chunk[k][0], pool_indices=chunk[k][1]) for k in active]
        ep_trs: list[list[_RawTrans]] = [[] for _ in chunk]
        while active:
            acts = model.act_batch(
                [obs_cur[k] for k in active],
                [workers[k].tile_pair_features for k in active],
                [workers[k].dir_features for k in active],
                deterministic=False,
                temperature=temperature,
            )
            nxt: list[int] = []
            for pos, k in enumerate(active):
                a_i, t_i, d_i, lp, val, pf, df = acts[pos]
                o = obs_cur[k]
                n_obs, r, done, out = workers[k].step(a_i, t_i, d_i)
                safe_u = min(a_i, nu - 1)
                ep_trs[k].append((o, o["tile_action_mask"][safe_u], pf, df, a_i, t_i, d_i, lp, val, r))
                if done:
                    assert out is not None
                    if out.stars == 3 and buf.add(chunk[k][0], chunk[k][1], out, ep_trs[k], min_stars=3):
                        added += 1
                else:
                    obs_cur[k] = n_obs
                    nxt.append(k)
            active = nxt
    return added


def train_ppo(
    env: TacticalDeploymentEnv,
    model_cfg: TransformerConfig,
    cfg: PPOConfig,
    *,
    val_env: TacticalDeploymentEnv | None = None,
    resume_path: Path | None = None,
    on_update: Callable[[UpdateMetrics], None] | None = None,
    on_status: Callable[[str], None] | None = None,
) -> tuple[TacticalTransformer, list[UpdateMetrics], Path]:
    """Train interactive `TacticalTransformer` v3 with batched PPO + optional BC warm-start, SIL & ExIt."""
    torch.set_num_threads(max(1, int(cfg.threads)))
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    if resume_path is not None and resume_path.exists():
        model, _ = TacticalTransformer.load_checkpoint(resume_path)
    else:
        model = TacticalTransformer(model_cfg)

    sil_buf = EliteStar3Buffer(
        max_per_stage=cfg.sil_max_per_stage,
        max_total_eps=cfg.sil_max_total_eps,
        gamma=cfg.gamma,
    )

    if cfg.bc_trials_per_stage > 0:
        t_bc = time.perf_counter()
        tot_h, s3_h, st_cov, neg_eps = _seed_heuristic_buffer(
            env, sil_buf, cfg.bc_trials_per_stage, cfg.bc_hard_extra_trials, cfg.randomize_pool, rng
        )
        bc_loss = 0.0
        bc_steps = 0
        if cfg.bc_epochs > 0 and sil_buf.num_episodes > 0:
            bc_loss, bc_steps = _run_bc_warmstart(
                model,
                sil_buf,
                neg_eps,
                epochs=cfg.bc_epochs,
                batch_size=cfg.minibatch_size,
                lr=cfg.bc_lr,
                weight_decay=cfg.weight_decay,
                aux_s3_coef=cfg.aux_s3_coef,
                rng=rng,
            )
        neg_eps.clear()  # free immediately before PPO loop
        if on_status is not None:
            on_status(
                f"[BC warmstart] runs={tot_h} 3★={s3_h} ({100.0*s3_h/max(1,tot_h):.1f}%) "
                f"buf={sil_buf.num_episodes} eps ({st_cov}/{len(env.stages)} stages) "
                f"epochs={cfg.bc_epochs} loss={bc_loss:.3f} ({bc_steps} steps, {time.perf_counter()-t_bc:.1f}s)"
            )

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, cfg.updates), eta_min=cfg.lr * cfg.lr_min_ratio
    )

    cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_path = cfg.checkpoint_dir / f"{cfg.run_name}.best.pt"
    best_val_path = cfg.checkpoint_dir / f"{cfg.run_name}.best_val.pt"
    last_path = cfg.checkpoint_dir / f"{cfg.run_name}.last.pt"
    log_path = cfg.checkpoint_dir / f"{cfg.run_name}.metrics.jsonl"

    history: list[UpdateMetrics] = []
    best_score = -1e9
    best_val_score = -1e9
    total_episodes = 0
    num_stages = len(env.stages)
    nu = env.max_units
    stage_ema_s3 = np.zeros(num_stages, dtype=np.float64)
    stage_ema_seen = np.zeros(num_stages, dtype=bool)

    bsz = max(1, min(cfg.batch_envs, cfg.episodes_per_update))
    workers = [env.clone_shared() for _ in range(bsz)]

    try:
        for upd in range(1, cfg.updates + 1):
            t0 = time.perf_counter()

            # Zone-of-Proximal-Development (ZPD) curriculum:
            # concentrate on learnable stages (0.05..0.85) & stages with a known 3★ in SIL buffer,
            # retain mastered stages (0.40), and avoid drowning PPO in currently-unsolvable 0★ noise (0.50).
            if cfg.curriculum and num_stages > 1:
                weights = np.empty(num_stages, dtype=np.float64)
                for si in range(num_stages):
                    if not stage_ema_seen[si]:
                        weights[si] = 1.25
                    else:
                        e = stage_ema_s3[si]
                        has_seed = si in sil_buf.by_stage and len(sil_buf.by_stage[si]) > 0
                        if e > 0.85:
                            weights[si] = 0.40
                        elif e >= 0.05:
                            weights[si] = 1.15 + 0.55 * (1.0 - e)
                        else:
                            weights[si] = 1.15 if has_seed else 0.50
                probs = weights / weights.sum()
                if cfg.episodes_per_update >= num_stages:
                    stage_seq = list(range(num_stages))
                    extra_n = cfg.episodes_per_update - num_stages
                    if extra_n > 0:
                        stage_seq.extend(int(x) for x in rng.choice(num_stages, size=extra_n, p=probs))
                else:
                    stage_seq = [int(x) for x in rng.choice(num_stages, size=cfg.episodes_per_update, p=probs)]
                rng.shuffle(stage_seq)
            else:
                probs = np.full(num_stages, 1.0 / max(1, num_stages), dtype=np.float64)
                stage_seq = [((upd - 1) * cfg.episodes_per_update + i) % num_stages for i in range(cfg.episodes_per_update)]

            # Collect `episodes_per_update` interactive episodes in lockstep batches
            model.eval()
            ep_records: list[tuple[int, list[int], list[_RawTrans], EpisodeOutcome]] = []
            next_job = 0
            active_slots: list[int] = []
            slot_stage: list[int] = [0] * bsz
            slot_pool: list[list[int]] = [[] for _ in range(bsz)]
            slot_obs: list[dict[str, torch.Tensor] | None] = [None] * bsz
            slot_trs: list[list[_RawTrans]] = [[] for _ in range(bsz)]

            def _start_slot(k: int) -> bool:
                nonlocal next_job
                if next_job >= len(stage_seq):
                    return False
                si = stage_seq[next_job]
                # Keep ~20% canonical mix even when randomizing so both canonical & random rosters shine
                use_rand = cfg.randomize_pool and (rng.random() < 0.82)
                pool = (
                    env.catalog.sample_pool(env.pool_size, rng=rng)
                    if use_rand
                    else list(env.default_pool)
                )
                next_job += 1
                slot_stage[k] = si
                slot_pool[k] = pool
                slot_trs[k] = []
                slot_obs[k] = workers[k].reset(si, pool_indices=pool)
                return True

            for k in range(bsz):
                if _start_slot(k):
                    active_slots.append(k)

            while active_slots:
                acts = model.act_batch(
                    [slot_obs[k] for k in active_slots],  # type: ignore[misc]
                    [workers[k].tile_pair_features for k in active_slots],
                    [workers[k].dir_features for k in active_slots],
                    deterministic=False,
                )
                nxt_active: list[int] = []
                for pos, k in enumerate(active_slots):
                    a_i, t_i, d_i, lp, val, pf, df = acts[pos]
                    o = slot_obs[k]
                    assert o is not None
                    n_obs, r, done, out = workers[k].step(a_i, t_i, d_i)
                    safe_u = min(a_i, nu - 1)
                    slot_trs[k].append((o, o["tile_action_mask"][safe_u], pf, df, a_i, t_i, d_i, lp, val, r))
                    if done:
                        assert out is not None
                        ep_records.append((slot_stage[k], slot_pool[k], slot_trs[k], out))
                        if cfg.sil_coef > 0.0 and out.stars >= cfg.sil_min_stars:
                            sil_buf.add(slot_stage[k], slot_pool[k], out, slot_trs[k], min_stars=cfg.sil_min_stars)
                        si = slot_stage[k]
                        is_s3 = 1.0 if out.stars == 3 else 0.0
                        stage_ema_s3[si] = is_s3 if not stage_ema_seen[si] else (0.80 * stage_ema_s3[si] + 0.20 * is_s3)
                        stage_ema_seen[si] = True
                        if _start_slot(k):
                            nxt_active.append(k)
                    else:
                        slot_obs[k] = n_obs
                        nxt_active.append(k)
                active_slots = nxt_active

            total_episodes += len(ep_records)
            ep_outcomes = [rec[3] for rec in ep_records]

            # Optional Expert Iteration (ExIt) boost on hard training maps
            if cfg.exit_every > 0 and upd % cfg.exit_every == 0 and cfg.sil_coef > 0.0:
                n_add = _run_exit_discovery(
                    model,
                    workers,
                    env,
                    sil_buf,
                    stage_ema_s3,
                    num_stages=cfg.exit_num_stages,
                    samples_per_stage=cfg.exit_samples,
                    temperature=cfg.exit_temp,
                    randomize_pool=cfg.randomize_pool,
                    rng=rng,
                )
                if on_status is not None and n_add > 0:
                    on_status(
                        f"  [ExIt upd={upd:03d}] +{n_add} elite 3★ clears -> "
                        f"buf={sil_buf.num_episodes} eps ({sil_buf.num_stages_covered}/{num_stages} stages)"
                    )

            # Build flattened GAE rollout buffer
            b_meta, b_tiles, b_tv, b_units, b_uv, b_en, b_ev = [], [], [], [], [], [], []
            b_am, b_tm, b_pf, b_df = [], [], [], []
            b_aid, b_tact, b_dact, b_old_lp, b_old_val, b_adv, b_ret, b_s3 = [], [], [], [], [], [], [], []

            for _, _, trs, out in ep_records:
                t_len = len(trs)
                s3_lbl = 1.0 if out.stars == 3 else 0.0
                adv_arr = np.zeros(t_len, dtype=np.float32)
                gae = 0.0
                for t in range(t_len - 1, -1, -1):
                    v_cur = trs[t][8]
                    v_nxt = trs[t + 1][8] if t + 1 < t_len else 0.0
                    delta = trs[t][9] + cfg.gamma * v_nxt - v_cur
                    gae = delta + cfg.gamma * cfg.gae_lambda * gae
                    adv_arr[t] = gae
                for t, tr in enumerate(trs):
                    o = tr[0]
                    b_meta.append(o["meta"])
                    b_tiles.append(o["tiles"])
                    b_tv.append(o["tile_valid"])
                    b_units.append(o["units"])
                    b_uv.append(o["unit_valid"])
                    b_en.append(o["enemies"])
                    b_ev.append(o["enemy_valid"])
                    b_am.append(o["action_mask"])
                    b_tm.append(tr[1])
                    b_pf.append(tr[2])
                    b_df.append(tr[3])
                    b_aid.append(tr[4])
                    b_tact.append(tr[5])
                    b_dact.append(tr[6])
                    b_old_lp.append(tr[7])
                    b_old_val.append(tr[8])
                    b_adv.append(float(adv_arr[t]))
                    b_ret.append(float(adv_arr[t] + tr[8]))
                    b_s3.append(s3_lbl)

            num_steps = len(b_aid)
            buf = {
                "meta": torch.stack(b_meta),
                "tiles": torch.stack(b_tiles),
                "tile_valid": torch.stack(b_tv),
                "units": torch.stack(b_units),
                "unit_valid": torch.stack(b_uv),
                "enemies": torch.stack(b_en),
                "enemy_valid": torch.stack(b_ev),
                "action_mask": torch.stack(b_am),
                "tile_action_mask": torch.stack(b_tm),
                "tile_pair_feats": torch.stack(b_pf),
                "dir_feats": torch.stack(b_df),
                "act_id": torch.tensor(b_aid, dtype=torch.long),
                "t_act": torch.tensor(b_tact, dtype=torch.long),
                "d_act": torch.tensor(b_dact, dtype=torch.long),
                "old_lp": torch.tensor(b_old_lp, dtype=torch.float32),
                "old_val": torch.tensor(b_old_val, dtype=torch.float32),
                "adv": torch.tensor(b_adv, dtype=torch.float32),
                "ret": torch.tensor(b_ret, dtype=torch.float32),
                "is_s3": torch.tensor(b_s3, dtype=torch.float32),
            }
            buf["adv"] = (buf["adv"] - buf["adv"].mean()) / buf["adv"].std(unbiased=False).clamp(min=1e-6)

            frac = (upd - 1) / max(1, cfg.updates - 1)
            ent_coef = cfg.ent_coef_start + frac * (cfg.ent_coef_end - cfg.ent_coef_start)

            model.train()
            pi_losses, v_losses, sil_losses, aux_losses, ents = [], [], [], [], []
            mb_size = min(num_steps, max(8, cfg.minibatch_size))

            for _ in range(cfg.ppo_epochs):
                perm = torch.randperm(num_steps)
                for start in range(0, num_steps, mb_size):
                    idx = perm[start : start + mb_size]
                    mb = {k: v[idx] for k, v in buf.items()}
                    new_lp, entropy, new_val, s3_logit = model.evaluate_actions(mb, return_star3_logit=True)
                    ratio = torch.exp((new_lp - mb["old_lp"]).clamp(-10.0, 10.0))
                    surr1 = ratio * mb["adv"]
                    surr2 = ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * mb["adv"]
                    pi_loss = -torch.min(surr1, surr2).mean()

                    v_clipped = mb["old_val"] + (new_val - mb["old_val"]).clamp(-cfg.clip_eps, cfg.clip_eps)
                    v_loss = 0.5 * torch.max((new_val - mb["ret"]).pow(2), (v_clipped - mb["ret"]).pow(2)).mean()

                    aux_loss = F.binary_cross_entropy_with_logits(s3_logit, mb["is_s3"])
                    ent_mean = entropy.mean()
                    loss = pi_loss + cfg.vf_coef * v_loss + cfg.aux_s3_coef * aux_loss - ent_coef * ent_mean

                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                    optimizer.step()

                    pi_losses.append(float(pi_loss.item()))
                    v_losses.append(float(v_loss.item()))
                    aux_losses.append(float(aux_loss.item()))
                    ents.append(float(ent_mean.item()))

                # Compact Elite-3★ SIL consolidation steps per PPO epoch
                if cfg.sil_coef > 0.0 and sil_buf.num_episodes > 0:
                    for _ in range(max(1, int(cfg.sil_steps_per_epoch))):
                        s_mb = sil_buf.sample_batch(cfg.sil_batch_size, rng, stage_weights=probs)
                        if s_mb is None:
                            break
                        s_lp, _, s_val, s_s3 = model.evaluate_actions(s_mb, return_star3_logit=True)
                        adv_pos = (s_mb["ret"] - s_val.detach()).clamp(min=0.25, max=4.0) / 2.0
                        sl = (adv_pos * (-s_lp).clamp(max=8.0)).mean()
                        sv = 0.20 * F.smooth_l1_loss(s_val, s_mb["ret"], beta=2.0)
                        sa = cfg.aux_s3_coef * F.binary_cross_entropy_with_logits(s_s3, s_mb["is_s3"])
                        tot_sil = cfg.sil_coef * (sl + sv + sa)
                        optimizer.zero_grad(set_to_none=True)
                        tot_sil.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                        optimizer.step()
                        sil_losses.append(float(sl.item()))

            cur_lr = float(optimizer.param_groups[0]["lr"])
            scheduler.step()
            elapsed = max(1e-4, time.perf_counter() - t0)

            eval_rew = eval_stars = eval_s3 = eval_clr = eval_u = eval_clk = eval_ret = eval_cplx = None
            val_rew = val_s3 = val_clr = val_u = val_clk = val_ret = val_cplx = None
            should_eval = upd == 1 or upd == cfg.updates or (cfg.eval_every > 0 and upd % cfg.eval_every == 0)
            if should_eval:
                ev = evaluate_policy(model, env, batch_size=cfg.batch_envs)
                eval_rew, eval_stars, eval_s3, eval_clr = ev.mean_reward, ev.mean_stars, ev.star3_rate, ev.clear_rate
                eval_u, eval_clk, eval_ret, eval_cplx = ev.mean_units, ev.mean_clicks, ev.mean_retreats, ev.mean_complexity

                extra: dict = {
                    "update": upd,
                    "total_episodes": total_episodes,
                    "max_rarity": env.catalog.max_rarity,
                    "min_rarity": env.catalog.min_rarity,
                    "auto_only": env.catalog.auto_only,
                    "catalog_loadouts": env.catalog.size,
                    "catalog_operators": env.catalog.unique_char_count,
                    "num_train_stages": num_stages,
                    "train_stages": [s.stage.code for s in env.stages],
                    "eval_reward": round(ev.mean_reward, 4),
                    "eval_star3_rate": round(ev.star3_rate, 4),
                    "eval_clear_rate": round(ev.clear_rate, 4),
                    "eval_units": round(ev.mean_units, 3),
                    "eval_clicks": round(ev.mean_clicks, 3),
                    "eval_retreats": round(ev.mean_retreats, 3),
                    "eval_complexity": round(ev.mean_complexity, 4),
                }
                if val_env is not None:
                    v_seeds = cfg.val_pool_seeds if len(cfg.val_pool_seeds) > 1 or cfg.val_pool_seeds != (0,) else None
                    vev = evaluate_policy(
                        model, val_env, pool_seeds=v_seeds, batch_size=cfg.batch_envs, label="val"
                    )
                    val_rew, val_s3, val_clr = vev.mean_reward, vev.star3_rate, vev.clear_rate
                    val_u, val_clk, val_ret, val_cplx = vev.mean_units, vev.mean_clicks, vev.mean_retreats, vev.mean_complexity
                    extra["val_stages"] = [s.stage.code for s in val_env.stages]
                    extra["val_pool_seeds"] = list(cfg.val_pool_seeds)
                    extra["val_reward"] = round(vev.mean_reward, 4)
                    extra["val_star3_rate"] = round(vev.star3_rate, 4)
                    extra["val_clear_rate"] = round(vev.clear_rate, 4)
                    extra["val_units"] = round(vev.mean_units, 3)
                    extra["val_clicks"] = round(vev.mean_clicks, 3)
                    extra["val_retreats"] = round(vev.mean_retreats, 3)
                    extra["val_complexity"] = round(vev.mean_complexity, 4)
                    val_sc = _selection_score(vev)
                    if val_sc >= best_val_score:
                        best_val_score = val_sc
                        model.save_checkpoint(best_val_path, extra=extra)
                    score = 0.50 * val_sc + 0.50 * _selection_score(ev)
                else:
                    score = _selection_score(ev)

                if score >= best_score:
                    best_score = score
                    model.save_checkpoint(best_path, extra=extra)
                # Always save rolling last checkpoint at each eval so long runs are 100% crash-resumable!
                model.save_checkpoint(last_path, extra=extra)

            m = UpdateMetrics(
                update=upd,
                total_episodes=total_episodes,
                mean_reward=float(np.mean([o.reward for o in ep_outcomes])),
                mean_stars=float(np.mean([o.stars for o in ep_outcomes])),
                star3_rate=float(np.mean([1.0 if o.stars == 3 else 0.0 for o in ep_outcomes])),
                clear_rate=float(np.mean([1.0 if o.cleared else 0.0 for o in ep_outcomes])),
                mean_kill_rate=float(np.mean([o.enemies_killed / max(1, o.total_enemies) for o in ep_outcomes])),
                mean_units=float(np.mean([o.num_deployed for o in ep_outcomes])),
                mean_clicks=float(np.mean([o.manual_skill_casts for o in ep_outcomes])),
                mean_retreats=float(np.mean([o.retreat_count for o in ep_outcomes])),
                mean_redeploys=float(np.mean([o.redeploy_count for o in ep_outcomes])),
                mean_saves=float(np.mean([o.save_retreat_count for o in ep_outcomes])),
                mean_steps=float(np.mean([o.decision_steps for o in ep_outcomes])),
                mean_auto_ratio=float(np.mean([o.auto_unit_ratio for o in ep_outcomes])),
                mean_complexity=float(np.mean([o.complexity_score for o in ep_outcomes])),
                mean_rarity=float(np.mean([o.avg_rarity for o in ep_outcomes])),
                sil_eps=sil_buf.num_episodes,
                sil_stages_covered=sil_buf.num_stages_covered,
                policy_loss=float(np.mean(pi_losses)) if pi_losses else 0.0,
                value_loss=float(np.mean(v_losses)) if v_losses else 0.0,
                sil_loss=float(np.mean(sil_losses)) if sil_losses else 0.0,
                aux_loss=float(np.mean(aux_losses)) if aux_losses else 0.0,
                entropy=float(np.mean(ents)) if ents else 0.0,
                lr=cur_lr,
                eps_per_sec=len(ep_outcomes) / elapsed,
                rss_mb=current_rss_mb(),
                eval_reward=eval_rew,
                eval_stars=eval_stars,
                eval_star3_rate=eval_s3,
                eval_clear_rate=eval_clr,
                eval_units=eval_u,
                eval_clicks=eval_clk,
                eval_retreats=eval_ret,
                eval_complexity=eval_cplx,
                val_reward=val_rew,
                val_star3_rate=val_s3,
                val_clear_rate=val_clr,
                val_units=val_u,
                val_clicks=val_clk,
                val_retreats=val_ret,
                val_complexity=val_cplx,
            )
            history.append(m)
            with log_path.open("a" if upd > 1 else "w", encoding="utf-8") as fh:
                fh.write(json.dumps(asdict(m), ensure_ascii=False) + "\n")

            if on_update is not None and (should_eval or (cfg.log_every > 0 and upd % cfg.log_every == 0)):
                on_update(m)
    finally:
        for w in workers:
            w.close()

    model.save_checkpoint(
        last_path,
        extra={
            "update": cfg.updates,
            "total_episodes": total_episodes,
            "max_rarity": env.catalog.max_rarity,
            "min_rarity": env.catalog.min_rarity,
            "auto_only": env.catalog.auto_only,
            "train_stages": [s.stage.code for s in env.stages],
        },
    )
    if best_path.exists():
        best_model, _ = TacticalTransformer.load_checkpoint(best_path)
        return best_model, history, best_path
    return model, history, last_path


# ------------------------------------------------------------------ AlphaZero-Style ReST-EM (3★ Distillation)
@dataclass
class ReSTConfig:
    """Reinforced Self-Training (ReST-EM / Expert Iteration) optimizing 3★ rate & low complexity."""

    rounds: int = 8
    seed_heur_trials: int = 8          # Round-0 heuristic trials/stage across canon + random rosters
    seed_hard_extra: int = 24          # Extra jittered heuristic trials on hard unsolved train stages
    samples_canon: int = 4             # Stochastic policy rollouts/stage on canonical pool per round
    samples_rand: int = 6              # Stochastic policy rollouts/stage on random limited rosters per round
    miss_mult: int = 2                 # Extra sampling multiplier for stages missed by greedy K=1
    temperatures: tuple[float, ...] = (0.65, 0.90, 1.15)
    m_steps_per_round: int = 120       # Gradient steps per M-step round (stage-balanced, miss-boosted)
    batch_size: int = 64
    lr: float = 1.4e-3
    lr_min_ratio: float = 0.12
    weight_decay: float = 4e-4
    ent_bonus: float = 0.002           # Mild calibration floor to preserve search diversity
    aux_s3_coef: float = 0.30
    unlik_coef: float = 0.0            # Disabled by default (unlikelihood on WAIT suppresses DP patience!)
    max_per_stage: int = 8
    max_total_eps: int = 420
    max_neg_steps: int = 1200          # Compact memory cap for leak/death unlikelihood & critic calibration
    miss_weight_boost: float = 2.2     # Extra M-step sampling weight for stages missed by greedy K=1
    reward_temp: float = 1.8           # Softmax temperature favoring simpler / higher-reward 3★ clears
    randomize_pool: bool = True
    batch_envs: int = 12
    val_pool_seeds: tuple[int, ...] = (0,)
    seed: int = 42
    threads: int = 1
    checkpoint_dir: Path = CHECKPOINTS_DIR
    run_name: str = "tactical_rest_v3"


@dataclass(frozen=True)
class ReSTRoundMetrics:
    round_idx: int
    total_episodes: int
    new_elites: int
    buf_eps: int
    stages_covered: int
    num_stages: int
    e_step_s3_rate: float
    ce_loss: float
    unlik_loss: float
    entropy: float
    lr: float
    wall_sec: float
    rss_mb: float
    train_s3_rate: float
    train_clr_rate: float
    train_reward: float
    train_units: float
    train_clicks: float
    train_retreats: float
    train_redeploys: float
    train_complexity: float
    val_s3_rate: float | None = None
    val_clr_rate: float | None = None
    val_reward: float | None = None
    val_complexity: float | None = None


def _pack_single_step(tr: _RawTrans, ret: float, is_s3: float) -> dict[str, torch.Tensor]:
    o = tr[0]
    return {
        "meta": o["meta"].to(torch.float16),
        "tiles": o["tiles"].to(torch.float16),
        "tile_valid": o["tile_valid"],
        "units": o["units"].to(torch.float16),
        "unit_valid": o["unit_valid"],
        "enemies": o["enemies"].to(torch.float16),
        "enemy_valid": o["enemy_valid"],
        "action_mask": o["action_mask"],
        "tile_action_mask": tr[1],
        "tile_pair_feats": tr[2].to(torch.float16),
        "dir_feats": tr[3].to(torch.float16),
        "act_id": torch.tensor(tr[4], dtype=torch.int16),
        "t_act": torch.tensor(tr[5], dtype=torch.int16),
        "d_act": torch.tensor(tr[6], dtype=torch.int8),
        "ret": torch.tensor(ret, dtype=torch.float32),
        "is_s3": torch.tensor(is_s3, dtype=torch.float32),
    }


def _stack_step_dicts(items: Sequence[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    f16_keys = ("meta", "tiles", "units", "enemies", "tile_pair_feats", "dir_feats")
    bool_keys = ("tile_valid", "unit_valid", "enemy_valid", "action_mask", "tile_action_mask")
    out: dict[str, torch.Tensor] = {}
    for k in f16_keys:
        out[k] = torch.stack([it[k] for it in items]).to(torch.float32)
    for k in bool_keys:
        out[k] = torch.stack([it[k] for it in items])
    out["act_id"] = torch.stack([it["act_id"] for it in items]).to(torch.long)
    out["t_act"] = torch.stack([it["t_act"] for it in items]).to(torch.long)
    out["d_act"] = torch.stack([it["d_act"] for it in items]).to(torch.long)
    out["ret"] = torch.stack([it["ret"] for it in items]).to(torch.float32)
    out["is_s3"] = torch.stack([it["is_s3"] for it in items]).to(torch.float32)
    return out


def _sample_weighted_elite_batch(
    buf: EliteStar3Buffer,
    batch_size: int,
    rng: np.random.Generator,
    stage_weights: np.ndarray,
    reward_temp: float,
) -> dict[str, torch.Tensor] | None:
    stages = [si for si, v in buf.by_stage.items() if v]
    if not stages:
        return None
    sw = np.array([max(0.05, float(stage_weights[si])) for si in stages], dtype=np.float64)
    sw /= sw.sum()
    chosen_st = rng.choice(stages, size=batch_size, p=sw)

    picks: list[tuple[_CompactEpisode, int]] = []
    inv_t = 1.0 / max(0.2, float(reward_temp))
    for si_raw in chosen_st:
        bucket = buf.by_stage[int(si_raw)]
        if len(bucket) == 1:
            ep = bucket[0]
        else:
            rews = np.array([e.reward for e in bucket], dtype=np.float64)
            lw = (rews - rews.max()) * inv_t
            p = np.exp(np.clip(lw, -10.0, 0.0))
            p /= p.sum()
            ep = bucket[int(rng.choice(len(bucket), p=p))]
        ti = int(rng.integers(0, ep.length))
        picks.append((ep, ti))

    def _f32(k: str) -> torch.Tensor:
        return torch.stack([ep.tensors[k][ti] for ep, ti in picks]).to(torch.float32)

    def _raw(k: str, dt: torch.dtype | None = None) -> torch.Tensor:
        t = torch.stack([ep.tensors[k][ti] for ep, ti in picks])
        return t if dt is None else t.to(dt)

    return {
        "meta": _f32("meta"),
        "tiles": _f32("tiles"),
        "tile_valid": _raw("tile_valid"),
        "units": _f32("units"),
        "unit_valid": _raw("unit_valid"),
        "enemies": _f32("enemies"),
        "enemy_valid": _raw("enemy_valid"),
        "action_mask": _raw("action_mask"),
        "tile_action_mask": _raw("tile_action_mask"),
        "tile_pair_feats": _f32("tile_pair_feats"),
        "dir_feats": _f32("dir_feats"),
        "act_id": _raw("act_id", torch.long),
        "t_act": _raw("t_act", torch.long),
        "d_act": _raw("d_act", torch.long),
        "ret": _raw("ret", torch.float32),
        "is_s3": _raw("is_s3", torch.float32),
    }


def train_rest_em(
    env: TacticalDeploymentEnv,
    model_cfg: TransformerConfig,
    cfg: ReSTConfig,
    *,
    val_env: TacticalDeploymentEnv | None = None,
    resume_path: Path | None = None,
    on_round: Callable[[ReSTRoundMetrics], None] | None = None,
    on_status: Callable[[str], None] | None = None,
) -> tuple[TacticalTransformer, list[ReSTRoundMetrics], Path]:
    """Train interactive `TacticalTransformer` v3 via iterative AlphaZero-style ReST-EM 3★ distillation."""
    torch.set_num_threads(max(1, int(cfg.threads)))
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    if resume_path is not None and resume_path.exists():
        model, _ = TacticalTransformer.load_checkpoint(resume_path)
    else:
        model = TacticalTransformer(model_cfg)

    buf = EliteStar3Buffer(
        max_per_stage=cfg.max_per_stage,
        max_total_eps=cfg.max_total_eps,
        gamma=0.99,
    )
    bad_steps: list[dict[str, torch.Tensor]] = []
    num_stages = len(env.stages)
    nu = env.max_units
    total_episodes = 0

    def _record_bad_steps(trs: list[_RawTrans], out: EpisodeOutcome) -> None:
        if out.stars == 3 or not trs:
            return
        g = 0.0
        rets = [0.0] * len(trs)
        for i in range(len(trs) - 1, -1, -1):
            g = float(trs[i][9]) + 0.99 * g
            rets[i] = g
        for i, tr in enumerate(trs):
            # Capture non-WAIT/non-HOLD mistake actions for optional unlikelihood + critic calibration
            if tr[4] < 3 * nu and tr[9] <= -1.1:
                pkt = _pack_single_step(tr, rets[i], 0.0)
                if len(bad_steps) < cfg.max_neg_steps:
                    bad_steps.append(pkt)
                else:
                    bad_steps[int(rng.integers(0, cfg.max_neg_steps))] = pkt
            elif (i == len(trs) - 1 and not out.cleared and rng.random() < 0.25) or (rng.random() < 0.06):
                pkt = _pack_single_step(tr, rets[i], 0.0)
                if len(bad_steps) < cfg.max_neg_steps:
                    bad_steps.append(pkt)
                else:
                    bad_steps[int(rng.integers(0, cfg.max_neg_steps))] = pkt

    # Round-0 general interactive heuristic seeding (zero per-map hardcoding, strictly train maps only!)
    if cfg.seed_heur_trials > 0:
        t_s = time.perf_counter()
        tot_h, s3_h, st_cov, neg_eps = _seed_heuristic_buffer(
            env, buf, cfg.seed_heur_trials, cfg.seed_hard_extra, cfg.randomize_pool, rng, max_neg_eps=80
        )
        total_episodes += tot_h
        for nep in neg_eps:
            # Take up to 4 representative steps per negative episode for critic/P(3★) calibration
            pick_n = min(4, nep.length)
            for ti in rng.choice(nep.length, size=pick_n, replace=False):
                pkt = {k: nep.tensors[k][int(ti)] for k in nep.tensors}
                if len(bad_steps) < cfg.max_neg_steps:
                    bad_steps.append(pkt)
        neg_eps.clear()
        if on_status is not None:
            on_status(
                f"[ReST seed] heur runs={tot_h} 3★={s3_h} ({100.0*s3_h/max(1,tot_h):.1f}%) "
                f"buf={buf.num_episodes} eps ({st_cov}/{num_stages} stages = {100.0*st_cov/num_stages:.1f}%) "
                f"neg_steps={len(bad_steps)} ({time.perf_counter()-t_s:.1f}s)"
            )

    cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_path = cfg.checkpoint_dir / f"{cfg.run_name}.best.pt"
    best_val_path = cfg.checkpoint_dir / f"{cfg.run_name}.best_val.pt"
    best_tr_path = cfg.checkpoint_dir / f"{cfg.run_name}.best_train.pt"
    last_path = cfg.checkpoint_dir / f"{cfg.run_name}.last.pt"
    log_path = cfg.checkpoint_dir / f"{cfg.run_name}.metrics.jsonl"

    total_grad_steps = max(1, cfg.rounds * cfg.m_steps_per_round)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_grad_steps, eta_min=cfg.lr * cfg.lr_min_ratio
    )

    history: list[ReSTRoundMetrics] = []
    best_blend = -1e9
    best_val_sc = -1e9
    best_tr_sc = -1e9
    missed_stages = np.ones(num_stages, dtype=bool)
    workers = [env.clone_shared() for _ in range(max(1, cfg.batch_envs))]

    try:
        for r_idx in range(1, cfg.rounds + 1):
            t0 = time.perf_counter()
            new_elites = 0
            e_runs = 0
            e_s3 = 0

            # Skip policy E-step on Round 1 ONLY if starting from scratch (fresh random weights + heuristic seeds)
            do_estep = (r_idx > 1) or (resume_path is not None and resume_path.exists()) or (buf.num_episodes == 0)
            if do_estep:
                jobs: list[tuple[int, list[int], float]] = []
                temps = cfg.temperatures or (0.85,)
                for si in range(num_stages):
                    mult = cfg.miss_mult if missed_stages[si] else 1
                    nc = max(0, cfg.samples_canon * mult)
                    nr = max(0, cfg.samples_rand * (mult if missed_stages[si] else 1)) if cfg.randomize_pool else 0
                    for k in range(nc):
                        jobs.append((si, list(env.default_pool), float(temps[k % len(temps)])))
                    for k in range(nr):
                        pool = env.catalog.sample_pool(env.pool_size, rng=rng)
                        jobs.append((si, pool, float(temps[k % len(temps)])))
                rng.shuffle(jobs)

                model.eval()
                bsz = len(workers)
                # Group by temperature so each batched forward pass uses a single temperature
                jobs.sort(key=lambda x: x[2])
                idx_pos = 0
                while idx_pos < len(jobs):
                    cur_temp = jobs[idx_pos][2]
                    chunk: list[tuple[int, list[int], float]] = []
                    while idx_pos < len(jobs) and len(chunk) < bsz and jobs[idx_pos][2] == cur_temp:
                        chunk.append(jobs[idx_pos])
                        idx_pos += 1
                    active = list(range(len(chunk)))
                    obs_cur = [workers[k].reset(chunk[k][0], pool_indices=chunk[k][1]) for k in active]
                    ep_trs: list[list[_RawTrans]] = [[] for _ in chunk]
                    while active:
                        acts = model.act_batch(
                            [obs_cur[k] for k in active],
                            [workers[k].tile_pair_features for k in active],
                            [workers[k].dir_features for k in active],
                            deterministic=False,
                            temperature=cur_temp,
                        )
                        nxt: list[int] = []
                        for pos, k in enumerate(active):
                            a_i, t_i, d_i, lp, val, pf, df = acts[pos]
                            o = obs_cur[k]
                            n_obs, rw, done, out = workers[k].step(a_i, t_i, d_i)
                            safe_u = min(a_i, nu - 1)
                            ep_trs[k].append((o, o["tile_action_mask"][safe_u], pf, df, a_i, t_i, d_i, lp, val, rw))
                            if done:
                                assert out is not None
                                e_runs += 1
                                if out.stars == 3:
                                    e_s3 += 1
                                    if buf.add(chunk[k][0], chunk[k][1], out, ep_trs[k], min_stars=3):
                                        new_elites += 1
                                else:
                                    _record_bad_steps(ep_trs[k], out)
                            else:
                                obs_cur[k] = n_obs
                                nxt.append(k)
                        active = nxt
                total_episodes += e_runs

            # M-step: stage-balanced, miss-boosted, reward-weighted pure-3★ distillation + critic/unlikelihood
            model.train()
            st_w = np.where(missed_stages, float(cfg.miss_weight_boost), 1.0)
            ce_vals, ul_vals, ent_vals = [], [], []
            for _ in range(cfg.m_steps_per_round):
                mb = _sample_weighted_elite_batch(buf, cfg.batch_size, rng, st_w, cfg.reward_temp)
                if mb is None:
                    break
                lp, ent, val, s3_logit = model.evaluate_actions(mb, return_star3_logit=True)
                ce = (-lp).mean()
                v_loss = 0.25 * F.smooth_l1_loss(val, mb["ret"], beta=2.0)
                aux = cfg.aux_s3_coef * F.binary_cross_entropy_with_logits(s3_logit, mb["is_s3"])
                loss = ce + v_loss + aux - cfg.ent_bonus * ent.mean()

                ul_scalar = 0.0
                if bad_steps and (cfg.unlik_coef > 0.0 or cfg.aux_s3_coef > 0.0):
                    nb = min(len(bad_steps), max(8, cfg.batch_size // 3))
                    b_idx = rng.integers(0, len(bad_steps), size=nb)
                    nmb = _stack_step_dicts([bad_steps[int(j)] for j in b_idx])
                    n_lp, _, n_val, n_s3 = model.evaluate_actions(nmb, return_star3_logit=True)
                    nv = 0.20 * F.smooth_l1_loss(n_val, nmb["ret"], beta=2.0)
                    na = cfg.aux_s3_coef * F.binary_cross_entropy_with_logits(n_s3, nmb["is_s3"])
                    loss = loss + nv + na
                    if cfg.unlik_coef > 0.0:
                        non_wait = nmb["act_id"] < (3 * nu)
                        if bool(non_wait.any().item()):
                            p_bad = torch.exp(n_lp[non_wait].clamp(max=-1e-4))
                            ul = (-torch.log((1.0 - p_bad).clamp(min=1e-4))).mean()
                            loss = loss + cfg.unlik_coef * ul
                            ul_scalar = float(ul.item())

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

                ce_vals.append(float(ce.item()))
                ul_vals.append(ul_scalar)
                ent_vals.append(float(ent.mean().item()))

            # Deterministic K=1 evaluation on train (& optional unseen val)
            tr_ev = evaluate_policy(model, env, batch_size=cfg.batch_envs, label="rest-tr")
            missed_stages = np.array([o.stars < 3 for o in tr_ev.outcomes], dtype=bool)
            tr_sc = _selection_score(tr_ev)

            extra: dict = {
                "algorithm": "rest-em-v3",
                "update": r_idx,
                "round": r_idx,
                "total_episodes": total_episodes,
                "buf_eps": buf.num_episodes,
                "stages_covered": buf.num_stages_covered,
                "max_rarity": env.catalog.max_rarity,
                "min_rarity": env.catalog.min_rarity,
                "auto_only": env.catalog.auto_only,
                "train_star3_rate": round(tr_ev.star3_rate, 4),
                "train_clear_rate": round(tr_ev.clear_rate, 4),
                "train_reward": round(tr_ev.mean_reward, 4),
                "train_complexity": round(tr_ev.mean_complexity, 4),
            }
            if tr_sc >= best_tr_sc:
                best_tr_sc = tr_sc
                model.save_checkpoint(best_tr_path, extra=extra)

            val_s3 = val_clr = val_rew = val_cplx = None
            if val_env is not None:
                v_seeds = cfg.val_pool_seeds if len(cfg.val_pool_seeds) > 1 or cfg.val_pool_seeds != (0,) else None
                vev = evaluate_policy(model, val_env, pool_seeds=v_seeds, batch_size=cfg.batch_envs, label="rest-val")
                val_s3, val_clr, val_rew, val_cplx = vev.star3_rate, vev.clear_rate, vev.mean_reward, vev.mean_complexity
                extra["val_star3_rate"] = round(vev.star3_rate, 4)
                extra["val_clear_rate"] = round(vev.clear_rate, 4)
                extra["val_reward"] = round(vev.mean_reward, 4)
                extra["val_pool_seeds"] = list(cfg.val_pool_seeds)
                v_sc = _selection_score(vev)
                if v_sc >= best_val_sc:
                    best_val_sc = v_sc
                    model.save_checkpoint(best_val_path, extra=extra)
                blend = 0.50 * v_sc + 0.50 * tr_sc
            else:
                blend = tr_sc

            if blend >= best_blend:
                best_blend = blend
                model.save_checkpoint(best_path, extra=extra)
            model.save_checkpoint(last_path, extra=extra)

            rm = ReSTRoundMetrics(
                round_idx=r_idx,
                total_episodes=total_episodes,
                new_elites=new_elites,
                buf_eps=buf.num_episodes,
                stages_covered=buf.num_stages_covered,
                num_stages=num_stages,
                e_step_s3_rate=(e_s3 / e_runs) if e_runs > 0 else 0.0,
                ce_loss=float(np.mean(ce_vals)) if ce_vals else 0.0,
                unlik_loss=float(np.mean(ul_vals)) if ul_vals else 0.0,
                entropy=float(np.mean(ent_vals)) if ent_vals else 0.0,
                lr=float(optimizer.param_groups[0]["lr"]),
                wall_sec=time.perf_counter() - t0,
                rss_mb=current_rss_mb(),
                train_s3_rate=tr_ev.star3_rate,
                train_clr_rate=tr_ev.clear_rate,
                train_reward=tr_ev.mean_reward,
                train_units=tr_ev.mean_units,
                train_clicks=tr_ev.mean_clicks,
                train_retreats=tr_ev.mean_retreats,
                train_redeploys=tr_ev.mean_redeploys,
                train_complexity=tr_ev.mean_complexity,
                val_s3_rate=val_s3,
                val_clr_rate=val_clr,
                val_reward=val_rew,
                val_complexity=val_cplx,
            )
            history.append(rm)
            with log_path.open("a" if r_idx > 1 else "w", encoding="utf-8") as fh:
                fh.write(json.dumps(asdict(rm), ensure_ascii=False) + "\n")
            if on_round is not None:
                on_round(rm)
    finally:
        for w in workers:
            w.close()

    best_m, _ = TacticalTransformer.load_checkpoint(best_path if best_path.exists() else last_path)
    return best_m, history, (best_path if best_path.exists() else last_path)
