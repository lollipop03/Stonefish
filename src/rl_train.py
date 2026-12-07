"""Vectorized CPU PPO trainer, adaptive curriculum, complexity metrics & baselines (v2).

Optimized for single-core/dual-thread low-RAM hosts:
  - Defaults to `threads=1` (avoids OpenMP barrier thrashing on tiny tensors; >2.3x faster).
  - Steps `batch_envs` environments simultaneously via `model.act_batch(...)` (~7x faster overall).
  - Adaptive curriculum weighting focuses rollouts on stages below 100% 3★ clear rate while
    retaining replay on mastered stages to prevent forgetting.
  - Per-episode randomized low-rarity operator pools train across the entire `<= max_rarity` catalog.
  - Evaluates periodically on BOTH train maps and optional held-out unseen validation maps.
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

from src.config import CHECKPOINTS_DIR
from src.fast_sim import TRIGGER_AUTO_OR_PASSIVE, TRIGGER_MANUAL_INFINITE
from src.rl_env import EpisodeOutcome, SimBackend, TacticalDeploymentEnv, render_ascii_map
from src.rl_model import TacticalTransformer, TransformerConfig


def current_rss_mb() -> float:
    """Return current process RSS in MiB on Linux."""
    try:
        with open("/proc/self/statm", "r", encoding="utf-8") as fh:
            pages = int(fh.read().split()[1])
        return (pages * os.sysconf("SC_PAGE_SIZE")) / (1024.0 * 1024.0)
    except Exception:
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


@dataclass
class PPOConfig:
    updates: int = 40
    episodes_per_update: int = 36
    batch_envs: int = 12
    ppo_epochs: int = 4
    minibatch_size: int = 64
    lr: float = 2.5e-3
    weight_decay: float = 1e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.20
    vf_coef: float = 0.50
    ent_coef_start: float = 0.018
    ent_coef_end: float = 0.002
    max_grad_norm: float = 1.0
    randomize_pool: bool = True
    curriculum: bool = True
    eval_every: int = 5
    seed: int = 42
    threads: int = 1
    checkpoint_dir: Path = CHECKPOINTS_DIR
    run_name: str = "tactical_lowstar"
    log_every: int = 2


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
    mean_auto_ratio: float
    mean_complexity: float
    mean_rarity: float
    policy_loss: float
    value_loss: float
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
    eval_complexity: float | None = None
    val_reward: float | None = None
    val_star3_rate: float | None = None
    val_clear_rate: float | None = None
    val_units: float | None = None
    val_clicks: float | None = None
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
    mean_auto_ratio: float
    mean_rarity: float
    mean_min_hp: float
    mean_complexity: float
    outcomes: tuple[EpisodeOutcome, ...]


# ------------------------------------------------------------------ Baselines & Policy Eval
def run_random_episode(
    env: TacticalDeploymentEnv,
    stage_idx: int,
    rng: np.random.Generator,
    *,
    pool_indices: Sequence[int] | None = None,
    stop_prob: float = 0.10,
) -> EpisodeOutcome:
    obs = env.reset(stage_idx, pool_indices=pool_indices)
    nu = env.num_active_units
    stop_id = env.max_units
    while True:
        u_mask = obs["unit_action_mask"].numpy()
        legal_u = np.flatnonzero(u_mask[:nu])
        can_stop = bool(u_mask[stop_id])
        if len(legal_u) == 0 or (can_stop and rng.random() < stop_prob):
            obs, _, done, outcome = env.step(stop_id, 0, 0)
        else:
            u_i = int(rng.choice(legal_u))
            legal_t = np.flatnonzero(obs["tile_action_mask"][u_i].numpy())
            t_i = int(rng.choice(legal_t))
            d_i = int(rng.integers(0, 4))
            obs, _, done, outcome = env.step(u_i, t_i, d_i)
        if done:
            assert outcome is not None
            return outcome


def run_greedy_danger_episode(
    env: TacticalDeploymentEnv,
    stage_idx: int,
    *,
    pool_indices: Sequence[int] | None = None,
) -> EpisodeOutcome:
    """DP-aware spatial danger-coverage heuristic baseline."""
    obs = env.reset(stage_idx, pool_indices=pool_indices)
    nu = env.num_active_units
    stop_id = env.max_units
    cur = env.current_stage
    cat = env.catalog
    pool = env.active_pool_indices
    dp_avail = float(cur.stage.initial_cost)
    while True:
        u_mask = obs["unit_action_mask"].numpy()
        legal_u = np.flatnonzero(u_mask[:nu])
        if len(legal_u) == 0:
            obs, _, done, outcome = env.step(stop_id, 0, 0)
            assert done and outcome is not None
            return outcome

        best_score = -1e9
        best_action = (int(legal_u[0]), 0, 0)
        for u_i in legal_u:
            u_int = int(u_i)
            c_idx = pool[u_int]
            tpl = cat.templates[c_idx]
            legal_t = np.flatnonzero(obs["tile_action_mask"][u_int].numpy())
            dps_w = float(cat.base_feats[c_idx, 13]) + 0.5 * float(cat.base_feats[c_idx, 14])
            is_heal = bool(cat.is_healer[c_idx])
            dp_penalty = max(0.0, tpl.cost - dp_avail) * 0.08
            ease_bonus = 0.08 if tpl.skill_trigger == TRIGGER_AUTO_OR_PASSIVE else (
                0.04 if tpl.skill_trigger == TRIGGER_MANUAL_INFINITE else 0.0
            )
            for t_i in legal_t:
                t_int = int(t_i)
                df = env.dir_features(u_int, t_int).numpy()
                for d_i in range(4):
                    if is_heal:
                        sc = 1.6 * float(df[d_i, 1]) + 0.4 * float(df[d_i, 3]) - 0.5 * float(cur.tile_exposure[t_int])
                    else:
                        sc = (2.0 * float(df[d_i, 1]) + 0.6 * float(df[d_i, 0]) + 0.25 * float(df[d_i, 2])) * (0.5 + dps_w)
                        if tpl.block_cnt >= 2 and cur.tile_ground_route[t_int] > 0.5:
                            sc += 0.35
                    sc = sc - dp_penalty + ease_bonus
                    if sc > best_score:
                        best_score = sc
                        best_action = (u_int, t_int, d_i)
        chosen_cost = float(cat.templates[pool[best_action[0]]].cost)
        dp_avail = max(0.0, dp_avail - chosen_cost) + 9.0
        obs, _, done, outcome = env.step(*best_action)
        if done:
            assert outcome is not None
            return outcome


def run_policy_episode(
    model: TacticalTransformer,
    env: TacticalDeploymentEnv,
    stage_idx: int,
    *,
    pool_indices: Sequence[int] | None = None,
    deterministic: bool = True,
    verify_backend: SimBackend | None = None,
) -> EpisodeOutcome:
    obs = env.reset(stage_idx, pool_indices=pool_indices)
    while True:
        u_i, t_i, d_i, _, _, _, _ = model.act(
            obs, env.tile_pair_features, env.dir_features, deterministic=deterministic
        )
        obs, _, done, outcome = env.step(u_i, t_i, d_i)
        if done:
            assert outcome is not None
            if verify_backend is not None and verify_backend != env.backend:
                return env.evaluate_current(backend=verify_backend)
            return outcome


def _summarize(label: str, outcomes: Sequence[EpisodeOutcome]) -> EvalSummary:
    be = outcomes[0].backend if outcomes else "none"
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
        mean_auto_ratio=float(np.mean([o.auto_unit_ratio for o in outcomes])),
        mean_rarity=float(np.mean([o.avg_rarity for o in outcomes])),
        mean_min_hp=float(np.mean([o.min_ally_hp_ratio for o in outcomes])),
        mean_complexity=float(np.mean([o.complexity_score for o in outcomes])),
        outcomes=tuple(outcomes),
    )


def evaluate_policy(
    model: TacticalTransformer,
    env: TacticalDeploymentEnv,
    *,
    pool_indices: Sequence[int] | None = None,
    pool_seeds: Sequence[int] | None = None,
    verify_backend: SimBackend | None = None,
    label: str = "transformer",
    batch_size: int = 12,
) -> EvalSummary:
    """Fast batched deterministic greedy evaluation across all stages (and optional multiple random pools)."""
    model.eval()
    tasks: list[tuple[int, Sequence[int] | None]] = []
    if pool_seeds:
        for sd in pool_seeds:
            p = (
                env.catalog.sample_pool(env.pool_size, canonical=True)
                if sd == 0
                else env.catalog.sample_pool(env.pool_size, rng=np.random.default_rng(sd))
            )
            for i in range(len(env.stages)):
                tasks.append((i, p))
    else:
        for i in range(len(env.stages)):
            tasks.append((i, pool_indices))

    outcomes: list[EpisodeOutcome | None] = [None] * len(tasks)
    workers = [env.clone_shared() for _ in range(min(max(1, batch_size), len(tasks)))]
    for start in range(0, len(tasks), len(workers)):
        chunk = tasks[start : start + len(workers)]
        active: list[tuple[int, TacticalDeploymentEnv, dict[str, torch.Tensor]]] = []
        for k, (st_idx, p_idx) in enumerate(chunk):
            w = workers[k]
            active.append((start + k, w, w.reset(st_idx, pool_indices=p_idx)))
        while active:
            obs_l = [item[2] for item in active]
            pf_fns = [item[1].tile_pair_features for item in active]
            df_fns = [item[1].dir_features for item in active]
            acts = model.act_batch(obs_l, pf_fns, df_fns, deterministic=True)
            nxt_active: list[tuple[int, TacticalDeploymentEnv, dict[str, torch.Tensor]]] = []
            for (slot, w, _), (u_i, t_i, d_i, _, _, _, _) in zip(active, acts):
                nobs, _, done, out = w.step(u_i, t_i, d_i)
                if done:
                    assert out is not None
                    if verify_backend is not None and verify_backend != w.backend:
                        out = w.evaluate_current(backend=verify_backend)
                    outcomes[slot] = out
                else:
                    nxt_active.append((slot, w, nobs))
            active = nxt_active

    final_outcomes = [o for o in outcomes if o is not None]
    return _summarize(label, final_outcomes)


def evaluate_random_baseline(
    env: TacticalDeploymentEnv,
    *,
    trials_per_stage: int = 4,
    seed: int = 0,
    pool_indices: Sequence[int] | None = None,
    verify_backend: SimBackend | None = None,
) -> EvalSummary:
    rng = np.random.default_rng(seed)
    outcomes: list[EpisodeOutcome] = []
    for i in range(len(env.stages)):
        for _ in range(trials_per_stage):
            o = run_random_episode(env, i, rng, pool_indices=pool_indices)
            if verify_backend is not None and verify_backend != env.backend:
                o = env.evaluate_current(backend=verify_backend)
            outcomes.append(o)
    return _summarize(f"random(x{trials_per_stage})", outcomes)


def evaluate_greedy_baseline(
    env: TacticalDeploymentEnv,
    *,
    pool_indices: Sequence[int] | None = None,
    verify_backend: SimBackend | None = None,
    label: str = "greedy-danger",
) -> EvalSummary:
    outcomes: list[EpisodeOutcome] = []
    for i in range(len(env.stages)):
        o = run_greedy_danger_episode(env, i, pool_indices=pool_indices)
        if verify_backend is not None and verify_backend != env.backend:
            o = env.evaluate_current(backend=verify_backend)
        outcomes.append(o)
    return _summarize(label, outcomes)


# ------------------------------------------------------------------ Vectorized Batched PPO Trainer
def _selection_score(ev: EvalSummary) -> float:
    """Checkpoint ranking score: prioritize 3★ rate first, then total low-complexity reward."""
    return 10.0 * ev.star3_rate + ev.mean_reward


def train_ppo(
    env: TacticalDeploymentEnv,
    model_cfg: TransformerConfig | None = None,
    ppo_cfg: PPOConfig | None = None,
    *,
    val_env: TacticalDeploymentEnv | None = None,
    resume_path: Path | None = None,
    on_update: Callable[[UpdateMetrics], None] | None = None,
) -> tuple[TacticalTransformer, list[UpdateMetrics], Path]:
    """Train `TacticalTransformer` v2 with vectorized batched rollouts, clipped PPO & curriculum."""
    cfg = ppo_cfg or PPOConfig()
    torch.set_num_threads(max(1, int(cfg.threads)))
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    if resume_path is not None and resume_path.exists():
        model, _ = TacticalTransformer.load_checkpoint(resume_path)
    else:
        model = TacticalTransformer(model_cfg or TransformerConfig())

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, cfg.updates), eta_min=cfg.lr * 0.1
    )

    ckpt_dir = Path(cfg.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / f"{cfg.run_name}.best.pt"
    last_path = ckpt_dir / f"{cfg.run_name}.last.pt"
    log_path = ckpt_dir / f"{cfg.run_name}.metrics.jsonl"

    if resume_path is None and log_path.exists():
        log_path.unlink()

    n_stages = len(env.stages)
    ema_star3 = np.full(n_stages, 0.25, dtype=np.float64)
    workers = [env.clone_shared() for _ in range(max(1, min(cfg.batch_envs, cfg.episodes_per_update)))]

    best_score = -1e9
    history: list[UpdateMetrics] = []
    total_episodes = 0

    for upd in range(1, cfg.updates + 1):
        t0 = time.perf_counter()
        model.eval()

        # Choose stages for this update using adaptive non-3★ curriculum weighting
        if cfg.curriculum and n_stages > 1:
            weights = 0.30 + (1.0 - ema_star3)
            probs = weights / weights.sum()
            stage_schedule = rng.choice(n_stages, size=cfg.episodes_per_update, p=probs).tolist()
        else:
            stage_schedule = [
                (total_episodes + ep) % n_stages for ep in range(cfg.episodes_per_update)
            ]

        # Storage for completed transition trajectories
        b_meta: list[torch.Tensor] = []
        b_tiles: list[torch.Tensor] = []
        b_tval: list[torch.Tensor] = []
        b_units: list[torch.Tensor] = []
        b_uval: list[torch.Tensor] = []
        b_en: list[torch.Tensor] = []
        b_eval: list[torch.Tensor] = []
        b_umask: list[torch.Tensor] = []
        b_tmask: list[torch.Tensor] = []
        b_pf: list[torch.Tensor] = []
        b_df: list[torch.Tensor] = []
        b_uact: list[int] = []
        b_tact: list[int] = []
        b_dact: list[int] = []
        b_old_lp: list[float] = []
        b_old_val: list[float] = []
        b_adv: list[float] = []
        b_ret: list[float] = []
        ep_outcomes: list[EpisodeOutcome] = []

        # Collect episodes in lockstep batches using `act_batch`
        for start in range(0, cfg.episodes_per_update, len(workers)):
            chunk = stage_schedule[start : start + len(workers)]
            active: list[dict] = []
            for k, st_idx in enumerate(chunk):
                w = workers[k]
                if cfg.randomize_pool:
                    p_idx = env.catalog.sample_pool(env.pool_size, rng=rng)
                else:
                    p_idx = env.default_pool
                obs0 = w.reset(int(st_idx), pool_indices=p_idx)
                active.append(
                    {
                        "w": w,
                        "st_idx": int(st_idx),
                        "obs": obs0,
                        "steps": [],
                        "rews": [],
                        "vals": [],
                    }
                )

            while active:
                obs_l = [a["obs"] for a in active]
                pf_fns = [a["w"].tile_pair_features for a in active]
                df_fns = [a["w"].dir_features for a in active]
                acts = model.act_batch(obs_l, pf_fns, df_fns, deterministic=False)

                nxt_active: list[dict] = []
                for a, (u_i, t_i, d_i, lp, val, pf, df) in zip(active, acts):
                    obs = a["obs"]
                    safe_u = min(u_i, env.max_units - 1)
                    a["steps"].append(
                        (
                            obs["meta"],
                            obs["tiles"],
                            obs["tile_valid"],
                            obs["units"],
                            obs["unit_valid"],
                            obs["enemies"],
                            obs["enemy_valid"],
                            obs["unit_action_mask"],
                            obs["tile_action_mask"][safe_u],
                            pf,
                            df,
                            u_i,
                            t_i,
                            d_i,
                            lp,
                            val,
                        )
                    )
                    a["vals"].append(val)
                    nobs, step_r, done, outcome = a["w"].step(u_i, t_i, d_i)
                    a["rews"].append(float(step_r))
                    if done:
                        assert outcome is not None
                        ep_outcomes.append(outcome)
                        s3 = 1.0 if outcome.stars == 3 else 0.0
                        ema_star3[a["st_idx"]] = 0.85 * ema_star3[a["st_idx"]] + 0.15 * s3

                        T = len(a["rews"])
                        adv_ep = [0.0] * T
                        gae = 0.0
                        vals_ep = a["vals"]
                        rews_ep = a["rews"]
                        for t_k in range(T - 1, -1, -1):
                            nv = vals_ep[t_k + 1] if t_k + 1 < T else 0.0
                            delta = rews_ep[t_k] + cfg.gamma * nv - vals_ep[t_k]
                            gae = delta + cfg.gamma * cfg.gae_lambda * gae
                            adv_ep[t_k] = gae
                        for t_k, tr in enumerate(a["steps"]):
                            b_meta.append(tr[0])
                            b_tiles.append(tr[1])
                            b_tval.append(tr[2])
                            b_units.append(tr[3])
                            b_uval.append(tr[4])
                            b_en.append(tr[5])
                            b_eval.append(tr[6])
                            b_umask.append(tr[7])
                            b_tmask.append(tr[8])
                            b_pf.append(tr[9])
                            b_df.append(tr[10])
                            b_uact.append(tr[11])
                            b_tact.append(tr[12])
                            b_dact.append(tr[13])
                            b_old_lp.append(tr[14])
                            b_old_val.append(tr[15])
                            b_adv.append(adv_ep[t_k])
                            b_ret.append(adv_ep[t_k] + vals_ep[t_k])
                    else:
                        a["obs"] = nobs
                        nxt_active.append(a)
                active = nxt_active

        total_episodes += len(ep_outcomes)
        num_steps = len(b_uact)

        buf = {
            "meta": torch.stack(b_meta),
            "tiles": torch.stack(b_tiles),
            "tile_valid": torch.stack(b_tval),
            "units": torch.stack(b_units),
            "unit_valid": torch.stack(b_uval),
            "enemies": torch.stack(b_en),
            "enemy_valid": torch.stack(b_eval),
            "unit_action_mask": torch.stack(b_umask),
            "tile_action_mask": torch.stack(b_tmask),
            "tile_pair_feats": torch.stack(b_pf),
            "dir_feats": torch.stack(b_df),
            "u_act": torch.tensor(b_uact, dtype=torch.long),
            "t_act": torch.tensor(b_tact, dtype=torch.long),
            "d_act": torch.tensor(b_dact, dtype=torch.long),
            "old_lp": torch.tensor(b_old_lp, dtype=torch.float32),
            "old_val": torch.tensor(b_old_val, dtype=torch.float32),
            "adv": torch.tensor(b_adv, dtype=torch.float32),
            "ret": torch.tensor(b_ret, dtype=torch.float32),
        }
        adv_std = buf["adv"].std(unbiased=False).clamp(min=1e-6)
        buf["adv"] = (buf["adv"] - buf["adv"].mean()) / adv_std

        frac = (upd - 1) / max(1, cfg.updates - 1)
        ent_coef = cfg.ent_coef_start + frac * (cfg.ent_coef_end - cfg.ent_coef_start)

        model.train()
        pi_losses: list[float] = []
        v_losses: list[float] = []
        ents: list[float] = []
        mb_size = min(num_steps, max(8, cfg.minibatch_size))

        for _ in range(cfg.ppo_epochs):
            perm = torch.randperm(num_steps)
            for start in range(0, num_steps, mb_size):
                idx = perm[start : start + mb_size]
                mb = {k: v[idx] for k, v in buf.items()}
                new_lp, entropy, new_val = model.evaluate_actions(mb)
                ratio = torch.exp((new_lp - mb["old_lp"]).clamp(-10.0, 10.0))
                surr1 = ratio * mb["adv"]
                surr2 = ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * mb["adv"]
                pi_loss = -torch.min(surr1, surr2).mean()

                v_clipped = mb["old_val"] + (new_val - mb["old_val"]).clamp(-cfg.clip_eps, cfg.clip_eps)
                v_loss = 0.5 * torch.max((new_val - mb["ret"]).pow(2), (v_clipped - mb["ret"]).pow(2)).mean()

                ent_mean = entropy.mean()
                loss = pi_loss + cfg.vf_coef * v_loss - ent_coef * ent_mean

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                optimizer.step()

                pi_losses.append(float(pi_loss.item()))
                v_losses.append(float(v_loss.item()))
                ents.append(float(ent_mean.item()))

        cur_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()
        elapsed = max(1e-4, time.perf_counter() - t0)

        eval_rew = eval_stars = eval_s3 = eval_clr = eval_u = eval_clk = eval_cplx = None
        val_rew = val_s3 = val_clr = val_u = val_clk = val_cplx = None
        should_eval = upd == 1 or upd == cfg.updates or (cfg.eval_every > 0 and upd % cfg.eval_every == 0)
        if should_eval:
            ev = evaluate_policy(model, env, batch_size=cfg.batch_envs)
            eval_rew, eval_stars, eval_s3, eval_clr = ev.mean_reward, ev.mean_stars, ev.star3_rate, ev.clear_rate
            eval_u, eval_clk, eval_cplx = ev.mean_units, ev.mean_clicks, ev.mean_complexity

            sel_ev = ev
            extra: dict = {
                "update": upd,
                "total_episodes": total_episodes,
                "max_rarity": env.catalog.max_rarity,
                "min_rarity": env.catalog.min_rarity,
                "auto_only": env.catalog.auto_only,
                "catalog_loadouts": env.catalog.size,
                "catalog_operators": env.catalog.unique_char_count,
                "num_train_stages": len(env.stages),
                "train_stages": [s.stage.code for s in env.stages],
                "eval_reward": round(ev.mean_reward, 4),
                "eval_star3_rate": round(ev.star3_rate, 4),
                "eval_clear_rate": round(ev.clear_rate, 4),
                "eval_units": round(ev.mean_units, 3),
                "eval_clicks": round(ev.mean_clicks, 3),
                "eval_complexity": round(ev.mean_complexity, 4),
            }
            if val_env is not None:
                vev = evaluate_policy(model, val_env, batch_size=cfg.batch_envs, label="val")
                val_rew, val_s3, val_clr = vev.mean_reward, vev.star3_rate, vev.clear_rate
                val_u, val_clk, val_cplx = vev.mean_units, vev.mean_clicks, vev.mean_complexity
                extra["val_stages"] = [s.stage.code for s in val_env.stages]
                extra["val_reward"] = round(vev.mean_reward, 4)
                extra["val_star3_rate"] = round(vev.star3_rate, 4)
                extra["val_clear_rate"] = round(vev.clear_rate, 4)
                extra["val_units"] = round(vev.mean_units, 3)
                extra["val_clicks"] = round(vev.mean_clicks, 3)
                extra["val_complexity"] = round(vev.mean_complexity, 4)
                # Equal blend of 45-map train & 12-map unseen val score to reduce small-val variance
                score = 0.50 * _selection_score(vev) + 0.50 * _selection_score(ev)
            else:
                score = _selection_score(sel_ev)

            if score >= best_score:
                best_score = score
                model.save_checkpoint(best_path, extra=extra)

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
            mean_auto_ratio=float(np.mean([o.auto_unit_ratio for o in ep_outcomes])),
            mean_complexity=float(np.mean([o.complexity_score for o in ep_outcomes])),
            mean_rarity=float(np.mean([o.avg_rarity for o in ep_outcomes])),
            policy_loss=float(np.mean(pi_losses)),
            value_loss=float(np.mean(v_losses)),
            entropy=float(np.mean(ents)),
            lr=cur_lr,
            eps_per_sec=len(ep_outcomes) / elapsed,
            rss_mb=current_rss_mb(),
            eval_reward=eval_rew,
            eval_stars=eval_stars,
            eval_star3_rate=eval_s3,
            eval_clear_rate=eval_clr,
            eval_units=eval_u,
            eval_clicks=eval_clk,
            eval_complexity=eval_cplx,
            val_reward=val_rew,
            val_star3_rate=val_s3,
            val_clear_rate=val_clr,
            val_units=val_u,
            val_clicks=val_clk,
            val_complexity=val_cplx,
        )
        history.append(m)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(m)) + "\n")
        if on_update is not None and (upd % max(1, cfg.log_every) == 0 or upd == cfg.updates or should_eval):
            on_update(m)

    model.save_checkpoint(
        last_path,
        extra={
            "update": cfg.updates,
            "total_episodes": total_episodes,
            "max_rarity": env.catalog.max_rarity,
            "num_train_stages": len(env.stages),
            "best_score": round(best_score, 4),
        },
    )
    if best_path.exists():
        best_model, _ = TacticalTransformer.load_checkpoint(best_path)
        return best_model, history, best_path
    return model, history, last_path


def format_eval_report(
    summary: EvalSummary,
    *,
    show_maps: bool = False,
    show_per_stage: bool = True,
    env: TacticalDeploymentEnv | None = None,
) -> str:
    lines = [
        f"[{summary.label} | {summary.backend}] "
        f"rew={summary.mean_reward:+.3f}  3★={summary.star3_rate*100:5.1f}%  "
        f"clr={summary.clear_rate*100:5.1f}%  stars={summary.mean_stars:.2f}/3  "
        f"kills={summary.mean_kill_rate*100:5.1f}%  u={summary.mean_units:.2f}  "
        f"clicks={summary.mean_clicks:.1f}  auto={summary.mean_auto_ratio*100:4.0f}%  "
        f"rar={summary.mean_rarity:.2f}★  hp={summary.mean_min_hp*100:3.0f}%  "
        f"cplx={summary.mean_complexity:.3f}"
    ]
    if show_per_stage and env is not None and len(summary.outcomes) == len(env.stages):
        for st, o in zip(env.stages, summary.outcomes):
            lines.append(
                f"  - {o.stage_code:<7} {'CLEAR' if o.cleared else 'FAIL ':<5} "
                f"{o.stars}★  kills={o.enemies_killed:2d}/{o.total_enemies:<2d}  "
                f"lk={o.leaked_count} dth={o.ally_deaths}  "
                f"u={o.num_deployed} clk={o.manual_skill_casts:2d} auto={o.auto_unit_ratio*100:3.0f}%  "
                f"hp={o.min_ally_hp_ratio*100:3.0f}% cplx={o.complexity_score:.2f}  rew={o.reward:+.2f}"
            )
            if show_maps:
                lines.append(render_ascii_map(st.stage, o.placements))
    return "\n".join(lines)
