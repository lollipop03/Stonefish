"""Lightweight CPU PPO trainer, evaluation routines & baselines for `TacticalTransformer`."""

from __future__ import annotations

import json
import os
import resource
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn as nn

from src.config import CHECKPOINTS_DIR
from src.rl_env import EpisodeOutcome, SimBackend, TacticalDeploymentEnv, render_ascii_map
from src.rl_model import TacticalTransformer, TransformerConfig


def current_rss_mb() -> float:
    """Return process peak/current RSS in MiB on Linux (ru_maxrss is in KiB)."""
    try:
        with open("/proc/self/statm", "r", encoding="utf-8") as fh:
            pages = int(fh.read().split()[1])
        return (pages * os.sysconf("SC_PAGE_SIZE")) / (1024.0 * 1024.0)
    except Exception:
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


@dataclass
class PPOConfig:
    updates: int = 30
    episodes_per_update: int = 32
    ppo_epochs: int = 4
    minibatch_size: int = 64
    lr: float = 2.5e-3
    weight_decay: float = 1e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.20
    vf_coef: float = 0.50
    ent_coef_start: float = 0.04
    ent_coef_end: float = 0.005
    max_grad_norm: float = 1.0
    seed: int = 42
    threads: int = 2
    checkpoint_dir: Path = CHECKPOINTS_DIR
    run_name: str = "tactical_tiny"
    log_every: int = 1


@dataclass(frozen=True)
class UpdateMetrics:
    update: int
    total_episodes: int
    mean_reward: float
    mean_stars: float
    clear_rate: float
    mean_kill_rate: float
    mean_units: float
    policy_loss: float
    value_loss: float
    entropy: float
    lr: float
    eps_per_sec: float
    rss_mb: float
    eval_reward: float | None = None
    eval_stars: float | None = None
    eval_clear_rate: float | None = None


@dataclass(frozen=True)
class EvalSummary:
    label: str
    backend: str
    mean_reward: float
    mean_stars: float
    clear_rate: float
    mean_kill_rate: float
    mean_units: float
    outcomes: tuple[EpisodeOutcome, ...]


# ------------------------------------------------------------------ Baselines & Policy Eval
def run_random_episode(
    env: TacticalDeploymentEnv,
    stage_idx: int,
    rng: np.random.Generator,
    *,
    stop_prob: float = 0.12,
) -> EpisodeOutcome:
    obs = env.reset(stage_idx)
    nu = env.max_units
    while True:
        u_mask = obs["unit_action_mask"].numpy()
        legal_u = np.flatnonzero(u_mask[:nu])
        can_stop = bool(u_mask[nu])
        if len(legal_u) == 0 or (can_stop and rng.random() < stop_prob):
            obs, _, done, outcome = env.step(nu, 0, 0)
        else:
            u_i = int(rng.choice(legal_u))
            legal_t = np.flatnonzero(obs["tile_action_mask"][u_i].numpy())
            t_i = int(rng.choice(legal_t))
            d_i = int(rng.integers(0, 4))
            obs, _, done, outcome = env.step(u_i, t_i, d_i)
        if done:
            assert outcome is not None
            return outcome


def run_greedy_danger_episode(env: TacticalDeploymentEnv, stage_idx: int) -> EpisodeOutcome:
    """Simple spatial heuristic baseline: pick highest new danger coverage per step (DP-aware)."""
    obs = env.reset(stage_idx)
    nu = env.max_units
    cur = env.current_stage
    dp_avail = float(cur.stage.initial_cost)
    while True:
        u_mask = obs["unit_action_mask"].numpy()
        legal_u = np.flatnonzero(u_mask[:nu])
        if len(legal_u) == 0:
            obs, _, done, outcome = env.step(nu, 0, 0)
            assert done and outcome is not None
            return outcome

        best_score = -1e9
        best_action = (int(legal_u[0]), 0, 0)
        for u_i in legal_u:
            u_int = int(u_i)
            legal_t = np.flatnonzero(obs["tile_action_mask"][u_int].numpy())
            dps_w = float(cur.base_unit_feats[u_int, 13]) + 0.5 * float(cur.base_unit_feats[u_int, 14])
            is_heal = bool(cur.is_healer[u_int])
            unit_cost = float(cur.templates[u_int].cost)
            dp_penalty = max(0.0, unit_cost - dp_avail) * 0.08
            for t_i in legal_t:
                t_int = int(t_i)
                df = env.dir_features(u_int, t_int).numpy()
                for d_i in range(4):
                    if is_heal:
                        sc = 1.6 * float(df[d_i, 1]) + 0.4 * float(df[d_i, 3]) - 0.5 * float(cur.exposure_flat[cur.tile_flat_idx[t_int]])
                    else:
                        sc = (2.0 * float(df[d_i, 1]) + 0.6 * float(df[d_i, 0]) + 0.25 * float(df[d_i, 2])) * (0.5 + dps_w)
                        if cur.templates[u_int].block_cnt >= 2 and cur.route_binary[cur.tile_flat_idx[t_int]] > 0.5:
                            sc += 0.35
                    sc -= dp_penalty
                    if sc > best_score:
                        best_score = sc
                        best_action = (u_int, t_int, d_i)
        dp_avail = max(0.0, dp_avail - float(cur.templates[best_action[0]].cost)) + 8.0
        obs, _, done, outcome = env.step(*best_action)
        if done:
            assert outcome is not None
            return outcome


def run_policy_episode(
    model: TacticalTransformer,
    env: TacticalDeploymentEnv,
    stage_idx: int,
    *,
    deterministic: bool = True,
    verify_backend: SimBackend | None = None,
) -> EpisodeOutcome:
    obs = env.reset(stage_idx)
    while True:
        u_i, t_i, d_i, _, _, _ = model.act(obs, env.dir_features, deterministic=deterministic)
        obs, _, done, outcome = env.step(u_i, t_i, d_i)
        if done:
            assert outcome is not None
            if verify_backend is not None and verify_backend != env.backend:
                return env.evaluate_current(backend=verify_backend)
            return outcome


def _summarize(label: str, outcomes: Sequence[EpisodeOutcome]) -> EvalSummary:
    n = max(1, len(outcomes))
    be = outcomes[0].backend if outcomes else "none"
    return EvalSummary(
        label=label,
        backend=be,
        mean_reward=float(np.mean([o.reward for o in outcomes])),
        mean_stars=float(np.mean([o.stars for o in outcomes])),
        clear_rate=float(np.mean([1.0 if o.cleared else 0.0 for o in outcomes])),
        mean_kill_rate=float(np.mean([o.enemies_killed / max(1, o.total_enemies) for o in outcomes])),
        mean_units=float(np.mean([o.num_deployed for o in outcomes])),
        outcomes=tuple(outcomes),
    )


def evaluate_policy(
    model: TacticalTransformer,
    env: TacticalDeploymentEnv,
    *,
    verify_backend: SimBackend | None = None,
    label: str = "transformer",
) -> EvalSummary:
    model.eval()
    outcomes = [
        run_policy_episode(model, env, i, deterministic=True, verify_backend=verify_backend)
        for i in range(len(env.stages))
    ]
    return _summarize(label, outcomes)


def evaluate_random_baseline(
    env: TacticalDeploymentEnv,
    *,
    trials_per_stage: int = 8,
    seed: int = 0,
    verify_backend: SimBackend | None = None,
) -> EvalSummary:
    rng = np.random.default_rng(seed)
    outcomes: list[EpisodeOutcome] = []
    for i in range(len(env.stages)):
        for _ in range(trials_per_stage):
            o = run_random_episode(env, i, rng)
            if verify_backend is not None and verify_backend != env.backend:
                o = env.evaluate_current(backend=verify_backend)
            outcomes.append(o)
    return _summarize(f"random(x{trials_per_stage})", outcomes)


def evaluate_greedy_baseline(
    env: TacticalDeploymentEnv,
    *,
    verify_backend: SimBackend | None = None,
) -> EvalSummary:
    outcomes: list[EpisodeOutcome] = []
    for i in range(len(env.stages)):
        o = run_greedy_danger_episode(env, i)
        if verify_backend is not None and verify_backend != env.backend:
            o = env.evaluate_current(backend=verify_backend)
        outcomes.append(o)
    return _summarize("greedy-danger", outcomes)


# ------------------------------------------------------------------ PPO Trainer
def train_ppo(
    env: TacticalDeploymentEnv,
    model_cfg: TransformerConfig | None = None,
    ppo_cfg: PPOConfig | None = None,
    *,
    resume_path: Path | None = None,
    on_update: Callable[[UpdateMetrics], None] | None = None,
) -> tuple[TacticalTransformer, list[UpdateMetrics], Path]:
    """Train `TacticalTransformer` with clipped PPO + GAE on CPU."""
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

    best_eval_reward = -1e9
    history: list[UpdateMetrics] = []
    total_episodes = 0
    n_stages = len(env.stages)

    # Clear previous log for a fresh run
    if resume_path is None and log_path.exists():
        log_path.unlink()

    for upd in range(1, cfg.updates + 1):
        t0 = time.perf_counter()
        model.eval()

        # Flat Python lists of per-step tensors (tiny RAM footprint: ~200 steps per update)
        b_meta: list[torch.Tensor] = []
        b_tiles: list[torch.Tensor] = []
        b_tval: list[torch.Tensor] = []
        b_units: list[torch.Tensor] = []
        b_uval: list[torch.Tensor] = []
        b_en: list[torch.Tensor] = []
        b_eval: list[torch.Tensor] = []
        b_umask: list[torch.Tensor] = []
        b_tmask: list[torch.Tensor] = []
        b_df: list[torch.Tensor] = []
        b_uact: list[int] = []
        b_tact: list[int] = []
        b_dact: list[int] = []
        b_old_lp: list[float] = []
        b_old_val: list[float] = []
        b_adv: list[float] = []
        b_ret: list[float] = []

        ep_outcomes: list[EpisodeOutcome] = []

        for ep in range(cfg.episodes_per_update):
            stage_idx = (total_episodes + ep) % n_stages if cfg.episodes_per_update >= n_stages else int(rng.integers(0, n_stages))
            obs = env.reset(stage_idx)
            ep_rews: list[float] = []
            ep_vals: list[float] = []

            while True:
                u_i, t_i, d_i, lp, val, df = model.act(obs, env.dir_features, deterministic=False)
                b_meta.append(obs["meta"])
                b_tiles.append(obs["tiles"])
                b_tval.append(obs["tile_valid"])
                b_units.append(obs["units"])
                b_uval.append(obs["unit_valid"])
                b_en.append(obs["enemies"])
                b_eval.append(obs["enemy_valid"])
                b_umask.append(obs["unit_action_mask"])
                safe_u = min(u_i, env.max_units - 1)
                b_tmask.append(obs["tile_action_mask"][safe_u])
                b_df.append(df)
                b_uact.append(u_i)
                b_tact.append(t_i)
                b_dact.append(d_i)
                b_old_lp.append(lp)
                b_old_val.append(val)
                ep_vals.append(val)

                obs, step_r, done, outcome = env.step(u_i, t_i, d_i)
                ep_rews.append(float(step_r))
                if done:
                    assert outcome is not None
                    ep_outcomes.append(outcome)
                    break

            # GAE(lambda) backward pass for this episode
            T = len(ep_rews)
            adv_ep = [0.0] * T
            gae = 0.0
            for k in range(T - 1, -1, -1):
                next_v = ep_vals[k + 1] if k + 1 < T else 0.0
                delta = ep_rews[k] + cfg.gamma * next_v - ep_vals[k]
                gae = delta + cfg.gamma * cfg.gae_lambda * gae
                adv_ep[k] = gae
            b_adv.extend(adv_ep)
            b_ret.extend([adv_ep[k] + ep_vals[k] for k in range(T)])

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
                v_loss_unclipped = (new_val - mb["ret"]).pow(2)
                v_loss_clipped = (v_clipped - mb["ret"]).pow(2)
                v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()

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

        # Deterministic greedy evaluation periodically (every 5 updates + first/last)
        eval_rew = eval_stars = eval_clear = None
        if upd == 1 or upd == cfg.updates or upd % 5 == 0:
            ev = evaluate_policy(model, env)
            eval_rew, eval_stars, eval_clear = ev.mean_reward, ev.mean_stars, ev.clear_rate
            if ev.mean_reward >= best_eval_reward:
                best_eval_reward = ev.mean_reward
                model.save_checkpoint(
                    best_path,
                    extra={
                        "update": upd,
                        "total_episodes": total_episodes,
                        "stages": [s.stage.code for s in env.stages],
                        "eval_reward": round(ev.mean_reward, 4),
                        "eval_stars": round(ev.mean_stars, 4),
                        "eval_clear_rate": round(ev.clear_rate, 4),
                    },
                )

        m = UpdateMetrics(
            update=upd,
            total_episodes=total_episodes,
            mean_reward=float(np.mean([o.reward for o in ep_outcomes])),
            mean_stars=float(np.mean([o.stars for o in ep_outcomes])),
            clear_rate=float(np.mean([1.0 if o.cleared else 0.0 for o in ep_outcomes])),
            mean_kill_rate=float(np.mean([o.enemies_killed / max(1, o.total_enemies) for o in ep_outcomes])),
            mean_units=float(np.mean([o.num_deployed for o in ep_outcomes])),
            policy_loss=float(np.mean(pi_losses)),
            value_loss=float(np.mean(v_losses)),
            entropy=float(np.mean(ents)),
            lr=cur_lr,
            eps_per_sec=len(ep_outcomes) / elapsed,
            rss_mb=current_rss_mb(),
            eval_reward=eval_rew,
            eval_stars=eval_stars,
            eval_clear_rate=eval_clear,
        )
        history.append(m)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(m)) + "\n")
        if on_update is not None and (upd % max(1, cfg.log_every) == 0 or upd == cfg.updates or eval_rew is not None):
            on_update(m)

    model.save_checkpoint(
        last_path,
        extra={
            "update": cfg.updates,
            "total_episodes": total_episodes,
            "stages": [s.stage.code for s in env.stages],
            "best_eval_reward": round(best_eval_reward, 4),
        },
    )
    if best_path.exists():
        best_model, _ = TacticalTransformer.load_checkpoint(best_path)
        return best_model, history, best_path
    return model, history, last_path


def format_eval_report(summary: EvalSummary, *, show_maps: bool = False, env: TacticalDeploymentEnv | None = None) -> str:
    lines = [
        f"[{summary.label} | backend={summary.backend}] "
        f"reward={summary.mean_reward:+.3f}  stars={summary.mean_stars:.2f}/3  "
        f"clear={summary.clear_rate*100:.1f}%  kills={summary.mean_kill_rate*100:.1f}%  "
        f"units={summary.mean_units:.2f}"
    ]
    if env is not None and len(summary.outcomes) == len(env.stages):
        for st, o in zip(env.stages, summary.outcomes):
            lines.append(
                f"  - {o.stage_code:<8} {'CLEAR' if o.cleared else 'FAIL ':<5} "
                f"{o.stars}★  kills={o.enemies_killed}/{o.total_enemies}  "
                f"leaks={o.leaked_count}  deaths={o.ally_deaths}  "
                f"units={o.num_deployed}  dp={o.total_dp_cost:.0f}  "
                f"t={o.duration_sec:.1f}s  rew={o.reward:+.3f}"
            )
            if show_maps:
                lines.append(render_ascii_map(st.stage, o.placements))
    return "\n".join(lines)
