"""Event-driven, per-second-discounted PPO (RL v2) for the Arknights tactical env.

This is the RL half of the RCSP slice: it takes the two defects identified in
`auto-clear-agent-design.md` §8.3/§9.3 head-on.

1. **Time**: the v1 trainer (`src/ml/rl_train.py`) discounts **per step** (`gamma=0.99`) while
   the amount of simulated time per step is `dt * ticks_per_step` (1.0 s in `PpoConfig`).
   Changing `dt` or `ticks_per_step` silently changes the horizon. Here the discount is
   `gamma_sec ** Δt` and GAE uses `(γλ)^{Δt}` with the **actual elapsed ticks**
   (`step_until` returns them).
2. **Reward density**: 3★ (no-leak) is only scored at the terminal step. Potential-based
   shaping (`rcsp.reward`) adds `γ^{Δt}Φ(s') − Φ(s)` from the live observation, which by
   Ng et al. (1999) does not change the optimal policy.

3. **Decision framing**: with `event_mode` the loop calls `step_until(action, max_ticks,
   event_mask)` (upstream `472f989`, issue #14) so the policy decides at mask changes /
   spawns / deaths / leaks / skill-ready windows instead of every 0.5 s of noop.

The v1 configuration is reproducible through the same API (`event_mode=False`,
`gamma_sec` chosen so that the per-step factor is 0.99, `shaping=False`), which is what
`tools/rl_v2_ab.py` uses for the A/B.

    python -m tools.rl_v2_ab --updates 40 --seeds 0,1,2 --out artifacts/rl_v2_ab.json
"""

from __future__ import annotations

import dataclasses
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from src.ml.rl_model import TacticalTransformer, TransformerConfig
from src.ml.rl_train import (
    MAX_STEPS_PER_EPISODE,
    PpoConfig,
    Rollout,
    _batch_from_rollout,
    episode_hints,
    flat_obs_to_tokens,
    infer_num_allies,
    model_action_to_env,
    tokens_to_obs_dict,
)
from src.ml.rcsp.reward import OutcomeState, ShapingWeights, potential
from src.ml.rcsp.semi_mdp import SemiMdpConfig, discounted_gae, sec_discount

#: Event bits from `rust/stonefish_sim/src/rl_env.rs:10-15`.
RL_EVENT_MASK_CHANGE = 1 << 0
RL_EVENT_ENEMY_SPAWN = 1 << 1
RL_EVENT_ALLY_DOWN = 1 << 2
RL_EVENT_LEAK = 1 << 3
RL_EVENT_SKILL_READY = 1 << 4
RL_EVENT_ALLY_LOW_HP = 1 << 5
RL_EVENT_ALL = (
    RL_EVENT_MASK_CHANGE
    | RL_EVENT_ENEMY_SPAWN
    | RL_EVENT_ALLY_DOWN
    | RL_EVENT_LEAK
    | RL_EVENT_SKILL_READY
    | RL_EVENT_ALLY_LOW_HP
)


@dataclass
class V2Config:
    """Training configuration for the v2 trainer (v1 is expressible too)."""

    updates: int = 40
    envs: int = 8
    steps_per_env: int = 48
    epochs: int = 3
    minibatch: int = 64
    lr: float = 2e-3
    gamma_sec: float = 0.999
    lam: float = 0.95
    clip: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    aux_s3_coef: float = 0.25
    max_grad_norm: float = 0.5
    reward_scale: float = 0.1
    squad_size: int = 6
    dt: float = 0.25
    ticks_per_step: int = 4
    preset: str = "tiny"
    seed: int = 42
    # v2 toggles
    event_mode: bool = True
    event_mask: int = RL_EVENT_ALL
    max_ticks: int = 300
    shaping: bool = True
    shaping_weights: ShapingWeights = field(default_factory=ShapingWeights)

    def semi(self) -> SemiMdpConfig:
        return SemiMdpConfig(gamma_sec=self.gamma_sec, lam=self.lam)

    @property
    def dt_step_sec(self) -> float:
        return self.dt * self.ticks_per_step

    def describe(self) -> dict[str, Any]:
        return {
            "updates": self.updates,
            "envs": self.envs,
            "steps_per_env": self.steps_per_env,
            "event_mode": self.event_mode,
            "shaping": self.shaping,
            "dt_step_sec": self.dt_step_sec,
            "gamma_step": sec_discount(self.gamma_sec, self.dt_step_sec),
            **{"semi": self.semi().describe(self.dt_step_sec)},
        }


def state_from_obs(obs: Sequence[float]) -> OutcomeState:
    """`OutcomeState` from the dense RL observation (`rl_env.rs:8-12`).

    The observation exposes ratios, not absolute counts, so the potential is built at a fixed
    100-enemy / 3-LP scale. Ally deaths are not in the observation; the corresponding term is
    therefore a constant and contributes no shaping gradient (documented, not accidental).
    """
    lp_ratio = float(obs[2]) if len(obs) > 2 else 1.0
    kill_ratio = float(obs[3]) if len(obs) > 3 else 0.0
    boss_hp = float(obs[7]) if len(obs) > 7 else 0.0
    return OutcomeState(
        killed=int(round(max(0.0, min(1.0, kill_ratio)) * 100)),
        total=100,
        lp=int(round(max(0.0, min(1.0, lp_ratio)) * 3)),
        max_lp=3,
        boss_progress=max(0.0, min(1.0, 1.0 - max(0.0, min(1.0, boss_hp)))),
        deaths=0,
        death_limit=8,
    )


def shaped_step_reward(
    prev_obs: Sequence[float],
    next_obs: Sequence[float],
    reward: float,
    *,
    dt_sec: float,
    cfg: V2Config,
) -> float:
    """Env reward (scaled) plus potential-based shaping for one decision interval."""
    base = float(reward) * cfg.reward_scale
    if not cfg.shaping:
        return base
    gamma_step = sec_discount(cfg.gamma_sec, dt_sec)
    phi_prev = potential(state_from_obs(prev_obs), cfg.shaping_weights)
    phi_next = potential(state_from_obs(next_obs), cfg.shaping_weights)
    return base + float(gamma_step * phi_next - phi_prev)


@dataclass
class Transition:
    obs: list[float]
    mask: list[bool]
    action: int
    tile: int
    direction: int
    logprob: float
    value: float
    reward: float
    done: bool
    star3: float
    env_id: int
    dt_sec: float


def collect_rollout(
    model: TacticalTransformer,
    envs: Sequence[Any],
    cfg: V2Config,
    *,
    update_index: int = 0,
    generator: torch.Generator | None = None,
) -> list[Transition]:
    """Collect one rollout batch across `envs` (one episode each, truncated at `steps_per_env`)."""
    transitions: list[Transition] = []
    max_steps = min(cfg.steps_per_env, MAX_STEPS_PER_EPISODE)

    for env_id, env in enumerate(envs):
        obs, mask = env.reset()
        steps = 0
        done = False
        while steps < max_steps and not done:
            k = infer_num_allies(obs)
            tokens = flat_obs_to_tokens(obs, mask, k)
            with torch.inference_mode():
                action, _tile, _direction, logprob, value = model.act(
                    tokens_to_obs_dict(tokens),
                    lambda _u, _t=tokens: _t.pair_feats,
                    lambda _u, _c, _t=tokens: _t.dir_feats,
                    deterministic=False,
                )[:5]
            env_action = model_action_to_env(int(action), k)
            if cfg.event_mode:
                obs2, reward, done, mask2, elapsed = env.step_until(int(env_action), cfg.max_ticks, cfg.event_mask)
                dt_sec = max(1, int(elapsed)) * cfg.dt
            else:
                obs2, reward, done, mask2 = env.step(int(env_action))
                dt_sec = cfg.dt_step_sec

            shaped = shaped_step_reward(obs, obs2, float(reward), dt_sec=dt_sec, cfg=cfg)
            transitions.append(
                Transition(
                    obs=list(obs),
                    mask=list(mask),
                    action=int(action),
                    tile=int(_tile),
                    direction=int(_direction),
                    logprob=float(logprob),
                    value=float(value),
                    reward=shaped,
                    done=bool(done),
                    star3=0.0,
                    env_id=env_id,
                    dt_sec=float(dt_sec),
                )
            )
            obs, mask = obs2, mask2
            steps += 1

        result = env.result()
        transitions.append(
            Transition(
                obs=list(obs),
                mask=list(mask),
                action=-1,
                tile=0,
                direction=0,
                logprob=0.0,
                value=0.0,
                reward=0.0,
                done=True,
                star3=1.0 if (result.cleared and result.stars >= 3) else 0.0,
                env_id=env_id,
                dt_sec=1.0,
            )
        )
    return transitions


def transitions_to_arrays(transitions: Sequence[Transition]) -> dict[str, Any]:
    """Split real transitions (the starred tail entries are labels only) into flat arrays."""
    live = [t for t in transitions if t.action >= 0]
    if not live:
        raise RuntimeError("no transitions collected")
    star3 = {t.env_id: t.star3 for t in transitions if t.action < 0}
    return {
        "live": live,
        "rewards": torch.tensor([t.reward for t in live], dtype=torch.float32),
        "values": torch.tensor([t.value for t in live], dtype=torch.float32),
        "dones": torch.tensor([float(t.done) for t in live], dtype=torch.float32),
        "dts": [t.dt_sec for t in live],
        "env_ids": [t.env_id for t in live],
        "star3": torch.tensor([star3.get(t.env_id, 0.0) for t in live], dtype=torch.float32),
        "logprobs": torch.tensor([t.logprob for t in live], dtype=torch.float32),
        "actions": [t.action for t in live],
        "tiles": [t.tile for t in live],
        "dirs": [t.direction for t in live],
    }


def gae_per_env(arrays: dict[str, Any], cfg: V2Config) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-environment (γλ)^{Δt} GAE over the interleaved rollout buffer."""
    rewards = arrays["rewards"]
    values = arrays["values"]
    dones = arrays["dones"]
    adv = torch.zeros_like(rewards)
    by_env: dict[int, list[int]] = {}
    for idx, env_id in enumerate(arrays["env_ids"]):
        by_env.setdefault(int(env_id), []).append(idx)
    for idxs in by_env.values():
        res = discounted_gae(
            [float(rewards[i]) for i in idxs],
            [float(values[i]) for i in idxs],
            [arrays["dts"][i] for i in idxs],
            config=cfg.semi(),
            dones=[bool(dones[i] > 0.5) for i in idxs],
            last_value=0.0,
        )
        adv[idxs] = torch.tensor(res.advantages, dtype=torch.float32)
    returns = adv + values
    return adv, returns


def ppo_update(
    model: TacticalTransformer,
    optimizer: torch.optim.Optimizer,
    arrays: dict[str, Any],
    cfg: V2Config,
) -> dict[str, float]:
    """Clipped PPO update mirroring `rl_train.py:596-670` but on the Δt-aware advantages."""
    live = arrays["live"]
    n = len(live)
    adv, returns = gae_per_env(arrays, cfg)
    if n > 1:
        adv = (adv - adv.mean()) / (adv.std() + 1e-6)

    rollout = Rollout(
        tokens=[flat_obs_to_tokens(t.obs, t.mask, infer_num_allies(t.obs)) for t in live],
        actions=list(arrays["actions"]),
        t_acts=list(arrays["tiles"]),
        d_acts=list(arrays["dirs"]),
    )
    batch = _batch_from_rollout(rollout)
    star3_target = arrays["star3"]
    old_logprobs = arrays["logprobs"]
    old_values = arrays["values"]

    stats: dict[str, float] = {}
    for _epoch in range(cfg.epochs):
        perm = torch.randperm(n)
        for start in range(0, n, cfg.minibatch):
            mb = perm[start : start + cfg.minibatch]
            logprob, entropy, value, star3_logit = model.evaluate_actions(
                {k: v[mb] for k, v in batch.items()}, return_star3_logit=True
            )
            mb_adv = adv[mb]
            ratio = torch.exp(torch.clamp(logprob - old_logprobs[mb], -20.0, 20.0))
            pg = -torch.min(ratio * mb_adv, torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * mb_adv).mean()
            old_v = old_values[mb]
            v_clipped = old_v + (value - old_v).clamp(-cfg.clip, cfg.clip)
            v_loss = 0.5 * torch.max((value - returns[mb]).pow(2), (v_clipped - returns[mb]).pow(2)).mean()
            aux = F.binary_cross_entropy_with_logits(star3_logit, star3_target[mb])
            loss = pg + cfg.value_coef * v_loss - cfg.entropy_coef * entropy.mean() + cfg.aux_s3_coef * aux
            if not torch.isfinite(loss):
                continue
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()
            stats = {
                "policy_loss": round(float(pg.item()), 4),
                "value_loss": round(float(v_loss.item()), 4),
                "aux_s3_loss": round(float(aux.item()), 4),
                "entropy": round(float(entropy.mean().item()), 4),
                "mean_dt_sec": round(sum(arrays["dts"]) / n, 3),
            }
    return stats


def train_v2(
    stages: Sequence[str],
    cfg: V2Config,
    *,
    out_path: Path | None = None,
    loadout_engine: Any | None = None,
    log: bool = True,
) -> dict[str, Any]:
    """Run `cfg.updates` PPO updates over random episodes on `stages`."""
    from src.ml.rl_train import episode_hints as _hints  # local import keeps the module light
    from src.operators.loadout import LoadoutSimilarityEngine
    from src.sim.native_bridge import make_native_rl_env
    from src.sim.stage import StageRepository

    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    repo = StageRepository()
    eng = loadout_engine or LoadoutSimilarityEngine.from_artifacts()
    model = TacticalTransformer(TransformerConfig.from_preset(cfg.preset))
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    stage_cache = {code: repo.load_stage(code) for code in stages}
    started = time.perf_counter()
    history: list[dict[str, Any]] = []

    for update in range(1, cfg.updates + 1):
        envs = []
        for env_id in range(cfg.envs):
            code = stages[(update * cfg.envs + env_id) % len(stages)]
            stage = stage_cache[code]
            hints = _hints(stage, eng, cfg.squad_size, seed=cfg.seed + 1000 * update + env_id)
            if not hints:
                continue
            envs.append(
                make_native_rl_env(
                    stage,
                    hints,
                    dt=cfg.dt,
                    ticks_per_step=cfg.ticks_per_step,
                )
            )
        if not envs:
            raise RuntimeError("no environments built - check stages / squad size")

        transitions = collect_rollout(model, envs, cfg, update_index=update)
        arrays = transitions_to_arrays(transitions)
        stats = ppo_update(model, optimizer, arrays, cfg)
        clears = sum(1 for t in transitions if t.action < 0 and t.star3 > 0)
        entry = {
            "update": update,
            "transitions": len(arrays["live"]),
            "decisions_per_env": round(len(arrays["live"]) / len(envs), 2),
            "episodes_3star": clears,
            **stats,
        }
        history.append(entry)
        if log and (update == 1 or update % 5 == 0 or update == cfg.updates):
            print(
                f"update {update:3d} | transitions {entry['transitions']:5d} "
                f"| decisions/env {entry['decisions_per_env']:5.1f} "
                f"| mean Δt {entry.get('mean_dt_sec', 0):.2f}s "
                f"| 3★ {clears}/{len(envs)} | entropy {entry.get('entropy', 0):.3f}",
                flush=True,
            )

    elapsed = round(time.perf_counter() - started, 1)
    report = {
        "config": cfg.describe(),
        "stages": list(stages),
        "updates": cfg.updates,
        "elapsed_sec": elapsed,
        "history": history,
        "checkpoint": None,
    }
    if out_path is not None:
        model.save_checkpoint(out_path)
        report["checkpoint"] = str(out_path)
    return {"report": report, "model": model}


def v1_config(**overrides: Any) -> V2Config:
    """The v1 trainer's effective settings, expressed through the v2 API (A/B control arm).

    v1 used `gamma=0.99` **per step** with Δt = 1.0 s, no shaping, and fixed-step decisions.
    Its per-step factor therefore equals 0.99, i.e. `gamma_sec = 0.99 ** (1 / 1.0)`.
    """
    base = V2Config(
        event_mode=False,
        shaping=False,
        gamma_sec=0.99,
        updates=overrides.pop("updates", 40),
    )
    return dataclasses.replace(base, **overrides)
