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

from src.ml.rl_model import NUM_DIRS, TacticalTransformer, TransformerConfig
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
from src.ml.rcsp.tile_observation import (
    GRID_W,
    TileAwareObservationBuilder,
    TileAwareTokens,
    dispatch_tile_aware_action,
)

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
    star3_bonus: float = 0.0
    leak_terminal_penalty: float = 0.0
    squad_size: int = 6
    dt: float = 0.25
    ticks_per_step: int = 4
    preset: str = "tiny"
    seed: int = 42
    device: str = "auto"  # auto | cpu | cuda
    # v2 toggles
    event_mode: bool = True
    event_mask: int = RL_EVENT_ALL
    max_ticks: int = 300
    shaping: bool = True
    shaping_weights: ShapingWeights = field(default_factory=ShapingWeights)
    # Use real stage tile tokens and `NativeTacticalEnv.deploy_at`. False retains the historical
    # timing-only control for reproducing the original v1/v2 A/B runs.
    tile_aware: bool = True
    max_units: int = 24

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
            "epochs": self.epochs,
            "minibatch": self.minibatch,
            "lr": self.lr,
            "seed": self.seed,
            "squad_size": self.squad_size,
            "preset": self.preset,
            "event_mode": self.event_mode,
            "event_mask": self.event_mask,
            "max_ticks": self.max_ticks,
            "shaping": self.shaping,
            "tile_aware": self.tile_aware,
            "max_units": self.max_units,
            "device": self.device,
            "dt_step_sec": self.dt_step_sec,
            "gamma_step": sec_discount(self.gamma_sec, self.dt_step_sec),
            **{"semi": self.semi().describe(self.dt_step_sec)},
        }


def state_from_obs(obs: Sequence[float], *, boss_seen: bool = False) -> OutcomeState:
    """`OutcomeState` from the dense RL observation (`rl_env.rs:8-12`).

    The observation exposes ratios, not absolute counts, so the potential is built at a fixed
    100-enemy / 3-LP scale. Ally deaths are not in the observation; the corresponding term is
    therefore a constant and contributes no shaping gradient (documented, not accidental).

    `boss_seen` distinguishes "boss has not spawned yet" (`obs[7] == 0`, progress 0.0) from
    "boss spawned and was defeated" (`obs[7] == 0`, progress 1.0).
    """
    lp_ratio = float(obs[2]) if len(obs) > 2 else 1.0
    kill_ratio = float(obs[3]) if len(obs) > 3 else 0.0
    boss_hp = max(0.0, min(1.0, float(obs[7]) if len(obs) > 7 else 0.0))
    if boss_hp > 0.0:
        boss_progress = 1.0 - boss_hp
    else:
        boss_progress = 1.0 if boss_seen else 0.0
    return OutcomeState(
        killed=int(round(max(0.0, min(1.0, kill_ratio)) * 100)),
        total=100,
        lp=int(round(max(0.0, min(1.0, lp_ratio)) * 3)),
        max_lp=3,
        boss_progress=max(0.0, min(1.0, boss_progress)),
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
    done: bool = False,
    boss_seen_prev: bool = False,
    boss_seen_next: bool = False,
) -> float:
    """Env reward (scaled) plus potential shaping; terminal next-state potential is zero."""
    base = float(reward) * cfg.reward_scale
    if not cfg.shaping:
        return base
    gamma_step = sec_discount(cfg.gamma_sec, dt_sec)
    phi_prev = potential(state_from_obs(prev_obs, boss_seen=boss_seen_prev), cfg.shaping_weights)
    phi_next = 0.0 if done else potential(state_from_obs(next_obs, boss_seen=boss_seen_next), cfg.shaping_weights)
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
    model_tokens: TileAwareTokens | None = None
    tile_pair_feats: torch.Tensor | None = None
    dir_feats: torch.Tensor | None = None
    deploy_valid: bool = True
    star3_known: bool = False
    bootstrap_value: float = 0.0


def collect_rollout(
    model: TacticalTransformer,
    envs: Sequence[Any],
    cfg: V2Config,
    *,
    update_index: int = 0,
    generator: torch.Generator | None = None,
    deterministic: bool = False,
    temperature: float = 1.0,
    hierarchical_argmax: bool = False,
) -> list[Transition]:
    """Collect rollouts; tile-aware envs choose a real map tile and facing on DEPLOY."""
    transitions: list[Transition] = []
    max_steps = min(cfg.steps_per_env, MAX_STEPS_PER_EPISODE)

    device = next(model.parameters()).device
    for env_id, env in enumerate(envs):
        obs, mask = env.reset()
        steps = 0
        done = False
        boss_seen = bool(len(obs) > 7 and float(obs[7]) > 0.0)
        builder: TileAwareObservationBuilder | None = getattr(env, "tile_observation_builder", None)
        while steps < max_steps and not done:
            k = infer_num_allies(obs)
            raw_env = getattr(env, "raw", env)
            time_before = float(raw_env.current_time()) if hasattr(raw_env, "current_time") else None
            if builder is not None:
                ready_mask = env.deploy_ready_mask() if hasattr(env, "deploy_ready_mask") else None
                tile_legal = (
                    [env.legal_deploy_tile_mask(uid) for uid in range(min(k, builder.n_hints))]
                    if hasattr(env, "legal_deploy_tile_mask")
                    else None
                )
                tokens = builder.build(
                    obs,
                    mask,
                    deploy_ready_mask=ready_mask,
                    legal_deploy_tile_masks=tile_legal,
                    current_time=float(raw_env.current_time()),
                )
                if steps == 0:
                    if tokens.native_units != len(builder.hints):
                        raise RuntimeError(
                            "native slot order/count does not match deployment hints at reset: "
                            f"native={tokens.native_units}, hints={len(builder.hints)}; "
                            "tile-aware uid→loadout alignment would be unsafe"
                        )
                    if hasattr(env, "action_space_size") and env.action_space_size() != 1 + 3 * tokens.native_units:
                        raise RuntimeError("native action-space size is inconsistent with observed ally slots")
                model_obs = {name: value.to(device) for name, value in tokens.obs_dict().items()}
                pair_fn = lambda u, t=tokens, d=device: t.pair_features_for(u).to(d)
                dir_fn = lambda u, tile, t=tokens, d=device: t.direction_features_for(u, tile).to(d)
            else:
                tokens = flat_obs_to_tokens(obs, mask, k)
                model_obs = {name: value.to(device) for name, value in tokens_to_obs_dict(tokens).items()}
                pair_fn = lambda _u, t=tokens, d=device: t.pair_feats.to(d)
                dir_fn = lambda _u, _tile, t=tokens, d=device: t.dir_feats.to(d)

            with torch.inference_mode():
                action, tile_idx, direction, logprob, value, pair_feats, dir_feats = model.act(
                    model_obs,
                    pair_fn,
                    dir_fn,
                    deterministic=deterministic,
                    temperature=temperature,
                    hierarchical_argmax=hierarchical_argmax,
                )

            if builder is not None:
                obs2, reward, done, mask2, dt_sec, deploy_ok = dispatch_tile_aware_action(
                    env,
                    int(action),
                    int(tile_idx),
                    int(direction),
                    policy_units=cfg.max_units,
                    native_units=tokens.native_units,
                    event_mode=cfg.event_mode,
                    max_ticks=cfg.max_ticks,
                    event_mask=cfg.event_mask,
                    dt=cfg.dt,
                )
                # The Python mask is conservative; a native rejection is a correctness signal.
                # Keep the transition (the simulator advanced), but mark it in info/history.
            else:
                env_action = model_action_to_env(int(action), k)
                if cfg.event_mode:
                    obs2, reward, done, mask2, elapsed = env.step_until(
                        int(env_action), cfg.max_ticks, cfg.event_mask
                    )
                    fallback_dt = max(0, int(elapsed)) * cfg.dt
                else:
                    obs2, reward, done, mask2 = env.step(int(env_action))
                    fallback_dt = cfg.dt_step_sec
                # Use the simulator clock for both fixed and event-driven paths when available.
                # This keeps the GAE Δt identical to the actual world transition.
                dt_sec = (
                    max(0.0, float(raw_env.current_time()) - time_before)
                    if time_before is not None and hasattr(raw_env, "current_time")
                    else fallback_dt
                )

            if builder is not None and int(action) < cfg.max_units and deploy_ok:
                row, col = builder.decode_tile(int(tile_idx))
                builder.record_deploy(int(action), row, col, int(direction), float(raw_env.current_time()))

            boss_seen_prev = boss_seen
            boss_seen_next = boss_seen_prev or bool(len(obs2) > 7 and float(obs2[7]) > 0.0)
            shaped = shaped_step_reward(
                obs,
                obs2,
                float(reward),
                dt_sec=dt_sec,
                cfg=cfg,
                done=bool(done),
                boss_seen_prev=boss_seen_prev,
                boss_seen_next=boss_seen_next,
            )
            if done and (cfg.star3_bonus != 0.0 or cfg.leak_terminal_penalty != 0.0):
                res_t = raw_env.result()
                if res_t.cleared and int(res_t.stars) >= 3:
                    shaped += float(cfg.star3_bonus)
                elif res_t.cleared and int(res_t.stars) < 3:
                    shaped -= float(cfg.leak_terminal_penalty) * min(3, int(res_t.leaked_count))
            boss_seen = boss_seen_next
            transitions.append(
                Transition(
                    obs=list(obs),
                    mask=list(mask),
                    action=int(action),
                    tile=int(tile_idx),
                    direction=int(direction),
                    logprob=float(logprob),
                    value=float(value),
                    reward=shaped,
                    done=bool(done),
                    star3=0.0,
                    env_id=env_id,
                    dt_sec=float(dt_sec),
                    model_tokens=tokens if builder is not None else None,
                    tile_pair_feats=pair_feats.detach().cpu(),
                    dir_feats=dir_feats.detach().cpu(),
                    deploy_valid=deploy_ok if builder is not None and int(action) < cfg.max_units else True,
                )
            )
            obs, mask = obs2, mask2
            steps += 1

        raw_env = getattr(env, "raw", env)
        result = raw_env.result()
        terminal = bool(done or raw_env.is_done())
        bootstrap = 0.0
        if not terminal:
            if builder is not None:
                ready_mask = env.deploy_ready_mask() if hasattr(env, "deploy_ready_mask") else None
                tile_legal = (
                    [env.legal_deploy_tile_mask(uid) for uid in range(min(infer_num_allies(obs), builder.n_hints))]
                    if hasattr(env, "legal_deploy_tile_mask")
                    else None
                )
                final_tokens = builder.build(
                    obs,
                    mask,
                    deploy_ready_mask=ready_mask,
                    legal_deploy_tile_masks=tile_legal,
                    current_time=float(raw_env.current_time()),
                )
                value_obs = final_tokens.obs_dict()
            else:
                final_tokens = flat_obs_to_tokens(obs, mask, infer_num_allies(obs))
                value_obs = tokens_to_obs_dict(final_tokens)
            with torch.inference_mode():
                encoded = model.encode(
                    value_obs["meta"].unsqueeze(0).to(device),
                    value_obs["tiles"].unsqueeze(0).to(device),
                    value_obs["tile_valid"].unsqueeze(0).to(device),
                    value_obs["units"].unsqueeze(0).to(device),
                    value_obs["unit_valid"].unsqueeze(0).to(device),
                    value_obs["enemies"].unsqueeze(0).to(device),
                    value_obs["enemy_valid"].unsqueeze(0).to(device),
                )
                bootstrap = float(encoded[4][0].item())
        transitions.append(
            Transition(
                obs=list(obs),
                mask=list(mask),
                action=-1,
                tile=0,
                direction=0,
                logprob=0.0,
                value=bootstrap,
                reward=0.0,
                done=terminal,
                star3=1.0 if (terminal and result.cleared and result.stars >= 3) else 0.0,
                env_id=env_id,
                dt_sec=1.0,
                star3_known=terminal,
                bootstrap_value=bootstrap,
            )
        )
    return transitions


def transitions_to_arrays(transitions: Sequence[Transition]) -> dict[str, Any]:
    """Split real transitions (the starred tail entries are labels only) into flat arrays."""
    live = [t for t in transitions if t.action >= 0]
    if not live:
        raise RuntimeError("no transitions collected")
    episode_tail = {t.env_id: t for t in transitions if t.action < 0}
    star3 = {env_id: tail.star3 for env_id, tail in episode_tail.items()}
    star3_known = {env_id: tail.star3_known for env_id, tail in episode_tail.items()}
    bootstrap_values = {env_id: tail.bootstrap_value for env_id, tail in episode_tail.items()}
    return {
        "live": live,
        "rewards": torch.tensor([t.reward for t in live], dtype=torch.float32),
        "values": torch.tensor([t.value for t in live], dtype=torch.float32),
        "dones": torch.tensor([float(t.done) for t in live], dtype=torch.float32),
        "dts": [t.dt_sec for t in live],
        "env_ids": [t.env_id for t in live],
        "star3": torch.tensor([star3.get(t.env_id, 0.0) for t in live], dtype=torch.float32),
        "star3_valid": torch.tensor([star3_known.get(t.env_id, False) for t in live], dtype=torch.bool),
        "bootstrap_values": bootstrap_values,
        "policy_valid": torch.tensor([bool(t.deploy_valid) for t in live], dtype=torch.bool),
        "logprobs": torch.tensor([t.logprob for t in live], dtype=torch.float32),
        "actions": [t.action for t in live],
        "tiles": [t.tile for t in live],
        "dirs": [t.direction for t in live],
        "model_tokens": [t.model_tokens for t in live],
        "tile_pair_feats": [t.tile_pair_feats for t in live],
        "dir_feats": [t.dir_feats for t in live],
        "invalid_deploys": sum(
            1 for t in live if 0 <= t.action < (t.model_tokens.controllable_units if t.model_tokens is not None else 0) and not t.deploy_valid
        ),
    }


def _stack_pad_tiles(
    tensors: Sequence[torch.Tensor],
    axis: int,
    max_nt: int,
    pad_value: float | bool = 0.0,
) -> torch.Tensor:
    if all(int(t.size(axis)) == max_nt for t in tensors):
        return torch.stack(list(tensors))
    t0 = tensors[0]
    shape = list(t0.shape)
    shape[axis] = max_nt
    out = t0.new_full((len(tensors), *shape), pad_value)
    for i, t in enumerate(tensors):
        n = int(t.size(axis))
        if axis == 0:
            out[i, :n] = t
        elif axis == 1:
            out[i, :, :n] = t
        else:
            sl = [slice(None)] * (t.ndim + 1)
            sl[0] = i
            sl[axis + 1] = slice(0, n)
            out[tuple(sl)] = t
    return out


def _collate_tile_aware_batch(arrays: dict[str, Any]) -> dict[str, torch.Tensor]:
    """Collate TileAwareTokens (supporting variable active tile counts `Nt`) and chosen action features."""
    tokens: list[TileAwareTokens | None] = arrays["model_tokens"]
    if not tokens or any(t is None for t in tokens):
        raise ValueError("tile-aware PPO batch must contain TileAwareTokens for every transition")
    rows: list[TileAwareTokens] = [t for t in tokens if t is not None]
    max_nt = max(int(t.tiles.shape[0]) for t in rows)
    fixed_keys = ("meta", "units", "unit_valid", "enemies", "enemy_valid", "action_mask")
    batch = {key: torch.stack([getattr(t, key) for t in rows]) for key in fixed_keys}
    batch["tiles"] = _stack_pad_tiles([t.tiles for t in rows], axis=0, max_nt=max_nt, pad_value=0.0)
    batch["tile_valid"] = _stack_pad_tiles([t.tile_valid for t in rows], axis=0, max_nt=max_nt, pad_value=False)

    selected_masks: list[torch.Tensor] = []
    selected_dir_masks: list[torch.Tensor] = []
    pair_features: list[torch.Tensor] = []
    dir_features: list[torch.Tensor] = []
    saved_pf = arrays.get("tile_pair_feats") or [None] * len(rows)
    saved_df = arrays.get("dir_feats") or [None] * len(rows)
    for token, action, tile, pf_item, df_item in zip(rows, arrays["actions"], arrays["tiles"], saved_pf, saved_df):
        nt_i = int(token.tile_action_mask.shape[1])
        if 0 <= int(action) < token.tile_action_mask.shape[0]:
            mask = token.tile_action_mask[int(action)].clone()
            if not bool(mask.any()):
                # Non-deploy actions use a harmless fallback; their pointer terms are gated out.
                mask[0] = True
        else:
            mask = torch.zeros(nt_i, dtype=torch.bool)
            mask[0] = True
        selected_masks.append(mask)
        if 0 <= int(action) < token.tile_action_mask.shape[0] and 0 <= int(tile) < nt_i:
            dm = token.direction_action_mask[int(action), int(tile)].clone()
            if not bool(dm.any()):
                dm[0] = True
            selected_dir_masks.append(dm)
            pf_use = pf_item.float() if (pf_item is not None and pf_item.shape[0] == nt_i) else token.pair_feats[int(action)].float()
            pair_features.append(pf_use)
            dir_features.append(df_item.float() if df_item is not None else token.dir_feats[int(action), int(tile)].float())
        else:
            dm = torch.zeros(NUM_DIRS, dtype=torch.bool)
            dm[0] = True
            selected_dir_masks.append(dm)
            pf_use = pf_item.float() if (pf_item is not None and pf_item.shape[0] == nt_i) else torch.zeros((nt_i, 12), dtype=torch.float32)
            pair_features.append(pf_use)
            dir_features.append(
                df_item.float() if df_item is not None else torch.zeros((NUM_DIRS, 9), dtype=torch.float32)
            )
    batch["tile_action_mask"] = _stack_pad_tiles(selected_masks, axis=0, max_nt=max_nt, pad_value=False)
    batch["tile_mask_all"] = _stack_pad_tiles([t.tile_action_mask for t in rows], axis=1, max_nt=max_nt, pad_value=False)
    batch["direction_action_mask"] = torch.stack(selected_dir_masks)
    batch["tile_pair_feats"] = _stack_pad_tiles(pair_features, axis=0, max_nt=max_nt, pad_value=0.0)
    batch["dir_feats"] = torch.stack(dir_features)
    batch["act_id"] = torch.tensor(arrays["actions"], dtype=torch.long)
    batch["t_act"] = torch.tensor(arrays["tiles"], dtype=torch.long)
    batch["d_act"] = torch.tensor(arrays["dirs"], dtype=torch.long)
    return batch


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
            last_value=float(arrays.get("bootstrap_values", {}).get(int(arrays["env_ids"][idxs[-1]]), 0.0)),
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
    device = next(model.parameters()).device
    adv, returns = gae_per_env(arrays, cfg)
    if n > 1:
        adv = (adv - adv.mean()) / (adv.std() + 1e-6)

    has_tile_tokens = [t is not None for t in arrays["model_tokens"]]
    if any(has_tile_tokens) and not all(has_tile_tokens):
        raise ValueError("mixed tile-aware and timing-only transitions in one PPO batch")
    if cfg.tile_aware and not all(has_tile_tokens):
        raise ValueError("cfg.tile_aware=True but a transition lacks TileAwareTokens")
    if all(has_tile_tokens):
        batch = _collate_tile_aware_batch(arrays)
    else:
        rollout = Rollout(
            tokens=[flat_obs_to_tokens(t.obs, t.mask, infer_num_allies(t.obs)) for t in live],
            actions=list(arrays["actions"]),
            t_acts=list(arrays["tiles"]),
            d_acts=list(arrays["dirs"]),
        )
        batch = _batch_from_rollout(rollout)
    batch = {key: value.to(device) for key, value in batch.items()}
    adv = adv.to(device)
    returns = returns.to(device)
    star3_target = arrays["star3"].to(device)
    star3_valid = arrays.get("star3_valid", torch.ones_like(arrays["star3"], dtype=torch.bool)).to(device)
    policy_valid = arrays.get("policy_valid", torch.ones(n, dtype=torch.bool)).to(device)
    old_logprobs = arrays["logprobs"].to(device)
    old_values = arrays["values"].to(device)

    stats: dict[str, float] = {}
    for _epoch in range(cfg.epochs):
        perm = torch.randperm(n)
        for start in range(0, n, cfg.minibatch):
            mb = perm[start : start + cfg.minibatch]
            logprob, entropy, value, star3_logit = model.evaluate_actions(
                {k: v[mb] for k, v in batch.items()}, return_star3_logit=True
            )
            mb_adv = adv[mb]
            valid_policy = policy_valid[mb].float()
            valid_count = valid_policy.sum().clamp_min(1.0)
            ratio = torch.exp(torch.clamp(logprob - old_logprobs[mb], -20.0, 20.0))
            pg_items = -torch.minimum(
                ratio * mb_adv,
                torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * mb_adv,
            )
            pg = (pg_items * valid_policy).sum() / valid_count
            entropy_mean = (entropy * valid_policy).sum() / valid_count
            old_v = old_values[mb]
            v_clipped = old_v + (value - old_v).clamp(-cfg.clip, cfg.clip)
            v_loss = 0.5 * torch.max((value - returns[mb]).pow(2), (v_clipped - returns[mb]).pow(2)).mean()
            s3_mask = star3_valid[mb].float()
            s3_count = s3_mask.sum()
            if bool(s3_count.item() > 0):
                s3_items = F.binary_cross_entropy_with_logits(
                    star3_logit, star3_target[mb], reduction="none"
                )
                aux = (s3_items * s3_mask).sum() / s3_count
            else:
                aux = torch.zeros((), dtype=star3_logit.dtype, device=star3_logit.device)
            loss = pg + cfg.value_coef * v_loss - cfg.entropy_coef * entropy_mean + cfg.aux_s3_coef * aux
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
                "entropy": round(float(entropy_mean.item()), 4),
                "invalid_policy_rows": int((valid_policy < 0.5).sum().item()),
                "star3_supervised_rows": int(s3_count.item()),
                "mean_dt_sec": round(sum(arrays["dts"]) / n, 3),
            }
    return stats


def train_v2(
    stages: Sequence[str],
    cfg: V2Config,
    *,
    out_path: Path | None = None,
    init_checkpoint: Path | None = None,
    start_update: int | None = None,
    loadout_engine: Any | None = None,
    log: bool = True,
) -> dict[str, Any]:
    """Run `cfg.updates` PPO updates over random episodes on `stages`."""
    from src.ml.rl_train import episode_hints as _hints  # local import keeps the module light
    from src.operators.loadout import LoadoutSimilarityEngine
    from src.sim.native_bridge import make_native_rl_env
    from src.sim.native_rl_env import NativeTacticalEnv
    from src.sim.stage import StageRepository

    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    if cfg.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(cfg.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("device='cuda' requested but CUDA is unavailable")
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)
    repo = StageRepository()
    eng = loadout_engine or LoadoutSimilarityEngine.from_artifacts()
    checkpoint_extra: dict[str, Any] = {}
    if init_checkpoint is not None:
        model, checkpoint_extra = TacticalTransformer.load_checkpoint(Path(init_checkpoint))
        if model.cfg.d_model != TransformerConfig.from_preset(cfg.preset).d_model:
            raise ValueError(
                f"checkpoint d_model={model.cfg.d_model} does not match preset={cfg.preset}"
            )
    else:
        model = TacticalTransformer(TransformerConfig.from_preset(cfg.preset))
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    if checkpoint_extra.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(checkpoint_extra["optimizer_state_dict"])
        # The CLI config is authoritative when resuming; this allows an explicit LR decay
        # without discarding Adam's moments.
        for group in optimizer.param_groups:
            group["lr"] = cfg.lr
    update_offset = (
        int(start_update)
        if start_update is not None
        else int(checkpoint_extra.get("global_update", 0))
    )

    stage_cache = {code: repo.load_stage(code) for code in stages}
    level_json_cache = {
        code: repo.load_level_json_for_stage(stage_cache[code].stage_id) for code in stages
    }
    started = time.perf_counter()
    history: list[dict[str, Any]] = []

    for update in range(1, cfg.updates + 1):
        envs = []
        global_update = update_offset + update
        for env_id in range(cfg.envs):
            code = stages[(global_update * cfg.envs + env_id) % len(stages)]
            stage = stage_cache[code]
            level_json = level_json_cache[code]
            hints = _hints(stage, eng, cfg.squad_size, seed=cfg.seed + 1000 * global_update + env_id)
            if not hints:
                continue
            if cfg.tile_aware:
                env = NativeTacticalEnv(
                    stage,
                    hints,
                    level_json=level_json,
                    stage_repo=repo,
                    dt=cfg.dt,
                    ticks_per_step=cfg.ticks_per_step,
                )
                env.tile_observation_builder = TileAwareObservationBuilder(
                    stage,
                    hints,
                    max_units=cfg.max_units,
                    level_json=level_json,
                )
            else:
                env = make_native_rl_env(
                    stage,
                    hints,
                    level_json=level_json,
                    stage_repo=repo,
                    dt=cfg.dt,
                    ticks_per_step=cfg.ticks_per_step,
                )
            envs.append(env)
        if not envs:
            raise RuntimeError("no environments built - check stages / squad size")

        transitions = collect_rollout(model, envs, cfg, update_index=update)
        arrays = transitions_to_arrays(transitions)
        stats = ppo_update(model, optimizer, arrays, cfg)
        clears = sum(1 for t in transitions if t.action < 0 and t.star3 > 0)
        entry = {
            "update": update,
            "global_update": update_offset + update,
            "transitions": len(arrays["live"]),
            "decisions_per_env": round(len(arrays["live"]) / len(envs), 2),
            "episodes_3star": clears,
            "invalid_deploys": arrays.get("invalid_deploys", 0),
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
        "device_actual": str(device),
        "stages": list(stages),
        "updates": cfg.updates,
        "start_update": update_offset,
        "global_update": update_offset + cfg.updates,
        "init_checkpoint": str(init_checkpoint) if init_checkpoint else None,
        "elapsed_sec": elapsed,
        "history": history,
        "checkpoint": None,
    }
    if out_path is not None:
        model.save_checkpoint(
            out_path,
            extra={
                "optimizer_state_dict": optimizer.state_dict(),
                "global_update": update_offset + cfg.updates,
                "stages": list(stages),
                "config": cfg.describe(),
            },
        )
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
        tile_aware=False,
        gamma_sec=0.99,
        updates=overrides.pop("updates", 40),
    )
    return dataclasses.replace(base, **overrides)
