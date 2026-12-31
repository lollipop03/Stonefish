"""Minimal PPO training loop for the tactical RL policy over the native (Rust) environment.

Scope of this slice: prove the ported policy can be *trained* against upstream's environment and be
measured with the lab's 3-star-first selection metric. Deliberately small — no BC warm-start, no
elite-3-star self-imitation, and placements are compiled per episode, so the tile-pointer head is
exercised but cannot choose the tile yet (that needs the token-level observation export).

    python -m src.ml.rl_train --stages 1-7 --eval-stages 1-8 --updates 8
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.ml.rl_model import ENEMY_DIM, META_DIM, TILE_DIM, UNIT_DIM, TacticalTransformer, TransformerConfig

NUM_ENEMY_SPECS = 12
ENEMY_FLAT_DIM = 7
GLOBAL_FLAT_DIM = 8
ALLY_FLAT_DIM = 10
PAIR_TILE_FEAT_DIM = 12
DIR_FEAT_DIM = 9
MAX_STEPS_PER_EPISODE = 200


@dataclass
class Tokens:
    """One model-ready observation."""

    meta: torch.Tensor
    tiles: torch.Tensor
    tile_valid: torch.Tensor
    units: torch.Tensor
    unit_valid: torch.Tensor
    enemies: torch.Tensor
    enemy_valid: torch.Tensor
    action_mask: torch.Tensor
    tile_action_mask: torch.Tensor
    pair_feats: torch.Tensor
    dir_feats: torch.Tensor


def infer_num_allies(obs: list[float]) -> int:
    """Recover `K` from the native flat observation (`8 + 10K + 84` floats).

    Must be derived, not assumed: auto-spawn tokens (e.g. Wis'adel T2 `ON_DEPLOY`) add allies to the
    world that never appear in the compiled placements, so `len(placements) != K`.
    """
    k = (len(obs) - GLOBAL_FLAT_DIM - NUM_ENEMY_SPECS * ENEMY_FLAT_DIM) // ALLY_FLAT_DIM
    return max(0, k)


def flat_obs_to_tokens(obs: list[float], flat_mask: list[bool], num_allies: int) -> Tokens:
    """Project the native flat observation onto the model's token layout.

    Native layout (`rl_env.rs::extract_obs`): `[8 global][10 * K allies][7 * 12 enemies]`.
    Model layout: `META_DIM / TILE_DIM / UNIT_DIM / ENEMY_DIM`. Only the leading columns are filled;
    the remaining columns stay at zero until the token-level observation export lands, which is why
    this slice's policy sees a reduced slice of the state.
    """
    num_allies = min(num_allies, infer_num_allies(obs)) if num_allies else infer_num_allies(obs)
    global_block = obs[:GLOBAL_FLAT_DIM]
    ally_start = GLOBAL_FLAT_DIM
    ally_block = obs[ally_start : ally_start + ALLY_FLAT_DIM * num_allies]
    enemy_block = obs[ally_start + ALLY_FLAT_DIM * num_allies :]

    meta = torch.zeros(META_DIM)
    meta[: len(global_block)] = torch.tensor(global_block, dtype=torch.float32)

    units = torch.zeros(num_allies, UNIT_DIM)
    for u in range(num_allies):
        chunk = ally_block[u * ALLY_FLAT_DIM : (u + 1) * ALLY_FLAT_DIM]
        if chunk:
            units[u, : len(chunk)] = torch.tensor(chunk, dtype=torch.float32)

    enemies = torch.zeros(NUM_ENEMY_SPECS, ENEMY_DIM)
    for e in range(NUM_ENEMY_SPECS):
        chunk = enemy_block[e * ENEMY_FLAT_DIM : (e + 1) * ENEMY_FLAT_DIM]
        if len(chunk) < ENEMY_FLAT_DIM:
            break
        enemies[e, :ENEMY_FLAT_DIM] = torch.tensor(chunk, dtype=torch.float32)

    # One tile token per squad slot: the compiled placement pins slot `u` to tile `u`.
    tiles = torch.zeros(num_allies, TILE_DIM)
    tiles[:, 0] = 1.0
    tile_valid = torch.ones(num_allies, dtype=torch.bool)
    unit_valid = torch.ones(num_allies, dtype=torch.bool)
    enemy_valid = enemies[:, 0] > 0.5

    # Flat mask `[NOOP][deploy x K][skill x K][retreat x K]` -> model mask
    # `[DEPLOY x Nu][SKILL x Nu][RETREAT x Nu][WAIT][HOLD]`.
    k = num_allies
    action_mask = torch.zeros(3 * k + 2, dtype=torch.bool)

    def _flat(index: int) -> bool:
        return bool(flat_mask[index]) if index < len(flat_mask) else False

    for u in range(k):
        action_mask[u] = _flat(1 + u)
        action_mask[k + u] = _flat(1 + k + u)
        action_mask[2 * k + u] = _flat(1 + 2 * k + u)
    action_mask[3 * k] = True  # WAIT
    action_mask[3 * k + 1] = True  # HOLD

    return Tokens(
        meta=meta,
        tiles=tiles,
        tile_valid=tile_valid,
        units=units,
        unit_valid=unit_valid,
        enemies=enemies,
        enemy_valid=enemy_valid,
        action_mask=action_mask,
        tile_action_mask=torch.eye(num_allies, dtype=torch.bool),
        pair_feats=torch.zeros(num_allies, PAIR_TILE_FEAT_DIM),
        dir_feats=torch.zeros(4, DIR_FEAT_DIM),
    )


def tokens_to_obs_dict(tokens: Tokens) -> dict[str, torch.Tensor]:
    return {
        "meta": tokens.meta,
        "tiles": tokens.tiles,
        "tile_valid": tokens.tile_valid,
        "units": tokens.units,
        "unit_valid": tokens.unit_valid,
        "enemies": tokens.enemies,
        "enemy_valid": tokens.enemy_valid,
        "action_mask": tokens.action_mask,
        "tile_action_mask": tokens.tile_action_mask,
    }


def model_action_to_env(action_id: int, num_allies: int) -> int:
    """Map the model's `3Nu+2` action id onto the native `1+3K` action id."""
    k = num_allies
    if action_id < k:
        return 1 + action_id
    if action_id < 2 * k:
        return 1 + k + (action_id - k)
    if action_id < 3 * k:
        return 1 + 2 * k + (action_id - 2 * k)
    return 0  # WAIT / HOLD -> NOOP so time advances


@dataclass
class PpoConfig:
    updates: int = 8
    envs: int = 8
    steps_per_env: int = 48
    epochs: int = 3
    minibatch: int = 64
    lr: float = 2e-3
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    aux_s3_coef: float = 0.25
    max_grad_norm: float = 0.5
    seed: int = 42
    preset: str = "tiny"
    dt: float = 0.25
    ticks_per_step: int = 4
    squad_size: int = 6
    bc_episodes: int = 0
    bc_epochs: int = 3
    kl_coef: float = 0.15
    sil_coef: float = 0.2
    reward_scale: float = 0.1  # stabilize critic targets; eval/selection still uses raw env reward
    placement_source: str = "random"  # "random" | "upstream"
    sil_batch: int = 64
    sil_max_transitions: int = 4096


@dataclass
class Rollout:
    tokens: list[Tokens] = field(default_factory=list)
    actions: list[int] = field(default_factory=list)
    t_acts: list[int] = field(default_factory=list)
    d_acts: list[int] = field(default_factory=list)
    logprobs: list[float] = field(default_factory=list)
    values: list[float] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    dones: list[bool] = field(default_factory=list)
    star3: list[float] = field(default_factory=list)
    env_ids: list[int] = field(default_factory=list)



def heuristic_action(flat_mask: list[bool], num_allies: int) -> int:
    """Scripted teacher used for BC warm-start: cast a ready skill, else deploy, else WAIT.

    Casting first is what makes the teacher stronger than plain "deploy only": on the held-out
    low-star demo set it lifts clear rate 0.762 -> 0.810 and avg kill ratio 0.706 -> 0.784.
    """
    k = num_allies
    for u in range(k):
        if len(flat_mask) > 1 + k + u and flat_mask[1 + k + u]:
            return k + u  # SKILL(u) in the model's action space
    for u in range(k):
        if len(flat_mask) > 1 + u and flat_mask[1 + u]:
            return u  # DEPLOY(u)
    return 3 * k  # WAIT


def collect_heuristic(
    stages, loadout_engine, *, episodes: int, cfg: PpoConfig
) -> tuple[list[Tokens], list[int], list[int], list[int], torch.Tensor, torch.Tensor]:
    """Roll out the scripted heuristic and record BC transitions + Monte-Carlo value targets."""
    from src.sim.native_bridge import make_native_rl_env

    tokens_all: list[Tokens] = []
    actions_all: list[int] = []
    t_acts_all: list[int] = []
    d_acts_all: list[int] = []
    rewards_all: list[float] = []
    dones_all: list[bool] = []
    env_ids_all: list[int] = []
    star3_all: list[float] = []
    for index in range(episodes):
        stage = stages[index % len(stages)]
        hints = episode_hints(stage, loadout_engine, cfg.squad_size, seed=5000 + index, source=cfg.placement_source)
        if not hints:
            continue
        env = make_native_rl_env(stage, hints, dt=cfg.dt, ticks_per_step=cfg.ticks_per_step)
        obs, mask = env.reset()
        steps = 0
        ep_start = len(tokens_all)
        while not env.is_done() and steps < MAX_STEPS_PER_EPISODE:
            k = infer_num_allies(obs)
            tokens = flat_obs_to_tokens(obs, mask, k)
            action = heuristic_action(list(mask), k)
            tokens_all.append(tokens)
            actions_all.append(action)
            # tile selection is identity (tile_action_mask is the unit's own row), dir arbitrary.
            t_acts_all.append(action if action < k else 0)
            d_acts_all.append(0)
            obs, reward, done, mask = env.step(model_action_to_env(action, k))
            rewards_all.append(float(reward))
            dones_all.append(bool(done))
            env_ids_all.append(index)
            steps += 1
        ep_end = len(tokens_all)
        try:
            res = env.result()
            s3 = 1.0 if int(res.stars) >= 3 else 0.0
        except Exception:
            s3 = 0.0
        star3_all.extend([s3] * (ep_end - ep_start))
    n = len(tokens_all)
    if n == 0:
        return tokens_all, actions_all, t_acts_all, d_acts_all, torch.zeros(0), torch.zeros(0)
    rewards_t = torch.tensor(rewards_all, dtype=torch.float32)
    dones_t = torch.tensor(dones_all, dtype=torch.float32)
    _adv_bc, returns_bc = compute_gae_per_env(
        rewards_t * float(cfg.reward_scale), torch.zeros_like(rewards_t), dones_t,
        env_ids_all[:n], gamma=cfg.gamma, lam=1.0,
    )
    star3_t = torch.tensor(star3_all[:n], dtype=torch.float32)
    return tokens_all, actions_all, t_acts_all, d_acts_all, returns_bc, star3_t


def behaviour_clone(
    model,
    tokens: list[Tokens],
    actions: list[int],
    *,
    epochs: int,
    lr: float,
    minibatch: int = 64,
    t_acts: list[int] | None = None,
    d_acts: list[int] | None = None,
    returns: torch.Tensor | None = None,
    star3_targets: torch.Tensor | None = None,
) -> float:
    """Supervised warm-start: policy CE + weakly trained critic and P(3★|s) heads."""
    if not tokens:
        return float("nan")
    opt = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)
    batch = _batch_from_rollout(Rollout(tokens=tokens, actions=actions, t_acts=list(t_acts or []),
                                       d_acts=list(d_acts or []), logprobs=[0.0] * len(tokens),
                                       values=[0.0] * len(tokens), rewards=[0.0] * len(tokens),
                                       dones=[False] * len(tokens), star3=[0.0] * len(tokens)))
    n = len(tokens)
    last = float("nan")
    for _epoch in range(epochs):
        perm = torch.randperm(n)
        for start_i in range(0, n, minibatch):
            mb = perm[start_i : start_i + minibatch]
            mb_batch = {key: tensor[mb] for key, tensor in batch.items()}
            logprob, _entropy, value, star3_logit = model.evaluate_actions(mb_batch, return_star3_logit=True)
            loss = -logprob.mean()
            if returns is not None and returns.numel() == n:
                loss = loss + 0.25 * F.smooth_l1_loss(value, returns[mb], beta=2.0)
            if star3_targets is not None and star3_targets.numel() == n:
                loss = loss + 0.25 * F.binary_cross_entropy_with_logits(star3_logit, star3_targets[mb])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()
            last = float(loss.item())
    return last


def selection_score(star3_rate: float, clear_rate: float, mean_reward: float) -> float:
    """Lab checkpoint-selection score: 3-star first, clears second, reward as tie-break."""
    return 20.0 * star3_rate + 2.0 * clear_rate + mean_reward


def compute_gae_per_env(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    env_ids: Sequence[int],
    *,
    gamma: float,
    lam: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GAE over independent per-environment trajectories interleaved in one rollout buffer.

    The previous flat implementation bootstrapped `values[t+1]` across different environments
    at each timestep boundary, producing huge noisy returns and PPO collapse after update 1.
    """
    n = int(rewards.shape[0])
    adv = torch.zeros_like(rewards)
    if n == 0:
        return adv, adv.clone()
    ids = list(env_ids) if len(env_ids) == n else list(range(n))
    by_env: dict[int, list[int]] = {}
    for idx, eid in enumerate(ids):
        by_env.setdefault(int(eid), []).append(idx)
    for idxs in by_env.values():
        running = 0.0
        for pos in range(len(idxs) - 1, -1, -1):
            t = idxs[pos]
            done_t = bool(float(dones[t].item()) > 0.5)
            if done_t:
                next_value = 0.0
            elif pos + 1 < len(idxs):
                next_value = float(values[idxs[pos + 1]].item())
            else:
                # Truncated rollout boundary: bootstrap from zero to avoid cross-env leakage.
                next_value = 0.0
            delta = float(rewards[t].item()) + float(gamma) * next_value - float(values[t].item())
            running = delta + (0.0 if done_t else float(gamma) * float(lam) * running)
            adv[t] = running
    returns = adv + values
    return adv, returns


def episode_placements(stage, loadout_engine, squad_size: int, seed: int):
    """Deterministically pick distinct legal placements for one episode."""
    from src.ml.active_learner import can_place_loadout_on_cell, create_manual_placement_hint

    rng = random.Random(seed)
    loadouts = [lo for lo in loadout_engine.bundle.loadouts if lo.operator.rarity <= 4]
    rng.shuffle(loadouts)
    hints = []
    used: set[tuple[int, int]] = set()
    seen_chars: set[str] = set()
    for loadout in loadouts:
        cid = loadout.operator.char_id
        if cid in seen_chars:
            continue
        cells = [
            (row, col)
            for row, cells_row in enumerate(stage.tile_grid)
            for col, cell in enumerate(cells_row)
            if can_place_loadout_on_cell(loadout, cell)[0] and (row, col) not in used
        ]
        if not cells:
            continue
        seen_chars.add(cid)
        row, col = cells[rng.randrange(len(cells))]
        used.add((row, col))
        hints.append(create_manual_placement_hint(stage, loadout, row, col, rng.randrange(4)))
        if len(hints) >= squad_size:
            break
    return hints


def upstream_placed_episode(stage, loadout_engine, squad_size: int, seed: int):
    """Same random <=4-star squad as `episode_placements`, but placed by upstream's model.

    Upstream's `PlacementPolicyValueTransformer` chooses the tiles (beam 1); the RL policy then
    controls timing on top of them. This is the "start from upstream's model" episode shape.
    """
    from src.ml.active_learner import RecommendedSquadMember, _classify_unit_role
    from src.ml.placement_transformer import get_default_placement_manager

    base = episode_placements(stage, loadout_engine, squad_size, seed=seed)
    if not base:
        return []
    members = [
        RecommendedSquadMember(
            loadout=hint.loadout,
            phase=int(hint.loadout.operator.max_phase),
            level=int(hint.loadout.operator.max_level),
            spec_cost=0.0,
            primary_gate_idx=0,
            primary_gate_name="",
            synergy_scale=1.0,
            role_tag=_classify_unit_role(hint.loadout),
        )
        for hint in base
    ]
    beams = get_default_placement_manager().generate_beam_operator_placements(
        stage, members, beam_width=1
    )
    return list(beams[0].hints) if beams else base


def episode_hints(stage, loadout_engine, squad_size: int, seed: int, *, source: str = "random"):
    """Episode placements from `random` sampling or `upstream`'s PlacementTransformer."""
    if source == "upstream":
        return upstream_placed_episode(stage, loadout_engine, squad_size, seed=seed)
    return episode_placements(stage, loadout_engine, squad_size, seed)


def evaluate(model, stages, loadout_engine, *, episodes: int, cfg: PpoConfig) -> dict:
    from src.sim.native_bridge import make_native_rl_env

    rewards, clears, star3 = [], [], []
    for index in range(episodes):
        stage = stages[index % len(stages)]
        hints = episode_hints(stage, loadout_engine, cfg.squad_size, seed=1000 + index, source=cfg.placement_source)
        if not hints:
            continue
        env = make_native_rl_env(stage, hints, dt=cfg.dt, ticks_per_step=cfg.ticks_per_step)
        obs, mask = env.reset()
        total = 0.0
        steps = 0
        k = infer_num_allies(obs)
        while not env.is_done() and steps < MAX_STEPS_PER_EPISODE:
            k = infer_num_allies(obs)
            tokens = flat_obs_to_tokens(obs, mask, k)
            with torch.inference_mode():
                a_i = model.act(
                    tokens_to_obs_dict(tokens),
                    lambda _u, _t=tokens: _t.pair_feats,
                    lambda _u, _c, _t=tokens: _t.dir_feats,
                    deterministic=True,
                )[0]
            obs, reward, done, mask = env.step(model_action_to_env(a_i, k))
            total += float(reward)
            steps += 1
        result = env.result()
        rewards.append(total)
        clears.append(1.0 if result.cleared else 0.0)
        star3.append(1.0 if result.stars >= 3 else 0.0)
    n = max(1, len(rewards))
    mean_reward = sum(rewards) / n
    clear_rate = sum(clears) / n
    star3_rate = sum(star3) / n
    return {
        "episodes": len(rewards),
        "mean_reward": round(mean_reward, 4),
        "clear_rate": round(clear_rate, 4),
        "star3_rate": round(star3_rate, 4),
        "selection_score": round(selection_score(star3_rate, clear_rate, mean_reward), 4),
    }


def _batch_from_rollout(rollout: Rollout) -> dict[str, torch.Tensor]:
    return {
        "meta": torch.stack([t.meta for t in rollout.tokens]),
        "tiles": torch.stack([t.tiles for t in rollout.tokens]),
        "tile_valid": torch.stack([t.tile_valid for t in rollout.tokens]),
        "units": torch.stack([t.units for t in rollout.tokens]),
        "unit_valid": torch.stack([t.unit_valid for t in rollout.tokens]),
        "enemies": torch.stack([t.enemies for t in rollout.tokens]),
        "enemy_valid": torch.stack([t.enemy_valid for t in rollout.tokens]),
        "action_mask": torch.stack([t.action_mask for t in rollout.tokens]),
        # `evaluate_actions` wants the tile mask of the *selected* unit only -> (B, Nt).
        "tile_action_mask": torch.stack(
            [
                t.tile_action_mask[int(a) if 0 <= int(a) < t.tile_action_mask.size(0) else 0]
                for t, a in zip(rollout.tokens, rollout.actions)
            ]
        ),
        "tile_pair_feats": torch.stack([t.pair_feats for t in rollout.tokens]),
        "dir_feats": torch.stack([t.dir_feats for t in rollout.tokens]),
        "act_id": torch.tensor(rollout.actions, dtype=torch.long),
        "t_act": torch.tensor(rollout.t_acts if rollout.t_acts else [0] * len(rollout.actions), dtype=torch.long),
        "d_act": torch.tensor(rollout.d_acts if rollout.d_acts else [0] * len(rollout.actions), dtype=torch.long),
    }


def train(stages_query: list[str], out_path: Path, cfg: PpoConfig, *, eval_stages: list[str] | None = None) -> dict:
    from src.operators.loadout import LoadoutSimilarityEngine
    from src.sim.native_bridge import make_native_rl_env
    from src.sim.stage import StageRepository
    from src.core.level_policy import recommendation_for_stage

    torch.manual_seed(cfg.seed)
    repo = StageRepository()
    stages = [repo.load_stage(q) for q in stages_query]
    eval_pool = [repo.load_stage(q) for q in (eval_stages or stages_query)]
    loadout_engine = LoadoutSimilarityEngine.from_artifacts()
    # Record the investment regime used, so a checkpoint is never compared across stat regimes.
    regimes = {stage.code: recommendation_for_stage(stage) for stage in stages}

    model = TacticalTransformer(TransformerConfig.from_preset(cfg.preset))
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)

    history: list[dict] = []
    bc_loss = None
    if cfg.bc_episodes > 0:
        # BC warm-start on the scripted heuristic: PPO alone spends its budget learning to deploy.
        tokens, actions, t_acts, d_acts, bc_returns, bc_star3 = collect_heuristic(
            stages, loadout_engine, episodes=cfg.bc_episodes, cfg=cfg
        )
        bc_loss = behaviour_clone(
            model, tokens, actions, epochs=cfg.bc_epochs, lr=3e-3,
            t_acts=t_acts, d_acts=d_acts,
            returns=bc_returns, star3_targets=bc_star3,
        )
        print(json.dumps({"bc_samples": len(tokens), "bc_loss": bc_loss}), flush=True)
    best = -1e9
    if bc_loss is not None:
        # The BC warm-start is the baseline PPO has to beat: keep it as the initial checkpoint.
        bc_eval = evaluate(model, eval_pool, loadout_engine, episodes=min(12, 3 * len(eval_pool)), cfg=cfg)
        best = bc_eval["selection_score"]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        model.save_checkpoint(
            out_path,
            extra={"selection_score": best, "update": 0, "bc_loss": bc_loss, "investment_regimes": regimes},
        )
        history.append({"update": 0, "samples": 0, "bc_loss": round(float(bc_loss), 4), **{f"eval_{k}": v for k, v in bc_eval.items()}})
        print(json.dumps(history[-1]), flush=True)
    ref_model = None
    if bc_loss is not None and cfg.kl_coef > 0.0:
        import copy

        ref_model = copy.deepcopy(model)
        ref_model.eval()
        for parameter in ref_model.parameters():
            parameter.requires_grad_(False)
    elite_transitions: list[tuple[Tokens, int]] = []
    started = time.perf_counter()

    for update in range(1, cfg.updates + 1):
        rollout = Rollout()
        live = []
        for e in range(cfg.envs):
            stage = stages[(update + e) % len(stages)]
            hints = episode_hints(stage, loadout_engine, cfg.squad_size, seed=cfg.seed + update * 31 + e, source=cfg.placement_source)
            if not hints:
                continue
            env = make_native_rl_env(stage, hints, dt=cfg.dt, ticks_per_step=cfg.ticks_per_step)
            obs, mask = env.reset()
            live.append([env, len(hints), obs, mask])

        trajectories: dict[int, list[int]] = {i: [] for i in range(len(live))}
        for _ in range(cfg.steps_per_env):
            for li, entry in enumerate(live):
                env, k, obs, mask = entry
                if env.is_done():
                    continue
                k = infer_num_allies(obs)
                tokens = flat_obs_to_tokens(obs, mask, k)
                with torch.no_grad():
                    a_i, t_i, d_i, lp, val, _pf, _df = model.act(
                        tokens_to_obs_dict(tokens),
                        lambda _u, _tk=tokens: _tk.pair_feats,
                        lambda _u, _c, _tk=tokens: _tk.dir_feats,
                        deterministic=False,
                    )
                obs2, reward, done, mask2 = env.step(model_action_to_env(a_i, k))
                trail_index = len(rollout.rewards)
                rollout.tokens.append(tokens)
                rollout.actions.append(a_i)
                rollout.t_acts.append(int(t_i))
                rollout.d_acts.append(int(d_i))
                rollout.logprobs.append(float(lp))
                rollout.values.append(float(val))
                rollout.rewards.append(float(reward))
                rollout.dones.append(bool(done))
                rollout.star3.append(1.0 if (done and env.result().stars >= 3) else 0.0)
                rollout.env_ids.append(int(li))
                trajectories.setdefault(li, []).append(trail_index)
                if done:
                    if int(env.result().stars) >= 3:
                        # Self-imitation buffer: transitions from verified 3-star episodes.
                        for ti in trajectories.get(li, []):
                            elite_transitions.append(
                                (rollout.tokens[ti], rollout.actions[ti], rollout.t_acts[ti], rollout.d_acts[ti])
                            )
                        if len(elite_transitions) > cfg.sil_max_transitions:
                            del elite_transitions[: len(elite_transitions) - cfg.sil_max_transitions]
                    trajectories[li] = []
                entry[2], entry[3] = obs2, mask2

        n = len(rollout.rewards)
        if n == 0:
            raise RuntimeError("no transitions collected; check stage squad size")
        rewards = torch.tensor(rollout.rewards) * float(cfg.reward_scale)
        values = torch.tensor(rollout.values)
        dones = torch.tensor(rollout.dones, dtype=torch.float32)

        adv, returns = compute_gae_per_env(
            rewards, values, dones, rollout.env_ids, gamma=cfg.gamma, lam=cfg.lam
        )
        if n > 1:
            adv = (adv - adv.mean()) / (adv.std() + 1e-6)

        batch = _batch_from_rollout(rollout)
        star3_target = torch.tensor(rollout.star3)
        old_logprobs = torch.tensor(rollout.logprobs)
        old_values = values
        ref_logprobs = None
        if ref_model is not None:
            with torch.no_grad():
                ref_logprobs = ref_model.evaluate_actions(batch)[0]

        stats: dict[str, float] = {}
        for _epoch in range(cfg.epochs):
            perm = torch.randperm(n)
            for start_i in range(0, n, cfg.minibatch):
                mb = perm[start_i : start_i + cfg.minibatch]
                logprob, entropy, value, star3_logit = model.evaluate_actions(
                    {key: tensor[mb] for key, tensor in batch.items()}, return_star3_logit=True
                )
                mb_adv = adv[mb]
                ratio = torch.exp(torch.clamp(logprob - old_logprobs[mb], -20.0, 20.0))
                pg = -torch.min(ratio * mb_adv, torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * mb_adv).mean()
                old_v = old_values[mb]
                v_clipped = old_v + (value - old_v).clamp(-cfg.clip, cfg.clip)
                v_loss = 0.5 * torch.max((value - returns[mb]).pow(2), (v_clipped - returns[mb]).pow(2)).mean()
                aux = F.binary_cross_entropy_with_logits(star3_logit, star3_target[mb])
                loss = pg + cfg.value_coef * v_loss - cfg.entropy_coef * entropy.mean() + cfg.aux_s3_coef * aux
                kl = torch.zeros(())
                if ref_logprobs is not None:
                    # Truncated reverse-KL-style log-prob anchor to the frozen BC checkpoint.
                    kl = 0.5 * (logprob - ref_logprobs[mb]).pow(2).mean()
                    loss = loss + cfg.kl_coef * kl
                sil_loss = torch.zeros(())
                if cfg.sil_coef > 0.0 and len(elite_transitions) >= cfg.sil_batch:
                    picks = [random.randrange(len(elite_transitions)) for _ in range(cfg.sil_batch)]
                    elite_rollout = Rollout(
                        tokens=[elite_transitions[i][0] for i in picks],
                        actions=[elite_transitions[i][1] for i in picks],
                        t_acts=[elite_transitions[i][2] for i in picks],
                        d_acts=[elite_transitions[i][3] for i in picks],
                    )
                    elite_batch = _batch_from_rollout(elite_rollout)
                    elogp = model.evaluate_actions(elite_batch)[0]
                    sil_loss = -elogp.mean()
                    loss = loss + cfg.sil_coef * sil_loss
                if not torch.isfinite(loss):
                    continue
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                opt.step()
                stats = {
                    "policy_loss": round(float(pg.item()), 4),
                    "value_loss": round(float(v_loss.item()), 4),
                    "aux_s3_loss": round(float(aux.item()), 4),
                    "entropy": round(float(entropy.mean().item()), 4),
                    "kl_loss": round(float(kl.item()), 4),
                    "sil_loss": round(float(sil_loss.item()), 4),
                    "elite_transitions": len(elite_transitions),
                }

        evaluation = evaluate(model, eval_pool, loadout_engine, episodes=min(12, 3 * len(eval_pool)), cfg=cfg)
        entry = {"update": update, "samples": n, **stats, **{f"eval_{k}": v for k, v in evaluation.items()}}
        history.append(entry)
        print(json.dumps(entry), flush=True)

        if evaluation["selection_score"] > best:
            best = evaluation["selection_score"]
            out_path.parent.mkdir(parents=True, exist_ok=True)
            model.save_checkpoint(
                out_path,
                extra={"selection_score": best, "update": update, "investment_regimes": regimes},
            )

    summary = {
        "stages": stages_query,
        "eval_stages": eval_stages or stages_query,
        "config": cfg.__dict__,
        "samples": sum(h["samples"] for h in history),
        "wall_sec": round(time.perf_counter() - started, 1),
        "bc_loss": None if bc_loss is None else round(bc_loss, 4),
        "best_selection_score": round(best, 4),
        "final": history[-1] if history else {},
        "checkpoint": str(out_path),
    }
    metrics_path = out_path.with_suffix(".metrics.jsonl")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text("\n".join(json.dumps(h) for h in history) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PPO smoke training for the tactical RL policy (native env).")
    parser.add_argument("--stages", default="1-7")
    parser.add_argument("--eval-stages", default=None)
    parser.add_argument("--updates", type=int, default=8)
    parser.add_argument("--envs", type=int, default=8)
    parser.add_argument("--steps-per-env", type=int, default=48)
    parser.add_argument("--preset", default="tiny")
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dt", type=float, default=0.25)
    parser.add_argument("--ticks-per-step", type=int, default=4)
    parser.add_argument("--squad-size", type=int, default=6)
    parser.add_argument("--bc-episodes", type=int, default=0)
    parser.add_argument("--bc-epochs", type=int, default=3)
    parser.add_argument("--kl-coef", type=float, default=0.15)
    parser.add_argument("--sil-coef", type=float, default=0.2)
    parser.add_argument("--sil-batch", type=int, default=64)
    parser.add_argument("--placement-source", choices=("random", "upstream"), default="random")
    parser.add_argument("--out", default="checkpoints/port_rl_policy.pt")
    args = parser.parse_args(argv)

    cfg = PpoConfig(
        updates=args.updates,
        envs=args.envs,
        steps_per_env=args.steps_per_env,
        preset=args.preset,
        lr=args.lr,
        seed=args.seed,
        dt=args.dt,
        ticks_per_step=args.ticks_per_step,
        squad_size=args.squad_size,
        bc_episodes=args.bc_episodes,
        bc_epochs=args.bc_epochs,
        kl_coef=args.kl_coef,
        sil_coef=args.sil_coef,
        sil_batch=args.sil_batch,
        placement_source=args.placement_source,
    )
    summary = train(
        args.stages.split(","),
        Path(args.out),
        cfg,
        eval_stages=args.eval_stages.split(",") if args.eval_stages else None,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
