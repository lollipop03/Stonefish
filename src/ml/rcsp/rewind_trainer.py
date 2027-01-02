"""Clean Track 1+2 Trainer fixing all 4 co-evolution flaws + Rewind ReST-EM + Short KL-PPO.

Fixes over v1 coevolution pilot:
  1. ZERO Track 2 star_budget_bonus (Track 2 optimizes pure tactical 3* clears).
  2. Decoupled `Track1SquadCritic` + FIFO-512 RecencyCriticBuffer + same-stage pairwise ranking
     (zero corruption of TacticalTransformer's `val_trunk`, no stale-label accumulation).
  3. 4-source fixed training mix (50% Co-Evolution / 20% comfort_full / 15% pure_spec / 15% Human),
     with rolling auto-ban applied ONLY to Co-Evolution and exempting <=4* budget ops.
  4. Operator-first RoleClusterPoolBuilder (or op_uniform / legacy for controlled A/B) strictly
     excluding `skill_audit` errors and held-out zero-shot operators.
  5. Chunked `ref_model.evaluate_actions` (minibatch=256) eliminating T4 VRAM spikes.
  6. Supports BOTH Pure Fixed Co-Evolution PPO AND Rewind-Search ReST-EM + Short KL-PPO cycles!
"""

from __future__ import annotations

import copy
import gc
import math
import random
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch
import torch.nn.functional as F

from src.core.roster import UserRoster
from src.ml.rcsp.bc_rest_em import _k3_kl
from src.ml.rcsp.coevolution import (
    DynamicOpBanTracker,
    EvolutionarySquadArchive,
    SquadKey,
    StageT0CriticCache,
    _canonical_squad,
)
from src.ml.rcsp.pool_and_eval import RoleClusterPoolBuilder, StageOpRetriever
from src.ml.rcsp.rewind_prune import (
    build_tactical_env_and_builder,
    rewind_search_episode,
)
from src.ml.rcsp.rl_v2 import (
    Transition,
    V2Config,
    _collate_tile_aware_batch,
    collect_rollout,
    gae_per_env,
    shaped_step_reward,
    transitions_to_arrays,
)
from src.ml.rcsp.tile_observation import GRID_H, GRID_W, TileAwareObservationBuilder, dispatch_tile_aware_action
from src.ml.rl_train import MAX_STEPS_PER_EPISODE, infer_num_allies
from src.ml.rcsp.track1_models import (
    OpFeatureTable,
    RecencyCriticBuffer,
    Track1SquadCritic,
    build_stage_ctx_vec,
)
from src.ml.rl_model import TacticalTransformer
from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.stage import StageRepository


def collect_rollout_batched(
    model: TacticalTransformer,
    envs: Sequence[Any],
    cfg: V2Config,
    *,
    deterministic: bool = False,
    temperature: float = 1.0,
    hierarchical_argmax: bool = False,
) -> list[Transition]:
    """Lockstep batched GPU rollout (`model.act_batch`) across all active envs.

    Produces identical per-env contiguous `Transition` streams as `collect_rollout` while
    eliminating ~8x Python->CUDA kernel launch overhead on T4.
    """
    n_envs = len(envs)
    if n_envs == 0:
        return []
    device = next(model.parameters()).device
    max_steps = min(cfg.steps_per_env, MAX_STEPS_PER_EPISODE)

    obs_list: list[list[float]] = []
    mask_list: list[list[bool]] = []
    boss_seen: list[bool] = []
    builders: list[TileAwareObservationBuilder] = []
    done_flags = [False] * n_envs
    step_counts = [0] * n_envs
    per_env: list[list[Transition]] = [[] for _ in range(n_envs)]

    for env in envs:
        b = getattr(env, "tile_observation_builder")
        b.reset()
        o, m = env.reset()
        obs_list.append(list(o))
        mask_list.append(list(m))
        boss_seen.append(bool(len(o) > 7 and float(o[7]) > 0.0))
        builders.append(b)

    while True:
        active = [i for i in range(n_envs) if not done_flags[i] and step_counts[i] < max_steps]
        if not active:
            break
        batch_obs: list[dict[str, torch.Tensor]] = []
        pair_fns = []
        dir_fns = []
        active_tokens = []
        for i in active:
            env = envs[i]
            raw_env = getattr(env, "raw", env)
            b = builders[i]
            k = infer_num_allies(obs_list[i])
            ready_mask = env.deploy_ready_mask()
            tile_legal = [env.legal_deploy_tile_mask(uid) for uid in range(min(k, b.n_hints))]
            tokens = b.build(
                obs_list[i],
                mask_list[i],
                deploy_ready_mask=ready_mask,
                legal_deploy_tile_masks=tile_legal,
                current_time=float(raw_env.current_time()),
            )
            active_tokens.append(tokens)
            batch_obs.append({nm: v.to(device) for nm, v in tokens.obs_dict().items()})
            pair_fns.append(lambda u, t=tokens, d=device: t.pair_features_for(u).to(d))
            dir_fns.append(lambda u, tl, t=tokens, d=device: t.direction_features_for(u, tl).to(d))

        with torch.inference_mode():
            acts = model.act_batch(
                batch_obs,
                pair_fns,
                dir_fns,
                deterministic=deterministic,
                temperature=temperature,
                hierarchical_argmax=hierarchical_argmax,
            )

        for local_k, i in enumerate(active):
            action, tile_idx, direction, logprob, value, pair_feats, dir_feats = acts[local_k]
            tokens = active_tokens[local_k]
            env = envs[i]
            raw_env = getattr(env, "raw", env)
            b = builders[i]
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
            if int(action) < cfg.max_units and deploy_ok:
                rw, cl = b.decode_tile(int(tile_idx))
                b.record_deploy(int(action), rw, cl, int(direction), float(raw_env.current_time()))

            bs_prev = boss_seen[i]
            bs_next = bs_prev or bool(len(obs2) > 7 and float(obs2[7]) > 0.0)
            shaped = shaped_step_reward(
                obs_list[i],
                obs2,
                float(reward),
                dt_sec=dt_sec,
                cfg=cfg,
                done=bool(done),
                boss_seen_prev=bs_prev,
                boss_seen_next=bs_next,
            )
            if done and (cfg.star3_bonus != 0.0 or cfg.leak_terminal_penalty != 0.0):
                res_t = raw_env.result()
                if res_t.cleared and int(res_t.stars) >= 3:
                    shaped += float(cfg.star3_bonus)
                elif res_t.cleared and int(res_t.stars) < 3:
                    shaped -= float(cfg.leak_terminal_penalty) * min(3, int(res_t.leaked_count))
            boss_seen[i] = bs_next
            per_env[i].append(
                Transition(
                    obs=list(obs_list[i]),
                    mask=list(mask_list[i]),
                    action=int(action),
                    tile=int(tile_idx),
                    direction=int(direction),
                    logprob=float(logprob),
                    value=float(value),
                    reward=float(shaped),
                    done=bool(done),
                    star3=0.0,
                    env_id=i,
                    dt_sec=float(dt_sec),
                    model_tokens=tokens,
                    tile_pair_feats=pair_feats.detach().cpu(),
                    dir_feats=dir_feats.detach().cpu(),
                    deploy_valid=deploy_ok if int(action) < cfg.max_units else True,
                )
            )
            obs_list[i] = obs2
            mask_list[i] = mask2
            done_flags[i] = bool(done)
            step_counts[i] += 1

    # Tail bootstrap/star3 records (matching collect_rollout contract)
    out: list[Transition] = []
    for i, env in enumerate(envs):
        raw_env = getattr(env, "raw", env)
        res = raw_env.result()
        terminal = bool(done_flags[i] or raw_env.is_done())
        bootstrap = 0.0
        if not terminal:
            b = builders[i]
            k = infer_num_allies(obs_list[i])
            ready_mask = env.deploy_ready_mask()
            tile_legal = [env.legal_deploy_tile_mask(uid) for uid in range(min(k, b.n_hints))]
            ft = b.build(
                obs_list[i], mask_list[i], deploy_ready_mask=ready_mask,
                legal_deploy_tile_masks=tile_legal, current_time=float(raw_env.current_time()),
            )
            vo = ft.obs_dict()
            with torch.inference_mode():
                enc = model.encode(
                    vo["meta"].unsqueeze(0).to(device),
                    vo["tiles"].unsqueeze(0).to(device),
                    vo["tile_valid"].unsqueeze(0).to(device),
                    vo["units"].unsqueeze(0).to(device),
                    vo["unit_valid"].unsqueeze(0).to(device),
                    vo["enemies"].unsqueeze(0).to(device),
                    vo["enemy_valid"].unsqueeze(0).to(device),
                )
                bootstrap = float(enc[4][0].item())
        out.extend(per_env[i])
        out.append(
            Transition(
                obs=list(obs_list[i]),
                mask=list(mask_list[i]),
                action=-1,
                tile=0,
                direction=0,
                logprob=0.0,
                value=bootstrap,
                reward=0.0,
                done=terminal,
                star3=1.0 if (terminal and res.cleared and res.stars >= 3) else 0.0,
                env_id=i,
                dt_sec=1.0,
                star3_known=terminal,
                bootstrap_value=bootstrap,
            )
        )
    return out


def chunked_ref_logprobs(
    ref_model: TacticalTransformer,
    batch: dict[str, torch.Tensor],
    chunk_size: int = 256,
) -> torch.Tensor:
    """Compute reference policy log-probs in bounded chunks so GPU VRAM never spikes on T4."""
    n = int(batch["act_id"].size(0))
    outs: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            sub = _trim_minibatch_tiles({k: v[start:end] for k, v in batch.items()})
            lp, _, _ = ref_model.evaluate_actions(sub)
            outs.append(lp)
    return torch.cat(outs, dim=0)


@dataclass
class V2TrainConfig:
    pool_mode: str = "role_cluster"  # "legacy" | "op_uniform" | "role_cluster"
    human_pool_cap: int = 8
    pool_size: int = 28
    squad_size: int = 12
    min_squad_size: int = 12  # set <12 (e.g. 5) for low-squad-size curriculum
    max_units: int = 24
    dt: float = 0.20
    ticks_per_step: int = 1
    max_ticks: int = 300
    steps_per_env: int = 160
    # 4-source batch composition (for envs=16: 8 coev, 3 comfort, 3 pure_spec, 2 human)
    envs: int = 16
    coev_envs: int = 8
    comfort_envs: int = 3
    pure_spec_envs: int = 3
    human_envs: int = 2
    negative_in_coev: int = 2  # 2 of coev_envs are negative squads for Critic contrast
    # Auto-ban (only on coev slice, exempting <=4* ops)
    ban_threshold: float = 0.16
    ban_exempt_max_rarity: int = 4
    # PPO hyperparameters (ZERO star_budget_bonus in Track 2!)
    lr: float = 6e-5
    lr_end_ratio: float = 0.25
    ppo_epochs: int = 3
    minibatch: int = 128
    clip: float = 0.15
    kl_coef: float = 0.10
    kl_floor: float = 0.03
    target_kl: float = 0.14
    entropy_coef: float = 0.010
    entropy_end_coef: float = 0.004
    star3_bonus: float = 0.60
    leak_terminal_penalty: float = 0.25
    # Decoupled Track 1 Critic
    critic_lr: float = 4e-4
    critic_buffer_size: int = 512
    critic_half_life: float = 20.0
    critic_steps_per_upd: int = 4
    critic_pair_weight: float = 0.30
    ga_candidates: int = 28
    # Rewind ReST-EM distillation hyperparameters
    rewind_retries: int = 6
    rewind_temp: float = 0.90
    hierarchical_argmax: bool = False
    distill_lr: float = 1.2e-4
    distill_kl_coef: float = 0.15
    distill_wait_weight: float = 0.35
    distill_epochs: int = 2
    distill_minibatch: int = 128
    max_traj_per_stage_squad: int = 2
    traj_buffer_cap: int = 240
    # Shared
    enrich_skill_features: bool = False
    tile_packing: str = "fixed192"
    seed: int = 42


def _trim_minibatch_tiles(mb_batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Trim trailing all-pad tile columns in a minibatch to minimize quadratic attention work."""
    tv = mb_batch.get("tile_valid")
    if tv is None or tv.ndim != 2:
        return mb_batch
    cur_nt = int(tv.size(1))
    any_valid = tv.any(dim=0)
    nz = any_valid.nonzero(as_tuple=False)
    if nz.numel() == 0:
        return mb_batch
    need_nt = int(nz[-1].item()) + 1
    if "t_act" in mb_batch and mb_batch["t_act"].numel() > 0:
        need_nt = max(need_nt, int(mb_batch["t_act"].max().item()) + 1)
    if need_nt >= cur_nt:
        return mb_batch
    out = dict(mb_batch)
    out["tiles"] = mb_batch["tiles"][:, :need_nt]
    out["tile_valid"] = tv[:, :need_nt]
    if "tile_action_mask" in mb_batch:
        out["tile_action_mask"] = mb_batch["tile_action_mask"][:, :need_nt]
    if "tile_mask_all" in mb_batch:
        out["tile_mask_all"] = mb_batch["tile_mask_all"][:, :, :need_nt]
    if "tile_pair_feats" in mb_batch:
        out["tile_pair_feats"] = mb_batch["tile_pair_feats"][:, :need_nt]
    return out


def _batch_from_transitions(transitions: Sequence[Transition], device: torch.device) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    arrays = transitions_to_arrays(list(transitions))
    batch = {k: v.to(device) for k, v in _collate_tile_aware_batch(arrays).items()}
    policy_valid = arrays["policy_valid"].to(device)
    actions = batch["act_id"]
    return batch, policy_valid, actions


def _ppo_update_step(
    model: TacticalTransformer,
    ref_model: TacticalTransformer,
    ppo_opt: torch.optim.Optimizer,
    transitions: Sequence[Transition],
    v2_cfg: V2Config,
    cfg: V2TrainConfig,
    cur_kl_coef: float,
    cur_ent: float,
    device: torch.device,
) -> tuple[dict[str, Any], float]:
    arrays = transitions_to_arrays(list(transitions))
    n = len(arrays["live"])
    if n < 8:
        return {"pg": 0.0, "v_loss": 0.0, "kl_ref": 0.0, "ent": 0.0, "transitions": n}, cur_kl_coef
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

    ref_lp_all = chunked_ref_logprobs(ref_model, batch, chunk_size=256)

    model.train()
    tot_pg = tot_v = tot_kl_ref = tot_kl_old = tot_ent = 0.0
    tot_mb = 0
    for _ep in range(v2_cfg.epochs):
        ep_kl_old = 0.0
        ep_mb = 0
        perm = torch.randperm(n)
        for start in range(0, n, v2_cfg.minibatch):
            mb = perm[start : start + v2_cfg.minibatch]
            mb_batch = _trim_minibatch_tiles({k: v[mb] for k, v in batch.items()})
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
                (F.binary_cross_entropy_with_logits(s3_logit, star3_target[mb], reduction="none") * s3_m).sum() / s3_c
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
            break

    mean_kl_ref = tot_kl_ref / max(1, tot_mb)
    if mean_kl_ref > 1.5 * cfg.target_kl:
        cur_kl_coef = min(2.0, cur_kl_coef * 1.35)
    elif mean_kl_ref < 0.5 * cfg.target_kl:
        cur_kl_coef = max(cfg.kl_floor, cur_kl_coef * 0.90)
    return {
        "transitions": n,
        "pg": round(tot_pg / max(1, tot_mb), 4),
        "v_loss": round(tot_v / max(1, tot_mb), 4),
        "kl_ref": round(mean_kl_ref, 4),
        "kl_coef": round(cur_kl_coef, 4),
        "ent": round(tot_ent / max(1, tot_mb), 4),
    }, cur_kl_coef


def distill_filtered_bc_step(
    model: TacticalTransformer,
    ref_model: TacticalTransformer,
    transitions: Sequence[Transition],
    *,
    lr: float,
    kl_coef: float,
    wait_weight: float,
    epochs: int,
    minibatch: int,
    max_units: int,
    device: torch.device,
) -> dict[str, float]:
    """Filtered BC (ReST-EM M-step) with downweighted WAIT actions and KL anchor to ref_model."""
    live = [t for t in transitions if t.action >= 0 and t.model_tokens is not None and t.deploy_valid]
    if len(live) < 16:
        return {"n_steps": 0, "ce": 0.0, "kl_ref": 0.0}

    batch, policy_valid, actions = _batch_from_transitions(live, device)
    n = int(actions.size(0))
    ref_lp_all = chunked_ref_logprobs(ref_model, batch, chunk_size=256)
    wait_id = 3 * max_units
    weights = torch.where(actions == wait_id, torch.full_like(ref_lp_all, wait_weight), torch.ones_like(ref_lp_all))
    weights = weights * policy_valid.float()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    model.train()
    tot_ce = tot_kl = 0.0
    tot_mb = 0
    for _ep in range(max(1, epochs)):
        perm = torch.randperm(n)
        for start in range(0, n, minibatch):
            mb = perm[start : start + minibatch]
            mb_batch = _trim_minibatch_tiles({k: v[mb] for k, v in batch.items()})
            lp, _ent, _val, s3_logit = model.evaluate_actions(mb_batch, return_star3_logit=True)
            w = weights[mb]
            w_sum = w.sum().clamp_min(1.0)
            ce = -(lp * w).sum() / w_sum
            kl_ref = _k3_kl(ref_lp_all[mb], lp)
            # Mild auxiliary 3* positive signal (all distilled trajectories are verified 3*)
            s3_aux = F.binary_cross_entropy_with_logits(s3_logit, torch.ones_like(s3_logit))
            loss = ce + kl_coef * kl_ref + 0.05 * s3_aux
            if not torch.isfinite(loss):
                continue
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()
            tot_ce += float(ce.item())
            tot_kl += float(kl_ref.item())
            tot_mb += 1
    return {
        "n_steps": n,
        "ce": round(tot_ce / max(1, tot_mb), 4),
        "kl_ref": round(tot_kl / max(1, tot_mb), 4),
    }


class Track12V2Trainer:
    """Reusable orchestrator for both Pure Fixed Co-Evolution PPO and Rewind ReST-EM + Short KL-PPO."""

    def __init__(
        self,
        model: TacticalTransformer,
        ref_model: TacticalTransformer,
        critic: Track1SquadCritic,
        *,
        train_stage_objs: dict[str, tuple[Any, dict[str, Any]]],
        upstream_train_squads: dict[str, dict[str, SquadKey]],  # sid -> {"comfort_full": sq, "pure_spec": sq}
        human_unions: dict[str, list[tuple[str, int]]],
        human_seeds: dict[str, list[SquadKey]],
        allowed_ops: frozenset[str],
        excluded_keys: frozenset[tuple[str, int]],
        repo: StageRepository,
        eng: LoadoutSimilarityEngine,
        critic_cache: StageT0CriticCache,
        retriever: StageOpRetriever,
        op_table: OpFeatureTable,
        cfg: V2TrainConfig,
        device: torch.device,
    ) -> None:
        self.model = model.to(device)
        self.ref_model = ref_model.to(device).eval()
        self.critic = critic.to(device)
        self.train_stage_objs = train_stage_objs
        self.upstream_train_squads = upstream_train_squads
        self.allowed_ops = allowed_ops
        self.excluded_keys = excluded_keys
        self.repo = repo
        self.eng = eng
        self.cache = critic_cache
        self.retriever = retriever
        self.op_table = op_table
        self.cfg = cfg
        self.device = device
        self.roster = UserRoster()
        self.rng = random.Random(cfg.seed)

        # Filter human_seeds strictly to allowed_ops (ZERO zero-shot operator leak!)
        self.clean_human_seeds: dict[str, list[SquadKey]] = {}
        for sid, sqs in human_seeds.items():
            clean_sqs = [
                sq for sq in sqs
                if len(sq) >= 4
                and all(c in allowed_ops and (c, s) not in excluded_keys for c, s in sq)
            ]
            if clean_sqs:
                self.clean_human_seeds[sid] = clean_sqs

        self.stage_ids = sorted(train_stage_objs.keys())
        self.stage_ctxs: dict[str, torch.Tensor] = {}
        for sid, (st, lj) in train_stage_objs.items():
            ctx = critic_cache.get_stage_ctx(st, lj)
            self.stage_ctxs[sid] = build_stage_ctx_vec(ctx, retriever, st, lj)

        self.pool_builder = RoleClusterPoolBuilder(
            critic_cache,
            human_unions,
            allowed_ops=allowed_ops,
            excluded_keys=excluded_keys,
            mode=cfg.pool_mode,
            human_pool_cap=cfg.human_pool_cap,
            pool_size=cfg.pool_size,
            seed=cfg.seed,
        )
        self.ban_tracker = DynamicOpBanTracker(
            ban_threshold=cfg.ban_threshold,
            unban_ratio=0.70,
            window=250,
        )
        self.archive = EvolutionarySquadArchive(
            critic_cache, squad_size=cfg.squad_size, elite_cap=6, ga_star_penalty=0.015
        )
        for sid, sqs in self.clean_human_seeds.items():
            if sid in train_stage_objs:
                self.archive.seed_stage(sid, sqs)

        self.critic_buf = RecencyCriticBuffer(
            maxlen=cfg.critic_buffer_size, half_life_updates=cfg.critic_half_life
        )
        self.ppo_opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=1e-4)
        self.critic_opt = torch.optim.AdamW(self.critic.parameters(), lr=cfg.critic_lr, weight_decay=1e-4)
        self.cur_kl_coef = float(cfg.kl_coef)

        # Verified 3* trajectory store for ReST-EM (capped per (stage, squad)) + all verified 3* squads for Op Scorer
        self.traj_by_key: dict[tuple[str, SquadKey], deque[list[Transition]]] = defaultdict(
            lambda: deque(maxlen=cfg.max_traj_per_stage_squad)
        )
        self.traj_order: deque[tuple[str, SquadKey]] = deque(maxlen=cfg.traj_buffer_cap)
        self.verified_3star_records: list[dict[str, Any]] = []

        self._stage_cursor = 0
        self._stage_order = list(self.stage_ids)
        self.rng.shuffle(self._stage_order)
        self.update_counter = 0

    def _next_stage(self) -> str:
        sid = self._stage_order[self._stage_cursor % len(self._stage_order)]
        self._stage_cursor += 1
        if self._stage_cursor % len(self._stage_order) == 0:
            self.rng.shuffle(self._stage_order)
        return sid

    def _effective_banned(self) -> frozenset[str]:
        raw_ban = self.ban_tracker.refresh_bans()
        if self.cfg.ban_exempt_max_rarity <= 0:
            return raw_ban
        return frozenset(
            cid for cid in raw_ban
            if self.op_table.rarity.get((cid, 1), 5) > self.cfg.ban_exempt_max_rarity
            and all(
                (m := self.cache.get_meta(k)) is None or m.rarity > self.cfg.ban_exempt_max_rarity
                for k in self.pool_builder._op_loadouts.get(cid, ())
            )
        )

    def _sample_batch_specs(self, n_total: int | None = None) -> list[tuple[str, SquadKey, str]]:
        """Sample `(stage_id, squad, source_kind)` following the 4-source fixed ratio."""
        cfg = self.cfg
        n_req = int(n_total or cfg.envs)
        banned = self._effective_banned()

        # Scale counts cleanly if n_req != cfg.envs
        scale = n_req / max(1, cfg.envs)
        n_comf = max(1, int(round(cfg.comfort_envs * scale)))
        n_pure = max(1, int(round(cfg.pure_spec_envs * scale)))
        n_hum = max(1, int(round(cfg.human_envs * scale)))
        n_coev = max(1, n_req - n_comf - n_pure - n_hum)
        n_neg = min(max(1, n_coev // 4), cfg.negative_in_coev)
        n_exp = max(1, (n_coev - n_neg) * 2 // 3)
        n_mut = max(0, n_coev - n_neg - n_exp)

        plan = (
            ["coev_exploit"] * n_exp
            + ["coev_explore"] * n_mut
            + ["coev_negative"] * n_neg
            + ["comfort_full"] * n_comf
            + ["pure_spec"] * n_pure
            + ["human"] * n_hum
        )

        specs: list[tuple[str, SquadKey, str]] = []
        for kind in plan:
            for _try in range(10):
                sid = self._next_stage()
                st, lj = self.train_stage_objs[sid]
                ctx = self.cache.get_stage_ctx(st, lj)
                k_target = (
                    self.rng.randint(cfg.min_squad_size, cfg.squad_size)
                    if cfg.min_squad_size < cfg.squad_size
                    else cfg.squad_size
                )
                if kind in ("comfort_full", "pure_spec"):
                    sq_up = self.upstream_train_squads.get(sid, {}).get(kind)
                    if sq_up and all(c in self.allowed_ops for c, _ in sq_up):
                        if len(sq_up) > k_target:
                            sq_up = _canonical_squad(self.rng.sample(list(sq_up), k_target))
                        specs.append((sid, sq_up, kind))
                        break
                    # Fallback to coev_exploit if upstream squad missing or contains zero-shot op
                    continue
                if kind == "human":
                    h_list = self.clean_human_seeds.get(sid)
                    if h_list:
                        sq_h = self.rng.choice(h_list)
                        specs.append((sid, sq_h, "human"))
                        break
                    continue

                # Co-evolution sources
                pool = self.pool_builder.sample_restricted_pool(ctx, banned, self.rng, ban_tracker=self.ban_tracker)
                if len(pool) < 4:
                    continue
                self.archive.squad_size = k_target
                if kind == "coev_negative":
                    sq = self.archive.build_negative_squad(pool, self.rng)
                    specs.append((sid, sq, kind))
                    break
                cands = self.archive.propose_candidates(sid, pool, banned, n_candidates=cfg.ga_candidates, rng=self.rng)
                if not cands:
                    continue
                probs, _ = self.critic.score_squads(self.stage_ctxs[sid], cands, self.op_table, self.device)
                scored = sorted(
                    zip(cands, probs),
                    key=lambda x: x[1] - 0.05 * (self.cache.star_sum(x[0]) / 72.0),
                    reverse=True,
                )
                if kind == "coev_exploit":
                    sq = scored[0][0]
                else:
                    top_half = scored[: max(2, len(scored) // 2)]
                    w = [math.exp(3.0 * (p - top_half[0][1])) for _, p in top_half]
                    sq = self.rng.choices(top_half, weights=w, k=1)[0][0]
                specs.append((sid, sq, kind))
                break
        return specs

    def run_ppo_update(self, *, total_updates_hint: int = 120) -> dict[str, Any]:
        """Execute ONE clean KL-PPO update + decoupled Track1SquadCritic update."""
        self.update_counter += 1
        upd = self.update_counter
        cfg = self.cfg
        prog = min(1.0, max(0.0, (upd - 1) / max(1, total_updates_hint - 1)))
        cur_lr = cfg.lr * (cfg.lr_end_ratio + 0.5 * (1.0 - cfg.lr_end_ratio) * (1.0 + math.cos(math.pi * prog)))
        for pg in self.ppo_opt.param_groups:
            pg["lr"] = cur_lr
        cur_ent = cfg.entropy_coef + (cfg.entropy_end_coef - cfg.entropy_coef) * prog

        specs = self._sample_batch_specs(cfg.envs)
        envs = []
        meta = []
        for sid, sq, kind in specs:
            st, lj = self.train_stage_objs[sid]
            built = build_tactical_env_and_builder(
                st, lj, sq, self.repo, self.eng, self.roster,
                dt=cfg.dt, ticks_per_step=cfg.ticks_per_step, max_units=cfg.max_units,
                shuffle_rng=self.rng,
                enrich_skill_features=cfg.enrich_skill_features,
                tile_packing=cfg.tile_packing,
            )
            if built is not None:
                envs.append(built[0])
                meta.append((sid, sq, kind))

        v2_cfg = V2Config(
            updates=1, envs=len(envs), steps_per_env=cfg.steps_per_env, squad_size=cfg.squad_size,
            max_units=cfg.max_units, dt=cfg.dt, ticks_per_step=cfg.ticks_per_step, max_ticks=cfg.max_ticks,
            event_mode=True, shaping=True, tile_aware=True,
            epochs=cfg.ppo_epochs, minibatch=cfg.minibatch, lr=cur_lr, clip=cfg.clip,
            entropy_coef=cur_ent, star3_bonus=cfg.star3_bonus, leak_terminal_penalty=cfg.leak_terminal_penalty,
            seed=cfg.seed + upd,
        )

        self.model.eval()
        transitions = collect_rollout_batched(self.model, envs, v2_cfg)

        src_s3 = defaultdict(int)
        src_n = defaultdict(int)
        for env, (sid, sq, kind) in zip(envs, meta):
            is_done = bool(env.raw.is_done())
            res = env.raw.result()
            clr = bool(is_done and res.cleared)
            stars = int(res.stars) if is_done else 0
            leaks = int(res.leaked_count)
            s3 = bool(clr and stars >= 3)
            src_n[kind] += 1
            src_s3[kind] += int(s3)
            if is_done:
                self.critic_buf.append(
                    sid, self.stage_ctxs[sid], sq, self.op_table,
                    y_star3=(1.0 if s3 else 0.0), update_idx=upd, source=kind,
                )
                if kind in ("coev_exploit", "coev_explore"):
                    self.archive.update(sid, sq, cleared=clr, stars=stars, leaks=leaks)
                if s3:
                    self.verified_3star_records.append({"stage_id": sid, "squad": list(sq), "source": kind})
            if kind in ("coev_exploit", "coev_explore"):
                self.ban_tracker.record_squad(sq)

        ppo_stats, self.cur_kl_coef = _ppo_update_step(
            self.model, self.ref_model, self.ppo_opt, transitions,
            v2_cfg, cfg, self.cur_kl_coef, cur_ent, self.device,
        )
        c_stats = self.critic_buf.train_critic_steps(
            self.critic, self.critic_opt, self.device,
            cur_update=upd, steps=cfg.critic_steps_per_upd, pair_weight=cfg.critic_pair_weight, rng=self.rng,
        )
        inv = sum(1 for t in transitions if 0 <= t.action < cfg.max_units and not t.deploy_valid)
        if upd % 10 == 0:
            gc.collect()
        return {
            "update": upd,
            "mode": "ppo",
            "src_s3": dict(src_s3),
            "src_n": dict(src_n),
            "invalid": inv,
            "banned": len(self._effective_banned()),
            "critic": c_stats,
            **ppo_stats,
        }

    def run_rewind_rest_em_cycle(
        self,
        *,
        n_harvest_episodes: int = 32,
        ppo_updates_after: int = 10,
        total_ppo_hint: int = 80,
    ) -> dict[str, Any]:
        """Execute ONE Rewind-Search -> Filtered BC (ReST-EM) -> Short KL-PPO cycle."""
        t0 = time.perf_counter()
        cfg = self.cfg
        self.model.eval()
        specs = self._sample_batch_specs(n_harvest_episodes)
        det_s3 = rew_s3 = total_ep = total_ticks = 0
        new_trajs = 0

        for idx, (sid, sq, kind) in enumerate(specs):
            st, lj = self.train_stage_objs[sid]
            rw = rewind_search_episode(
                self.model, st, lj, sq, self.repo, self.eng, self.roster,
                max_retries=cfg.rewind_retries,
                sample_temperature=cfg.rewind_temp,
                hierarchical_argmax=cfg.hierarchical_argmax,
                seed=cfg.seed * 1000 + self.update_counter * 100 + idx,
                max_units=cfg.max_units,
                steps_per_env=cfg.steps_per_env,
                dt=cfg.dt,
                max_ticks=cfg.max_ticks,
                shuffle_rng=self.rng,
                keep_transitions=True,
                enrich_skill_features=cfg.enrich_skill_features,
                tile_packing=cfg.tile_packing,
            )
            total_ep += 1
            total_ticks += rw.total_ticks
            if rw.det_star3:
                det_s3 += 1
            if rw.star3:
                rew_s3 += 1
                key = (sid, _canonical_squad(rw.squad))
                self.traj_by_key[key].append(rw.transitions)
                self.traj_order.append(key)
                new_trajs += 1
                self.verified_3star_records.append({"stage_id": sid, "squad": list(rw.squad), "source": f"rew_{kind}"})

            # Update decoupled Critic buffer with det outcome (reflecting current det policy!)
            self.critic_buf.append(
                sid, self.stage_ctxs[sid], sq, self.op_table,
                y_star3=(1.0 if rw.det_star3 else 0.0), update_idx=self.update_counter, source=kind,
            )
            if kind in ("coev_exploit", "coev_explore"):
                self.archive.update(sid, sq, cleared=rw.cleared, stars=rw.stars, leaks=rw.leaks)
                self.ban_tracker.record_squad(sq)

        # Build curated distillation dataset (unique keys in traj_order, capped per (stage, squad))
        seen_keys: set[tuple[str, SquadKey]] = set()
        distill_trans: list[Transition] = []
        for k in reversed(self.traj_order):
            if k in seen_keys:
                continue
            seen_keys.add(k)
            for traj in self.traj_by_key[k]:
                distill_trans.extend(traj)

        bc_stats = distill_filtered_bc_step(
            self.model, self.ref_model, distill_trans,
            lr=cfg.distill_lr,
            kl_coef=cfg.distill_kl_coef,
            wait_weight=cfg.distill_wait_weight,
            epochs=cfg.distill_epochs,
            minibatch=cfg.distill_minibatch,
            max_units=cfg.max_units,
            device=self.device,
        )
        c_stats = self.critic_buf.train_critic_steps(
            self.critic, self.critic_opt, self.device,
            cur_update=self.update_counter, steps=cfg.critic_steps_per_upd * 2,
            pair_weight=cfg.critic_pair_weight, rng=self.rng,
        )

        # Short KL-PPO fine-tuning phase
        ppo_logs = []
        for _ in range(ppo_updates_after):
            ppo_logs.append(self.run_ppo_update(total_updates_hint=total_ppo_hint))

        return {
            "elapsed_sec": round(time.perf_counter() - t0, 1),
            "harvest_n": total_ep,
            "harvest_det_3star": round(det_s3 / max(1, total_ep), 4),
            "harvest_rew_3star": round(rew_s3 / max(1, total_ep), 4),
            "harvest_ticks": total_ticks,
            "new_trajs": new_trajs,
            "active_traj_keys": len(seen_keys),
            "bc_stats": bc_stats,
            "critic_stats": c_stats,
            "ppo_updates": len(ppo_logs),
            "last_ppo": ppo_logs[-1] if ppo_logs else {},
        }
