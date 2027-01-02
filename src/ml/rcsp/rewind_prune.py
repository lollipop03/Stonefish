"""Deterministic Rust snapshot rewind search & post-hoc lexicographic solution pruning.

Exploits the zero-RNG determinism of `stonefish_sim::SimWorld`:
  1. `rewind_search_episode`: runs deterministic rollout saving lightweight snapshots at
     every decision point; on leak/fail, rewinds 4-30s before first leak and samples only
     the tail (up to `max_retries`), yielding 100% reproducible 3* trajectories at a
     fraction of from-scratch Best-of-N tick cost.
  2. `prune_solution_lexicographic`: given a 3* clear, strictly preserves 3* while
     greedily minimizing:
       (a) unused / redundant operators (squad size & deployed count),
       (b) operator rarity (downgrading 6* -> 5* -> 4* -> 3* same-role ops),
       (c) player action clicks (removing redundant manual skills & retreats).
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import torch

from src.core.roster import UserRoster
from src.ml.rcsp.bc_rest_em import _initial_hints
from src.ml.rcsp.coevolution import SquadKey, StageT0CriticCache, _canonical_squad, _squad_to_dicts
from src.ml.rcsp.rl_v2 import Transition, V2Config, shaped_step_reward
from src.ml.rcsp.tile_observation import (
    GRID_W,
    TileAwareObservationBuilder,
    dispatch_tile_aware_action,
)
from src.ml.rl_model import TacticalTransformer
from src.ml.rl_train import MAX_STEPS_PER_EPISODE, infer_num_allies
from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.native_rl_env import NativeTacticalEnv
from src.sim.stage import StageRepository


@dataclass
class ActionStats:
    n_deploy: int = 0
    n_skill: int = 0
    n_retreat: int = 0
    n_wait: int = 0
    n_hold: int = 0
    invalid_deploys: int = 0
    deployed_uids: tuple[int, ...] = ()

    @property
    def n_clicks(self) -> int:
        return int(self.n_deploy + self.n_skill + self.n_retreat)

    @property
    def n_deployed_unique(self) -> int:
        return len(self.deployed_uids)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_deploy": self.n_deploy,
            "n_skill": self.n_skill,
            "n_retreat": self.n_retreat,
            "n_wait": self.n_wait,
            "n_clicks": self.n_clicks,
            "n_deployed_unique": self.n_deployed_unique,
            "invalid_deploys": self.invalid_deploys,
        }


def compute_action_stats(transitions: Sequence[Transition], max_units: int = 24) -> ActionStats:
    n_dep = n_skl = n_ret = n_wait = n_hold = inv = 0
    dep_uids: set[int] = set()
    for tr in transitions:
        a = int(tr.action)
        if a < 0:
            continue
        if a < max_units:
            if tr.deploy_valid:
                n_dep += 1
                dep_uids.add(a)
            else:
                inv += 1
        elif a < 2 * max_units:
            n_skl += 1
        elif a < 3 * max_units:
            n_ret += 1
        elif a == 3 * max_units:
            n_wait += 1
        elif a == 3 * max_units + 1:
            n_hold += 1
    return ActionStats(
        n_deploy=n_dep,
        n_skill=n_skl,
        n_retreat=n_ret,
        n_wait=n_wait,
        n_hold=n_hold,
        invalid_deploys=inv,
        deployed_uids=tuple(sorted(dep_uids)),
    )


def squad_cost_summary(
    squad: Sequence[tuple[str, int]],
    critic_cache: StageT0CriticCache,
    stats: ActionStats,
) -> dict[str, Any]:
    counts = {6: 0, 5: 0, 4: 0, 3: 0, 2: 0, 1: 0}
    star_sum = 0
    for k in squad:
        m = critic_cache.get_meta(k)
        r = int(m.rarity) if m is not None else 4
        r_clamped = max(1, min(6, r))
        counts[r_clamped] += 1
        star_sum += r_clamped
    n_sq = len(squad)
    avg_r = star_sum / max(1, n_sq)
    return {
        "squad_size": n_sq,
        "deployed_unique": stats.n_deployed_unique,
        "n6": counts[6],
        "n5": counts[5],
        "n4": counts[4],
        "n3": counts[3],
        "star_sum": star_sum,
        "avg_rarity": round(avg_r, 3),
        "clicks": stats.n_clicks,
        "n_deploy": stats.n_deploy,
        "n_skill": stats.n_skill,
        "n_retreat": stats.n_retreat,
        "lex_tuple": [counts[6], counts[5], counts[4], n_sq, stats.n_deployed_unique, stats.n_clicks],
    }


@dataclass
class RewindEpisodeResult:
    cleared: bool
    stars: int
    leaks: int
    killed: int
    total_enemies: int
    duration_sec: float
    det_cleared: bool
    det_stars: int
    det_leaks: int
    rewind_retries_used: int
    rewind_time_sec: float | None
    det_ticks: int
    total_ticks: int
    transitions: list[Transition] = field(default_factory=list)
    action_stats: ActionStats = field(default_factory=ActionStats)
    squad: SquadKey = ()

    @property
    def star3(self) -> bool:
        return bool(self.cleared and self.stars >= 3)

    @property
    def det_star3(self) -> bool:
        return bool(self.det_cleared and self.det_stars >= 3)


def build_tactical_env_and_builder(
    stage: Any,
    level_json: dict[str, Any] | None,
    squad: Sequence[tuple[str, int]],
    repo: StageRepository,
    eng: LoadoutSimilarityEngine,
    roster: UserRoster,
    *,
    dt: float = 0.20,
    ticks_per_step: int = 1,
    max_units: int = 24,
    shuffle_rng: random.Random | None = None,
    enrich_skill_features: bool = False,
    tile_packing: str = "fixed192",
) -> tuple[NativeTacticalEnv, TileAwareObservationBuilder, list[tuple[str, int]]] | None:
    """Build NativeTacticalEnv + TileAwareObservationBuilder, returning actual aligned squad keys."""
    sq_dicts = _squad_to_dicts(squad, eng, shuffle_rng=shuffle_rng)
    if not sq_dicts:
        return None
    hints = _initial_hints(stage, sq_dicts, eng, roster)
    if not (1 <= len(hints) <= max_units):
        return None
    aligned_keys = [(str(h.loadout.operator.char_id), int(h.loadout.skill_slot)) for h in hints]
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
    builder = TileAwareObservationBuilder(
        stage,
        hints,
        max_units=max_units,
        level_json=level_json,
        enrich_skill_features=enrich_skill_features,
        tile_packing=tile_packing,
    )
    env.tile_observation_builder = builder
    return env, builder, aligned_keys


def _step_policy_loop(
    model: TacticalTransformer,
    env: NativeTacticalEnv,
    builder: TileAwareObservationBuilder,
    cfg: V2Config,
    *,
    obs: list[float],
    mask: list[bool],
    boss_seen: bool,
    start_step: int,
    max_steps: int,
    deterministic: bool,
    temperature: float,
    hierarchical_argmax: bool,
    capture_snapshots: bool,
) -> tuple[
    list[Transition],
    list[tuple[Any, Any, list[float], list[bool], bool, float, int]],
    int,
    float | None,
]:
    device = next(model.parameters()).device
    raw_env = env.raw
    transitions: list[Transition] = []
    snapshots: list[tuple[Any, Any, list[float], list[bool], bool, float, int]] = []
    steps = start_step
    done = bool(raw_env.is_done())
    ticks = 0
    first_leak_t: float | None = None
    dt_safe = max(1e-4, float(cfg.dt))

    while steps < max_steps and not done:
        cur_t = float(raw_env.current_time())
        if capture_snapshots:
            snapshots.append(
                (
                    env.snapshot(),
                    builder.snapshot(),
                    list(obs),
                    list(mask),
                    bool(boss_seen),
                    cur_t,
                    len(transitions),
                )
            )
        k = infer_num_allies(obs)
        ready_mask = env.deploy_ready_mask()
        tile_legal = [env.legal_deploy_tile_mask(uid) for uid in range(min(k, builder.n_hints))]
        tokens = builder.build(
            obs,
            mask,
            deploy_ready_mask=ready_mask,
            legal_deploy_tile_masks=tile_legal,
            current_time=cur_t,
        )
        model_obs = {name: val.to(device) for name, val in tokens.obs_dict().items()}
        pair_fn = lambda u, t=tokens, d=device: t.pair_features_for(u).to(d)
        dir_fn = lambda u, tile, t=tokens, d=device: t.direction_features_for(u, tile).to(d)

        with torch.inference_mode():
            action, tile_idx, direction, logprob, value, pair_feats, dir_feats = model.act(
                model_obs,
                pair_fn,
                dir_fn,
                deterministic=deterministic,
                temperature=temperature,
                hierarchical_argmax=hierarchical_argmax,
            )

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
        ticks += max(1, int(round(dt_sec / dt_safe)))
        if int(action) < cfg.max_units and deploy_ok:
            row, col = builder.decode_tile(int(tile_idx))
            builder.record_deploy(int(action), row, col, int(direction), float(raw_env.current_time()))

        if first_leak_t is None and len(obs2) > 2 and float(obs2[2]) < 0.9999:
            first_leak_t = float(raw_env.current_time())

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
                reward=float(shaped),
                done=bool(done),
                star3=0.0,
                env_id=0,
                dt_sec=float(dt_sec),
                model_tokens=tokens,
                tile_pair_feats=pair_feats.detach().cpu(),
                dir_feats=dir_feats.detach().cpu(),
                deploy_valid=deploy_ok if int(action) < cfg.max_units else True,
            )
        )
        obs, mask = obs2, mask2
        steps += 1

    return transitions, snapshots, ticks, first_leak_t


def rewind_search_episode(
    model: TacticalTransformer,
    stage: Any,
    level_json: dict[str, Any] | None,
    squad: Sequence[tuple[str, int]],
    repo: StageRepository,
    eng: LoadoutSimilarityEngine,
    roster: UserRoster,
    *,
    max_retries: int = 8,
    rewind_offsets: Sequence[float] = (10.0, 22.0, 999.0, 999.0, 6.0, 999.0, 16.0, 999.0),
    sample_temperature: float = 0.90,
    hierarchical_argmax: bool = False,
    seed: int = 0,
    max_units: int = 24,
    steps_per_env: int = 200,
    dt: float = 0.20,
    max_ticks: int = 300,
    shuffle_rng: random.Random | None = None,
    keep_transitions: bool = True,
    pre_built: tuple[NativeTacticalEnv, TileAwareObservationBuilder, list[tuple[str, int]]] | None = None,
    enrich_skill_features: bool = False,
    tile_packing: str = "fixed192",
) -> RewindEpisodeResult:
    """Run det rollout with snapshots; on fail/leak, rewind before first leak & sample tail."""
    built = pre_built or build_tactical_env_and_builder(
        stage,
        level_json,
        squad,
        repo,
        eng,
        roster,
        dt=dt,
        ticks_per_step=1,
        max_units=max_units,
        shuffle_rng=shuffle_rng,
        enrich_skill_features=enrich_skill_features,
        tile_packing=tile_packing,
    )
    if built is None:
        return RewindEpisodeResult(
            cleared=False, stars=0, leaks=99, killed=0, total_enemies=0, duration_sec=0.0,
            det_cleared=False, det_stars=0, det_leaks=99,
            rewind_retries_used=0, rewind_time_sec=None, det_ticks=0, total_ticks=0,
        )
    env, builder, aligned_keys = built
    cfg = V2Config(
        updates=1, envs=1, steps_per_env=steps_per_env, squad_size=len(aligned_keys),
        max_units=max_units, dt=dt, ticks_per_step=1, max_ticks=max_ticks,
        event_mode=True, shaping=False, tile_aware=True, seed=seed,
    )
    max_steps = min(cfg.steps_per_env, MAX_STEPS_PER_EPISODE)
    builder.reset()
    obs0, mask0 = env.reset()
    boss0 = bool(len(obs0) > 7 and float(obs0[7]) > 0.0)

    det_trans, snapshots, det_ticks, first_leak_t = _step_policy_loop(
        model, env, builder, cfg,
        obs=obs0, mask=mask0, boss_seen=boss0, start_step=0, max_steps=max_steps,
        deterministic=True, temperature=1.0, hierarchical_argmax=hierarchical_argmax,
        capture_snapshots=(max_retries > 0),
    )
    det_res = env.raw.result()
    det_clr = bool(env.raw.is_done() and det_res.cleared)
    det_stars = int(det_res.stars) if env.raw.is_done() else 0
    det_leaks = int(det_res.leaked_count)
    det_s3 = bool(det_clr and det_stars >= 3)

    best_tuple = (int(det_clr), int(det_s3), -det_leaks, int(det_res.enemies_killed))
    best_out = RewindEpisodeResult(
        cleared=det_clr,
        stars=det_stars,
        leaks=det_leaks,
        killed=int(det_res.enemies_killed),
        total_enemies=int(det_res.total_enemies),
        duration_sec=float(det_res.duration_sec),
        det_cleared=det_clr,
        det_stars=det_stars,
        det_leaks=det_leaks,
        rewind_retries_used=0,
        rewind_time_sec=None,
        det_ticks=det_ticks,
        total_ticks=det_ticks,
        transitions=det_trans if keep_transitions else [],
        action_stats=compute_action_stats(det_trans, max_units=max_units),
        squad=tuple(aligned_keys),
    )
    if det_s3 or max_retries <= 0 or not snapshots:
        return best_out

    ref_t = float(first_leak_t) if first_leak_t is not None else float(env.raw.current_time())
    total_ticks = det_ticks
    for r_i in range(max_retries):
        offset = float(rewind_offsets[r_i % len(rewind_offsets)])
        target_t = max(0.0, ref_t - offset)
        # Latest snapshot at or before target_t
        chosen_idx = 0
        for s_idx, snap_item in enumerate(snapshots):
            if snap_item[5] <= target_t + 1e-6:
                chosen_idx = s_idx
            else:
                break
        snap_env, snap_b, s_obs, s_mask, s_boss, s_t, t_cut = snapshots[chosen_idx]
        env.restore(snap_env)
        builder.restore(snap_b)

        r_seed = int(seed * 10007 + (r_i + 1) * 997)
        random.seed(r_seed)
        torch.manual_seed(r_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(r_seed)

        suf_trans, _, suf_ticks, _ = _step_policy_loop(
            model, env, builder, cfg,
            obs=list(s_obs), mask=list(s_mask), boss_seen=bool(s_boss),
            start_step=t_cut, max_steps=max_steps,
            deterministic=False, temperature=sample_temperature, hierarchical_argmax=False,
            capture_snapshots=False,
        )
        total_ticks += suf_ticks
        res_r = env.raw.result()
        r_done = bool(env.raw.is_done())
        r_clr = bool(r_done and res_r.cleared)
        r_stars = int(res_r.stars) if r_done else 0
        r_leaks = int(res_r.leaked_count)
        r_s3 = bool(r_clr and r_stars >= 3)
        cand_tuple = (int(r_clr), int(r_s3), -r_leaks, int(res_r.enemies_killed))
        if cand_tuple > best_tuple or r_s3:
            full_trans = det_trans[:t_cut] + suf_trans
            best_tuple = cand_tuple
            best_out = RewindEpisodeResult(
                cleared=r_clr,
                stars=r_stars,
                leaks=r_leaks,
                killed=int(res_r.enemies_killed),
                total_enemies=int(res_r.total_enemies),
                duration_sec=float(res_r.duration_sec),
                det_cleared=det_clr,
                det_stars=det_stars,
                det_leaks=det_leaks,
                rewind_retries_used=r_i + 1,
                rewind_time_sec=round(float(s_t), 2),
                det_ticks=det_ticks,
                total_ticks=total_ticks,
                transitions=full_trans if keep_transitions else [],
                action_stats=compute_action_stats(full_trans, max_units=max_units),
                squad=tuple(aligned_keys),
            )
        if r_s3:
            break

    best_out.total_ticks = total_ticks
    if not best_out.star3:
        best_out.rewind_retries_used = max_retries
    return best_out


def replay_action_timeline(
    stage: Any,
    level_json: dict[str, Any] | None,
    squad: Sequence[tuple[str, int]],
    actions: Sequence[tuple[int, int, int]],
    repo: StageRepository,
    eng: LoadoutSimilarityEngine,
    roster: UserRoster,
    *,
    max_units: int = 24,
    dt: float = 0.20,
    max_ticks: int = 300,
    pre_built: tuple[NativeTacticalEnv, TileAwareObservationBuilder, list[tuple[str, int]]] | None = None,
    tile_packing: str = "fixed192",
) -> tuple[bool, int, int, int]:
    """Deterministically replay a sequence of `(action, tile_idx, direction)`, returning `(cleared, stars, leaks, clicks)`."""
    built = pre_built or build_tactical_env_and_builder(
        stage, level_json, squad, repo, eng, roster, dt=dt, ticks_per_step=1, max_units=max_units,
        tile_packing=tile_packing,
    )
    if built is None:
        return False, 0, 99, 0
    env, builder, aligned_keys = built
    builder.reset()
    obs, _mask = env.reset()
    native_units = infer_num_allies(obs)
    cfg = V2Config(
        updates=1, envs=1, steps_per_env=len(actions) + 10, squad_size=len(aligned_keys),
        max_units=max_units, dt=dt, ticks_per_step=1, max_ticks=max_ticks,
        event_mode=True, shaping=False, tile_aware=True,
    )
    clicks = 0
    done = False
    for act, tile_idx, direction in actions:
        if done or env.raw.is_done():
            break
        k = infer_num_allies(obs)
        # Validate legality for skill/retreat/deploy; fall back to WAIT if illegal
        eff_act = int(act)
        if max_units <= eff_act < 2 * max_units:
            uid = eff_act - max_units
            if uid >= k:
                eff_act = 3 * max_units
        elif 2 * max_units <= eff_act < 3 * max_units:
            uid = eff_act - 2 * max_units
            if uid >= k:
                eff_act = 3 * max_units
        obs, _r, done, _m, _dt, ok = dispatch_tile_aware_action(
            env,
            eff_act,
            int(tile_idx),
            int(direction),
            policy_units=max_units,
            native_units=k,
            event_mode=cfg.event_mode,
            max_ticks=cfg.max_ticks,
            event_mask=cfg.event_mask,
            dt=cfg.dt,
        )
        if eff_act < max_units:
            if ok:
                clicks += 1
        elif eff_act < 3 * max_units:
            clicks += 1
    if not env.raw.is_done():
        env.hold()
    res = env.raw.result()
    is_done = bool(env.raw.is_done())
    return bool(is_done and res.cleared), int(res.stars) if is_done else 0, int(res.leaked_count), clicks


def prune_solution_lexicographic(
    model: TacticalTransformer,
    stage: Any,
    level_json: dict[str, Any] | None,
    initial_squad: Sequence[tuple[str, int]],
    critic_cache: StageT0CriticCache,
    candidate_roster: Sequence[tuple[str, int]],
    repo: StageRepository,
    eng: LoadoutSimilarityEngine,
    roster: UserRoster,
    *,
    hierarchical_argmax: bool = False,
    verify_rewind_retries: int = 1,
    max_downgrade_cands: int = 4,
    enable_downgrade: bool = True,
    enable_drop: bool = True,
    enable_click_prune: bool = True,
    max_units: int = 24,
    dt: float = 0.20,
    initial_result: RewindEpisodeResult | None = None,
    tile_packing: str = "fixed192",
) -> dict[str, Any]:
    """Post-hoc deterministic lexicographic pruner: strictly preserves 3* while minimizing
    (1) rarity (n6, n5, n4), (2) squad/deployed size, (3) player clicks.
    """
    t0 = time.perf_counter()
    sim_evals = 0

    def _eval_sq(sq: Sequence[tuple[str, int]], retries: int) -> RewindEpisodeResult:
        nonlocal sim_evals
        sim_evals += 1
        return rewind_search_episode(
            model, stage, level_json, sq, repo, eng, roster,
            max_retries=retries,
            rewind_offsets=(8.0, 18.0, 999.0),
            hierarchical_argmax=hierarchical_argmax,
            seed=42,
            max_units=max_units,
            dt=dt,
            keep_transitions=True,
            tile_packing=tile_packing,
        )

    cur_res = initial_result
    if cur_res is None:
        cur_res = _eval_sq(initial_squad, max(verify_rewind_retries, 4))
    if not cur_res.star3:
        return {"skipped_not_3star": True, "sim_evals": sim_evals, "elapsed_sec": round(time.perf_counter() - t0, 2)}

    cur_squad: list[tuple[str, int]] = list(cur_res.squad)
    before = squad_cost_summary(cur_squad, critic_cache, cur_res.action_stats)
    ctx = critic_cache.get_stage_ctx(stage, level_json)

    # Index legal roster candidates by (is_ranged, profession) and rarity for fast downgrade lookup
    legal_roster = [k for k in candidate_roster if critic_cache.is_legal_on_stage(k, ctx)]
    by_type_prof: dict[tuple[bool, str], list[tuple[str, int]]] = {}
    by_type_all: dict[bool, list[tuple[str, int]]] = {False: [], True: []}
    for k in legal_roster:
        m = critic_cache.get_meta(k)
        if m is None:
            continue
        by_type_prof.setdefault((m.is_ranged, m.profession), []).append(k)
        by_type_all[m.is_ranged].append(k)

    # Phase A1: Drop operators that were NEVER deployed in the winning 3* clear
    if enable_drop and cur_res.action_stats.n_deployed_unique < len(cur_squad) and cur_res.action_stats.n_deployed_unique >= 1:
        dep_set = set(cur_res.action_stats.deployed_uids)
        trimmed = [cur_squad[i] for i in range(len(cur_squad)) if i in dep_set]
        if trimmed and len(trimmed) < len(cur_squad):
            r_try = _eval_sq(trimmed, verify_rewind_retries)
            if r_try.star3:
                cur_squad = list(r_try.squad)
                cur_res = r_try

    # Phase A2: Greedily drop ops one by one (highest rarity first -> drops 6* before 3*!)
    if enable_drop and len(cur_squad) > 1:
        order = sorted(
            range(len(cur_squad)),
            key=lambda i: (
                -(critic_cache.get_meta(cur_squad[i]).rarity if critic_cache.get_meta(cur_squad[i]) else 4),
                -(critic_cache.get_meta(cur_squad[i]).cost if critic_cache.get_meta(cur_squad[i]) else 12.0),
            ),
        )
        dropped_keys: set[tuple[str, int]] = set()
        for idx in order:
            key = cur_squad[idx]
            if key in dropped_keys or len(cur_squad) - len(dropped_keys) <= 1:
                continue
            cand_sq = [k for k in cur_squad if k != key and k not in dropped_keys]
            r_try = _eval_sq(cand_sq, verify_rewind_retries)
            if r_try.star3:
                dropped_keys.add(key)
                cur_res = r_try
        if dropped_keys:
            cur_squad = list(cur_res.squad)

    # Phase B: Downgrade high-rarity operators (6* -> 3*/4*/5* same-role replacement)
    if enable_downgrade:
        for _pass in range(2):
            improved = False
            # Try downgrading highest rarity ops first
            sq_order = sorted(
                range(len(cur_squad)),
                key=lambda i: -(critic_cache.get_meta(cur_squad[i]).rarity if critic_cache.get_meta(cur_squad[i]) else 4),
            )
            for pos in sq_order:
                if pos >= len(cur_squad):
                    continue
                old_k = cur_squad[pos]
                old_m = critic_cache.get_meta(old_k)
                if old_m is None or old_m.rarity <= 3:
                    continue
                used_cids = {c for c, _ in cur_squad}
                # Same (is_ranged, profession) lower-rarity candidates first
                same_prof = [
                    k for k in by_type_prof.get((old_m.is_ranged, old_m.profession), [])
                    if k[0] not in used_cids
                    and (cm := critic_cache.get_meta(k)) is not None
                    and cm.rarity < old_m.rarity
                    and (not old_m.is_heal or cm.is_heal)
                ]
                # Score by: prefer lowest rarity, then closest unit_static cosine similarity
                def _sim_score(k_c: tuple[str, int]) -> tuple[int, float]:
                    cm = critic_cache.get_meta(k_c)
                    assert cm is not None
                    sim = float(torch.dot(old_m.unit_static, cm.unit_static).item())
                    return (cm.rarity, -sim)

                # Pick best 1-2 candidates per lower rarity tier (3*, 4*, 5*) so we jump straight to 3* when possible
                by_r: dict[int, list[tuple[str, int]]] = {}
                for k_c in same_prof:
                    cm = critic_cache.get_meta(k_c)
                    if cm is not None:
                        by_r.setdefault(cm.rarity, []).append(k_c)
                cands: list[tuple[str, int]] = []
                for rr in sorted(by_r.keys()):  # 3* first, then 4*, then 5*
                    ranked_r = sorted(by_r[rr], key=lambda kc: _sim_score(kc)[1])
                    cands.extend(ranked_r[:2])
                cands = cands[:max_downgrade_cands]

                for repl in cands:
                    cand_sq = list(cur_squad)
                    cand_sq[pos] = repl
                    r_try = _eval_sq(cand_sq, verify_rewind_retries)
                    if r_try.star3:
                        cur_squad = list(r_try.squad)
                        cur_res = r_try
                        improved = True
                        break
            if not improved:
                break

    # Phase C: Prune redundant manual SKILL and RETREAT clicks via exact deterministic replay
    clicks_removed = 0
    final_actions = [(int(t.action), int(t.tile), int(t.direction)) for t in cur_res.transitions if int(t.action) >= 0]
    if enable_click_prune and final_actions:
        built_replay = build_tactical_env_and_builder(
            stage, level_json, cur_squad, repo, eng, roster, dt=dt, ticks_per_step=1, max_units=max_units,
            tile_packing=tile_packing,
        )
        if built_replay is not None:
            # Verify baseline replay matches 3* first
            sim_evals += 1
            clr0, st0, _lk0, _cl0 = replay_action_timeline(
                stage, level_json, cur_squad, final_actions, repo, eng, roster,
                max_units=max_units, dt=dt, pre_built=built_replay,
            )
            if clr0 and st0 >= 3:
                # Identify removable SKILL or non-redeployed RETREAT indices (back-to-front)
                redeployed_after: set[int] = set()
                removable: list[int] = []
                for idx in range(len(final_actions) - 1, -1, -1):
                    a = final_actions[idx][0]
                    if a < max_units:
                        redeployed_after.add(a)
                    elif max_units <= a < 2 * max_units:
                        removable.append(idx)
                    elif 2 * max_units <= a < 3 * max_units:
                        uid = a - 2 * max_units
                        if uid not in redeployed_after:
                            removable.append(idx)
                for idx in removable:
                    trial = list(final_actions)
                    # Replace SKILL/RETREAT with WAIT at the same decision step
                    trial[idx] = (3 * max_units, 0, 0)
                    sim_evals += 1
                    clr_t, st_t, _lk_t, _cl_t = replay_action_timeline(
                        stage, level_json, cur_squad, trial, repo, eng, roster,
                        max_units=max_units, dt=dt, pre_built=built_replay,
                    )
                    if clr_t and st_t >= 3:
                        final_actions = trial
                        clicks_removed += 1

    # Recompute final action stats accurately from final_actions
    n_dep = sum(1 for a, _, _ in final_actions if 0 <= a < max_units)
    n_skl = sum(1 for a, _, _ in final_actions if max_units <= a < 2 * max_units)
    n_ret = sum(1 for a, _, _ in final_actions if 2 * max_units <= a < 3 * max_units)
    n_wait = sum(1 for a, _, _ in final_actions if a == 3 * max_units)
    dep_uids = tuple(sorted({a for a, _, _ in final_actions if 0 <= a < max_units}))
    final_stats = ActionStats(
        n_deploy=n_dep,
        n_skill=n_skl,
        n_retreat=n_ret,
        n_wait=n_wait,
        deployed_uids=dep_uids,
    )
    after = squad_cost_summary(cur_squad, critic_cache, final_stats)
    return {
        "skipped_not_3star": False,
        "before": before,
        "after": after,
        "clicks_removed_phase_c": clicks_removed,
        "pruned_squad": [[c, s] for c, s in cur_squad],
        "sim_evals": sim_evals,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
