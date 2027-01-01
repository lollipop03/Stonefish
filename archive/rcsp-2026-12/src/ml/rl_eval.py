"""Evaluate the tactical RL policy under upstream's simulator criteria.

`artifacts/sim_to_real_report.json` measures *the simulator* by replaying recorded clears and
reporting `clear_recall`, `star3_recall` and `avg_kill_ratio`. This module applies the same field
definitions to *a policy*: play an episode from scratch through the native environment and aggregate
its outcome, next to same-episode baselines so the comparison is apples-to-apples.

Policies compared on the same episodes (same stage, same squad, same seed):
  - `ours_trained`               the RL policy checkpoint under test
  - `untrained_init`             the same architecture with fresh weights (no training)
  - `scripted_heuristic`         the BC teacher ("cast a ready skill, else deploy, else WAIT")
  - `upstream_default_sim`       `simulate_stage_battle` on the *same* placements with upstream's
        default timings (the control for the RL timing decisions)
  - `upstream_placement_transformer`  upstream's committed `PlacementPolicyValueTransformer`:
        it chooses the placements (beam 1), then `simulate_stage_battle` plays them with upstream's
        default timings — i.e. upstream's current pipeline end to end.

A reference row quotes `artifacts/sim_to_real_report.json`'s `overall` block; it is not the same
experiment (7,433 recorded human squads on many stages) and is reported only as the benchmark the
field names come from.

Usage:
    python -m src.ml.rl_eval --checkpoint records/rl_policy.pt --out artifacts/rl_policy_report.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import torch

from src.ml.rl_model import TacticalTransformer, TransformerConfig
from src.ml.rl_train import (
    MAX_STEPS_PER_EPISODE,
    episode_hints,
    episode_placements,
    heuristic_action,
    infer_num_allies,
    model_action_to_env,
    tokens_to_obs_dict,
    flat_obs_to_tokens,
)

# The lab's held-out low-star stages (zero overlap with the training split).
LOWSTAR_VAL_STAGES: tuple[str, ...] = (
    "0-5", "0-11", "1-4", "1-12", "2-4", "2-8",
    "3-2", "3-6", "S3-2", "LS-3", "CE-3", "SK-3",
)
DEFAULT_SEEDS: tuple[int, ...] = (101, 202, 303)
DEFAULT_SQUAD_SIZE = 6
DEFAULT_DT = 0.25
DEFAULT_TICKS_PER_STEP = 4


@dataclass(frozen=True)
class Rollout:
    """One episode outcome, keyed so it aggregates like `sim_to_real_report.overall`."""

    stage_code: str
    seed: int
    engineered: str
    cleared: bool
    stars: int
    enemies_killed: int
    total_enemies: int
    leaked_count: int
    ally_deaths: int
    duration_sec: float
    steps: int

    @property
    def kill_ratio(self) -> float:
        return self.enemies_killed / max(1, self.total_enemies)


def _outcome_from_native(result: Any, *, stage_code: str, seed: int, engineered: str, steps: int) -> Rollout:
    return Rollout(
        stage_code=stage_code,
        seed=seed,
        engineered=engineered,
        cleared=bool(result.cleared),
        stars=int(result.stars),
        enemies_killed=int(result.enemies_killed),
        total_enemies=int(result.total_enemies),
        leaked_count=int(result.leaked_count),
        ally_deaths=int(result.ally_deaths),
        duration_sec=float(result.duration_sec),
        steps=steps,
    )


def _run_native_env(stage: Any, hints: Sequence[Any], *, action_fn: Callable[[Any, int], int], dt: float, ticks_per_step: int) -> tuple[Any, int]:
    """Drive a native env to completion with `action_fn(obs, num_allies) -> model action id`."""
    from src.sim.native_bridge import make_native_rl_env

    env = make_native_rl_env(stage, list(hints), dt=dt, ticks_per_step=ticks_per_step)
    obs, mask = env.reset()
    steps = 0
    while not env.is_done() and steps < MAX_STEPS_PER_EPISODE:
        k = infer_num_allies(obs)
        obs, _reward, done, mask = env.step(model_action_to_env(action_fn(obs, mask, k), k))
        steps += 1
        if done:
            break
    return env.result(), steps


def rollout_model(
    model: TacticalTransformer,
    stage: Any,
    hints: Sequence[Any],
    *,
    seed: int = 0,
    dt: float = DEFAULT_DT,
    ticks_per_step: int = DEFAULT_TICKS_PER_STEP,
    deterministic: bool = True,
) -> Rollout:
    """Play one episode with the RL policy (greedy by default)."""

    def act(obs: list[float], mask: list[bool], k: int) -> int:
        tokens = flat_obs_to_tokens(obs, mask, k)
        with torch.inference_mode():
            action = model.act(
                tokens_to_obs_dict(tokens),
                lambda _u, _t=tokens: _t.pair_feats,
                lambda _u, _c, _t=tokens: _t.dir_feats,
                deterministic=deterministic,
            )[0]
        return int(action)

    result, steps = _run_native_env(stage, hints, action_fn=act, dt=dt, ticks_per_step=ticks_per_step)
    return _outcome_from_native(result, stage_code=str(stage.code), seed=seed, engineered="rl_policy", steps=steps)


def rollout_heuristic(
    stage: Any,
    hints: Sequence[Any],
    *,
    seed: int = 0,
    dt: float = DEFAULT_DT,
    ticks_per_step: int = DEFAULT_TICKS_PER_STEP,
) -> Rollout:
    """Play one episode with the scripted BC teacher: first affordable deploy, else WAIT."""

    def act(obs: list[float], mask: list[bool], k: int) -> int:
        return heuristic_action(list(mask), k)

    result, steps = _run_native_env(stage, hints, action_fn=act, dt=dt, ticks_per_step=ticks_per_step)
    return _outcome_from_native(result, stage_code=str(stage.code), seed=seed, engineered="scripted_heuristic", steps=steps)


def rollout_upstream_default_sim(
    stage: Any,
    hints: Sequence[Any],
    *,
    seed: int = 0,
    dt: float = DEFAULT_DT,
) -> Rollout:
    """Upstream's simulator playing the *same* placements with its default timings."""
    from src.sim.battle_sim import simulate_stage_battle

    result = simulate_stage_battle(stage, hints, dt=dt)
    return Rollout(
        stage_code=str(stage.code),
        seed=seed,
        engineered="upstream_default_sim",
        cleared=bool(result.cleared),
        stars=int(result.stars),
        enemies_killed=int(result.enemies_killed),
        total_enemies=int(result.total_enemies),
        leaked_count=int(result.leaked_count),
        ally_deaths=int(result.ally_deaths),
        duration_sec=float(getattr(result, "duration_sec", 0.0) or 0.0),
        steps=int(getattr(result, "steps", 0) or 0),
    )


def rollout_upstream_placement(
    stage: Any,
    hints: Sequence[Any],
    *,
    seed: int = 0,
    dt: float = DEFAULT_DT,
) -> Rollout:
    """Upstream's current pipeline: its placement model picks tiles, then its sim plays them."""
    from src.ml.active_learner import RecommendedSquadMember, _classify_unit_role
    from src.ml.placement_transformer import get_default_placement_manager
    from src.sim.battle_sim import simulate_stage_battle

    members = [
        RecommendedSquadMember(
            loadout=h.loadout,
            phase=int(h.loadout.operator.max_phase),
            level=int(h.loadout.operator.max_level),
            spec_cost=0.0,
            primary_gate_idx=0,
            primary_gate_name="",
            synergy_scale=1.0,
            role_tag=_classify_unit_role(h.loadout),
        )
        for h in hints
    ]
    pm = get_default_placement_manager()
    beams = pm.generate_beam_operator_placements(stage, members, beam_width=1)
    if not beams:
        return Rollout(
            stage_code=str(stage.code), seed=seed, engineered="upstream_placement_transformer",
            cleared=False, stars=0, enemies_killed=0, total_enemies=0, leaked_count=0,
            ally_deaths=0, duration_sec=0.0, steps=0,
        )
    result = simulate_stage_battle(stage, beams[0].hints, dt=dt)
    return Rollout(
        stage_code=str(stage.code),
        seed=seed,
        engineered="upstream_placement_transformer",
        cleared=bool(result.cleared),
        stars=int(result.stars),
        enemies_killed=int(result.enemies_killed),
        total_enemies=int(result.total_enemies),
        leaked_count=int(result.leaked_count),
        ally_deaths=int(result.ally_deaths),
        duration_sec=float(getattr(result, "duration_sec", 0.0) or 0.0),
        steps=int(getattr(result, "steps", 0) or 0),
    )


def aggregate(rollouts: Sequence[Rollout]) -> dict[str, Any]:
    """Summarise outcomes with the exact field names of `sim_to_real_report.overall`."""
    n = len(rollouts)
    if n == 0:
        return {"count": 0}
    cleared = sum(1 for r in rollouts if r.cleared)
    star3 = sum(1 for r in rollouts if r.stars >= 3)
    return {
        "count": n,
        "cleared": cleared,
        "star3": star3,
        "clear_recall": round(cleared / n, 4),
        "star3_recall": round(star3 / n, 4),
        "avg_kill_ratio": round(sum(r.kill_ratio for r in rollouts) / n, 4),
        "avg_leaks": round(sum(r.leaked_count for r in rollouts) / n, 3),
        "avg_deaths": round(sum(r.ally_deaths for r in rollouts) / n, 3),
        "avg_duration_sec": round(sum(r.duration_sec for r in rollouts) / n, 2),
    }


def _load_checkpoint(path: str | Path) -> TacticalTransformer:
    model, _extra = TacticalTransformer.load_checkpoint(Path(path))
    model.eval()
    return model


def _fresh_model(seed: int) -> TacticalTransformer:
    torch.manual_seed(seed)
    model = TacticalTransformer(TransformerConfig.from_preset("tiny"))
    model.eval()
    return model


def build_report(
    checkpoint: str | Path,
    stages: Sequence[str],
    *,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    squad_size: int = DEFAULT_SQUAD_SIZE,
    dt: float = DEFAULT_DT,
    ticks_per_step: int = DEFAULT_TICKS_PER_STEP,
    skip_baselines: bool = False,
    placement_source: str = "random",
) -> dict[str, Any]:
    from src.ml.evaluation import report_to_jsonable  # noqa: F401  (json helper present upstream)
    from src.sim.stage import StageRepository
    from src.operators.loadout import LoadoutSimilarityEngine

    repo = StageRepository()
    loadout_engine = LoadoutSimilarityEngine.from_artifacts()
    model = _load_checkpoint(checkpoint)
    untrained = _fresh_model(1234)

    rows: dict[str, list[Rollout]] = {"ours_trained": [], "untrained_init": [], "scripted_heuristic": []}
    if not skip_baselines:
        rows["upstream_default_sim"] = []
        if placement_source == "random":
            rows["upstream_placement_transformer"] = []

    started = time.perf_counter()
    for code in stages:
        stage = repo.load_stage(code)
        for seed in seeds:
            hints = episode_hints(stage, loadout_engine, squad_size, seed=seed, source=placement_source)
            rows["ours_trained"].append(
                rollout_model(model, stage, hints, seed=seed, dt=dt, ticks_per_step=ticks_per_step)
            )
            rows["untrained_init"].append(
                rollout_model(untrained, stage, hints, seed=seed, dt=dt, ticks_per_step=ticks_per_step)
            )
            rows["scripted_heuristic"].append(
                rollout_heuristic(stage, hints, seed=seed, dt=dt, ticks_per_step=ticks_per_step)
            )
            if not skip_baselines:
                rows["upstream_default_sim"].append(
                    rollout_upstream_default_sim(stage, hints, seed=seed, dt=dt)
                )
                if placement_source == "random":
                    rows["upstream_placement_transformer"].append(
                        rollout_upstream_placement(stage, hints, seed=seed, dt=dt)
                    )
        print(f"evaluated {code}", flush=True)

    report: dict[str, Any] = {
        "engine": "rust_stonefish_sim",
        "dt": dt,
        "ticks_per_step": ticks_per_step,
        "checkpoint": str(checkpoint),
        "stages": list(stages),
        "seeds": list(seeds),
        "squad_size": squad_size,
        "placement_source": placement_source,
        "elapsed_sec": round(time.perf_counter() - started, 1),
        "criteria": "upstream sim_to_real_report fields: clear_recall, star3_recall, avg_kill_ratio",
        "policies": {name: aggregate(values) for name, values in rows.items()},
        "episodes": {name: [asdict(r) for r in values] for name, values in rows.items()},
    }
    return report


def upstream_reference() -> dict[str, Any] | None:
    """Quote `artifacts/sim_to_real_report.json`'s overall block, when present."""
    from src.core.config import ARTIFACTS_DIR

    path = ARTIFACTS_DIR / "sim_to_real_report.json"
    if not path.exists():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    overall = raw.get("overall") or {}
    return {
        "source": "artifacts/sim_to_real_report.json",
        "note": "simulator replay of recorded human clears (not the same experiment as a policy rollout)",
        "engine": raw.get("engine"),
        "dt": raw.get("dt"),
        "stages_evaluated": raw.get("stages_evaluated"),
        "overall": overall,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate the RL policy with upstream's sim_to_real criteria.")
    parser.add_argument("--checkpoint", default="records/rl_policy.pt")
    parser.add_argument("--stages", default=",".join(LOWSTAR_VAL_STAGES))
    parser.add_argument("--seeds", default=",".join(str(s) for s in DEFAULT_SEEDS))
    parser.add_argument("--squad-size", type=int, default=DEFAULT_SQUAD_SIZE)
    parser.add_argument("--dt", type=float, default=DEFAULT_DT)
    parser.add_argument("--ticks-per-step", type=int, default=DEFAULT_TICKS_PER_STEP)
    parser.add_argument("--skip-baselines", action="store_true")
    parser.add_argument("--placement-source", choices=("random", "upstream"), default="random")
    parser.add_argument("--out", default="artifacts/rl_policy_report.json")
    args = parser.parse_args(argv)

    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    report = build_report(
        args.checkpoint,
        stages,
        seeds=seeds,
        squad_size=args.squad_size,
        dt=args.dt,
        ticks_per_step=args.ticks_per_step,
        skip_baselines=args.skip_baselines,
        placement_source=args.placement_source,
    )
    report["upstream_reference"] = upstream_reference()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("policies", "elapsed_sec")}, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
