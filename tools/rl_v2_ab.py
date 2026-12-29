"""A/B: v1 PPO (fixed-step, per-step discount, raw reward) vs v2 (event-driven, γ_sec, Φ shaping).

Runs both variants for the same seeds on the same stages, then evaluates every trained model on
the held-out low-star stages with **identical placements** (upstream's placement transformer,
same episode seed), so the only difference between policies is the trained timing policy.

Paired statistics use `rcsp.stats.paired_binary` (exact McNemar over the same episodes).

    python -m tools.rl_v2_ab --updates 15 --steps-per-env 96 --seeds 0,1,2 \
        --out artifacts/rl_v2_ab.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Sequence

from src.ml.rcsp.rl_v2 import V2Config, train_v2
from src.ml.rcsp.stats import format_paired, paired_binary
from src.ml.rl_eval import (
    DEFAULT_DT,
    DEFAULT_TICKS_PER_STEP,
    LOWSTAR_VAL_STAGES,
    Rollout,
    aggregate,
    rollout_heuristic,
    rollout_model,
    rollout_upstream_default_sim,
)
from src.ml.rl_train import episode_hints
from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.stage import StageRepository

TRAIN_STAGES: tuple[str, ...] = (
    "main_00-01",
    "main_00-07",
    "main_01-08",
    "main_02-03",
    "tr_05",
)


def _outcomes(rollouts: Sequence[Rollout]) -> dict[str, bool]:
    return {f"{r.stage_code}|{r.seed}": bool(r.cleared) for r in rollouts}


def _star3_outcomes(rollouts: Sequence[Rollout]) -> dict[str, bool]:
    return {f"{r.stage_code}|{r.seed}": bool(r.stars >= 3) for r in rollouts}


def evaluate_model(model: Any, cfg: V2Config, eval_stages: Sequence[str], episode_seeds: Sequence[int]) -> dict[str, Any]:
    repo = StageRepository()
    eng = LoadoutSimilarityEngine.from_artifacts()
    rows: dict[str, list[Rollout]] = {"policy": [], "upstream_default": [], "scripted_teacher": []}
    for code in eval_stages:
        stage = repo.load_stage(code)
        for seed in episode_seeds:
            # Same placements for every policy: the comparison isolates timing.
            hints = episode_hints(stage, eng, cfg.squad_size, seed=seed, source="upstream")
            if not hints:
                continue
            rows["policy"].append(
                rollout_model(
                    model,
                    stage,
                    hints,
                    seed=seed,
                    dt=cfg.dt,
                    ticks_per_step=cfg.ticks_per_step,
                )
            )
            rows["upstream_default"].append(rollout_upstream_default_sim(stage, hints, seed=seed, dt=cfg.dt))
            rows["scripted_teacher"].append(
                rollout_heuristic(stage, hints, seed=seed, dt=cfg.dt, ticks_per_step=cfg.ticks_per_step)
            )
    return {
        "aggregate": {name: aggregate(values) for name, values in rows.items()},
        "outcomes": {name: _outcomes(values) for name, values in rows.items()},
        "star3": {name: _star3_outcomes(values) for name, values in rows.items()},
        "episodes": {name: [r.__dict__ for r in values] for name, values in rows.items()},
    }


def run(
    *,
    updates: int,
    steps_per_env: int,
    envs: int,
    seeds: Sequence[int],
    eval_stages: Sequence[str],
    episode_seeds: Sequence[int],
    out_path: Path,
    train_stages: Sequence[str] = TRAIN_STAGES,
) -> dict[str, Any]:
    started = time.perf_counter()
    report: dict[str, Any] = {
        "train_stages": list(train_stages),
        "eval_stages": list(eval_stages),
        "episode_seeds": list(episode_seeds),
        "budget": {"updates": updates, "steps_per_env": steps_per_env, "envs": envs},
        "variants": {},
        "per_seed": {},
        "paired": {},
    }

    variants = {
        # v1: what `src/ml/rl_train.py` does today (fixed-step, gamma per step = 0.99, raw reward)
        "v1_fixed_gamma_raw": V2Config(
            updates=updates,
            steps_per_env=steps_per_env,
            envs=envs,
            event_mode=False,
            shaping=False,
            gamma_sec=0.99,
            tile_aware=False,
        ),
        # v2: this branch (event-driven, per-second discount, potential shaping)
        "v2_event_gammasec_shaped": V2Config(
            updates=updates,
            steps_per_env=steps_per_env,
            envs=envs,
            event_mode=True,
            shaping=True,
            gamma_sec=0.999,
            tile_aware=False,
        ),
    }

    for name, base_cfg in variants.items():
        per_seed: list[dict[str, Any]] = []
        pooled_clear: list[dict[str, bool]] = []
        pooled_star3: list[dict[str, bool]] = []
        for seed in seeds:
            cfg = V2Config(**{**base_cfg.__dict__, "seed": seed})
            ckpt = out_path.parent / f"{out_path.stem}_{name}_seed{seed}.pt"
            t0 = time.perf_counter()
            trained = train_v2(train_stages, cfg, out_path=ckpt)
            train_sec = round(time.perf_counter() - t0, 1)
            evaluated = evaluate_model(trained["model"], cfg, eval_stages, episode_seeds)
            history = trained["report"]["history"]
            per_seed.append(
                {
                    "seed": seed,
                    "train_sec": train_sec,
                    "checkpoint": str(ckpt),
                    "decisions_per_env": round(
                        sum(h["transitions"] for h in history) / max(len(history), 1) / cfg.envs, 2
                    ),
                    "mean_dt_sec": history[-1].get("mean_dt_sec"),
                    "final_entropy": history[-1].get("entropy"),
                    "policy": evaluated["aggregate"]["policy"],
                    "upstream_default": evaluated["aggregate"]["upstream_default"],
                    "scripted_teacher": evaluated["aggregate"]["scripted_teacher"],
                }
            )
            pooled_clear.append(evaluated["outcomes"]["policy"])
            pooled_star3.append(evaluated["star3"]["policy"])
            print(
                f"[{name}] seed {seed}: policy clear={evaluated['aggregate']['policy']['clear_recall']:.3f} "
                f"3star={evaluated['aggregate']['policy']['star3_recall']:.3f} "
                f"(default {evaluated['aggregate']['upstream_default']['clear_recall']:.3f}/"
                f"{evaluated['aggregate']['upstream_default']['star3_recall']:.3f}) "
                f"| {train_sec}s train",
                flush=True,
            )
        report["variants"][name] = {
            "config": base_cfg.describe(),
            "seeds": per_seed,
            "mean_clear": round(sum(s["policy"]["clear_recall"] for s in per_seed) / len(per_seed), 4),
            "mean_star3": round(sum(s["policy"]["star3_recall"] for s in per_seed) / len(per_seed), 4),
            "mean_upstream_clear": round(sum(s["upstream_default"]["clear_recall"] for s in per_seed) / len(per_seed), 4),
            "mean_upstream_star3": round(sum(s["upstream_default"]["star3_recall"] for s in per_seed) / len(per_seed), 4),
            "pooled_outcomes": pooled_clear,
            "pooled_star3": pooled_star3,
        }

    # Paired comparisons pooled over seeds (episode keys include the stage and episode seed).
    v1, v2 = report["variants"]["v1_fixed_gamma_raw"], report["variants"]["v2_event_gammasec_shaped"]
    for label, key, metric in (
        ("v2_vs_v1", "pooled_outcomes", "cleared"),
        ("v2_vs_v1_3star", "pooled_star3", "star3"),
    ):
        flat_v1 = {f"s{i}:{k}": v for i, d in enumerate(v1[key]) for k, v in d.items()}
        flat_v2 = {f"s{i}:{k}": v for i, d in enumerate(v2[key]) for k, v in d.items()}
        result = paired_binary(flat_v2, flat_v1, label_a="v2", label_b="v1", metric=metric)
        report["paired"][label] = {**result.__dict__, "text": format_paired(result)}
        print(f"paired {label}: {format_paired(result)}", flush=True)

    report["elapsed_sec"] = round(time.perf_counter() - started, 1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RL v1 vs v2 A/B (event-driven, gamma_sec, shaping).")
    parser.add_argument("--updates", type=int, default=15)
    parser.add_argument("--steps-per-env", type=int, default=96)
    parser.add_argument("--envs", type=int, default=8)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--eval-stages", default=",".join(LOWSTAR_VAL_STAGES[:5]))
    parser.add_argument("--episode-seeds", default="101,202,303")
    parser.add_argument("--out", default="artifacts/rl_v2_ab.json")
    args = parser.parse_args(argv)

    report = run(
        updates=args.updates,
        steps_per_env=args.steps_per_env,
        envs=args.envs,
        seeds=[int(s) for s in args.seeds.split(",") if s.strip()],
        eval_stages=[s.strip() for s in args.eval_stages.split(",") if s.strip()],
        episode_seeds=[int(s) for s in args.episode_seeds.split(",") if s.strip()],
        out_path=Path(args.out),
    )
    print(json.dumps({k: report[k] for k in ("variants", "paired", "elapsed_sec")}, indent=2)[:2000])
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
