"""Train the RCSP tile-aware tactical policy against the native Rust environment.

Unlike ``src.ml.rl_train``'s timing-only path, this entry point supplies real map tokens,
per-operator legal tile masks, pair features, direction features, and dispatches sampled Deploy
actions through ``NativeTacticalEnv.deploy_at_until``.

    python -m tools.train_tile_policy \
        --stages main_00-01,main_00-07,main_01-08 \
        --updates 20 --envs 2 --squad-size 4 --max-units 12 \
        --out records/agent/checkpoints/tile_policy.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from src.ml.rcsp.rl_v2 import V2Config, train_v2


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the tile-aware RCSP tactical policy.")
    parser.add_argument("--stages", default="main_00-01,main_00-07,main_01-08")
    parser.add_argument("--updates", type=int, default=20)
    parser.add_argument("--envs", type=int, default=2)
    parser.add_argument("--steps-per-env", type=int, default=64)
    parser.add_argument("--squad-size", type=int, default=6)
    parser.add_argument("--max-units", type=int, default=24)
    parser.add_argument("--preset", choices=("nano", "micro", "tiny", "small"), default="tiny")
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--gamma-sec", type=float, default=0.999)
    parser.add_argument("--dt", type=float, default=0.25)
    parser.add_argument("--ticks-per-step", type=int, default=4)
    parser.add_argument("--max-ticks", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--timing-only", action="store_true", help="use the legacy fixed-placement tokenizer")
    parser.add_argument("--no-shaping", action="store_true")
    parser.add_argument("--init-checkpoint", default="", help="optional checkpoint to continue training from")
    parser.add_argument("--start-update", type=int, default=None, help="global update offset if resuming an older checkpoint")
    parser.add_argument("--out", default="records/agent/checkpoints/tile_policy.pt")
    parser.add_argument("--report", default="")
    args = parser.parse_args(argv)

    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    if not stages:
        parser.error("--stages must include at least one stage")
    cfg = V2Config(
        updates=args.updates,
        envs=args.envs,
        steps_per_env=args.steps_per_env,
        squad_size=args.squad_size,
        max_units=args.max_units,
        preset=args.preset,
        lr=args.lr,
        gamma_sec=args.gamma_sec,
        dt=args.dt,
        ticks_per_step=args.ticks_per_step,
        max_ticks=args.max_ticks,
        seed=args.seed,
        device=args.device,
        tile_aware=not args.timing_only,
        shaping=not args.no_shaping,
    )
    result = train_v2(
        stages,
        cfg,
        out_path=Path(args.out),
        init_checkpoint=Path(args.init_checkpoint) if args.init_checkpoint else None,
        start_update=args.start_update,
        log=True,
    )
    report_path = Path(args.report) if args.report else Path(args.out).with_suffix(".json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = result["report"]
    report["report_path"] = str(report_path)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"checkpoint": report["checkpoint"], "report": str(report_path), "last_update": report["history"][-1]}, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
