"""Gate evaluation: per-map squad-draw matrix on the authoritative eval path.

Never re-implements the evaluator. It shells out to `stonefish eval --stage-levels`
(the only path that plays each map at its own `dangerLevel`) and parses the
per-stage lines, so gate numbers cannot drift from the trainer/evaluator.

Reports three numbers per checkpoint:
  * mean 3-star over squad draws   -> policy quality with an average squad
  * best-of-pools per map          -> P1 "favorable 12-member squad" (upper bound)
  * W = (n3 + 0.5*n2) / N          -> owner's weighted score

Usage:
    python scripts/gate_eval.py --checkpoint checkpoints/x.best.pt \
        --pools 0,901,902,303,404 --stages real:lowstar-val --search-k 1 \
        --out artifacts/ref/gate_x.json
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path

STAGE_LINE = re.compile(r"^\s*-\s+(\S+)\s+(CLEAR|FAIL)\s+(\d)★")


def run_pool(args: argparse.Namespace, pool: int) -> dict[str, int]:
    cmd = [
        ".venv/bin/stonefish",
        "eval",
        args.checkpoint,
        "--stages",
        args.stages,
        "--max-rarity",
        str(args.max_rarity),
        "--search-k",
        str(args.search_k),
        "--stage-levels",
        "--pool-seed",
        str(pool),
        "--show-maps",
    ]
    if args.extra:
        cmd.extend(args.extra.split())
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
    stars: dict[str, int] = {}
    for line in out.stdout.splitlines():
        match = STAGE_LINE.match(line)
        if match:
            stars[match.group(1)] = int(match.group(3))
    if not stars:
        print(f"[pool {pool}] no per-stage lines parsed; stderr tail:\n{out.stderr[-400:]}")
    return stars


def _git_head_short() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return out.stdout.strip() if out.returncode == 0 else ""
    except Exception:
        return ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--stages", default="real:lowstar-val")
    ap.add_argument("--max-rarity", type=int, default=4)
    ap.add_argument("--search-k", type=int, default=1)
    ap.add_argument("--pools", default="0,901,902")
    ap.add_argument("--extra", default="")
    ap.add_argument("--label", default="")
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    pools = [int(x) for x in args.pools.split(",") if x.strip()]
    extra_toks = args.extra.split()
    policy_mode = (
        "squad-model"
        if "--squad-model" in extra_toks
        else (
            "p2-template"
            if "--p2-template" in extra_toks
            else ("p1-squad" if "--p1-squad" in extra_toks else "fixed-pool")
        )
    )
    guard_hold = "--guard-hold" in extra_toks

    matrix: dict[str, dict[int, int]] = defaultdict(dict)
    for pool in pools:
        stars = run_pool(args, pool)
        for code, value in stars.items():
            matrix[code][pool] = value
        if stars:
            n3 = sum(1 for v in stars.values() if v == 3)
            print(f"[pool {pool}] 3star={n3}/{len(stars)} = {n3/len(stars)*100:.1f}%", flush=True)

    codes = sorted(matrix)
    per_pool_w = {}
    for pool in pools:
        vals = [matrix[c].get(pool) for c in codes if pool in matrix[c]]
        if not vals:
            continue
        per_pool_w[pool] = {
            "n": len(vals),
            "three_star": sum(1 for v in vals if v == 3) / len(vals),
            "W": (sum(1 for v in vals if v == 3) + 0.5 * sum(1 for v in vals if v == 2)) / len(vals),
        }

    best_per_map = {c: max(matrix[c].values()) for c in codes if matrix[c]}
    best_n3 = sum(1 for v in best_per_map.values() if v == 3)

    print(f"\n== {args.label or args.checkpoint} ==")
    print(f"{'map':<8}" + "".join(f"{p:>6}" for p in pools) + "   best")
    for code in codes:
        row = "".join(f"{matrix[code].get(p, '-'):>6}" for p in pools)
        print(f"{code:<8}{row}   {best_per_map.get(code, '-')}")

    w_mean = sum(v["W"] for v in per_pool_w.values()) / len(per_pool_w) if per_pool_w else 0.0
    three_mean = (
        sum(v["three_star"] for v in per_pool_w.values()) / len(per_pool_w) if per_pool_w else 0.0
    )
    print(
        f"\nmean over draws: 3star={three_mean*100:.1f}%  W={w_mean*100:.1f}%  "
        f"spread={min(v['three_star'] for v in per_pool_w.values())*100:.1f}..{max(v['three_star'] for v in per_pool_w.values())*100:.1f}%"
    )
    print(
        f"best squad per map: 3star={best_n3}/{len(codes)} = {best_n3/max(1,len(codes))*100:.1f}% (P1 favorable-squad score)"
    )

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {
                    "checkpoint": args.checkpoint,
                    "label": args.label,
                    "git_head": _git_head_short(),
                    "true_stage_levels": True,
                    "policy_mode": policy_mode,
                    "guard_hold": guard_hold,
                    "stages": args.stages,
                    "search_k": args.search_k,
                    "extra": args.extra,
                    "pools": pools,
                    "matrix": {c: {str(p): v for p, v in matrix[c].items()} for c in codes},
                    "per_pool": per_pool_w,
                    "mean_three_star": three_mean,
                    "mean_W": w_mean,
                    "best_per_map_three_star": best_n3 / max(1, len(codes)),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
