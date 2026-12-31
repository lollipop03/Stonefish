"""Run the full stage-disjoint BC -> ReST-EM -> KL-anchored PPO pipeline for tile-aware RCSP."""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path
from typing import Sequence

import torch

from src.ml.rcsp.bc_rest_em import (
    load_clean_records,
    replay_record_to_bc_samples,
    run_kl_ppo,
    run_rest_em,
    train_supervised,
)
from src.ml.rcsp.rl_v2 import V2Config
from src.ml.rl_model import TacticalTransformer, TransformerConfig
from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.stage import StageRepository

DEFAULT_EXCLUDE = (
    "main_00-01,main_00-07,"
    "main_00-02,main_00-03,main_00-06,main_00-09,main_00-10,main_00-11"
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train BC -> ReST-EM -> KL-PPO on Clean Static Core records.")
    parser.add_argument("--records", default="records/zoot_full_actions.jsonl")
    parser.add_argument("--train-ledger", required=True)
    parser.add_argument("--exclude-stages", default=DEFAULT_EXCLUDE)
    parser.add_argument("--preset", choices=("nano", "micro", "tiny", "small"), default="nano")
    parser.add_argument("--max-units", type=int, default=24)
    parser.add_argument("--max-squad-size", type=int, default=12)
    parser.add_argument("--max-records", type=int, default=160)
    parser.add_argument("--max-per-stage", type=int, default=6)
    parser.add_argument("--dt", type=float, default=0.20)
    parser.add_argument("--max-ticks", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    # Optional integrated 4-stage held-out evaluation (random -> bc -> rest_em -> ppo)
    parser.add_argument("--eval-a-records", default="")
    parser.add_argument("--eval-a-ledger", default="")
    parser.add_argument("--eval-b-records", default="")
    parser.add_argument("--eval-b-ledger", default="")
    parser.add_argument("--eval-b-exclude", default="main_00-01,main_00-07,main_00-04,main_00-05,main_00-08")
    parser.add_argument("--eval-seed", type=int, default=7)
    # BC
    parser.add_argument("--bc-epochs", type=int, default=12)
    parser.add_argument("--bc-lr", type=float, default=2e-3)
    # ReST-EM
    parser.add_argument("--rest-rounds", type=int, default=3)
    parser.add_argument("--rest-episodes-per-round", type=int, default=40)
    parser.add_argument("--rest-rollouts-per-ep", type=int, default=4)
    parser.add_argument("--rest-epochs", type=int, default=4)
    parser.add_argument("--rest-lr", type=float, default=7e-4)
    parser.add_argument("--rest-kl-coef", type=float, default=0.05)
    # PPO
    parser.add_argument("--ppo-updates", type=int, default=20)
    parser.add_argument("--ppo-envs", type=int, default=8)
    parser.add_argument("--ppo-steps-per-env", type=int, default=64)
    parser.add_argument("--ppo-lr", type=float, default=2e-4)
    parser.add_argument("--ppo-clip", type=float, default=0.15)
    parser.add_argument("--ppo-entropy-coef", type=float, default=0.005)
    parser.add_argument("--ppo-kl-coef", type=float, default=0.10)
    # Outputs
    parser.add_argument("--out-random", default="/tmp/rcsp_random.pt")
    parser.add_argument("--out-bc", default="/tmp/rcsp_bc.pt")
    parser.add_argument("--out-rest", default="/tmp/rcsp_rest_em.pt")
    parser.add_argument("--out-ppo", default="/tmp/rcsp_ppo.pt")
    parser.add_argument("--report", default="/tmp/rcsp_pipeline_report.json")
    args = parser.parse_args(argv)

    t_start = time.perf_counter()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("device='cuda' requested but CUDA is unavailable")

    exclude = [s.strip() for s in args.exclude_stages.split(",") if s.strip()]
    records = load_clean_records(
        Path(args.records),
        Path(args.train_ledger),
        exclude_stages=exclude,
        max_squad_size=args.max_squad_size,
        max_records=args.max_records,
        max_per_stage=args.max_per_stage,
        require_star3=True,
    )
    train_stages = sorted({str(r["stage_id"]) for r in records})
    overlap = set(train_stages) & set(exclude)
    assert not overlap, f"Train/eval stage leakage detected: {sorted(overlap)}"
    print(f"[DATA] Loaded {len(records)} Clean Static Core 3★ candidate records across {len(train_stages)} stages", flush=True)

    repo = StageRepository()
    eng = LoadoutSimilarityEngine.from_artifacts()
    stage_cache: dict[str, object] = {}
    env_cache: dict[str, tuple[object, object, list[object]]] = {}

    cfg = V2Config(
        updates=args.ppo_updates,
        envs=args.ppo_envs,
        steps_per_env=args.ppo_steps_per_env,
        epochs=3,
        minibatch=64,
        lr=args.ppo_lr,
        gamma_sec=0.999,
        lam=0.95,
        clip=args.ppo_clip,
        entropy_coef=args.ppo_entropy_coef,
        squad_size=args.max_squad_size,
        max_units=args.max_units,
        dt=args.dt,
        ticks_per_step=1,
        max_ticks=args.max_ticks,
        preset=args.preset,
        seed=args.seed,
        event_mode=True,
        shaping=True,
        tile_aware=True,
    )

    # 1) Replay human records and keep ONLY verified 3★ trajectories (invalid_deploys == 0)
    t_rep = time.perf_counter()
    bc_samples = []
    verified_records = []
    status_counts: dict[str, int] = {}
    fail_diags: list[dict[str, object]] = []
    for i, rec in enumerate(records, 1):
        samples, info = replay_record_to_bc_samples(
            rec, repo, eng, stage_cache=stage_cache, env_cache=env_cache, cfg=cfg
        )
        st = info["status"]
        status_counts[st] = status_counts.get(st, 0) + 1
        if samples:
            bc_samples.extend(samples)
            verified_records.append(rec)
        elif len(fail_diags) < 10:
            fail_diags.append(info)
        if i % 25 == 0 or i == len(records):
            print(
                f"[REPLAY] {i}/{len(records)} | verified_3star={len(verified_records)} | samples={len(bc_samples)} | statuses={status_counts}",
                flush=True,
            )
    if fail_diags:
        print(f"[REPLAY] sample non-3star diagnostics: {json.dumps(fail_diags, ensure_ascii=False)}", flush=True)
    print(f"[REPLAY] Done in {time.perf_counter() - t_rep:.1f}s | verified={len(verified_records)}/{len(records)}", flush=True)
    if len(verified_records) < 15:
        raise RuntimeError(f"Too few verified 3★ BC trajectories ({len(verified_records)} < 15); statuses={status_counts}")

    # 2) Stage 1: BC (save seeded random init first for paired evaluation)
    t_bc = time.perf_counter()
    model = TacticalTransformer(TransformerConfig.from_preset(args.preset)).to(device)
    model.save_checkpoint(
        Path(args.out_random),
        extra={"stage": "random_init", "train_stages": [], "seed": args.seed},
    )
    bc_hist = train_supervised(
        model,
        bc_samples,
        epochs=args.bc_epochs,
        lr=args.bc_lr,
        minibatch=cfg.minibatch,
        device=device,
        seed=args.seed,
        log_prefix="BC",
    )
    model.save_checkpoint(
        Path(args.out_bc),
        extra={"stage": "bc", "train_stages": train_stages, "verified_records": len(verified_records)},
    )
    bc_anchor = copy.deepcopy(model).eval()
    print(f"[BC] Saved {args.out_bc} ({time.perf_counter() - t_bc:.1f}s)", flush=True)

    # 3) Stage 2: ReST-EM
    t_rest = time.perf_counter()
    rest_logs = run_rest_em(
        model,
        bc_anchor,
        verified_records,
        bc_samples,
        repo,
        eng,
        stage_cache=stage_cache,
        env_cache=env_cache,
        cfg=cfg,
        rounds=args.rest_rounds,
        episodes_per_round=args.rest_episodes_per_round,
        rollouts_per_ep=args.rest_rollouts_per_ep,
        m_epochs=args.rest_epochs,
        lr=args.rest_lr,
        kl_coef=args.rest_kl_coef,
        device=device,
        seed=args.seed,
    )
    model.save_checkpoint(
        Path(args.out_rest),
        extra={"stage": "rest_em", "train_stages": train_stages, "verified_records": len(verified_records)},
    )
    rest_anchor = copy.deepcopy(model).eval()
    print(f"[ReST-EM] Saved {args.out_rest} ({time.perf_counter() - t_rest:.1f}s)", flush=True)

    # 4) Stage 3: KL-anchored PPO (initialized from ReST-EM, real records only)
    t_ppo = time.perf_counter()
    ppo_logs = run_kl_ppo(
        model,
        rest_anchor,
        verified_records,
        repo,
        eng,
        stage_cache=stage_cache,
        env_cache=env_cache,
        cfg=cfg,
        kl_coef=args.ppo_kl_coef,
        device=device,
    )
    model.save_checkpoint(
        Path(args.out_ppo),
        extra={"stage": "ppo", "train_stages": train_stages, "verified_records": len(verified_records)},
    )
    print(f"[PPO] Saved {args.out_ppo} ({time.perf_counter() - t_ppo:.1f}s)", flush=True)

    checkpoints = {
        "random": args.out_random,
        "bc": args.out_bc,
        "rest_em": args.out_rest,
        "ppo": args.out_ppo,
    }
    eval_results: dict[str, dict[str, object]] = {}
    eval_specs = []
    if args.eval_a_records and args.eval_a_ledger:
        eval_specs.append(("eval_a_main00_01_07", args.eval_a_records, args.eval_a_ledger, [], 1, 24))
    if args.eval_b_records and args.eval_b_ledger:
        eval_b_excl = [s.strip() for s in args.eval_b_exclude.split(",") if s.strip()]
        eval_specs.append(("eval_b_unseen_prologue", args.eval_b_records, args.eval_b_ledger, eval_b_excl, 3, 4))
    if eval_specs:
        from tools.benchmark_tile_policy import run as run_benchmark

        out_dir = Path(args.report).parent
        for eval_name, rec_p, led_p, excl, min_sq, max_sq in eval_specs:
            eval_results[eval_name] = {}
            for stage_name, ckpt_p in checkpoints.items():
                rep = run_benchmark(
                    records_path=Path(rec_p),
                    ledger_path=Path(led_p),
                    limit=0,
                    seed=args.eval_seed,
                    checkpoint=Path(ckpt_p),
                    exclude_stages=excl,
                    min_squad_size=min_sq,
                    max_squad_size=max_sq,
                    dt=args.dt,
                    ticks_per_step=1,
                    max_ticks=args.max_ticks,
                    max_steps=200,
                    max_units=args.max_units,
                    preset=args.preset,
                    out_path=out_dir / f"{eval_name}_{stage_name}.json",
                )
                eval_results[eval_name][stage_name] = {
                    "human_audit": rep["human_audit"],
                    "policy": rep["policy"],
                    "paired_vs_human_audit": rep["paired_vs_human_audit"],
                    "records_evaluated": rep["records_evaluated"],
                    "completed_episodes": rep["completed_episodes"],
                }
            print(f"\n=== {eval_name} ===", flush=True)
            print(f"{'stage':<10} {'n':>4} {'clear':>7} {'3*':>7} {'leaks':>7} {'inv':>5} {'dec':>6}", flush=True)
            for stage_name in ("random", "bc", "rest_em", "ppo"):
                pol = eval_results[eval_name][stage_name]["policy"]
                print(
                    f"{stage_name:<10} {pol['count']:>4d} {pol['clear_recall']:>7.3f} {pol['star3_recall']:>7.3f} "
                    f"{pol['avg_leaks']:>7.3f} {pol['invalid_deploys']:>5d} {pol['avg_decisions']:>6.1f}",
                    flush=True,
                )

    report = {
        "preset": args.preset,
        "device": str(device),
        "exclude_stages": exclude,
        "train_stages": train_stages,
        "candidate_records": len(records),
        "verified_bc_records": len(verified_records),
        "bc_samples": len(bc_samples),
        "replay_status_counts": status_counts,
        "bc_history": bc_hist,
        "rest_em_rounds": rest_logs,
        "ppo_history": ppo_logs,
        "checkpoints": checkpoints,
        "evaluations": eval_results,
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
    }
    Path(args.report).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Total elapsed {report['elapsed_sec']}s -> {args.report}", flush=True)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
