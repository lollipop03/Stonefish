"""Run the full stage-disjoint BC -> ReST-EM -> KL-anchored PPO pipeline for tile-aware RCSP."""

from __future__ import annotations

import argparse
import copy
import json
import random
import statistics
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


def _seeded_ckpt_path(base: str, seed: int, multi: bool) -> Path:
    p = Path(base)
    if not multi:
        return p
    return p.with_name(f"{p.stem}_seed{seed}{p.suffix}")


def _split_bc_samples(
    verified_records: Sequence[dict[str, object]],
    bc_samples_by_rec: dict[str, list[object]],
    *,
    val_frac: float,
    seed: int,
) -> tuple[list[object], list[object], list[str]]:
    """Deterministic stage-level (preferred) or record-level BC train/val split."""
    if val_frac <= 0.0 or len(verified_records) < 4:
        all_s = [s for r in verified_records for s in bc_samples_by_rec[str(r["record_id"])]]
        return all_s, [], []
    rng = random.Random(seed)
    stages = sorted({str(r["stage_id"]) for r in verified_records})
    if len(stages) >= 10:
        rng.shuffle(stages)
        n_val = max(1, round(len(stages) * val_frac))
        val_stages = sorted(stages[:n_val])
        val_set = set(val_stages)
        tr_s = [s for r in verified_records if str(r["stage_id"]) not in val_set for s in bc_samples_by_rec[str(r["record_id"])]]
        va_s = [s for r in verified_records if str(r["stage_id"]) in val_set for s in bc_samples_by_rec[str(r["record_id"])]]
        if tr_s and va_s:
            return tr_s, va_s, val_stages
    idxs = list(range(len(verified_records)))
    rng.shuffle(idxs)
    n_val = max(1, round(len(idxs) * val_frac))
    val_idx = set(idxs[:n_val])
    tr_s = [s for i, r in enumerate(verified_records) if i not in val_idx for s in bc_samples_by_rec[str(r["record_id"])]]
    va_s = [s for i, r in enumerate(verified_records) if i in val_idx for s in bc_samples_by_rec[str(r["record_id"])]]
    return tr_s, va_s, []


def _mean_std(vals: Sequence[float]) -> dict[str, float]:
    if not vals:
        return {"mean": 0.0, "std": 0.0}
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return {"mean": round(m, 4), "std": round(s, 4)}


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
    parser.add_argument("--minibatch", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", default="", help="comma-separated seeds for multi-seed runs")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    # Optional integrated 4-stage held-out evaluation (random -> bc -> rest_em -> ppo)
    parser.add_argument("--eval-a-records", default="")
    parser.add_argument("--eval-a-ledger", default="")
    parser.add_argument("--eval-b-records", default="")
    parser.add_argument("--eval-b-ledger", default="")
    parser.add_argument("--eval-b-exclude", default="main_00-01,main_00-07,main_00-04,main_00-05,main_00-08")
    parser.add_argument("--eval-c-records", default="")
    parser.add_argument("--eval-c-ledger", default="")
    parser.add_argument("--eval-c-name", default="eval_c_unseen_midgame")
    parser.add_argument("--eval-seed", type=int, default=7)
    # BC
    parser.add_argument("--bc-epochs", type=int, default=12)
    parser.add_argument("--bc-lr", type=float, default=2e-3)
    parser.add_argument("--bc-val-frac", type=float, default=0.10)
    parser.add_argument("--bc-patience", type=int, default=4)
    # ReST-EM
    parser.add_argument("--rest-rounds", type=int, default=3)
    parser.add_argument("--rest-episodes-per-round", type=int, default=40)
    parser.add_argument("--rest-rollouts-per-ep", type=int, default=4)
    parser.add_argument("--rest-epochs", type=int, default=4)
    parser.add_argument("--rest-lr", type=float, default=7e-4)
    parser.add_argument("--rest-kl-coef", type=float, default=0.05)
    # PPO
    parser.add_argument("--ppo-critic-warmup", type=int, default=4)
    parser.add_argument("--ppo-updates", type=int, default=20)
    parser.add_argument("--ppo-envs", type=int, default=8)
    parser.add_argument("--ppo-steps-per-env", type=int, default=64)
    parser.add_argument("--ppo-lr", type=float, default=2e-4)
    parser.add_argument("--ppo-clip", type=float, default=0.15)
    parser.add_argument("--ppo-entropy-coef", type=float, default=0.005)
    parser.add_argument("--ppo-kl-coef", type=float, default=0.10)
    parser.add_argument("--ppo-target-kl", type=float, default=0.15)
    parser.add_argument("--ppo-adaptive-kl", action=argparse.BooleanOptionalAction, default=True)
    # Outputs
    parser.add_argument("--out-random", default="/tmp/rcsp_random.pt")
    parser.add_argument("--out-bc", default="/tmp/rcsp_bc.pt")
    parser.add_argument("--out-rest", default="/tmp/rcsp_rest_em.pt")
    parser.add_argument("--out-ppo", default="/tmp/rcsp_ppo.pt")
    parser.add_argument("--report", default="/tmp/rcsp_pipeline_report.json")
    args = parser.parse_args(argv)

    t_start = time.perf_counter()
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()] or [int(args.seed)]
    multi_seed = len(seeds) > 1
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
    print(
        f"[DATA] Loaded {len(records)} Clean Static Core 3★ candidate records across {len(train_stages)} stages | seeds={seeds}",
        flush=True,
    )

    repo = StageRepository()
    eng = LoadoutSimilarityEngine.from_artifacts()
    stage_cache: dict[str, object] = {}
    env_cache: dict[str, tuple[object, object, list[object]]] = {}

    base_cfg = V2Config(
        updates=args.ppo_updates,
        envs=args.ppo_envs,
        steps_per_env=args.ppo_steps_per_env,
        epochs=3,
        minibatch=args.minibatch,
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
        seed=seeds[0],
        event_mode=True,
        shaping=True,
        tile_aware=True,
    )

    # 1) Replay human records ONCE and keep ONLY verified 3★ trajectories (invalid_deploys == 0)
    t_rep = time.perf_counter()
    bc_samples: list[object] = []
    bc_samples_by_rec: dict[str, list[object]] = {}
    verified_records: list[dict[str, object]] = []
    status_counts: dict[str, int] = {}
    fail_diags: list[dict[str, object]] = []
    for i, rec in enumerate(records, 1):
        samples, info = replay_record_to_bc_samples(
            rec, repo, eng, stage_cache=stage_cache, env_cache=env_cache, cfg=base_cfg
        )
        st = info["status"]
        status_counts[st] = status_counts.get(st, 0) + 1
        if samples:
            rid = str(rec["record_id"])
            bc_samples_by_rec[rid] = samples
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

    eval_specs: list[tuple[str, str, str, list[str], int, int]] = []
    if args.eval_a_records and args.eval_a_ledger:
        eval_specs.append(("eval_a_main00_01_07", args.eval_a_records, args.eval_a_ledger, [], 1, 24))
    if args.eval_b_records and args.eval_b_ledger:
        eval_b_excl = [s.strip() for s in args.eval_b_exclude.split(",") if s.strip()]
        eval_specs.append(("eval_b_unseen_prologue", args.eval_b_records, args.eval_b_ledger, eval_b_excl, 3, 4))
    if args.eval_c_records and args.eval_c_ledger:
        eval_specs.append((args.eval_c_name, args.eval_c_records, args.eval_c_ledger, [], 1, 24))

    out_dir = Path(args.report).parent
    per_seed_entries: list[dict[str, object]] = []

    for seed_i, seed in enumerate(seeds, 1):
        print(f"\n================ SEED {seed} ({seed_i}/{len(seeds)}) ================", flush=True)
        torch.manual_seed(seed)
        random.seed(seed)
        cfg = V2Config(
            updates=args.ppo_updates,
            envs=args.ppo_envs,
            steps_per_env=args.ppo_steps_per_env,
            epochs=3,
            minibatch=args.minibatch,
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
            seed=seed,
            event_mode=True,
            shaping=True,
            tile_aware=True,
        )

        # Save seeded random init first for paired evaluation
        out_random = Path(args.out_random)
        out_bc = Path(args.out_bc)
        out_rest = Path(args.out_rest)
        out_ppo = Path(args.out_ppo)
        model = TacticalTransformer(TransformerConfig.from_preset(args.preset)).to(device)
        model.save_checkpoint(out_random, extra={"stage": "random_init", "train_stages": [], "seed": seed})
        if multi_seed:
            model.save_checkpoint(
                _seeded_ckpt_path(args.out_random, seed, True),
                extra={"stage": "random_init", "train_stages": [], "seed": seed},
            )

        # Stage 1: BC with stage-level val split & early stopping
        t_bc = time.perf_counter()
        bc_train, bc_val, bc_val_stages = _split_bc_samples(
            verified_records, bc_samples_by_rec, val_frac=args.bc_val_frac, seed=seed
        )
        print(
            f"[BC] seed={seed} train_samples={len(bc_train)} val_samples={len(bc_val)} val_stages={bc_val_stages}",
            flush=True,
        )
        bc_hist = train_supervised(
            model,
            bc_train,
            epochs=args.bc_epochs,
            lr=args.bc_lr,
            minibatch=cfg.minibatch,
            val_samples=bc_val,
            early_stop_patience=args.bc_patience,
            device=device,
            seed=seed,
            log_prefix=f"BC-s{seed}",
        )
        bc_best_epoch = int(bc_hist[-1].get("best_epoch", len(bc_hist))) if bc_hist else 0
        bc_extra = {
            "stage": "bc",
            "seed": seed,
            "train_stages": train_stages,
            "verified_records": len(verified_records),
            "bc_best_epoch": bc_best_epoch,
            "bc_val_stages": bc_val_stages,
        }
        model.save_checkpoint(out_bc, extra=bc_extra)
        if multi_seed:
            model.save_checkpoint(_seeded_ckpt_path(args.out_bc, seed, True), extra=bc_extra)
        bc_anchor = copy.deepcopy(model).eval()
        print(f"[BC] Saved {out_bc} best_ep={bc_best_epoch}/{len(bc_hist)} ({time.perf_counter() - t_bc:.1f}s)", flush=True)

        # Stage 2: ReST-EM (all verified human BC samples seed elite_buffer)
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
            seed=seed,
        )
        rest_extra = {"stage": "rest_em", "seed": seed, "train_stages": train_stages, "verified_records": len(verified_records)}
        model.save_checkpoint(out_rest, extra=rest_extra)
        if multi_seed:
            model.save_checkpoint(_seeded_ckpt_path(args.out_rest, seed, True), extra=rest_extra)
        rest_anchor = copy.deepcopy(model).eval()
        print(f"[ReST-EM] Saved {out_rest} ({time.perf_counter() - t_rest:.1f}s)", flush=True)

        # Stage 3: Critic warmup + KL-stabilized PPO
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
            critic_warmup_updates=args.ppo_critic_warmup,
            target_kl=args.ppo_target_kl,
            adaptive_kl=bool(args.ppo_adaptive_kl),
            device=device,
        )
        ppo_extra = {
            "stage": "ppo",
            "seed": seed,
            "train_stages": train_stages,
            "verified_records": len(verified_records),
            "critic_warmup_updates": args.ppo_critic_warmup,
            "target_kl": args.ppo_target_kl,
            "adaptive_kl": bool(args.ppo_adaptive_kl),
        }
        model.save_checkpoint(out_ppo, extra=ppo_extra)
        if multi_seed:
            model.save_checkpoint(_seeded_ckpt_path(args.out_ppo, seed, True), extra=ppo_extra)
        print(f"[PPO] Saved {out_ppo} ({time.perf_counter() - t_ppo:.1f}s)", flush=True)

        checkpoints = {
            "random": str(out_random),
            "bc": str(out_bc),
            "rest_em": str(out_rest),
            "ppo": str(out_ppo),
        }
        eval_results: dict[str, dict[str, object]] = {}
        if eval_specs:
            from tools.benchmark_tile_policy import run as run_benchmark

            for eval_name, rec_p, led_p, excl, min_sq, max_sq in eval_specs:
                eval_results[eval_name] = {}
                for stage_name, ckpt_p in checkpoints.items():
                    suffix = f"_seed{seed}" if multi_seed else ""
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
                        out_path=out_dir / f"{eval_name}_{stage_name}{suffix}.json",
                    )
                    eval_results[eval_name][stage_name] = {
                        "human_audit": rep["human_audit"],
                        "policy": rep["policy"],
                        "paired_vs_human_audit": rep["paired_vs_human_audit"],
                        "records_evaluated": rep["records_evaluated"],
                        "completed_episodes": rep["completed_episodes"],
                    }
                print(f"\n=== {eval_name} (seed {seed}) ===", flush=True)
                print(f"{'stage':<10} {'n':>4} {'clear':>7} {'3*':>7} {'leaks':>7} {'inv':>5} {'dec':>6}", flush=True)
                for stage_name in ("random", "bc", "rest_em", "ppo"):
                    pol = eval_results[eval_name][stage_name]["policy"]
                    print(
                        f"{stage_name:<10} {pol['count']:>4d} {pol['clear_recall']:>7.3f} {pol['star3_recall']:>7.3f} "
                        f"{pol['avg_leaks']:>7.3f} {pol['invalid_deploys']:>5d} {pol['avg_decisions']:>6.1f}",
                        flush=True,
                    )

        per_seed_entries.append(
            {
                "seed": seed,
                "bc_val_stages": bc_val_stages,
                "bc_best_epoch": bc_best_epoch,
                "bc_epochs_run": len(bc_hist),
                "bc_history": bc_hist,
                "rest_em_rounds": rest_logs,
                "ppo_history": ppo_logs,
                "checkpoints": checkpoints,
                "evaluations": eval_results,
            }
        )

    # Aggregate mean +/- std across seeds
    aggregate: dict[str, dict[str, dict[str, object]]] = {}
    for eval_name, *_rest in eval_specs:
        aggregate[eval_name] = {}
        print(f"\n=== AGGREGATE {eval_name} (seeds={seeds}) ===", flush=True)
        print(f"{'stage':<10} {'n':>4} {'clear (mean±std)':>19} {'3* (mean±std)':>19} {'leaks (mean±std)':>19} {'inv':>5}", flush=True)
        for stage_name in ("random", "bc", "rest_em", "ppo"):
            pols = [e["evaluations"][eval_name][stage_name]["policy"] for e in per_seed_entries]
            clear_ms = _mean_std([float(p["clear_recall"]) for p in pols])
            s3_ms = _mean_std([float(p["star3_recall"]) for p in pols])
            leak_ms = _mean_std([float(p["avg_leaks"]) for p in pols])
            inv_sum = sum(int(p["invalid_deploys"]) for p in pols)
            aggregate[eval_name][stage_name] = {
                "count": int(pols[0]["count"]),
                "clear_recall": clear_ms,
                "star3_recall": s3_ms,
                "avg_leaks": leak_ms,
                "invalid_deploys_total": inv_sum,
            }
            print(
                f"{stage_name:<10} {int(pols[0]['count']):>4d} "
                f"{clear_ms['mean']:>8.3f} ± {clear_ms['std']:<8.3f} "
                f"{s3_ms['mean']:>8.3f} ± {s3_ms['std']:<8.3f} "
                f"{leak_ms['mean']:>8.3f} ± {leak_ms['std']:<8.3f} "
                f"{inv_sum:>5d}",
                flush=True,
            )

    last = per_seed_entries[-1]
    report = {
        "preset": args.preset,
        "device": str(device),
        "seeds": seeds,
        "exclude_stages": exclude,
        "train_stages": train_stages,
        "candidate_records": len(records),
        "verified_bc_records": len(verified_records),
        "bc_samples": len(bc_samples),
        "replay_status_counts": status_counts,
        "hyperparams": {
            "minibatch": args.minibatch,
            "bc_epochs": args.bc_epochs,
            "bc_lr": args.bc_lr,
            "bc_val_frac": args.bc_val_frac,
            "bc_patience": args.bc_patience,
            "rest_rounds": args.rest_rounds,
            "rest_episodes_per_round": args.rest_episodes_per_round,
            "rest_rollouts_per_ep": args.rest_rollouts_per_ep,
            "rest_epochs": args.rest_epochs,
            "rest_lr": args.rest_lr,
            "rest_kl_coef": args.rest_kl_coef,
            "ppo_critic_warmup": args.ppo_critic_warmup,
            "ppo_updates": args.ppo_updates,
            "ppo_envs": args.ppo_envs,
            "ppo_lr": args.ppo_lr,
            "ppo_clip": args.ppo_clip,
            "ppo_entropy_coef": args.ppo_entropy_coef,
            "ppo_kl_coef": args.ppo_kl_coef,
            "ppo_target_kl": args.ppo_target_kl,
            "ppo_adaptive_kl": bool(args.ppo_adaptive_kl),
        },
        "bc_history": last["bc_history"],
        "rest_em_rounds": last["rest_em_rounds"],
        "ppo_history": last["ppo_history"],
        "checkpoints": last["checkpoints"],
        "evaluations": last["evaluations"],
        "per_seed": per_seed_entries,
        "aggregate": aggregate,
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
    }
    Path(args.report).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Total elapsed {report['elapsed_sec']}s -> {args.report}", flush=True)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
