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
    SquadDiversifier,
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


def _best_ckpt_path(path: Path) -> Path:
    return path.with_name(f"{path.stem}_best{path.suffix}")


def _eval_rank(ev_policies: dict[str, dict[str, object]], eval_c_name: str) -> float:
    a = ev_policies.get("eval_a_main00_01_07") or {}
    b = ev_policies.get("eval_b_unseen_prologue") or {}
    c = ev_policies.get(eval_c_name)
    if c is None:
        return (
            float(a.get("star3_recall", 0.0))
            + 0.5 * float(a.get("clear_recall", 0.0))
            - 0.05 * float(a.get("avg_leaks", 0.0))
        )
    return (
        0.50 * float(c.get("star3_recall", 0.0))
        + 0.30 * float(c.get("clear_recall", 0.0))
        + 0.12 * float(b.get("star3_recall", 0.0))
        + 0.08 * float(a.get("star3_recall", 0.0))
        - 0.02 * float(c.get("avg_leaks", 0.0))
    )


def _eval_model_all_splits(
    model: TacticalTransformer,
    eval_specs: Sequence[tuple[str, str, str, list[str], int, int]],
    *,
    repo: StageRepository,
    eng: LoadoutSimilarityEngine,
    stage_cache: dict[str, object],
    level_json_cache: dict[str, dict[str, object] | None],
    eval_env_cache: dict[tuple[str, str], tuple[object, object]],
    args: argparse.Namespace,
) -> dict[str, dict[str, object]]:
    from tools.benchmark_tile_policy import run as run_benchmark

    out: dict[str, dict[str, object]] = {}
    for eval_name, rec_p, led_p, excl, min_sq, max_sq in eval_specs:
        rep = run_benchmark(
            records_path=Path(rec_p),
            ledger_path=Path(led_p),
            limit=0,
            seed=args.eval_seed,
            checkpoint=None,
            exclude_stages=excl,
            min_squad_size=min_sq,
            max_squad_size=max_sq,
            dt=args.dt,
            ticks_per_step=1,
            max_ticks=args.max_ticks,
            max_steps=200,
            max_units=args.max_units,
            preset=args.preset,
            out_path=None,
            model=model,
            repo=repo,
            eng=eng,
            stage_cache=stage_cache,
            level_json_cache=level_json_cache,
            env_cache=eval_env_cache,
            quiet=True,
        )
        out[eval_name] = {
            "human_audit": rep["human_audit"],
            "policy": rep["policy"],
            "paired_vs_human_audit": rep["paired_vs_human_audit"],
            "records_evaluated": rep["records_evaluated"],
            "completed_episodes": rep["completed_episodes"],
        }
    return out


def _fmt_eval_line(label: str, ev_policies: dict[str, dict[str, object]], eval_c_name: str) -> str:
    parts = [f"[{label}]"]
    for key, tag in (
        ("eval_a_main00_01_07", "A"),
        ("eval_b_unseen_prologue", "B"),
        (eval_c_name, "C"),
    ):
        pol = ev_policies.get(key)
        if pol is not None:
            parts.append(
                f"{tag}: clr={pol['clear_recall']:.3f} 3*={pol['star3_recall']:.3f} lk={pol['avg_leaks']:.2f}"
            )
    return " | ".join(parts)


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
    parser.add_argument("--bc-weight-decay", type=float, default=1e-4)
    parser.add_argument("--bc-val-frac", type=float, default=0.10)
    parser.add_argument("--bc-patience", type=int, default=4)
    parser.add_argument("--bc-only", action="store_true")
    parser.add_argument("--verified-ids-file", default="")
    parser.add_argument("--init-bc-checkpoint", default="")
    parser.add_argument("--resume-ppo-checkpoint", default="")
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
    parser.add_argument("--ppo-anchor-refresh-every", type=int, default=0)
    parser.add_argument("--ppo-eval-every", type=int, default=0)
    parser.add_argument(
        "--ab-compare-no-rest",
        action="store_true",
        help="run paired BC->PPO (no ReST-EM) vs BC->ReST-EM->PPO from identical BC weights",
    )
    parser.add_argument(
        "--skip-rest-em",
        action="store_true",
        help="skip Stage 2 ReST-EM and run BC -> Critic Warmup -> KL-PPO directly",
    )
    parser.add_argument("--ppo-diversify-prob", type=float, default=0.0)
    parser.add_argument("--ppo-overused-threshold", type=float, default=0.12)
    parser.add_argument("--ppo-max-swaps", type=int, default=2)
    parser.add_argument("--ppo-star3-bonus", type=float, default=0.0)
    parser.add_argument("--ppo-leak-penalty", type=float, default=0.0)
    parser.add_argument("--ppo-lr-end-ratio", type=float, default=1.0)
    parser.add_argument("--ppo-entropy-end-coef", type=float, default=-1.0)
    parser.add_argument("--ppo-total-updates", type=int, default=0)
    parser.add_argument("--ppo-save-every", type=int, default=0)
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
    level_json_cache: dict[str, dict[str, object] | None] = {}
    eval_env_cache: dict[tuple[str, str], tuple[object, object]] = {}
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
    #    When resuming from an existing BC/PPO checkpoint with a saved verified-ID list, skip replay.
    bc_samples: list[object] = []
    bc_samples_by_rec: dict[str, list[object]] = {}
    verified_records: list[dict[str, object]] = []
    status_counts: dict[str, int] = {}
    skip_replay = bool(
        (not args.bc_only)
        and (args.init_bc_checkpoint or args.resume_ppo_checkpoint)
        and args.verified_ids_file
        and Path(args.verified_ids_file).exists()
    )
    if skip_replay:
        wanted_ids = set(json.loads(Path(args.verified_ids_file).read_text(encoding="utf-8")))
        verified_records = [r for r in records if str(r.get("record_id") or "") in wanted_ids]
        status_counts = {"loaded_cached_ids": len(verified_records)}
        print(f"[REPLAY] Skipped (loaded {len(verified_records)} verified IDs from {args.verified_ids_file})", flush=True)
    else:
        t_rep = time.perf_counter()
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
        if args.verified_ids_file:
            Path(args.verified_ids_file).parent.mkdir(parents=True, exist_ok=True)
            Path(args.verified_ids_file).write_text(
                json.dumps([str(r["record_id"]) for r in verified_records]), encoding="utf-8"
            )
    if len(verified_records) < 15:
        raise RuntimeError(f"Too few verified 3★ BC trajectories ({len(verified_records)} < 15); statuses={status_counts}")

    squad_diversifier: SquadDiversifier | None = None
    overused_ops_list: list[str] = []
    if args.ppo_diversify_prob > 0.0:
        squad_diversifier = SquadDiversifier(
            verified_records,
            eng,
            overused_threshold=args.ppo_overused_threshold,
            max_swaps=args.ppo_max_swaps,
        )
        overused_ops_list = sorted(squad_diversifier.overused_ops)
        top_preview = ", ".join(
            f"{cid}:{squad_diversifier.op_frequencies[cid]:.1%}"
            for cid in list(squad_diversifier.op_frequencies)[:10]
        )
        print(
            f"[DIVERSIFY] prob={args.ppo_diversify_prob:.2f} | overused>={args.ppo_overused_threshold:.0%}: "
            f"{len(overused_ops_list)} banned ops | top10=[{top_preview}]",
            flush=True,
        )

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
            star3_bonus=args.ppo_star3_bonus,
            leak_terminal_penalty=args.ppo_leak_penalty,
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

        out_random = Path(args.out_random)
        out_bc = Path(args.out_bc)
        out_rest = Path(args.out_rest)
        out_ppo = Path(args.out_ppo)

        resume_mode = bool((not args.bc_only) and (args.init_bc_checkpoint or args.resume_ppo_checkpoint))
        bc_val_stages: list[str] = []
        bc_best_epoch = 0
        bc_hist: list[dict[str, float]] = []
        if resume_mode:
            bc_src = Path(args.init_bc_checkpoint) if args.init_bc_checkpoint else out_bc
            bc_loaded, bc_meta = TacticalTransformer.load_checkpoint(bc_src)
            bc_anchor = bc_loaded.to(device).eval()
            bc_best_epoch = int(bc_meta.get("bc_best_epoch", 0))
            bc_val_stages = list(bc_meta.get("bc_val_stages") or [])
            model = copy.deepcopy(bc_anchor).to(device)
            if not out_random.exists():
                TacticalTransformer(TransformerConfig.from_preset(args.preset)).to(device).save_checkpoint(
                    out_random, extra={"stage": "random_init", "train_stages": [], "seed": seed}
                )
            print(f"[BC] Loaded anchor from {bc_src} (best_ep={bc_best_epoch})", flush=True)
        else:
            # Save seeded random init first for paired evaluation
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
                weight_decay=args.bc_weight_decay,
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

        if args.bc_only:
            ev_bc_only: dict[str, dict[str, object]] = {}
            if eval_specs:
                rand_ckpt, _ = TacticalTransformer.load_checkpoint(out_random)
                rand_ckpt = rand_ckpt.to(device).eval()
                ev_r = _eval_model_all_splits(
                    rand_ckpt, eval_specs, repo=repo, eng=eng, stage_cache=stage_cache,
                    level_json_cache=level_json_cache, eval_env_cache=eval_env_cache, args=args,
                )
                ev_b = _eval_model_all_splits(
                    model, eval_specs, repo=repo, eng=eng, stage_cache=stage_cache,
                    level_json_cache=level_json_cache, eval_env_cache=eval_env_cache, args=args,
                )
                print(_fmt_eval_line("random", {k: v["policy"] for k, v in ev_r.items()}, args.eval_c_name), flush=True)
                print(_fmt_eval_line("bc@0", {k: v["policy"] for k, v in ev_b.items()}, args.eval_c_name), flush=True)
                for ename, *_ in eval_specs:
                    ev_bc_only[ename] = {"random": ev_r[ename], "bc": ev_b[ename]}
            report_bc = {
                "preset": args.preset,
                "device": str(device),
                "seed": seed,
                "train_stages": train_stages,
                "exclude_stages": exclude,
                "candidate_records": len(records),
                "verified_bc_records": len(verified_records),
                "bc_samples": len(bc_samples),
                "replay_status_counts": status_counts,
                "bc_val_stages": bc_val_stages,
                "bc_best_epoch": bc_best_epoch,
                "bc_history": bc_hist,
                "evaluations": ev_bc_only,
                "elapsed_sec": round(time.perf_counter() - t_start, 1),
            }
            Path(args.report).write_text(json.dumps(report_bc, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"[BC-ONLY DONE] {report_bc['elapsed_sec']}s -> {args.report}", flush=True)
            return 0

        def _make_eval_callback(
            arm_label: str,
            curve: list[dict[str, object]],
            best_ckpt_path: Path,
            best_tracker: dict[str, object],
        ):
            def _cb(upd: int, cur_model: TacticalTransformer) -> dict[str, object]:
                ev_full = _eval_model_all_splits(
                    cur_model,
                    eval_specs,
                    repo=repo,
                    eng=eng,
                    stage_cache=stage_cache,
                    level_json_cache=level_json_cache,
                    eval_env_cache=eval_env_cache,
                    args=args,
                )
                ev_pol = {k: v["policy"] for k, v in ev_full.items()}
                rank = _eval_rank(ev_pol, args.eval_c_name)
                is_best = rank > best_tracker["rank"]
                if is_best:
                    best_tracker["rank"] = rank
                    best_tracker["update"] = upd
                    best_tracker["eval"] = ev_pol
                    cur_model.save_checkpoint(
                        best_ckpt_path,
                        extra={"stage": f"{arm_label}_best", "seed": seed, "update": upd, "eval": ev_pol},
                    )
                curve.append({"update": upd, "eval": ev_pol, "is_best": is_best})
                star = " *" if is_best else ""
                print(_fmt_eval_line(f"{arm_label}@{upd:3d}{star}", ev_pol, args.eval_c_name), flush=True)
                return ev_pol

            return _cb

        ab_long_ppo: dict[str, object] | None = None
        if args.ab_compare_no_rest:
            # Evaluate shared random init & BC once for both paired arms.
            rand_ckpt, _ = TacticalTransformer.load_checkpoint(out_random)
            rand_ckpt = rand_ckpt.to(device).eval()
            ev_random_full = _eval_model_all_splits(
                rand_ckpt, eval_specs, repo=repo, eng=eng, stage_cache=stage_cache,
                level_json_cache=level_json_cache, eval_env_cache=eval_env_cache, args=args,
            )
            ev_bc_full = _eval_model_all_splits(
                model, eval_specs, repo=repo, eng=eng, stage_cache=stage_cache,
                level_json_cache=level_json_cache, eval_env_cache=eval_env_cache, args=args,
            )
            ev_bc_pol = {k: v["policy"] for k, v in ev_bc_full.items()}
            print(_fmt_eval_line("random", {k: v["policy"] for k, v in ev_random_full.items()}, args.eval_c_name), flush=True)
            print(_fmt_eval_line("bc@0", ev_bc_pol, args.eval_c_name), flush=True)

            # Arm 1: BC -> Critic Warmup -> Long KL-PPO (skip ReST-EM)
            t_arm1 = time.perf_counter()
            bc_ppo_model = copy.deepcopy(model).to(device)
            bc_ppo_anchor = copy.deepcopy(model).to(device).eval()
            arm1_curve: list[dict[str, object]] = [{"update": 0, "eval": ev_bc_pol, "is_best": True}]
            arm1_best: dict[str, object] = {"rank": _eval_rank(ev_bc_pol, args.eval_c_name), "update": 0, "eval": ev_bc_pol}
            out_bc_ppo = out_ppo.with_name(f"{out_ppo.stem}_bc_ppo{out_ppo.suffix}")
            out_bc_ppo_best = _best_ckpt_path(out_bc_ppo)
            bc_ppo_model.save_checkpoint(out_bc_ppo_best, extra={"stage": "bc_to_ppo_best", "seed": seed, "update": 0})
            arm1_cb = _make_eval_callback("BC->PPO", arm1_curve, out_bc_ppo_best, arm1_best) if (eval_specs and args.ppo_eval_every > 0) else None
            arm1_logs = run_kl_ppo(
                bc_ppo_model,
                bc_ppo_anchor,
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
                anchor_refresh_every=args.ppo_anchor_refresh_every,
                eval_every=args.ppo_eval_every,
                eval_callback=arm1_cb,
                squad_diversifier=squad_diversifier,
                diversify_prob=args.ppo_diversify_prob,
                log_prefix="BC->PPO",
                device=device,
            )
            bc_ppo_model.save_checkpoint(out_bc_ppo, extra={"stage": "bc_to_ppo", "seed": seed, "updates": args.ppo_updates})
            arm1_elapsed = round(time.perf_counter() - t_arm1, 1)
            print(f"[BC->PPO] Saved {out_bc_ppo} & {out_bc_ppo_best} ({arm1_elapsed}s)", flush=True)

            # Arm 2: BC -> ReST-EM -> Critic Warmup -> Long KL-PPO (from exact same BC weights)
            t_rest = time.perf_counter()
            rest_model = copy.deepcopy(model).to(device)
            rest_logs = run_rest_em(
                rest_model,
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
            rest_model.save_checkpoint(out_rest, extra=rest_extra)
            if multi_seed:
                rest_model.save_checkpoint(_seeded_ckpt_path(args.out_rest, seed, True), extra=rest_extra)
            print(f"[ReST-EM] Saved {out_rest} ({time.perf_counter() - t_rest:.1f}s)", flush=True)

            ev_rest_full = _eval_model_all_splits(
                rest_model, eval_specs, repo=repo, eng=eng, stage_cache=stage_cache,
                level_json_cache=level_json_cache, eval_env_cache=eval_env_cache, args=args,
            )
            ev_rest_pol = {k: v["policy"] for k, v in ev_rest_full.items()}
            print(_fmt_eval_line("ReST@0", ev_rest_pol, args.eval_c_name), flush=True)

            t_ppo = time.perf_counter()
            rest_anchor = copy.deepcopy(rest_model).to(device).eval()
            arm2_curve: list[dict[str, object]] = [{"update": 0, "eval": ev_rest_pol, "is_best": True}]
            arm2_best: dict[str, object] = {"rank": _eval_rank(ev_rest_pol, args.eval_c_name), "update": 0, "eval": ev_rest_pol}
            out_ppo_best = _best_ckpt_path(out_ppo)
            rest_model.save_checkpoint(out_ppo_best, extra={"stage": "bc_rest_to_ppo_best", "seed": seed, "update": 0})
            arm2_cb = _make_eval_callback("ReST->PPO", arm2_curve, out_ppo_best, arm2_best) if (eval_specs and args.ppo_eval_every > 0) else None
            ppo_logs = run_kl_ppo(
                rest_model,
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
                anchor_refresh_every=args.ppo_anchor_refresh_every,
                eval_every=args.ppo_eval_every,
                eval_callback=arm2_cb,
                squad_diversifier=squad_diversifier,
                diversify_prob=args.ppo_diversify_prob,
                log_prefix="ReST->PPO",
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
                "anchor_refresh_every": args.ppo_anchor_refresh_every,
            }
            rest_model.save_checkpoint(out_ppo, extra=ppo_extra)
            if multi_seed:
                rest_model.save_checkpoint(_seeded_ckpt_path(args.out_ppo, seed, True), extra=ppo_extra)
            arm2_elapsed = round(time.perf_counter() - t_ppo, 1)
            print(f"[ReST->PPO] Saved {out_ppo} & {out_ppo_best} ({arm2_elapsed}s)", flush=True)

            # Print side-by-side learning curve table
            print("\n=== A/B LONG KL-PPO LEARNING CURVE ===", flush=True)
            print(f"{'upd':>4} | {'BC->PPO A 3*':>12} {'B 3*':>6} {'C clr/3*/lk':>16} | {'ReST->PPO A 3*':>14} {'B 3*':>6} {'C clr/3*/lk':>16}", flush=True)
            a1_map = {int(x["update"]): x["eval"] for x in arm1_curve}
            a2_map = {int(x["update"]): x["eval"] for x in arm2_curve}
            for u in sorted(set(a1_map) | set(a2_map)):
                def _cell(mp, k):
                    e = mp.get(u) or {}
                    pa = e.get("eval_a_main00_01_07") or {}
                    pb = e.get("eval_b_unseen_prologue") or {}
                    pc = e.get(args.eval_c_name) or {}
                    if not e:
                        return "   -    ", "  -  ", "      -       "
                    return (
                        f"{pa.get('star3_recall', 0.0):.3f}",
                        f"{pb.get('star3_recall', 0.0):.3f}",
                        f"{pc.get('clear_recall', 0.0):.3f}/{pc.get('star3_recall', 0.0):.3f}/{pc.get('avg_leaks', 0.0):.2f}",
                    )
                a1a, a1b, a1c = _cell(a1_map, u)
                a2a, a2b, a2c = _cell(a2_map, u)
                print(f"{u:4d} | {a1a:>12} {a1b:>6} {a1c:>16} | {a2a:>14} {a2b:>6} {a2c:>16}", flush=True)

            ab_long_ppo = {
                "seed": seed,
                "eval_c_name": args.eval_c_name,
                "random": {k: v["policy"] for k, v in ev_random_full.items()},
                "bc": ev_bc_pol,
                "rest_em": ev_rest_pol,
                "bc_to_ppo": {
                    "elapsed_sec": arm1_elapsed,
                    "curve": arm1_curve,
                    "best_update": arm1_best["update"],
                    "best_eval": arm1_best["eval"],
                    "final_eval": arm1_curve[-1]["eval"],
                    "ppo_history": arm1_logs,
                    "checkpoint": str(out_bc_ppo),
                    "best_checkpoint": str(out_bc_ppo_best),
                },
                "bc_rest_to_ppo": {
                    "elapsed_sec": arm2_elapsed,
                    "curve": arm2_curve,
                    "best_update": arm2_best["update"],
                    "best_eval": arm2_best["eval"],
                    "final_eval": arm2_curve[-1]["eval"],
                    "ppo_history": ppo_logs,
                    "checkpoint": str(out_ppo),
                    "best_checkpoint": str(out_ppo_best),
                },
            }
            checkpoints = {
                "random": str(out_random),
                "bc": str(out_bc),
                "rest_em": str(out_rest),
                "ppo": str(out_ppo),
            }
            eval_results = {}
            ev_arm2_final = _eval_model_all_splits(
                rest_model, eval_specs, repo=repo, eng=eng, stage_cache=stage_cache,
                level_json_cache=level_json_cache, eval_env_cache=eval_env_cache, args=args,
            )
            for eval_name, *_rest in eval_specs:
                eval_results[eval_name] = {
                    "random": ev_random_full[eval_name],
                    "bc": ev_bc_full[eval_name],
                    "rest_em": ev_rest_full[eval_name],
                    "ppo": ev_arm2_final[eval_name],
                }
        elif args.skip_rest_em:
            rest_logs = []
            start_upd = 0
            prior_ppo_logs: list[dict[str, object]] = []
            prior_curve: list[dict[str, object]] = []
            ev_random_full: dict[str, dict[str, object]] = {}
            ev_bc_full: dict[str, dict[str, object]] = {}
            ev_bc_pol: dict[str, dict[str, object]] = {}
            out_ppo_best = _best_ckpt_path(out_ppo)
            ppo_best: dict[str, object] = {"rank": -999.0, "update": 0, "eval": {}}

            if args.resume_ppo_checkpoint and Path(args.resume_ppo_checkpoint).exists():
                res_m, res_meta = TacticalTransformer.load_checkpoint(Path(args.resume_ppo_checkpoint))
                model = res_m.to(device)
                start_upd = int(res_meta.get("last_update", 0))
                prior_curve = list(res_meta.get("curve") or [])
                prior_ppo_logs = list(res_meta.get("ppo_history") or [])
                ppo_best = {
                    "rank": float(res_meta.get("best_rank", -999.0)),
                    "update": int(res_meta.get("best_update", 0)),
                    "eval": dict(res_meta.get("best_eval") or {}),
                }
                ev_bc_pol = dict(res_meta.get("bc_eval") or {})
                print(
                    f"[PPO] Resuming from {args.resume_ppo_checkpoint} at upd {start_upd} -> {args.ppo_updates} "
                    f"(best_upd={ppo_best['update']}, rank={ppo_best['rank']:.4f})",
                    flush=True,
                )
            else:
                rand_ckpt, _ = TacticalTransformer.load_checkpoint(out_random)
                rand_ckpt = rand_ckpt.to(device).eval()
                ev_random_full = _eval_model_all_splits(
                    rand_ckpt, eval_specs, repo=repo, eng=eng, stage_cache=stage_cache,
                    level_json_cache=level_json_cache, eval_env_cache=eval_env_cache, args=args,
                )
                ev_bc_full = _eval_model_all_splits(
                    bc_anchor, eval_specs, repo=repo, eng=eng, stage_cache=stage_cache,
                    level_json_cache=level_json_cache, eval_env_cache=eval_env_cache, args=args,
                )
                ev_bc_pol = {k: v["policy"] for k, v in ev_bc_full.items()}
                print(_fmt_eval_line("random", {k: v["policy"] for k, v in ev_random_full.items()}, args.eval_c_name), flush=True)
                print(_fmt_eval_line("bc@0", ev_bc_pol, args.eval_c_name), flush=True)
                prior_curve = [{"update": 0, "eval": ev_bc_pol, "is_best": True}]
                ppo_best = {"rank": _eval_rank(ev_bc_pol, args.eval_c_name), "update": 0, "eval": ev_bc_pol}
                model.save_checkpoint(out_ppo_best, extra={"stage": "ppo_best", "seed": seed, "update": 0, "eval": ev_bc_pol})

            t_ppo = time.perf_counter()
            ppo_curve: list[dict[str, object]] = list(prior_curve)
            total_upds = int(args.ppo_total_updates or args.ppo_updates)
            ent_end = None if args.ppo_entropy_end_coef < 0.0 else float(args.ppo_entropy_end_coef)

            def _save_ppo_state(upd_now: int, cur_m: TacticalTransformer, cur_hist: list[dict[str, object]]) -> None:
                cur_m.save_checkpoint(
                    out_ppo,
                    extra={
                        "stage": "ppo",
                        "seed": seed,
                        "train_stages": train_stages,
                        "verified_records": len(verified_records),
                        "last_update": int(upd_now),
                        "total_updates": total_upds,
                        "best_rank": float(ppo_best["rank"]),
                        "best_update": int(ppo_best["update"]),
                        "best_eval": ppo_best["eval"],
                        "curve": ppo_curve,
                        "ppo_history": prior_ppo_logs + list(cur_hist),
                        "bc_eval": ev_bc_pol,
                    },
                )

            ppo_cb = _make_eval_callback("PPO", ppo_curve, out_ppo_best, ppo_best) if (eval_specs and args.ppo_eval_every > 0) else None
            new_ppo_logs = run_kl_ppo(
                model,
                bc_anchor,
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
                anchor_refresh_every=args.ppo_anchor_refresh_every,
                eval_every=args.ppo_eval_every,
                eval_callback=ppo_cb,
                squad_diversifier=squad_diversifier,
                diversify_prob=args.ppo_diversify_prob,
                lr_end_ratio=args.ppo_lr_end_ratio,
                entropy_end_coef=ent_end,
                start_update=start_upd,
                total_updates=total_upds,
                save_every=args.ppo_save_every,
                save_callback=_save_ppo_state,
                device=device,
            )
            ppo_logs = prior_ppo_logs + new_ppo_logs
            _save_ppo_state(args.ppo_updates, model, new_ppo_logs)
            if multi_seed:
                model.save_checkpoint(_seeded_ckpt_path(args.out_ppo, seed, True), extra={"stage": "ppo", "seed": seed, "last_update": args.ppo_updates})
                best_src, _ = TacticalTransformer.load_checkpoint(out_ppo_best)
                best_src.save_checkpoint(_seeded_ckpt_path(str(out_ppo_best), seed, True), extra={"stage": "ppo_best", "seed": seed, "update": ppo_best["update"]})
            print(f"[PPO] Saved {out_ppo} & {out_ppo_best} (best_upd={ppo_best['update']}, {time.perf_counter() - t_ppo:.1f}s)", flush=True)

            checkpoints = {
                "random": str(out_random),
                "bc": str(out_bc),
                "ppo": str(out_ppo),
                "ppo_best": str(out_ppo_best),
            }
            eval_results = {}
            ev_ppo_final = _eval_model_all_splits(
                model, eval_specs, repo=repo, eng=eng, stage_cache=stage_cache,
                level_json_cache=level_json_cache, eval_env_cache=eval_env_cache, args=args,
            )
            best_m, _ = TacticalTransformer.load_checkpoint(out_ppo_best)
            best_m = best_m.to(device).eval()
            ev_ppo_best = _eval_model_all_splits(
                best_m, eval_specs, repo=repo, eng=eng, stage_cache=stage_cache,
                level_json_cache=level_json_cache, eval_env_cache=eval_env_cache, args=args,
            )
            if not ev_random_full and out_random.exists():
                rand_ckpt, _ = TacticalTransformer.load_checkpoint(out_random)
                ev_random_full = _eval_model_all_splits(
                    rand_ckpt.to(device).eval(), eval_specs, repo=repo, eng=eng, stage_cache=stage_cache,
                    level_json_cache=level_json_cache, eval_env_cache=eval_env_cache, args=args,
                )
            if not ev_bc_full:
                ev_bc_full = _eval_model_all_splits(
                    bc_anchor, eval_specs, repo=repo, eng=eng, stage_cache=stage_cache,
                    level_json_cache=level_json_cache, eval_env_cache=eval_env_cache, args=args,
                )
            for eval_name, *_rest in eval_specs:
                eval_results[eval_name] = {
                    "random": ev_random_full[eval_name],
                    "bc": ev_bc_full[eval_name],
                    "ppo": ev_ppo_final[eval_name],
                    "ppo_best": ev_ppo_best[eval_name],
                }
            ab_long_ppo = {"curve": ppo_curve, "best_update": ppo_best["update"], "best_eval": ppo_best["eval"]}
        else:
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
            ppo_curve: list[dict[str, object]] = []
            ppo_best: dict[str, object] = {"rank": -999.0, "update": 0, "eval": {}}
            out_ppo_best = _best_ckpt_path(out_ppo)
            ppo_cb = _make_eval_callback("PPO", ppo_curve, out_ppo_best, ppo_best) if (eval_specs and args.ppo_eval_every > 0) else None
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
                anchor_refresh_every=args.ppo_anchor_refresh_every,
                eval_every=args.ppo_eval_every,
                eval_callback=ppo_cb,
                squad_diversifier=squad_diversifier,
                diversify_prob=args.ppo_diversify_prob,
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
                "anchor_refresh_every": args.ppo_anchor_refresh_every,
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
            eval_results = {}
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
                "ab_long_ppo": ab_long_ppo,
            }
        )

    # Aggregate mean +/- std across seeds
    aggregate: dict[str, dict[str, dict[str, object]]] = {}
    for eval_name, *_rest in eval_specs:
        aggregate[eval_name] = {}
        stage_order = [
            s for s in ("random", "bc", "rest_em", "ppo", "ppo_best")
            if all(s in e["evaluations"].get(eval_name, {}) for e in per_seed_entries)
        ]
        print(f"\n=== AGGREGATE {eval_name} (seeds={seeds}) ===", flush=True)
        print(f"{'stage':<10} {'n':>4} {'clear (mean±std)':>19} {'3* (mean±std)':>19} {'leaks (mean±std)':>19} {'inv':>5}", flush=True)
        for stage_name in stage_order:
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
            "ppo_anchor_refresh_every": args.ppo_anchor_refresh_every,
            "ppo_eval_every": args.ppo_eval_every,
            "ppo_steps_per_env": args.ppo_steps_per_env,
            "ppo_diversify_prob": args.ppo_diversify_prob,
            "ppo_overused_threshold": args.ppo_overused_threshold,
            "ppo_max_swaps": args.ppo_max_swaps,
            "skip_rest_em": bool(args.skip_rest_em),
            "ab_compare_no_rest": bool(args.ab_compare_no_rest),
        },
        "overused_ops": overused_ops_list,
        "bc_history": last["bc_history"],
        "rest_em_rounds": last["rest_em_rounds"],
        "ppo_history": last["ppo_history"],
        "checkpoints": last["checkpoints"],
        "evaluations": last["evaluations"],
        "ab_long_ppo": last["ab_long_ppo"],
        "per_seed": per_seed_entries,
        "aggregate": aggregate,
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
    }
    Path(args.report).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Total elapsed {report['elapsed_sec']}s -> {args.report}", flush=True)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
