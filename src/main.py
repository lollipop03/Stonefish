"""Stonefish CLI — lightweight Arknights tactical simulator, gamedata pipeline & RL Transformer."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from src.config import ARTIFACTS_DIR, CHECKPOINTS_DIR, FAST_SIM_SO, LOCK_FILE, SUPPORTED_SERVERS
from src.fast_sim import compile_fast_sim, is_fast_sim_available
from src.sync import load_lock, sync_gamedata
from src.vectorizer import build_artifacts, load_artifacts


def _cmd_info(_args: argparse.Namespace) -> int:
    lock = load_lock(LOCK_FILE) if LOCK_FILE.exists() else {}
    print("=== Stonefish RL Runtime ===")
    print(f"Lock repo   : {lock.get('repo', 'n/a')} ({lock.get('server', 'n/a')})")
    print(f"Lock commit : {str(lock.get('commit_sha', 'n/a'))[:12]}  ({lock.get('committed_at', '')})")
    try:
        _, meta = load_artifacts(ARTIFACTS_DIR)
        print(f"Artifacts   : {meta.operator_count} operators, {meta.loadout_count} loadouts, schema {meta.schema_version}")
    except FileNotFoundError:
        print("Artifacts   : missing (run `stonefish sync && stonefish build`)")
    print(f"C++ accel   : {'ready (' + str(FAST_SIM_SO.name) + ')' if is_fast_sim_available() else 'not built (run `stonefish build-accel`)'}")
    ckpts = sorted(CHECKPOINTS_DIR.glob("*.pt")) if CHECKPOINTS_DIR.exists() else []
    print(f"Checkpoints : {len(ckpts)} in {CHECKPOINTS_DIR}")
    for p in ckpts:
        print(f"  - {p.name} ({p.stat().st_size / 1024:.1f} KB)")
    return 0


def _cmd_sync(args: argparse.Namespace) -> int:
    res = sync_gamedata(
        update_lock=args.update_lock,
        check_only=args.check_only,
        force=args.force,
        server=args.server,
    )
    status = "updated" if res.updated else "up-to-date"
    print(f"Sync {status}: {res.current_sha[:12]} (downloaded={len(res.downloaded_files)}, skipped={len(res.skipped_files)})")
    return 0


def _cmd_build(_args: argparse.Namespace) -> int:
    _, meta = build_artifacts(artifacts_dir=ARTIFACTS_DIR)
    print(
        f"Built artifacts: server={meta.server} operators={meta.operator_count} "
        f"loadouts={meta.loadout_count} dims={meta.total_dimensions}"
    )
    return 0


def _cmd_build_accel(args: argparse.Namespace) -> int:
    out = compile_fast_sim(force=args.force)
    print(f"Compiled C++ fast simulator -> {out} ({out.stat().st_size / 1024:.1f} KB)")
    return 0


def _resolve_backend(req: str) -> str:
    if req == "auto":
        if is_fast_sim_available():
            return "cpp"
        try:
            compile_fast_sim()
            return "cpp"
        except Exception:
            return "python"
    if req == "cpp" and not is_fast_sim_available():
        compile_fast_sim()
    return req


def _cmd_stage_info(args: argparse.Namespace) -> int:
    from src.rl_env import load_prepared_stages, render_ascii_map

    prepared, _ = load_prepared_stages([args.stage], pool_size=6)
    ps = prepared[0]
    st = ps.stage
    print(f"{st.code} ({st.stage_id}) — {st.name}")
    print(
        f"Grid {st.tiles.rows}x{st.tiles.cols} | melee={st.tiles.melee_tiles} ranged={st.tiles.ranged_tiles} "
        f"limit={st.character_limit} lp={st.max_life_point} dp={st.initial_cost}/{st.max_cost}"
    )
    print(
        f"Enemies={st.enemies.total_enemies} (elite={st.enemies.elite_count}, boss={st.enemies.boss_count}, "
        f"air={st.enemies.aerial_count}, ranged={st.enemies.ranged_enemy_count}, "
        f"p90_def={st.enemies.p90_def:.0f}, p90_res={st.enemies.p90_res:.0f})"
    )
    print(render_ascii_map(st))
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    from src.rl_env import TacticalDeploymentEnv, load_prepared_stages
    from src.rl_model import MODEL_PRESETS, TacticalTransformer, TransformerConfig
    from src.rl_train import (
        PPOConfig,
        UpdateMetrics,
        evaluate_greedy_baseline,
        evaluate_policy,
        evaluate_random_baseline,
        format_eval_report,
        train_ppo,
    )

    backend = _resolve_backend(args.backend)
    stage_list = [s.strip() for s in args.stages.split(",") if s.strip()]
    prepared, pool = load_prepared_stages(
        stage_list,
        pool_size=args.pool_size,
        pool_seed=args.pool_seed,
        dt=args.dt,
        max_tiles=args.max_tiles,
    )
    env = TacticalDeploymentEnv(
        prepared,
        backend=backend,  # type: ignore[arg-type]
        max_deploy=args.max_deploy,
        step_shaping=args.step_shaping,
    )

    m_cfg = TransformerConfig.from_preset(
        args.preset,
        d_model=args.d_model,
        n_heads=args.heads,
        n_layers=args.layers,
        dim_ff=args.ff,
    )
    probe = TacticalTransformer(m_cfg)
    print(
        f"Model preset={args.preset} (d={m_cfg.d_model}, h={m_cfg.n_heads}, L={m_cfg.n_layers}, ff={m_cfg.dim_ff}) "
        f"params={probe.num_parameters:,} (~{probe.num_parameters * 4 / 1024:.1f} KB fp32)"
    )
    print(
        f"Env stages={[s.stage.code for s in prepared]} pool={len(pool)} "
        f"max_tiles={env.max_tiles} backend={backend} dt={args.dt}"
    )

    rand_sum = evaluate_random_baseline(env, trials_per_stage=6, seed=args.seed)
    greedy_sum = evaluate_greedy_baseline(env)
    print(format_eval_report(rand_sum))
    print(format_eval_report(greedy_sum))

    p_cfg = PPOConfig(
        updates=args.updates,
        episodes_per_update=args.episodes,
        ppo_epochs=args.ppo_epochs,
        minibatch_size=args.minibatch,
        lr=args.lr,
        ent_coef_start=args.ent_start,
        ent_coef_end=args.ent_end,
        seed=args.seed,
        threads=args.threads,
        checkpoint_dir=Path(args.ckpt_dir),
        run_name=args.name,
        log_every=args.log_every,
    )

    def _log(m: UpdateMetrics) -> None:
        ev_str = ""
        if m.eval_reward is not None:
            ev_str = f" | eval rew={m.eval_reward:+.3f} stars={m.eval_stars:.2f} clr={m.eval_clear_rate*100:.0f}%"
        print(
            f"[upd {m.update:03d}/{p_cfg.updates:03d} ep={m.total_episodes:04d}] "
            f"rew={m.mean_reward:+.3f} stars={m.mean_stars:.2f} clr={m.clear_rate*100:4.0f}% "
            f"kill={m.mean_kill_rate*100:4.0f}% u={m.mean_units:.1f} "
            f"pi={m.policy_loss:+.3f} vf={m.value_loss:.3f} ent={m.entropy:.2f} "
            f"{m.eps_per_sec:5.1f} ep/s rss={m.rss_mb:.0f}MB{ev_str}",
            flush=True,
        )

    resume = Path(args.resume) if args.resume else None
    best_model, _, best_path = train_ppo(env, m_cfg, p_cfg, resume_path=resume, on_update=_log)
    print(f"\nSaved best checkpoint -> {best_path} ({best_path.stat().st_size / 1024:.1f} KB)")

    final_ev = evaluate_policy(best_model, env, label="trained(best)")
    print(format_eval_report(final_ev, show_maps=args.show_maps, env=env))

    if args.verify_python and backend != "python":
        py_ev = evaluate_policy(best_model, env, verify_backend="python", label="trained(py-verify)")
        print(format_eval_report(py_ev, env=env))
    _ = MODEL_PRESETS
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    import torch
    from src.rl_env import TacticalDeploymentEnv, load_prepared_stages
    from src.rl_model import TacticalTransformer
    from src.rl_train import (
        evaluate_greedy_baseline,
        evaluate_policy,
        evaluate_random_baseline,
        format_eval_report,
    )

    torch.set_num_threads(max(1, int(args.threads)))
    backend = _resolve_backend(args.backend)
    stage_list = [s.strip() for s in args.stages.split(",") if s.strip()]
    prepared, _ = load_prepared_stages(
        stage_list,
        pool_size=args.pool_size,
        pool_seed=args.pool_seed,
        dt=args.dt,
        max_tiles=args.max_tiles,
    )
    env = TacticalDeploymentEnv(prepared, backend=backend, max_deploy=args.max_deploy)  # type: ignore[arg-type]

    model, extra = TacticalTransformer.load_checkpoint(Path(args.checkpoint))
    print(
        f"Loaded {args.checkpoint} | params={model.num_parameters:,} | "
        f"cfg=d{model.cfg.d_model}/h{model.cfg.n_heads}/L{model.cfg.n_layers} | meta={extra}"
    )
    if args.baselines:
        print(format_eval_report(evaluate_random_baseline(env, trials_per_stage=6, seed=0)))
        print(format_eval_report(evaluate_greedy_baseline(env)))
    ev = evaluate_policy(model, env, label="transformer")
    print(format_eval_report(ev, show_maps=args.show_maps, env=env))
    if args.verify_python and backend != "python":
        py_ev = evaluate_policy(model, env, verify_backend="python", label="transformer(py-verify)")
        print(format_eval_report(py_ev, env=env))
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    import numpy as np
    import torch
    from src.rl_env import TacticalDeploymentEnv, load_prepared_stages
    from src.rl_model import TacticalTransformer, TransformerConfig
    from src.rl_train import current_rss_mb, run_greedy_danger_episode

    torch.set_num_threads(max(1, int(args.threads)))
    prepared, _ = load_prepared_stages([args.stage], pool_size=args.pool_size, dt=args.dt)
    ps = prepared[0]

    # Use greedy placement as a realistic squad benchmark
    env_py = TacticalDeploymentEnv([ps], backend="python")
    greedy_out = run_greedy_danger_episode(env_py, 0)
    hints = greedy_out.placements
    packed = [
        (
            ps.tiles[t_i].row,
            ps.tiles[t_i].col,
            ps.templates[u_i],
            ps.base_range_flat[u_i][t_i][d_i],
            ps.skill_range_flat[u_i][t_i][d_i],
        )
        for u_i, t_i, d_i in env_py._chosen
    ]

    # Python battle_sim timing
    n_py = max(1, args.py_runs)
    t0 = time.perf_counter()
    for _ in range(n_py):
        py_o = env_py.evaluate_current(backend="python")
    py_ms = (time.perf_counter() - t0) * 1000.0 / n_py

    # C++ fast_sim timing
    cpp_ms = None
    cpp_o = None
    if is_fast_sim_available() or args.auto_build:
        try:
            compile_fast_sim()
            n_cpp = max(10, args.cpp_runs)
            t1 = time.perf_counter()
            for _ in range(n_cpp):
                cpp_o = ps.packed_sim.run_packed(packed)
            cpp_ms = (time.perf_counter() - t1) * 1000.0 / n_cpp
        except Exception as exc:
            print(f"C++ accel unavailable: {exc}")

    # Transformer inference timing
    m_cfg = TransformerConfig.from_preset(args.preset)
    model = TacticalTransformer(m_cfg)
    model.eval()
    obs = env_py.reset(0)
    n_fwd = 200
    t2 = time.perf_counter()
    for _ in range(n_fwd):
        model.act(obs, env_py.dir_features, deterministic=True)
    fwd_ms = (time.perf_counter() - t2) * 1000.0 / n_fwd

    print(f"=== Stonefish Benchmark ({ps.stage.code}, {len(hints)} deployed, dt={args.dt}) ===")
    print(f"Python battle_sim : {py_ms:7.2f} ms/ep  ({1000.0 / max(1e-6, py_ms):7.1f} ep/s)  stars={py_o.stars} kills={py_o.enemies_killed}/{py_o.total_enemies}")
    if cpp_ms is not None and cpp_o is not None:
        speedup = py_ms / max(1e-6, cpp_ms)
        print(f"C++17 fast_sim    : {cpp_ms:7.3f} ms/ep  ({1000.0 / max(1e-6, cpp_ms):7.1f} ep/s)  stars={cpp_o.stars} kills={cpp_o.enemies_killed}/{cpp_o.total_enemies}  ({speedup:.1f}x speedup)")
    print(f"Transformer ({args.preset:<5}): {fwd_ms:7.3f} ms/step ({model.num_parameters:,} params, ~{model.num_parameters * 4 / 1024:.1f} KB fp32)")
    print(f"Process RSS       : {current_rss_mb():.1f} MiB")
    _ = np
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stonefish",
        description="Lightweight Arknights tactical simulator, CLI, and minimal RL Transformer.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Show lockfile, artifacts, C++ accelerator, and checkpoints.")
    p_info.set_defaults(func=_cmd_info)

    p_sync = sub.add_parser("sync", help="Download pinned ArknightsGamedata JSON tables.")
    p_sync.add_argument("--update-lock", action="store_true", help="Update gamedata.lock.json to latest upstream HEAD.")
    p_sync.add_argument("--check-only", action="store_true", help="Check upstream commit without downloading.")
    p_sync.add_argument("--force", action="store_true", help="Re-download even when SHA-256 matches.")
    p_sync.add_argument("--server", choices=SUPPORTED_SERVERS, default=None, help="Target server folder.")
    p_sync.set_defaults(func=_cmd_sync)

    p_build = sub.add_parser("build", help="Parse cached gamedata JSON and rebuild operator/loadout artifacts.")
    p_build.set_defaults(func=_cmd_build)

    p_acc = sub.add_parser("build-accel", help="Compile C++17 fast rollout simulator (src/fast_sim.cpp).")
    p_acc.add_argument("--force", action="store_true", help="Force recompilation.")
    p_acc.set_defaults(func=_cmd_build_accel)

    p_st = sub.add_parser("stage-info", help="Inspect a stage (`synth:corridor`, `1-7`, etc.) and render ASCII map.")
    p_st.add_argument("stage", help="Stage query or synthetic stage name (e.g. synth:corridor, synth:boss, 0-1).")
    p_st.set_defaults(func=_cmd_stage_info)

    p_tr = sub.add_parser("train", help="Train the minimal TacticalTransformer with PPO.")
    p_tr.add_argument("--stages", default="synth:all", help="Comma-separated stages or `synth:all` (default: synth:all).")
    p_tr.add_argument("--preset", choices=("nano", "tiny", "small"), default="tiny", help="Model size preset.")
    p_tr.add_argument("--d-model", type=int, default=None, help="Override transformer width.")
    p_tr.add_argument("--heads", type=int, default=None, help="Override attention heads.")
    p_tr.add_argument("--layers", type=int, default=None, help="Override encoder layers.")
    p_tr.add_argument("--ff", type=int, default=None, help="Override FFN hidden width.")
    p_tr.add_argument("--pool-size", type=int, default=12, help="Candidate operator pool size.")
    p_tr.add_argument("--pool-seed", type=int, default=0, help="Operator pool selection seed (0=canonical).")
    p_tr.add_argument("--max-tiles", type=int, default=40, help="Max deployable tile tokens kept per stage.")
    p_tr.add_argument("--max-deploy", type=int, default=None, help="Optional cap on deployed operators per episode.")
    p_tr.add_argument("--updates", type=int, default=40, help="Number of PPO updates.")
    p_tr.add_argument("--episodes", type=int, default=36, help="Episodes collected per PPO update.")
    p_tr.add_argument("--ppo-epochs", type=int, default=4, help="Optimization epochs per update.")
    p_tr.add_argument("--minibatch", type=int, default=64, help="Minibatch size.")
    p_tr.add_argument("--lr", type=float, default=2.5e-3, help="Initial AdamW learning rate.")
    p_tr.add_argument("--ent-start", type=float, default=0.04, help="Initial entropy bonus coefficient.")
    p_tr.add_argument("--ent-end", type=float, default=0.005, help="Final entropy bonus coefficient.")
    p_tr.add_argument("--step-shaping", type=float, default=0.25, help="Danger-coverage step shaping weight.")
    p_tr.add_argument("--dt", type=float, default=0.25, help="Simulator tick size in seconds.")
    p_tr.add_argument("--backend", choices=("auto", "cpp", "python"), default="auto", help="Simulator backend.")
    p_tr.add_argument("--threads", type=int, default=2, help="PyTorch CPU thread count.")
    p_tr.add_argument("--seed", type=int, default=42, help="Random seed.")
    p_tr.add_argument("--name", default="tactical_tiny", help="Checkpoint / metric log run name.")
    p_tr.add_argument("--ckpt-dir", default=str(CHECKPOINTS_DIR), help="Checkpoint output directory.")
    p_tr.add_argument("--resume", default=None, help="Optional checkpoint `.pt` path to resume from.")
    p_tr.add_argument("--log-every", type=int, default=2, help="Print metrics every N updates.")
    p_tr.add_argument("--show-maps", action="store_true", help="Print ASCII deployment maps after training.")
    p_tr.add_argument("--verify-python", action="store_true", help="Cross-verify best policy in full Python battle_sim.")
    p_tr.set_defaults(func=_cmd_train)

    p_ev = sub.add_parser("eval", help="Evaluate a trained TacticalTransformer checkpoint.")
    p_ev.add_argument("checkpoint", help="Path to `.pt` checkpoint file.")
    p_ev.add_argument("--stages", default="synth:all", help="Comma-separated stages or `synth:all`.")
    p_ev.add_argument("--pool-size", type=int, default=12)
    p_ev.add_argument("--pool-seed", type=int, default=0)
    p_ev.add_argument("--max-tiles", type=int, default=40)
    p_ev.add_argument("--max-deploy", type=int, default=None)
    p_ev.add_argument("--dt", type=float, default=0.25)
    p_ev.add_argument("--backend", choices=("auto", "cpp", "python"), default="auto")
    p_ev.add_argument("--threads", type=int, default=2)
    p_ev.add_argument("--baselines", action="store_true", help="Also print random and greedy-danger baselines.")
    p_ev.add_argument("--show-maps", action="store_true", help="Print ASCII deployment maps.")
    p_ev.add_argument("--verify-python", action="store_true", help="Cross-verify in full Python battle_sim.")
    p_ev.set_defaults(func=_cmd_eval)

    p_bn = sub.add_parser("bench", help="Benchmark Python vs C++ simulator and Transformer throughput.")
    p_bn.add_argument("--stage", default="synth:boss", help="Stage to benchmark.")
    p_bn.add_argument("--preset", choices=("nano", "tiny", "small"), default="tiny")
    p_bn.add_argument("--pool-size", type=int, default=12)
    p_bn.add_argument("--dt", type=float, default=0.25)
    p_bn.add_argument("--py-runs", type=int, default=5)
    p_bn.add_argument("--cpp-runs", type=int, default=200)
    p_bn.add_argument("--threads", type=int, default=2)
    p_bn.add_argument("--auto-build", action="store_true", default=True)
    p_bn.set_defaults(func=_cmd_bench)

    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
