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
    from src.rl_env import STAGE_PRESETS

    lock = load_lock(LOCK_FILE) if LOCK_FILE.exists() else {}
    print("=== Stonefish RL Runtime (v2) ===")
    print(f"Lock repo   : {lock.get('repo', 'n/a')} ({lock.get('server', 'n/a')})")
    print(f"Lock commit : {str(lock.get('commit_sha', 'n/a'))[:12]}  ({lock.get('committed_at', '')})")
    try:
        bundle, meta = load_artifacts(ARTIFACTS_DIR)
        low_cnt = sum(1 for op in bundle.operators if op.rarity <= 4)
        print(
            f"Artifacts   : {meta.operator_count} operators ({low_cnt} <=4★), "
            f"{meta.loadout_count} loadouts, schema {meta.schema_version}"
        )
    except FileNotFoundError:
        print("Artifacts   : missing (run `stonefish sync && stonefish build`)")
    print(
        f"C++ accel   : {'ready (' + str(FAST_SIM_SO.name) + ')' if is_fast_sim_available() else 'not built / stale (run `stonefish build-accel`)'}"
    )
    print(
        "Presets     : " + ", ".join(f"{k}({len(v)})" for k, v in STAGE_PRESETS.items())
    )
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
    print(
        f"Sync {status}: {res.current_sha[:12]} "
        f"(downloaded={len(res.downloaded_files)}, skipped={len(res.skipped_files)})"
    )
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
            compile_fast_sim(force=True)
            return "cpp"
        except Exception:
            return "python"
    if req == "cpp" and not is_fast_sim_available():
        compile_fast_sim(force=True)
    return req


def _cmd_list_stages(args: argparse.Namespace) -> int:
    from collections import Counter
    from src.rl_env import STAGE_PRESETS
    from src.stage import StageRepository

    print("Built-in stage presets:")
    for name, codes in STAGE_PRESETS.items():
        print(f"  - {name:<20} ({len(codes):2d}): {', '.join(codes[:8])}{' ...' if len(codes) > 8 else ''}")
    repo = StageRepository()
    entries = repo.list_playable_stages()
    if args.type:
        t_up = args.type.upper()
        entries = [e for e in entries if e.stage_type.upper() == t_up]
    if args.prefix:
        p_up = args.prefix.upper()
        entries = [e for e in entries if e.code.upper().startswith(p_up)]
    counts = Counter(e.stage_type for e in entries)
    print(f"\nMatched {len(entries)} synced stages: {dict(counts)}")
    for e in entries[: args.limit]:
        print(f"  {e.code:<10} [{e.stage_type:<11}] {e.stage_id:<22} {e.name}")
    return 0


def _cmd_stage_info(args: argparse.Namespace) -> int:
    from src.rl_env import load_prepared_stages, render_ascii_map

    prepared, _ = load_prepared_stages([args.stage], warm_ranges=False, skip_predefined=False)
    ps = prepared[0]
    st = ps.stage
    print(f"{st.code} ({st.stage_id}) — {st.name}")
    print(
        f"Grid {st.tiles.rows}x{st.tiles.cols} | melee={st.tiles.melee_tiles} ranged={st.tiles.ranged_tiles} "
        f"limit={st.character_limit} lp={st.max_life_point} dp={st.initial_cost}/{st.max_cost} "
        f"predef={st.is_predefined}"
    )
    print(
        f"Enemies={st.enemies.total_enemies} (elite={st.enemies.elite_count}, boss={st.enemies.boss_count}, "
        f"air={st.enemies.aerial_count}, ranged={st.enemies.ranged_enemy_count}, "
        f"p90_def={st.enemies.p90_def:.0f}, p90_res={st.enemies.p90_res:.0f})"
    )
    print(render_ascii_map(st))
    return 0


def _parse_csv(raw: str) -> list[str]:
    return [s.strip() for s in raw.split(",") if s.strip()]


def _cmd_train(args: argparse.Namespace) -> int:
    import numpy as np
    from src.rl_env import TacticalDeploymentEnv, load_prepared_stages
    from src.rl_model import TacticalTransformer, TransformerConfig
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
    train_specs = _parse_csv(args.stages)
    prepared, catalog = load_prepared_stages(
        train_specs,
        min_rarity=args.min_rarity,
        max_rarity=args.max_rarity,
        auto_only=args.auto_only,
        dt=args.dt,
        max_tiles=args.max_tiles,
    )

    val_prepared = None
    if args.val_stages:
        val_prepared, _ = load_prepared_stages(
            _parse_csv(args.val_stages),
            catalog=catalog,
            dt=args.dt,
            max_tiles=args.max_tiles,
        )

    shared_max_tiles = max(
        max(s.num_tiles for s in prepared),
        max((s.num_tiles for s in val_prepared), default=1),
    )
    shared_max_enemies = max(
        max(s.num_enemies for s in prepared),
        max((s.num_enemies for s in val_prepared), default=1),
    )

    eval_pool = (
        catalog.sample_pool(args.pool_size, canonical=True)
        if args.pool_seed == 0
        else catalog.sample_pool(args.pool_size, rng=np.random.default_rng(args.pool_seed))
    )

    env = TacticalDeploymentEnv(
        prepared,
        catalog,
        pool_size=args.pool_size,
        default_pool_indices=eval_pool,
        backend=backend,  # type: ignore[arg-type]
        max_deploy=args.max_deploy,
        step_shaping=args.step_shaping,
        complexity_weight=args.complexity_weight,
        max_tiles=shared_max_tiles,
        max_enemies=shared_max_enemies,
    )
    val_env = (
        TacticalDeploymentEnv(
            val_prepared,
            catalog,
            pool_size=args.pool_size,
            default_pool_indices=eval_pool,
            backend=backend,  # type: ignore[arg-type]
            max_deploy=args.max_deploy,
            step_shaping=args.step_shaping,
            complexity_weight=args.complexity_weight,
            max_tiles=shared_max_tiles,
            max_enemies=shared_max_enemies,
        )
        if val_prepared is not None
        else None
    )

    m_cfg = TransformerConfig.from_preset(
        args.preset,
        d_model=args.d_model,
        n_heads=args.heads,
        n_layers=args.layers,
        dim_ff=args.ff,
        spatial_bias=not args.no_spatial_bias,
    )
    probe = TacticalTransformer(m_cfg)
    print(
        f"Model v2 preset={args.preset} (d={m_cfg.d_model}, h={m_cfg.n_heads}, L={m_cfg.n_layers}, "
        f"ff={m_cfg.dim_ff}, alibi2d={m_cfg.spatial_bias}) "
        f"params={probe.num_parameters:,} (~{probe.num_parameters * 4 / 1024:.1f} KB fp32)"
    )
    print(
        f"Catalog rarity={args.min_rarity}..{args.max_rarity}★ auto_only={args.auto_only} -> "
        f"{catalog.unique_char_count} ops / {catalog.size} loadouts "
        f"(0-click={catalog.auto_loadout_count}, inf={catalog.inf_loadout_count}) | "
        f"pool={env.pool_size} randomize={not args.fixed_pool}"
    )
    print(
        f"Stages train={len(prepared)} {[s.stage.code for s in prepared[:8]]}"
        f"{'...' if len(prepared) > 8 else ''}"
        + (f" | val={len(val_prepared)} {[s.stage.code for s in val_prepared]}" if val_prepared else "")
        + f" | max_tiles={shared_max_tiles} backend={backend} batch_envs={args.batch_envs} threads={args.threads}"
    )

    print(format_eval_report(evaluate_random_baseline(env, trials_per_stage=3, seed=args.seed), show_per_stage=False))
    print(format_eval_report(evaluate_greedy_baseline(env, label="greedy(train)"), show_per_stage=False))
    if val_env is not None:
        print(format_eval_report(evaluate_greedy_baseline(val_env, label="greedy(val)"), show_per_stage=False))

    p_cfg = PPOConfig(
        updates=args.updates,
        episodes_per_update=args.episodes,
        batch_envs=args.batch_envs,
        ppo_epochs=args.ppo_epochs,
        minibatch_size=args.minibatch,
        lr=args.lr,
        ent_coef_start=args.ent_start,
        ent_coef_end=args.ent_end,
        randomize_pool=not args.fixed_pool,
        curriculum=not args.no_curriculum,
        eval_every=args.eval_every,
        seed=args.seed,
        threads=args.threads,
        checkpoint_dir=Path(args.ckpt_dir),
        run_name=args.name,
        log_every=args.log_every,
    )

    def _log(m: UpdateMetrics) -> None:
        ev_str = ""
        if m.eval_reward is not None:
            ev_str = (
                f" | tr 3★={m.eval_star3_rate*100:4.0f}% clr={m.eval_clear_rate*100:4.0f}% "
                f"u={m.eval_units:.1f} clk={m.eval_clicks:.1f} cplx={m.eval_complexity:.2f} rew={m.eval_reward:+.2f}"
            )
        if m.val_reward is not None:
            ev_str += (
                f" | val 3★={m.val_star3_rate*100:4.0f}% clr={m.val_clear_rate*100:4.0f}% "
                f"u={m.val_units:.1f} clk={m.val_clicks:.1f} rew={m.val_reward:+.2f}"
            )
        print(
            f"[upd {m.update:03d}/{p_cfg.updates:03d} ep={m.total_episodes:04d}] "
            f"rew={m.mean_reward:+.2f} 3★={m.star3_rate*100:3.0f}% clr={m.clear_rate*100:3.0f}% "
            f"u={m.mean_units:.1f} clk={m.mean_clicks:.1f} auto={m.mean_auto_ratio*100:2.0f}% "
            f"ent={m.entropy:.2f} {m.eps_per_sec:4.1f}ep/s {m.rss_mb:.0f}MB{ev_str}",
            flush=True,
        )

    resume = Path(args.resume) if args.resume else None
    best_model, _, best_path = train_ppo(
        env, m_cfg, p_cfg, val_env=val_env, resume_path=resume, on_update=_log
    )
    print(f"\nSaved best checkpoint -> {best_path} ({best_path.stat().st_size / 1024:.1f} KB)")

    show_tr_rows = len(prepared) <= 20 or args.show_maps
    tr_ev = evaluate_policy(best_model, env, label="trained(train)", batch_size=args.batch_envs)
    print(format_eval_report(tr_ev, show_maps=args.show_maps, show_per_stage=show_tr_rows, env=env))

    if val_env is not None:
        vl_ev = evaluate_policy(best_model, val_env, label="trained(val-unseen)", batch_size=args.batch_envs)
        print(format_eval_report(vl_ev, show_maps=args.show_maps, show_per_stage=True, env=val_env))
        if not args.fixed_pool:
            vl_rnd = evaluate_policy(
                best_model,
                val_env,
                pool_seeds=(101, 202, 303),
                label="trained(val-unseen+rand-ops x3)",
                batch_size=args.batch_envs,
            )
            print(format_eval_report(vl_rnd, show_per_stage=False))
        if args.verify_python and backend != "python":
            py_vl = evaluate_policy(
                best_model,
                val_env,
                verify_backend="python",
                label="trained(val-py-verify)",
                batch_size=args.batch_envs,
            )
            print(format_eval_report(py_vl, show_per_stage=True, env=val_env))
    elif args.verify_python and backend != "python":
        py_ev = evaluate_policy(
            best_model,
            env,
            verify_backend="python",
            label="trained(py-verify)",
            batch_size=args.batch_envs,
        )
        print(format_eval_report(py_ev, show_per_stage=show_tr_rows, env=env))
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    import numpy as np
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
    prepared, catalog = load_prepared_stages(
        _parse_csv(args.stages),
        min_rarity=args.min_rarity,
        max_rarity=args.max_rarity,
        auto_only=args.auto_only,
        dt=args.dt,
        max_tiles=args.max_tiles,
    )
    eval_pool = (
        catalog.sample_pool(args.pool_size, canonical=True)
        if args.pool_seed == 0
        else catalog.sample_pool(args.pool_size, rng=np.random.default_rng(args.pool_seed))
    )
    env = TacticalDeploymentEnv(
        prepared,
        catalog,
        pool_size=args.pool_size,
        default_pool_indices=eval_pool,
        backend=backend,  # type: ignore[arg-type]
        max_deploy=args.max_deploy,
        complexity_weight=args.complexity_weight,
    )

    model, extra = TacticalTransformer.load_checkpoint(Path(args.checkpoint))
    print(
        f"Loaded {args.checkpoint} | params={model.num_parameters:,} | "
        f"cfg=d{model.cfg.d_model}/h{model.cfg.n_heads}/L{model.cfg.n_layers}/alibi2d={model.cfg.spatial_bias} | "
        f"rarity={args.min_rarity}..{args.max_rarity}★ ({catalog.unique_char_count} ops) | "
        f"meta_upd={extra.get('update')}"
    )
    if args.baselines:
        print(format_eval_report(evaluate_random_baseline(env, trials_per_stage=4, seed=0), show_per_stage=False))
        print(format_eval_report(evaluate_greedy_baseline(env), show_per_stage=False))
    pool_seeds = [int(x) for x in _parse_csv(args.pool_seeds)] if args.pool_seeds else None
    ev = evaluate_policy(model, env, pool_seeds=pool_seeds, label="transformer")
    print(format_eval_report(ev, show_maps=args.show_maps, show_per_stage=not pool_seeds, env=env))
    if args.verify_python and backend != "python":
        py_ev = evaluate_policy(model, env, pool_seeds=pool_seeds, verify_backend="python", label="transformer(py-verify)")
        print(format_eval_report(py_ev, show_per_stage=not pool_seeds, env=env))
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    import torch
    from src.rl_env import TacticalDeploymentEnv, load_prepared_stages
    from src.rl_model import TacticalTransformer, TransformerConfig
    from src.rl_train import current_rss_mb, run_greedy_danger_episode

    torch.set_num_threads(max(1, int(args.threads)))
    prepared, catalog = load_prepared_stages(
        [args.stage],
        max_rarity=args.max_rarity,
        dt=args.dt,
    )
    ps = prepared[0]
    env = TacticalDeploymentEnv([ps], catalog, pool_size=args.pool_size, backend="python")
    greedy_out = run_greedy_danger_episode(env, 0)
    packed = []
    for u_i, t_i, d_i in env._chosen:
        c_idx = env.active_pool_indices[u_i]
        cell = ps.tiles[t_i]
        b_sh = catalog.base_shapes[c_idx]
        s_sh = catalog.skill_shapes[c_idx]
        bf = ps.get_range_proj(b_sh).flat_lists[t_i][d_i]
        sf = bf if s_sh == b_sh else ps.get_range_proj(s_sh).flat_lists[t_i][d_i]
        packed.append((cell.row, cell.col, catalog.templates[c_idx], bf, sf))

    n_py = max(1, args.py_runs)
    t0 = time.perf_counter()
    for _ in range(n_py):
        py_o = env.evaluate_current(backend="python")
    py_ms = (time.perf_counter() - t0) * 1000.0 / n_py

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

    m_cfg = TransformerConfig.from_preset(args.preset)
    model = TacticalTransformer(m_cfg).eval()
    obs = env.reset(0)
    for _ in range(3):
        model.act(obs, env.tile_pair_features, env.dir_features, deterministic=True)
    n_fwd = 80
    t2 = time.perf_counter()
    for _ in range(n_fwd):
        model.act(obs, env.tile_pair_features, env.dir_features, deterministic=True)
    fwd1_ms = (time.perf_counter() - t2) * 1000.0 / n_fwd

    bsz = 12
    obs_b = [obs] * bsz
    pf_b = [env.tile_pair_features] * bsz
    df_b = [env.dir_features] * bsz
    n_bfwd = 20
    t3 = time.perf_counter()
    for _ in range(n_bfwd):
        model.act_batch(obs_b, pf_b, df_b, deterministic=True)
    fwd_b_ms = (time.perf_counter() - t3) * 1000.0 / (n_bfwd * bsz)

    print(
        f"=== Stonefish v2 Benchmark ({ps.stage.code}, {len(greedy_out.placements)} deployed, "
        f"<={args.max_rarity}★, dt={args.dt}, threads={args.threads}) ==="
    )
    print(
        f"Python battle_sim : {py_ms:7.2f} ms/ep  ({1000.0 / max(1e-6, py_ms):7.1f} ep/s)  "
        f"stars={py_o.stars} kills={py_o.enemies_killed}/{py_o.total_enemies}"
    )
    if cpp_ms is not None and cpp_o is not None:
        speedup = py_ms / max(1e-6, cpp_ms)
        print(
            f"C++17 fast_sim    : {cpp_ms:7.3f} ms/ep  ({1000.0 / max(1e-6, cpp_ms):7.1f} ep/s)  "
            f"stars={cpp_o.stars} kills={cpp_o.enemies_killed}/{cpp_o.total_enemies}  "
            f"clicks={cpp_o.manual_skill_casts} hp={cpp_o.min_ally_hp_ratio*100:.0f}%  ({speedup:.1f}x speedup)"
        )
    print(
        f"NN v2 ({args.preset:<5}) B=1  : {fwd1_ms:7.3f} ms/step "
        f"({model.num_parameters:,} params, ~{model.num_parameters * 4 / 1024:.1f} KB fp32)"
    )
    print(
        f"NN v2 ({args.preset:<5}) B={bsz:<2d} : {fwd_b_ms:7.3f} ms/step "
        f"({fwd1_ms / max(1e-6, fwd_b_ms):.1f}x batch speedup)"
    )
    print(f"Process RSS       : {current_rss_mb():.1f} MiB")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stonefish",
        description="Lightweight Arknights tactical simulator, CLI, and low-rarity RL Transformer (v2).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Show lockfile, artifacts, presets, C++ accelerator & checkpoints.")
    p_info.set_defaults(func=_cmd_info)

    p_sync = sub.add_parser("sync", help="Download pinned ArknightsGamedata JSON tables.")
    p_sync.add_argument("--update-lock", action="store_true")
    p_sync.add_argument("--check-only", action="store_true")
    p_sync.add_argument("--force", action="store_true")
    p_sync.add_argument("--server", choices=SUPPORTED_SERVERS, default=None)
    p_sync.set_defaults(func=_cmd_sync)

    p_build = sub.add_parser("build", help="Parse cached gamedata JSON and rebuild operator/loadout artifacts.")
    p_build.set_defaults(func=_cmd_build)

    p_acc = sub.add_parser("build-accel", help="Compile C++17 fast rollout simulator (src/fast_sim.cpp).")
    p_acc.add_argument("--force", action="store_true")
    p_acc.set_defaults(func=_cmd_build_accel)

    p_ls = sub.add_parser("list-stages", help="List built-in stage presets and synced playable stages.")
    p_ls.add_argument("--type", default=None, help="Filter by stage_type (MAIN, SUB, DAILY, ACTIVITY, ...).")
    p_ls.add_argument("--prefix", default=None, help="Filter stage code prefix (e.g. 2-, LS-, S3-).")
    p_ls.add_argument("--limit", type=int, default=40)
    p_ls.set_defaults(func=_cmd_list_stages)

    p_st = sub.add_parser("stage-info", help="Inspect a stage (`synth:corridor`, `1-7`, etc.) and render ASCII map.")
    p_st.add_argument("stage")
    p_st.set_defaults(func=_cmd_stage_info)

    p_tr = sub.add_parser("train", help="Train TacticalTransformer v2 with batched PPO (defaults to <=4★).")
    p_tr.add_argument("--stages", default="real:lowstar-train", help="CSV stage codes or preset (`synth:all`, `real:lowstar-train`, `real:lowstar-quick`, `real:auto:30`).")
    p_tr.add_argument("--val-stages", default=None, help="Optional held-out unseen validation stages / preset (e.g. `real:lowstar-val`).")
    p_tr.add_argument("--preset", choices=("nano", "tiny", "small"), default="tiny")
    p_tr.add_argument("--d-model", type=int, default=None)
    p_tr.add_argument("--heads", type=int, default=None)
    p_tr.add_argument("--layers", type=int, default=None)
    p_tr.add_argument("--ff", type=int, default=None)
    p_tr.add_argument("--no-spatial-bias", action="store_true", help="Disable 2D ALiBi distance bias.")
    p_tr.add_argument("--min-rarity", type=int, default=1, help="Minimum operator rarity (default: 1).")
    p_tr.add_argument("--max-rarity", type=int, default=4, help="Maximum operator rarity (default: 4, i.e. <5★).")
    p_tr.add_argument("--auto-only", action="store_true", help="Restrict catalog to 0-click (S0/AUTO/PASSIVE) & 1-click infinite skills.")
    p_tr.add_argument("--pool-size", type=int, default=12, help="Operators offered per episode (default: 12).")
    p_tr.add_argument("--pool-seed", type=int, default=0, help="Deterministic eval pool seed (0=canonical).")
    p_tr.add_argument("--fixed-pool", action="store_true", help="Disable per-episode randomized operator pool sampling.")
    p_tr.add_argument("--no-curriculum", action="store_true", help="Disable adaptive non-3★ stage curriculum weighting.")
    p_tr.add_argument("--max-tiles", type=int, default=40)
    p_tr.add_argument("--max-deploy", type=int, default=None)
    p_tr.add_argument("--updates", type=int, default=40)
    p_tr.add_argument("--episodes", type=int, default=36)
    p_tr.add_argument("--batch-envs", type=int, default=12, help="Parallel lockstep rollout envs per forward pass.")
    p_tr.add_argument("--ppo-epochs", type=int, default=4)
    p_tr.add_argument("--minibatch", type=int, default=64)
    p_tr.add_argument("--lr", type=float, default=2.5e-3)
    p_tr.add_argument("--ent-start", type=float, default=0.018)
    p_tr.add_argument("--ent-end", type=float, default=0.002)
    p_tr.add_argument("--step-shaping", type=float, default=0.06)
    p_tr.add_argument("--complexity-weight", type=float, default=1.0, help="Scale for 3★ low-complexity bonus.")
    p_tr.add_argument("--dt", type=float, default=0.25)
    p_tr.add_argument("--backend", choices=("auto", "cpp", "python"), default="auto")
    p_tr.add_argument("--threads", type=int, default=1, help="PyTorch CPU threads (1 is fastest on 1-core/2-SMT VMs).")
    p_tr.add_argument("--seed", type=int, default=42)
    p_tr.add_argument("--name", default="tactical_lowstar")
    p_tr.add_argument("--ckpt-dir", default=str(CHECKPOINTS_DIR))
    p_tr.add_argument("--resume", default=None)
    p_tr.add_argument("--eval-every", type=int, default=5)
    p_tr.add_argument("--log-every", type=int, default=2)
    p_tr.add_argument("--show-maps", action="store_true")
    p_tr.add_argument("--verify-python", action="store_true")
    p_tr.set_defaults(func=_cmd_train)

    p_ev = sub.add_parser("eval", help="Evaluate a trained TacticalTransformer v2 checkpoint.")
    p_ev.add_argument("checkpoint")
    p_ev.add_argument("--stages", default="real:lowstar-val")
    p_ev.add_argument("--min-rarity", type=int, default=1)
    p_ev.add_argument("--max-rarity", type=int, default=4)
    p_ev.add_argument("--auto-only", action="store_true")
    p_ev.add_argument("--pool-size", type=int, default=12)
    p_ev.add_argument("--pool-seed", type=int, default=0)
    p_ev.add_argument("--pool-seeds", default=None, help="Optional CSV of pool seeds to average over (e.g. `0,101,202,303`).")
    p_ev.add_argument("--max-tiles", type=int, default=40)
    p_ev.add_argument("--max-deploy", type=int, default=None)
    p_ev.add_argument("--complexity-weight", type=float, default=1.0)
    p_ev.add_argument("--dt", type=float, default=0.25)
    p_ev.add_argument("--backend", choices=("auto", "cpp", "python"), default="auto")
    p_ev.add_argument("--threads", type=int, default=1)
    p_ev.add_argument("--baselines", action="store_true")
    p_ev.add_argument("--show-maps", action="store_true")
    p_ev.add_argument("--verify-python", action="store_true")
    p_ev.set_defaults(func=_cmd_eval)

    p_bn = sub.add_parser("bench", help="Benchmark Python vs C++ simulator and batched v2 Transformer throughput.")
    p_bn.add_argument("--stage", default="synth:boss")
    p_bn.add_argument("--preset", choices=("nano", "tiny", "small"), default="tiny")
    p_bn.add_argument("--max-rarity", type=int, default=4)
    p_bn.add_argument("--pool-size", type=int, default=12)
    p_bn.add_argument("--dt", type=float, default=0.25)
    p_bn.add_argument("--py-runs", type=int, default=5)
    p_bn.add_argument("--cpp-runs", type=int, default=200)
    p_bn.add_argument("--threads", type=int, default=1)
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
