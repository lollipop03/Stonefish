"""Stonefish minimal RL Transformer v3 CLI (`uv run stonefish ...`)."""

from __future__ import annotations

import argparse
import gc
import os
import sys
import time
from pathlib import Path
from typing import Sequence

from src.config import ARTIFACTS_DIR, CHECKPOINTS_DIR, FAST_SIM_SO, LOCK_FILE
from src.fast_sim import compile_fast_sim, is_fast_sim_available


def _parse_csv(raw: str) -> list[str]:
    return [part.strip() for part in raw.split(",") if part.strip()]


def _stage_level_map(level_offset: int = 0) -> dict[str, tuple[int, int] | None]:
    """Map every stage code to the promotion/level the map recommends (+ optional offset).

    `level_offset` is a rarity-compensation allowance: the in-game recommendation assumes
    a 5-6 star squad, so a <=4 star squad can need a few levels above it. Clamping to each
    operator's own phase cap still applies per operator.
    """
    from src.level_policy import stage_recommendations

    recs = stage_recommendations()
    if level_offset:
        return {
            code: (rec[0], max(1, rec[1] + int(level_offset))) if rec is not None else None
            for code, rec in recs.items()
        }
    return recs


def _parse_level_ladder(spec: str | None) -> list[tuple[int, int]] | None:
    """Parse `--level-ladder "0:1,0:10,0:20,0:30,1:20,1:40"` into (phase, level) rungs."""
    if not spec:
        return None
    rungs: list[tuple[int, int]] = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        phase_raw, _, level_raw = part.partition(":")
        rungs.append((int(phase_raw), int(level_raw)))
    return rungs or None


def _load_optional_roster(roster_path: str | None):
    if not roster_path:
        return None
    from src.roster import UserRoster

    p = Path(roster_path)
    if not p.exists():
        raise FileNotFoundError(f"Roster file not found: {p}")
    return UserRoster.model_validate_json(p.read_text(encoding="utf-8"))


def _cmd_info(_: argparse.Namespace) -> int:
    import numpy as np
    import torch

    from src.rl_env import STAGE_PRESETS
    from src.rl_model import MODEL_PRESETS, TacticalTransformer, TransformerConfig

    print(f"Python        : {sys.version.split()[0]}")
    print(f"CPU threads   : {os.cpu_count()} (default PyTorch threads=1 for 1-core/2-SMT speed)")
    print(f"PyTorch       : {torch.__version__} (cuda={torch.cuda.is_available()})")
    print(f"NumPy         : {np.__version__}")
    print(f"C++ fast_sim  : {'READY' if is_fast_sim_available() else 'NOT BUILT'} ({FAST_SIM_SO})")
    print(f"Artifacts dir : {ARTIFACTS_DIR} (exists={ARTIFACTS_DIR.exists()})")
    print(f"Lockfile      : {LOCK_FILE} (exists={LOCK_FILE.exists()})")
    print("Model presets (v3 interactive deploy/retreat/redeploy/skill/wait/hold):")
    for name in ("nano", "micro", "tiny", "small"):
        spec = MODEL_PRESETS[name]
        m = TacticalTransformer(TransformerConfig.from_preset(name))
        kb = m.num_parameters * 4 / 1024.0
        print(
            f"  - {name:<5s}: d={spec['d_model']:2d} h={spec['n_heads']} L={spec['n_layers']} "
            f"ff={spec['dim_ff']:3d}  params={m.num_parameters:7,d}  (~{kb:5.1f} KB fp32)"
        )
    print("Stage presets:")
    for key, codes in STAGE_PRESETS.items():
        print(f"  - {key:<18s}: {len(codes):2d} stages ({', '.join(codes[:6])}{'...' if len(codes) > 6 else ''})")
    return 0


def _cmd_build_accel(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    so = compile_fast_sim(force=args.force)
    dt = (time.perf_counter() - t0) * 1000.0
    print(f"Built {so} ({so.stat().st_size / 1024:.1f} KB) in {dt:.0f} ms")
    return 0


def _cmd_sync(args: argparse.Namespace) -> int:
    from src.gamedata import sync_gamedata

    sync_gamedata(server=args.server, ref=args.ref, force=args.force)
    print(f"Synced gamedata ({args.server}).")
    return 0


def _cmd_build(args: argparse.Namespace) -> int:
    from src.pipeline import build_artifacts

    build_artifacts(server=args.server)
    print(f"Rebuilt operator artifacts in {ARTIFACTS_DIR}.")
    return 0


def _cmd_list_stages(args: argparse.Namespace) -> int:
    from src.rl_env import build_series_number_index, classify_stage_difficulty
    from src.stage import StageRepository

    repo = StageRepository()
    entries = repo.list_playable_stages()
    ser_idx = build_series_number_index([(e.code, e.stage_type) for e in entries])
    counts: dict[str, int] = {}
    diff_counts = {"easy": 0, "hard": 0}
    entry_diffs: dict[str, str] = {}
    for e in entries:
        counts[e.stage_type] = counts.get(e.stage_type, 0) + 1
        pref = e.code.rsplit("-", 1)[0] if "-" in e.code else ""
        df = classify_stage_difficulty(e.code, stage_type=e.stage_type, series_nums=ser_idx.get(pref))
        entry_diffs[e.stage_id] = df
        diff_counts[df] += 1
    print(f"Total playable stages: {len(entries)} | easy={diff_counts['easy']} hard={diff_counts['hard']} | by type: {counts}")

    filtered = entries
    if args.type:
        want = {t.upper() for t in _parse_csv(args.type)}
        filtered = [e for e in filtered if e.stage_type.upper() in want]
    if args.difficulty:
        filtered = [e for e in filtered if entry_diffs.get(e.stage_id) == args.difficulty]
    if args.prefix:
        pf = args.prefix.upper()
        filtered = [e for e in filtered if e.code.upper().startswith(pf)]
    if args.limit > 0:
        filtered = filtered[: args.limit]
    for e in filtered:
        print(f"  {e.code:<10s} [{e.stage_type:<11s}] [{entry_diffs[e.stage_id]:<4s}] {e.name}")
    return 0


def _cmd_stage_info(args: argparse.Namespace) -> int:
    from src.rl_env import load_prepared_stages, render_ascii_map

    prepared, _ = load_prepared_stages([args.stage], max_rarity=args.max_rarity, warm_ranges=False)
    ps = prepared[0]
    st = ps.stage
    print(
        f"{st.code} | {st.name} | {st.tiles.rows}x{st.tiles.cols} "
        f"(melee={st.tiles.melee_tiles}, ranged={st.tiles.ranged_tiles}, kept={ps.num_tiles})"
    )
    print(
        f"LP={st.max_life_point} | deploy_limit={st.character_limit} | "
        f"DP={st.initial_cost}/{st.max_cost} (+{1.0 / max(0.1, st.cost_increase_time):.2f}/s)"
    )
    print(
        f"Enemies={st.enemies.total_enemies} (air={st.enemies.aerial_count}, elite={st.enemies.elite_count}, "
        f"boss={st.enemies.boss_count}, ranged={st.enemies.ranged_enemy_count}, "
        f"p90_def={st.enemies.p90_def:.0f}, p90_res={st.enemies.p90_res:.0f})"
    )
    print(render_ascii_map(st))
    return 0


def _resolve_backend(choice: str) -> str:
    if choice == "python":
        return "python"
    if choice == "cpp":
        compile_fast_sim(force=False)
        return "cpp"
    if is_fast_sim_available():
        return "cpp"
    try:
        compile_fast_sim(force=False)
        return "cpp"
    except Exception as exc:
        raise RuntimeError(f"Interactive v3 env requires C++17 fast_sim, compile failed: {exc}") from exc


def _load_optional_squad_selector(raw_path: str | None):
    if not raw_path:
        return None
    from src.squad_selector import SquadSelectorTransformer

    model, _ = SquadSelectorTransformer.load_checkpoint(Path(raw_path))
    model.eval()
    return model


def _cmd_train(args: argparse.Namespace) -> int:
    import numpy as np
    import torch

    from src.rl_env import TacticalDeploymentEnv, load_prepared_stages
    from src.rl_model import TacticalTransformer, TransformerConfig
    from src.rl_train import (
        PPOConfig,
        ReSTConfig,
        ReSTRoundMetrics,
        UpdateMetrics,
        evaluate_greedy_baseline,
        evaluate_policy,
        evaluate_random_baseline,
        format_eval_report,
        train_ppo,
        train_rest_em,
    )

    torch.set_num_threads(max(1, int(args.threads)))
    backend = _resolve_backend(args.backend)
    roster = _load_optional_roster(args.roster)
    stage_specs = _parse_csv(args.stages)
    val_specs = _parse_csv(args.val_stages) if args.val_stages else []

    prepared, catalog = load_prepared_stages(
        stage_specs,
        min_rarity=args.min_rarity,
        max_rarity=args.max_rarity,
        auto_only=args.auto_only,
        roster=roster,
        dt=args.dt,
        max_tiles=args.max_tiles,
        warm_ranges=False,
    )
    val_prepared = []
    if val_specs:
        val_prepared, _ = load_prepared_stages(
            val_specs,
            catalog=catalog,
            roster=roster,
            dt=args.dt,
            max_tiles=args.max_tiles,
            warm_ranges=False,
        )
    gc.collect()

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

    squad_sel = _load_optional_squad_selector(getattr(args, "squad_model", None))
    env_kw = dict(
        pool_size=args.pool_size,
        default_pool_indices=eval_pool,
        backend=backend,
        max_deploy=args.max_deploy,
        max_steps=args.max_steps,
        wait_max_sec=args.wait_max,
        wait_min_sec=args.wait_min,
        auto_skip_idle_sec=args.auto_skip,
        retreat_min_stay_sec=args.retreat_min_stay,
        step_shaping=args.step_shaping,
        complexity_weight=args.complexity_weight,
        max_tiles=shared_max_tiles,
        max_enemies=shared_max_enemies,
        guard_premature_hold=bool(getattr(args, "guard_hold", False)),
        use_p1_squad=bool(getattr(args, "p1_squad", False)),
        p1_archetype=str(getattr(args, "p1_archetype", "auto") or "auto"),
        squad_selector=squad_sel,
        level_ladder=_parse_level_ladder(getattr(args, "level_ladder", None)),
        stage_levels=(
            {c: v for c, v in _stage_level_map().items() if v is not None}
            if getattr(args, "stage_levels", False)
            else None
        ),
    )
    env = TacticalDeploymentEnv(prepared, catalog, **env_kw)  # type: ignore[arg-type]
    val_env = (
        TacticalDeploymentEnv(val_prepared, catalog, **env_kw)  # type: ignore[arg-type]
        if val_prepared
        else None
    )

    m_cfg = TransformerConfig.from_preset(
        args.preset,
        d_model=args.d_model,
        n_heads=args.heads,
        n_layers=args.layers,
        dim_ff=args.ff,
        spatial_bias=not args.no_spatial_bias,
        enemy_spatial_bias=bool(args.enemy_spatial_bias),
        ffn_type=args.ffn_type,
        arch=args.arch,
        temporal_wave=bool(args.temporal_wave),
    )
    probe = TacticalTransformer(m_cfg)
    print(
        f"Model v3 preset={args.preset} (d={m_cfg.d_model}, h={m_cfg.n_heads}, L={m_cfg.n_layers}, "
        f"ff={m_cfg.dim_ff}/{m_cfg.ffn_type}, alibi2d={m_cfg.spatial_bias}) "
        f"params={probe.num_parameters:,} (~{probe.num_parameters * 4 / 1024:.1f} KB fp32)",
        flush=True,
    )
    print(
        f"Catalog rarity={args.min_rarity}..{args.max_rarity}★ auto_only={args.auto_only} "
        f"-> {catalog.unique_char_count} ops / {catalog.size} loadouts "
        f"(0-click={catalog.auto_loadout_count}, inf={catalog.inf_loadout_count}) | "
        f"pool={env.pool_size} randomize={not args.fixed_pool}",
        flush=True,
    )
    tr_codes = [s.stage.code for s in prepared]
    vl_codes = [s.stage.code for s in val_prepared]
    print(
        f"Stages train={len(tr_codes)} {tr_codes[:8]}{'...' if len(tr_codes) > 8 else ''} | "
        f"val={len(vl_codes)} {vl_codes[:12]}{'...' if len(vl_codes) > 12 else ''} | "
        f"max_steps={args.max_steps} wait={args.wait_min:.1f}..{args.wait_max:.1f}s "
        f"batch_envs={args.batch_envs} threads={args.threads}",
        flush=True,
    )

    if not args.skip_baselines:
        print(format_eval_report(evaluate_random_baseline(env, trials_per_stage=2, seed=args.seed), show_per_stage=False), flush=True)
        print(format_eval_report(evaluate_greedy_baseline(env, label="greedy(train)"), show_per_stage=False), flush=True)
        if val_env is not None:
            print(format_eval_report(evaluate_greedy_baseline(val_env, label="greedy(val)"), show_per_stage=False), flush=True)

    val_pool_seeds = tuple(int(x) for x in _parse_csv(args.val_pool_seeds)) if args.val_pool_seeds else (0,)
    p_cfg = PPOConfig(
        updates=args.updates,
        episodes_per_update=args.episodes,
        batch_envs=args.batch_envs,
        ppo_epochs=args.ppo_epochs,
        minibatch_size=args.minibatch,
        lr=args.lr,
        aux_s3_coef=args.aux_s3_coef,
        ent_coef_start=args.ent_start,
        ent_coef_end=args.ent_end,
        randomize_pool=not args.fixed_pool,
        curriculum=not args.no_curriculum,
        bc_trials_per_stage=args.bc_trials,
        bc_hard_extra_trials=args.bc_hard_extra,
        bc_epochs=args.bc_epochs,
        bc_lr=args.bc_lr,
        sil_coef=args.sil_coef,
        sil_batch_size=args.sil_batch,
        sil_steps_per_epoch=args.sil_steps,
        sil_max_per_stage=args.sil_per_stage,
        sil_max_total_eps=args.sil_max_eps,
        exit_every=args.exit_every,
        exit_num_stages=args.exit_stages,
        exit_samples=args.exit_samples,
        exit_temp=args.exit_temp,
        eval_every=args.eval_every,
        val_pool_seeds=val_pool_seeds,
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
                f"u={m.eval_units:.1f} clk={m.eval_clicks:.1f} ret={m.eval_retreats:.1f} "
                f"cplx={m.eval_complexity:.2f} rew={m.eval_reward:+.2f}"
            )
        if m.val_reward is not None:
            ev_str += (
                f" | val 3★={m.val_star3_rate*100:4.0f}% clr={m.val_clear_rate*100:4.0f}% "
                f"clk={m.val_clicks:.1f} ret={m.val_retreats:.1f} rew={m.val_reward:+.2f}"
            )
        print(
            f"[upd {m.update:03d}/{p_cfg.updates:03d} ep={m.total_episodes:04d}] "
            f"3★={m.star3_rate*100:3.0f}% clr={m.clear_rate*100:3.0f}% rew={m.mean_reward:+.2f} "
            f"u={m.mean_units:.1f} clk={m.mean_clicks:.1f} ret={m.mean_retreats:.1f}(s{m.mean_saves:.1f}) "
            f"rdp={m.mean_redeploys:.1f} st={m.mean_steps:4.1f} sil={m.sil_stages_covered}/{len(prepared)} "
            f"ent={m.entropy:.2f} {m.eps_per_sec:4.1f}ep/s {m.rss_mb:.0f}MB{ev_str}",
            flush=True,
        )

    resume = Path(args.resume) if args.resume else None
    try:
        if args.rest_rounds > 0:
            r_cfg = ReSTConfig(
                rounds=args.rest_rounds,
                seed_heur_trials=args.bc_trials,
                seed_hard_extra=args.bc_hard_extra,
                m_steps_per_round=args.rest_m_steps,
                batch_size=args.minibatch,
                lr=args.lr,
                aux_s3_coef=args.aux_s3_coef,
                max_per_stage=args.sil_per_stage,
                max_total_eps=args.sil_max_eps,
                rank_mode=args.rest_rank_mode,
                repair_budget=int(args.rest_repair_budget),
                repair_mode=str(getattr(args, 'rest_repair_mode', 'legacy')),
                init_buffer_path=Path(args.rest_buffer) if args.rest_buffer else None,
                save_buffer=bool(args.save_buffer),
                randomize_pool=not args.fixed_pool,
                batch_envs=args.batch_envs,
                val_pool_seeds=val_pool_seeds,
                seed=args.seed,
                threads=args.threads,
                checkpoint_dir=Path(args.ckpt_dir),
                run_name=f"{args.name}_rest" if args.updates > 0 else args.name,
            )

            def _log_r(rm: ReSTRoundMetrics) -> None:
                vs = (
                    f" | val 3★={rm.val_s3_rate*100:4.0f}% clr={rm.val_clr_rate*100:4.0f}% rew={rm.val_reward:+.2f}"
                    if rm.val_s3_rate is not None
                    else ""
                )
                print(
                    f"[ReST {rm.round_idx:02d}/{r_cfg.rounds:02d} ep={rm.total_episodes:04d}] "
                    f"+{rm.new_elites:2d} elite buf={rm.buf_eps} ({rm.stages_covered}/{rm.num_stages}) "
                    f"ce={rm.ce_loss:.3f} ul={rm.unlik_loss:.3f} ent={rm.entropy:.2f} "
                    f"tr 3★={rm.train_s3_rate*100:4.1f}% clr={rm.train_clr_rate*100:4.0f}% "
                    f"u={rm.train_units:.1f} clk={rm.train_clicks:.1f} ret={rm.train_retreats:.1f} "
                    f"cplx={rm.train_complexity:.2f} {rm.wall_sec:.0f}s {rm.rss_mb:.0f}MB{vs}",
                    flush=True,
                )

            best_model, _, best_path = train_rest_em(
                env,
                m_cfg,
                r_cfg,
                val_env=val_env,
                resume_path=resume,
                on_round=_log_r,
                on_status=lambda msg: print(msg, flush=True),
            )
            resume = best_path

        if args.updates > 0 or args.rest_rounds <= 0:
            best_model, _, best_path = train_ppo(
                env,
                m_cfg,
                p_cfg,
                val_env=val_env,
                resume_path=resume,
                on_update=_log,
                on_status=lambda msg: print(msg, flush=True),
            )
        print(f"\nSaved best checkpoint -> {best_path} ({best_path.stat().st_size / 1024:.1f} KB)", flush=True)

        show_tr_rows = len(prepared) <= 20 or args.show_maps
        tr_ev = evaluate_policy(best_model, env, label="trained(train)", batch_size=args.batch_envs)
        print(format_eval_report(tr_ev, show_maps=args.show_maps, show_per_stage=show_tr_rows, env=env), flush=True)

        if val_env is not None:
            vl_ev = evaluate_policy(best_model, val_env, label="trained(val-unseen)", batch_size=args.batch_envs)
            print(format_eval_report(vl_ev, show_maps=args.show_maps, show_per_stage=True, env=val_env), flush=True)
            if not args.fixed_pool:
                vl_rnd = evaluate_policy(
                    best_model,
                    val_env,
                    pool_seeds=(101, 202, 303, 404, 505),
                    label="trained(val-unseen+rand-ops x5)",
                    batch_size=args.batch_envs,
                )
                print(format_eval_report(vl_rnd, show_per_stage=False), flush=True)
            if args.search_k > 1:
                vl_sk = evaluate_policy(
                    best_model,
                    val_env,
                    label=f"trained(val-search K={args.search_k})",
                    batch_size=args.batch_envs,
                    search_k=args.search_k,
                )
                print(format_eval_report(vl_sk, show_per_stage=False), flush=True)
            if args.verify_python and backend != "python":
                py_vl = evaluate_policy(
                    best_model,
                    val_env,
                    verify_backend="python",
                    label="trained(val-py-verify)",
                    batch_size=args.batch_envs,
                )
                print(format_eval_report(py_vl, show_per_stage=True, env=val_env), flush=True)
        elif args.verify_python and backend != "python":
            py_ev = evaluate_policy(
                best_model,
                env,
                verify_backend="python",
                label="trained(py-verify)",
                batch_size=args.batch_envs,
            )
            print(format_eval_report(py_ev, show_per_stage=show_tr_rows, env=env), flush=True)
    finally:
        env.close()
        if val_env is not None:
            val_env.close()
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
    roster = _load_optional_roster(args.roster)
    prepared, catalog = load_prepared_stages(
        _parse_csv(args.stages),
        min_rarity=args.min_rarity,
        max_rarity=args.max_rarity,
        auto_only=args.auto_only,
        roster=roster,
        dt=args.dt,
        max_tiles=args.max_tiles,
        warm_ranges=False,
    )
    gc.collect()
    use_p2 = bool(getattr(args, "p2_template", False))
    if use_p2:
        from src.p2_sampler import sample_p2_template_pool

        eval_pool = sample_p2_template_pool(
            catalog, np.random.default_rng(int(args.pool_seed)), pool_size=args.pool_size
        )
    else:
        eval_pool = (
            catalog.sample_pool(args.pool_size, canonical=True)
            if args.pool_seed == 0
            else catalog.sample_pool(args.pool_size, rng=np.random.default_rng(args.pool_seed))
        )
    squad_sel = None if use_p2 else _load_optional_squad_selector(getattr(args, "squad_model", None))
    env = TacticalDeploymentEnv(
        prepared,
        catalog,
        pool_size=args.pool_size,
        default_pool_indices=eval_pool,
        backend=backend,  # type: ignore[arg-type]
        max_deploy=args.max_deploy,
        max_steps=args.max_steps,
        complexity_weight=args.complexity_weight,
        guard_premature_hold=bool(args.guard_hold),
        use_stage_pool=False if use_p2 else bool(args.stage_pool),
        use_p1_squad=False if use_p2 else bool(getattr(args, "p1_squad", False)),
        use_p2_template=use_p2,
        p1_archetype=str(getattr(args, "p1_archetype", "auto") or "auto"),
        squad_selector=squad_sel,
        stage_levels=(
            {
                c: v
                for c, v in _stage_level_map(getattr(args, "level_offset", 0) or 0).items()
                if v is not None
            }
            if getattr(args, "stage_levels", False)
            else None
        ),
    )
    try:
        model, extra = TacticalTransformer.load_checkpoint(Path(args.checkpoint))
        print(
            f"Loaded {args.checkpoint} | params={model.num_parameters:,} | "
            f"cfg=d{model.cfg.d_model}/h{model.cfg.n_heads}/L{model.cfg.n_layers}/{model.cfg.ffn_type}/"
            f"alibi2d={model.cfg.spatial_bias} | rarity={args.min_rarity}..{args.max_rarity}★ "
            f"({catalog.unique_char_count} ops) | meta_upd={extra.get('update')}"
        )
        pool_seeds = [int(x) for x in _parse_csv(args.pool_seeds)] if args.pool_seeds else None
        if args.baselines:
            print(format_eval_report(evaluate_random_baseline(env, trials_per_stage=3, seed=0, pool_seeds=pool_seeds), show_per_stage=False))
            print(format_eval_report(evaluate_greedy_baseline(env, pool_seeds=pool_seeds), show_per_stage=False))
        ev = evaluate_policy(
            model,
            env,
            pool_seeds=pool_seeds,
            label=f"transformer({args.search_mode},K={args.search_k})" if args.search_k > 1 else "transformer",
            search_k=args.search_k,
            search_temp=args.search_temp,
            search_mode=args.search_mode,
        )
        print(format_eval_report(ev, show_maps=args.show_maps, show_per_stage=not pool_seeds, env=env))
        if args.verify_python and backend != "python":
            top_m = max(1, int(args.verify_top_m)) if args.search_k > 1 else 1
            py_lbl = f"transformer(py-verify,top_m={top_m})" if top_m > 1 else "transformer(py-verify)"
            py_ev = evaluate_policy(
                model,
                env,
                pool_seeds=pool_seeds,
                verify_backend="python",
                label=py_lbl,
                search_k=args.search_k,
                search_temp=args.search_temp,
                search_mode=args.search_mode,
                verify_top_m=top_m,
            )
            print(format_eval_report(py_ev, show_per_stage=not pool_seeds, env=env))
    finally:
        env.close()
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    import torch

    from src.rl_env import TacticalDeploymentEnv, load_prepared_stages
    from src.rl_model import TacticalTransformer, TransformerConfig
    from src.rl_train import current_rss_mb, run_greedy_danger_episode

    torch.set_num_threads(max(1, int(args.threads)))
    compile_fast_sim(force=False)
    prepared, catalog = load_prepared_stages([args.stage], max_rarity=args.max_rarity, dt=args.dt)
    ps = prepared[0]
    env = TacticalDeploymentEnv([ps], catalog, pool_size=args.pool_size, backend="cpp")
    try:
        n_cpp = max(5, args.cpp_runs)
        t1 = time.perf_counter()
        cpp_o = None
        for _ in range(n_cpp):
            cpp_o = run_greedy_danger_episode(env, 0)
        cpp_ms = (time.perf_counter() - t1) * 1000.0 / n_cpp
        assert cpp_o is not None

        n_py = max(1, args.py_runs)
        t0 = time.perf_counter()
        py_o = None
        for _ in range(n_py):
            py_o = env.evaluate_current(backend="python")
        py_ms = (time.perf_counter() - t0) * 1000.0 / n_py
        assert py_o is not None

        m_cfg = TransformerConfig.from_preset(args.preset, ffn_type=args.ffn_type)
        model = TacticalTransformer(m_cfg).eval()
        obs = env.reset(0)
        for _ in range(3):
            model.act(obs, env.tile_pair_features, env.dir_features, deterministic=True)
        n_fwd = 60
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
            f"=== Stonefish v3 Interactive Benchmark ({ps.stage.code}, <={args.max_rarity}★, "
            f"dt={args.dt}, threads={args.threads}) ==="
        )
        print(
            f"Python timeline replay : {py_ms:7.2f} ms/ep  ({1000.0/max(1e-6,py_ms):7.1f} ep/s)  "
            f"stars={py_o.stars}★ kills={py_o.enemies_killed}/{py_o.total_enemies} "
            f"ret={py_o.retreat_count} rdp={py_o.redeploy_count}"
        )
        print(
            f"C++17 interactive ep   : {cpp_ms:7.3f} ms/ep  ({1000.0/max(1e-6,cpp_ms):7.1f} ep/s)  "
            f"stars={cpp_o.stars}★ kills={cpp_o.enemies_killed}/{cpp_o.total_enemies} "
            f"clk={cpp_o.manual_skill_casts} ret={cpp_o.retreat_count}(s{cpp_o.save_retreat_count}) "
            f"st={cpp_o.decision_steps}  ({py_ms/max(1e-6,cpp_ms):.1f}x speedup)"
        )
        print(
            f"NN v3 ({args.preset:<5}/{args.ffn_type}) B=1  : {fwd1_ms:7.3f} ms/step "
            f"({model.num_parameters:,} params, ~{model.num_parameters * 4 / 1024:.1f} KB fp32)"
        )
        print(
            f"NN v3 ({args.preset:<5}/{args.ffn_type}) B={bsz:<2d} : {fwd_b_ms:7.3f} ms/step "
            f"({fwd1_ms / max(1e-6, fwd_b_ms):.1f}x batch speedup)"
        )
        print(f"Process RSS            : {current_rss_mb():.1f} MiB")
    finally:
        env.close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="stonefish",
        description="Stonefish — minimal real-time interactive RL Transformer (v3) & C++17 simulator.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("info", help="Print runtime, presets, and stage split info.").set_defaults(func=_cmd_info)

    p_ba = sub.add_parser("build-accel", help="Compile C++17 fast rollout simulator (libstonefish_sim.so).")
    p_ba.add_argument("--force", action="store_true")
    p_ba.set_defaults(func=_cmd_build_accel)

    p_sy = sub.add_parser("sync", help="Sync pinned Arknights gamedata from upstream.")
    p_sy.add_argument("--server", default="kr")
    p_sy.add_argument("--ref", default=None)
    p_sy.add_argument("--force", action="store_true")
    p_sy.set_defaults(func=_cmd_sync)

    p_bd = sub.add_parser("build", help="Rebuild artifacts/operators.json from synced gamedata.")
    p_bd.add_argument("--server", default="kr")
    p_bd.set_defaults(func=_cmd_build)

    p_ls = sub.add_parser("list-stages", help="List available playable Arknights stages.")
    p_ls.add_argument("--type", default=None)
    p_ls.add_argument("--difficulty", choices=("easy", "hard"), default=None)
    p_ls.add_argument("--prefix", default=None)
    p_ls.add_argument("--limit", type=int, default=40)
    p_ls.set_defaults(func=_cmd_list_stages)

    p_si = sub.add_parser("stage-info", help="Inspect stage geometry, stats, and ASCII layout.")
    p_si.add_argument("stage")
    p_si.add_argument("--max-rarity", type=int, default=4)
    p_si.set_defaults(func=_cmd_stage_info)

    p_tr = sub.add_parser("train", help="Train interactive TacticalTransformer v3 (PPO + optional BC/SIL/ExIt).")
    p_tr.add_argument("--stages", default="real:lowstar-train")
    p_tr.add_argument("--val-stages", default="real:lowstar-val")
    p_tr.add_argument("--val-pool-seeds", default="0", help="CSV of pool seeds for checkpoint selection (e.g. `0,101,202`).")
    p_tr.add_argument("--preset", choices=("nano", "micro", "tiny", "small", "medium", "large"), default="tiny")
    p_tr.add_argument("--ffn-type", choices=("gelu", "swiglu"), default="gelu")
    p_tr.add_argument(
        "--arch",
        choices=("transformer", "mlp_fast", "deepsets", "gnn", "gnn_spatial", "hybrid_gnn_attn", "spatial_joint"),
        default="transformer",
    )
    p_tr.add_argument("--temporal-wave", action="store_true")
    p_tr.add_argument("--d-model", type=int, default=None)
    p_tr.add_argument("--heads", type=int, default=None)
    p_tr.add_argument("--layers", type=int, default=None)
    p_tr.add_argument("--ff", type=int, default=None)
    p_tr.add_argument("--no-spatial-bias", action="store_true")
    p_tr.add_argument("--enemy-spatial-bias", action="store_true", help="Assign enemy spawn coords in 2D ALiBi.")
    p_tr.add_argument("--min-rarity", type=int, default=1)
    p_tr.add_argument("--max-rarity", type=int, default=4)
    p_tr.add_argument("--auto-only", action="store_true")
    p_tr.add_argument("--roster", default=None, help="Optional UserRoster JSON path to filter owned operators.")
    p_tr.add_argument(
        "--stage-levels",
        action="store_true",
        help="Eval-matched curriculum: play each stage at its own map dangerLevel recommendation.",
    )
    p_tr.add_argument(
        "--level-ladder",
        default=None,
        help="Comma list of phase:level rungs rotated per episode so training spans the eval investment axis (e.g. 0:1,0:10,0:20,0:30,1:20,1:40).",
    )
    p_tr.add_argument("--p1-squad", action="store_true", help="Use deterministic stage-adaptive P1 squad selection.")
    p_tr.add_argument("--p2-template", action="store_true", help="Sample P2 random role-template 12-op squads.")
    p_tr.add_argument("--p1-archetype", choices=("auto", "aoe_phys", "arts_heavy", "anti_air"), default="auto")
    p_tr.add_argument("--squad-model", default=None, help="Optional SquadSelectorTransformer checkpoint path.")
    p_tr.add_argument("--guard-hold", action="store_true", help="Prevent premature HOLD while slots are free and interactive actions/high-ATK waves remain.")
    p_tr.add_argument("--pool-size", type=int, default=12)
    p_tr.add_argument("--pool-seed", type=int, default=0)
    p_tr.add_argument("--fixed-pool", action="store_true")
    p_tr.add_argument("--no-curriculum", action="store_true")
    p_tr.add_argument("--max-tiles", type=int, default=40)
    p_tr.add_argument("--max-deploy", type=int, default=None)
    p_tr.add_argument("--max-steps", type=int, default=36)
    p_tr.add_argument("--wait-max", type=float, default=8.0)
    p_tr.add_argument("--wait-min", type=float, default=2.0)
    p_tr.add_argument("--auto-skip", type=float, default=20.0)
    p_tr.add_argument("--retreat-min-stay", type=float, default=4.0)
    p_tr.add_argument("--updates", type=int, default=80)
    p_tr.add_argument("--episodes", type=int, default=24)
    p_tr.add_argument("--batch-envs", type=int, default=12)
    p_tr.add_argument("--ppo-epochs", type=int, default=3)
    p_tr.add_argument("--minibatch", type=int, default=64)
    p_tr.add_argument("--lr", type=float, default=2.0e-3)
    p_tr.add_argument("--aux-s3-coef", type=float, default=0.25)
    p_tr.add_argument("--ent-start", type=float, default=0.016)
    p_tr.add_argument("--ent-end", type=float, default=0.002)
    p_tr.add_argument("--step-shaping", type=float, default=0.05)
    p_tr.add_argument("--complexity-weight", type=float, default=1.0)
    p_tr.add_argument("--bc-trials", type=int, default=0, help="Heuristic trials/stage to seed Elite 3★ buffer.")
    p_tr.add_argument("--bc-hard-extra", type=int, default=12, help="Extra jittered trials on unsolved train stages.")
    p_tr.add_argument("--bc-epochs", type=int, default=0, help="BC warm-start epochs on seeded 3★ clears.")
    p_tr.add_argument("--bc-lr", type=float, default=3.0e-3)
    p_tr.add_argument("--sil-coef", type=float, default=0.20, help="Elite 3★ Self-Imitation Learning coef (0=off).")
    p_tr.add_argument("--sil-batch", type=int, default=64)
    p_tr.add_argument("--sil-steps", type=int, default=2, help="SIL minibatch steps per PPO epoch.")
    p_tr.add_argument("--sil-per-stage", type=int, default=5)
    p_tr.add_argument("--sil-max-eps", type=int, default=240)
    p_tr.add_argument("--exit-every", type=int, default=0, help="Run hard-stage ExIt discovery every N updates.")
    p_tr.add_argument("--exit-stages", type=int, default=6)
    p_tr.add_argument("--exit-samples", type=int, default=6)
    p_tr.add_argument("--exit-temp", type=float, default=1.10)
    p_tr.add_argument("--rest-rounds", type=int, default=0, help=">0 runs AlphaZero-style ReST-EM 3★ distillation rounds (before optional PPO polish).")
    p_tr.add_argument("--rest-m-steps", type=int, default=140, help="Gradient steps per ReST-EM M-step round.")
    p_tr.add_argument("--rest-rank-mode", choices=("balanced", "safety", "reward", "clicks"), default="balanced", help="EliteStar3Buffer 3★ tie-breaking rule.")
    p_tr.add_argument("--rest-repair-budget", type=int, default=0, help=">0 runs snapshot-rollback repair search on missed canonical stages per ReST round.")
    p_tr.add_argument("--rest-repair-mode", choices=("legacy", "targeted"), default="legacy", help="Repair search flavor for missed stages (targeted = Phase 1 failure-driven).")
    p_tr.add_argument("--rest-buffer", default=None, help="Optional persisted .elite_buf.pt path to warm-load into ReST-EM.")
    p_tr.add_argument("--save-buffer", action="store_true", help="Save <name>.elite_buf.pt after each ReST-EM round.")
    p_tr.add_argument("--dt", type=float, default=0.25)
    p_tr.add_argument("--backend", choices=("auto", "cpp", "python"), default="auto")
    p_tr.add_argument("--threads", type=int, default=1)
    p_tr.add_argument("--seed", type=int, default=42)
    p_tr.add_argument("--name", default="tactical_v3")
    p_tr.add_argument("--ckpt-dir", default=str(CHECKPOINTS_DIR))
    p_tr.add_argument("--resume", default=None)
    p_tr.add_argument("--eval-every", type=int, default=10)
    p_tr.add_argument("--log-every", type=int, default=5)
    p_tr.add_argument("--skip-baselines", action="store_true")
    p_tr.add_argument("--search-k", type=int, default=1)
    p_tr.add_argument("--show-maps", action="store_true")
    p_tr.add_argument("--verify-python", action="store_true")
    p_tr.set_defaults(func=_cmd_train)

    p_ev = sub.add_parser("eval", help="Evaluate a trained TacticalTransformer v3 checkpoint.")
    p_ev.add_argument("checkpoint")
    p_ev.add_argument("--stages", default="real:lowstar-val")
    p_ev.add_argument("--min-rarity", type=int, default=1)
    p_ev.add_argument("--max-rarity", type=int, default=4)
    p_ev.add_argument("--auto-only", action="store_true")
    p_ev.add_argument("--roster", default=None)
    p_ev.add_argument("--pool-size", type=int, default=12)
    p_ev.add_argument("--pool-seed", type=int, default=0)
    p_ev.add_argument("--pool-seeds", default=None)
    p_ev.add_argument("--max-tiles", type=int, default=40)
    p_ev.add_argument("--max-deploy", type=int, default=None)
    p_ev.add_argument("--max-steps", type=int, default=36)
    p_ev.add_argument("--complexity-weight", type=float, default=1.0)
    p_ev.add_argument("--search-k", type=int, default=1)
    p_ev.add_argument("--search-temp", type=float, default=0.85)
    p_ev.add_argument(
        "--search-mode",
        choices=("sample", "portfolio", "repair", "beam", "hybrid", "puct", "targeted"),
        default="sample",
    )
    p_ev.add_argument("--dt", type=float, default=0.25)
    p_ev.add_argument("--backend", choices=("auto", "cpp", "python"), default="auto")
    p_ev.add_argument("--threads", type=int, default=1)
    p_ev.add_argument("--baselines", action="store_true")
    p_ev.add_argument("--show-maps", action="store_true")
    p_ev.add_argument("--verify-python", action="store_true")
    p_ev.add_argument(
        "--verify-top-m",
        type=int,
        default=6,
        help="Max distinct top safety-ranked C++ candidates to rerank in Python when --verify-python and --search-k > 1 (1 = legacy single replay).",
    )
    p_ev.add_argument("--guard-hold", action="store_true", help="Prevent premature HOLD while slots are free and interactive actions/high-ATK waves remain.")
    p_ev.add_argument("--stage-pool", action="store_true", help="Select a deterministic stage-aware 12-op squad (extra DP batteries on tight/zero-DP stages, anti-air on drone maps, Arts on armor).")
    p_ev.add_argument("--p1-squad", action="store_true", help="Select a deterministic stage-adaptive P1 squad (DP battery, AoE guard, Cuora/Dur-nar, AoE medic, AoE/Arts/AA ranged).")
    p_ev.add_argument("--p2-template", action="store_true", help="Sample P2 random role-template 12-op squads (2 VG + 2 G + 1 pure D + 1 heal D + 2 S + 2 C + 2 M with 0-4 Sup/Spec swaps).")
    p_ev.add_argument("--p1-archetype", choices=("auto", "aoe_phys", "arts_heavy", "anti_air"), default="auto")
    p_ev.add_argument("--squad-model", default=None, help="Optional SquadSelectorTransformer checkpoint path.")
    p_ev.add_argument(
        "--level-offset",
        type=int,
        default=0,
        help="Add N levels to each map's recommended level (rarity-compensation allowance).",
    )
    p_ev.add_argument(
        "--stage-levels",
        action="store_true",
        help="Play each map at its own dangerLevel recommendation (gate definition). Without this the eval uses one fixed roster level.",
    )
    p_ev.set_defaults(func=_cmd_eval)

    p_bn = sub.add_parser("bench", help="Benchmark C++17 interactive sim, Python timeline replay & NN.")
    p_bn.add_argument("--stage", default="2-7")
    p_bn.add_argument("--preset", choices=("nano", "micro", "tiny", "small", "medium", "large"), default="tiny")
    p_bn.add_argument("--ffn-type", choices=("gelu", "swiglu"), default="gelu")
    p_bn.add_argument("--max-rarity", type=int, default=4)
    p_bn.add_argument("--pool-size", type=int, default=12)
    p_bn.add_argument("--dt", type=float, default=0.25)
    p_bn.add_argument("--threads", type=int, default=1)
    p_bn.add_argument("--py-runs", type=int, default=2)
    p_bn.add_argument("--cpp-runs", type=int, default=20)
    p_bn.set_defaults(func=_cmd_bench)

    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
