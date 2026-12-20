"""Fixed a-priori M=4 squad portfolio offline P1 solver + click-pruned certificate writer."""

from __future__ import annotations

import argparse
import gc
import json
import re
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from src.click_pruner import count_timeline_clicks, current_git_head, prune_timeline_clicks, write_verified_certificate
from src.level_policy import stage_level_provenance, stage_recommendations
from src.rl_env import TacticalDeploymentEnv, catalog_with_levels, load_prepared_stages
from src.rl_model import TacticalTransformer
from src.rl_train import evaluate_policy
from src.squad_selector import SquadSelectorTransformer

PORTFOLIO_ARMS: tuple[str, ...] = (
    "p1_auto",
    "p1_aoe_phys",
    "p1_arts_heavy",
    "squad_xfmr_greedy",
)
PORTFOLIO_ARMS_M5: tuple[str, ...] = (
    "p1_auto",
    "p1_aoe_phys",
    "p1_arts_heavy",
    "p1_anti_air",
    "squad_xfmr_greedy",
)


def _clicks(o: Any) -> int:
    return int(o.total_deploys + o.manual_skill_casts + o.retreat_count)


def _quartiles(vals: list[int]) -> dict[str, float | int] | None:
    if not vals:
        return None
    arr = np.sort(np.asarray(vals, dtype=np.float64))
    return {
        "n": int(len(arr)),
        "min": int(arr[0]),
        "q1": round(float(np.percentile(arr, 25)), 2),
        "median": round(float(np.percentile(arr, 50)), 2),
        "q3": round(float(np.percentile(arr, 75)), 2),
        "max": int(arr[-1]),
        "mean": round(float(np.mean(arr)), 2),
    }


def _safe_stage_filename(code: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", code)


def _summarize_arm_outcomes(outs: Sequence[Any]) -> dict[str, Any]:
    n = max(1, len(outs))
    s3 = sum(1 for o in outs if int(o.stars) == 3)
    s2 = sum(1 for o in outs if int(o.stars) == 2)
    clr = sum(1 for o in outs if bool(o.cleared))
    clks_all = [_clicks(o) for o in outs]
    clks_3 = [_clicks(o) for o in outs if int(o.stars) == 3]
    return {
        "n": len(outs),
        "s3": s3,
        "s2": s2,
        "clr": clr,
        "star3_rate": round(s3 / n, 4),
        "clear_rate": round(clr / n, 4),
        "W": round((s3 + 0.5 * s2) / n, 4),
        "mean_clicks": round(sum(clks_all) / n, 2),
        "clicks_3star": _quartiles(clks_3),
        "per_stage": {
            str(o.stage_code): {
                "stars": int(o.stars),
                "clr": bool(o.cleared),
                "clicks": _clicks(o),
                "deploys": int(o.total_deploys),
                "skills": int(o.manual_skill_casts),
                "retreats": int(o.retreat_count),
                "k": int(o.enemies_killed),
                "tot": int(o.total_enemies),
                "lk": int(o.leaked_count),
                "d": int(o.ally_deaths),
            }
            for o in outs
        },
    }


def run_p1_portfolio(
    *,
    stage_specs: Sequence[str],
    policy_ckpt: Path = Path("checkpoints/v4_p1_4star_s1.best.pt"),
    policy_ckpts: Sequence[Path] | None = None,
    squad_ckpt: Path = Path("checkpoints/v4_squad_xfmr.best.pt"),
    arms: Sequence[str] = PORTFOLIO_ARMS,
    search_k: int = 24,
    search_mode: str = "hybrid",
    verify_top_m: int = 6,
    prune_clicks: bool = True,
    prune_max_passes: int = 2,
    prune_max_sec: float = 30.0,
    cert_dir: Path | None = None,
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Run fixed a-priori M-squad P1 portfolio with exact-Python certification & click pruning."""
    torch.set_num_threads(1)
    t_start = time.perf_counter()
    git_head = current_git_head()

    ckpts = [Path(p) for p in policy_ckpts] if policy_ckpts else [Path(policy_ckpt)]
    multi_policy = len(ckpts) >= 2
    per_k = max(1, int(search_k) // len(ckpts)) if multi_policy else int(search_k)
    per_vtm = max(1, int(verify_top_m) // len(ckpts)) if multi_policy else int(verify_top_m)

    stages, cat4 = load_prepared_stages(
        list(stage_specs), min_rarity=1, max_rarity=4, dt=0.25, max_tiles=40, warm_ranges=False
    )
    recs = {c: v for c, v in stage_recommendations().items() if v is not None}
    prov_map = stage_level_provenance()
    sq_mod, _ = SquadSelectorTransformer.load_checkpoint(squad_ckpt)
    sq_mod.eval()

    ps_by_code = {str(ps.stage.code): ps for ps in stages}
    stage_codes = [str(ps.stage.code) for ps in stages]
    roster_cache: dict[tuple[int, int], Any] = {}

    def _stage_roster(code: str) -> Any:
        rung = recs.get(code)
        if rung is None:
            return None
        cached = roster_cache.get(rung)
        if cached is None:
            cached = catalog_with_levels(cat4, rung[0], rung[1]).roster
            roster_cache[rung] = cached
        return cached

    result: dict[str, Any] = {
        "meta": {
            "stage_specs": list(stage_specs),
            "n_maps": len(stage_codes),
            "policy_ckpt": str(ckpts[0]),
            "policy_ckpts": [str(p) for p in ckpts],
            "per_policy_search_k": int(per_k),
            "per_policy_verify_top_m": int(per_vtm),
            "squad_ckpt": str(squad_ckpt),
            "arms": list(arms),
            "search_k": int(search_k),
            "search_mode": str(search_mode),
            "verify_top_m": int(verify_top_m),
            "verify_backend": "python",
            "prune_clicks": bool(prune_clicks),
            "git_head": git_head,
        },
        "arms": {},
        "portfolio": {},
    }

    def _save() -> None:
        if out_json is not None:
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    # Store full Python EpisodeOutcome & squad pool per (code, arm_key) so winner can be pruned without re-searching.
    best_candidates: dict[str, list[tuple[str, str, Any, list[int]]]] = {c: [] for c in stage_codes}

    for ckpt_path in ckpts:
        policy, _ = TacticalTransformer.load_checkpoint(ckpt_path)
        policy.eval()
        for arm in arms:
            arm_key = f"{arm}@{ckpt_path.stem}" if multi_policy else arm
            if arm in ("p1_auto", "p1_aoe_phys", "p1_arts_heavy", "p1_anti_air", "anti_air"):
                arch = arm.removeprefix("p1_")
                kw: dict[str, Any] = {"use_p1_squad": True, "p1_archetype": arch, "squad_selector": None}
            elif arm == "squad_xfmr_greedy":
                kw = {"use_p1_squad": False, "p1_archetype": "auto", "squad_selector": sq_mod}
            else:
                raise ValueError(f"Unknown portfolio arm: {arm}")

            env = TacticalDeploymentEnv(
                stages,
                cat4,
                pool_size=12,
                backend="cpp",
                max_tiles=40,
                guard_premature_hold=True,
                stage_levels=recs,
                **kw,
            )
            try:
                t0 = time.perf_counter()
                res = evaluate_policy(
                    policy,
                    env,
                    pool_seeds=[0],
                    search_k=per_k,
                    search_mode=str(search_mode),
                    verify_backend="python",
                    verify_top_m=per_vtm,
                    search_seed=0,
                )
                el = round(time.perf_counter() - t0, 1)
                outs = list(res.outcomes)
                arm_rec = _summarize_arm_outcomes(outs)
                arm_rec["elapsed_sec"] = el
                arm_rec["policy_ckpt"] = str(ckpt_path)
                result["arms"][arm_key] = arm_rec

                for si, o in enumerate(outs):
                    pool_idx = env.default_pool_for_stage(si)
                    best_candidates[str(o.stage_code)].append((arm_key, str(ckpt_path), o, pool_idx))

                print(
                    f"[portfolio {stage_specs[0]} | {arm_key:<36}] 3★={arm_rec['s3']:2d}/{len(stage_codes)} "
                    f"({arm_rec['star3_rate']*100:5.1f}%) clr={arm_rec['clr']:2d} W={arm_rec['W']*100:5.1f}% "
                    f"clk={arm_rec['mean_clicks']:4.1f} ({el}s)",
                    flush=True,
                )
                _save()
            finally:
                env.close()

    # Aggregate fixed-arm best-per-map selection + backward click pruning + verified JSON certificates
    per_map_summary: dict[str, dict[str, Any]] = {}
    clicks_before_3star: list[int] = []
    clicks_after_3star: list[int] = []
    solved_3_codes: list[str] = []
    cleared_non3_codes: list[str] = []
    unsolved_codes: list[str] = []
    certs_written: list[str] = []
    n3 = 0
    n2 = 0
    nclr = 0

    for code in stage_codes:
        cands = best_candidates[code]
        if not cands:
            continue
        win_arm, win_ckpt, win_out, win_pool = max(
            cands,
            key=lambda it: (
                int(it[2].stars),
                int(bool(it[2].cleared)),
                -int(it[2].leaked_count),
                -int(it[2].ally_deaths),
                -_clicks(it[2]),
            ),
        )
        stars = int(win_out.stars)
        clr = bool(win_out.cleared)
        if clr:
            nclr += 1
        clk_raw, bd_raw = count_timeline_clicks(win_out.timeline)
        clk_final = clk_raw
        bd_final = dict(bd_raw)
        cert_file = None

        if stars == 3 and win_out.timeline:
            n3 += 1
            solved_3_codes.append(code)
            clicks_before_3star.append(clk_raw)
            ps = ps_by_code[code]
            st_roster = _stage_roster(code)
            squad_cids = [str(cat4.char_ids[ci]) for ci in win_pool]

            if prune_clicks:
                pr = prune_timeline_clicks(
                    ps,
                    st_roster,
                    win_out.timeline,
                    max_passes=prune_max_passes,
                    max_sec=prune_max_sec,
                )
                if pr.verified_3star:
                    clk_final = int(pr.clicks_after)
                    bd_final = dict(pr.breakdown_after)
                    final_tl = pr.timeline
                    final_py = pr.outcome_py
                else:
                    final_tl = tuple(ev for ev in win_out.timeline if ev.kind != "HOLD")
                    final_py = pr.outcome_py
            else:
                from src.click_pruner import replay_timeline_python

                final_tl = tuple(ev for ev in win_out.timeline if ev.kind != "HOLD")
                final_py = replay_timeline_python(ps, st_roster, final_tl)

            clicks_after_3star.append(clk_final)
            if cert_dir is not None:
                cpath = cert_dir / f"{_safe_stage_filename(code)}.cert.json"
                write_verified_certificate(
                    cpath,
                    stage_code=code,
                    danger_level=recs.get(code),
                    provenance=str(prov_map.get(code, "unknown")),
                    policy_checkpoint=win_ckpt,
                    squad_arm=win_arm,
                    squad_char_ids=squad_cids,
                    timeline=final_tl,
                    py_res=final_py,
                    clicks_before=clk_raw,
                    clicks_after=clk_final,
                    clicks_breakdown=bd_final,
                    dt=float(ps.packed_sim.dt),
                    git_head=git_head,
                )
                cert_file = str(cpath)
                certs_written.append(cert_file)
        elif clr:
            cleared_non3_codes.append(code)
            if stars == 2:
                n2 += 1
        else:
            unsolved_codes.append(code)

        per_map_summary[code] = {
            "winning_arm": win_arm,
            "winning_ckpt": win_ckpt,
            "stars": stars,
            "clr": clr,
            "k": int(win_out.enemies_killed),
            "tot": int(win_out.total_enemies),
            "lk": int(win_out.leaked_count),
            "d": int(win_out.ally_deaths),
            "clicks_before": clk_raw,
            "clicks_after": clk_final,
            "clicks_breakdown": bd_final,
            "cert_file": cert_file,
        }

    best_single_arm = max(
        result["arms"].items(),
        key=lambda kv: (int(kv[1]["s3"]), float(kv[1]["W"]), int(kv[1]["clr"])),
    )[0]
    best_single_s3 = int(result["arms"][best_single_arm]["s3"])
    n = max(1, len(stage_codes))

    result["portfolio"] = {
        "n_maps": len(stage_codes),
        "best_single_arm": best_single_arm,
        "best_single_arm_s3": best_single_s3,
        "portfolio_s3": n3,
        "portfolio_gain_maps": n3 - best_single_s3,
        "portfolio_3star_rate": round(n3 / n, 4),
        "portfolio_clear_count": nclr,
        "portfolio_clear_rate": round(nclr / n, 4),
        "portfolio_W": round((n3 + 0.5 * n2) / n, 4),
        "clicks_3star_before_prune": _quartiles(clicks_before_3star),
        "clicks_3star_after_prune": _quartiles(clicks_after_3star),
        "certs_written_count": len(certs_written),
        "solved_3star_codes": solved_3_codes,
        "cleared_non3_codes": cleared_non3_codes,
        "unsolved_codes": unsolved_codes,
        "per_map": per_map_summary,
    }
    result["meta"]["total_elapsed_sec"] = round(time.perf_counter() - t_start, 1)
    _save()
    pf = result["portfolio"]
    print(
        f"[PORTFOLIO DONE {stage_specs[0]}] single({best_single_arm})={best_single_s3}/{len(stage_codes)} -> "
        f"portfolio={n3}/{len(stage_codes)} ({pf['portfolio_3star_rate']*100:.1f}%, +{pf['portfolio_gain_maps']} maps), "
        f"W={pf['portfolio_W']*100:.1f}%, clr={nclr}/{len(stage_codes)}, "
        f"clicks_before={pf['clicks_3star_before_prune']}, clicks_after={pf['clicks_3star_after_prune']}",
        flush=True,
    )
    del stages
    gc.collect()
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description="Run fixed M=4 P1 portfolio + click pruner.")
    ap.add_argument("--stages", required=True)
    ap.add_argument("--policy-ckpt", default="checkpoints/v4_p1_4star_s1.best.pt")
    ap.add_argument("--policy-ckpts", default=None, help="Optional comma-separated multi-policy budget-split checkpoints.")
    ap.add_argument("--squad-ckpt", default="checkpoints/v4_squad_xfmr.best.pt")
    ap.add_argument("--arms", default=None, help="Optional comma-separated portfolio arms (default M=4).")
    ap.add_argument("--search-k", type=int, default=24)
    ap.add_argument("--search-mode", default="hybrid")
    ap.add_argument("--verify-top-m", type=int, default=6)
    ap.add_argument("--no-prune", action="store_true")
    ap.add_argument("--prune-max-passes", type=int, default=2)
    ap.add_argument("--prune-max-sec", type=float, default=30.0)
    ap.add_argument("--cert-dir", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    specs = [s.strip() for s in args.stages.split(",") if s.strip()]
    multi_ckpts = (
        [Path(p.strip()) for p in args.policy_ckpts.split(",") if p.strip()]
        if args.policy_ckpts
        else None
    )
    arms_list = tuple(a.strip() for a in args.arms.split(",") if a.strip()) if args.arms else PORTFOLIO_ARMS
    run_p1_portfolio(
        stage_specs=specs,
        policy_ckpt=Path(args.policy_ckpt),
        policy_ckpts=multi_ckpts,
        squad_ckpt=Path(args.squad_ckpt),
        arms=arms_list,
        search_k=args.search_k,
        search_mode=args.search_mode,
        verify_top_m=args.verify_top_m,
        prune_clicks=not args.no_prune,
        prune_max_passes=args.prune_max_passes,
        prune_max_sec=args.prune_max_sec,
        cert_dir=Path(args.cert_dir) if args.cert_dir else None,
        out_json=Path(args.out),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
