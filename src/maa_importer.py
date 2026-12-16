"""Split-disjoint MAA Copilot <=4★ guide importer with exact Python `battle_sim` admission."""

from __future__ import annotations

import argparse
import gc
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import torch

from src.level_policy import stage_recommendations
from src.rl_env import (
    DIR_FEAT_DIM,
    PAIR_TILE_FEAT_DIM,
    REAL_HARD_VAL_STAGES,
    REAL_LOWSTAR_S2_STAGES,
    REAL_LOWSTAR_SIDESTORY_STAGES,
    REAL_LOWSTAR_VAL_STAGES,
    EpisodeOutcome,
    TacticalDeploymentEnv,
    UnitCatalog,
    expand_stage_specs,
    load_prepared_stages,
)
from src.rl_train import EliteStar3Buffer
from src.stage import StageRepository

FROZEN_HOLDOUT_CODES: frozenset[str] = frozenset(
    set(REAL_LOWSTAR_VAL_STAGES)
    | set(REAL_LOWSTAR_S2_STAGES)
    | set(REAL_LOWSTAR_SIDESTORY_STAGES)
    | set(REAL_HARD_VAL_STAGES)
)

DEFAULT_ALLOWED_SPECS: tuple[str, ...] = ("real:lowstar-train", "real:easy-ch56")
DEFAULT_ZOOT_ROOT = Path("data/zoot-plus-store")
DEFAULT_CN_MAP_PATH = Path("data/cn_char_names.json")
DIR_MAP: dict[str, int] = {"right": 0, "down": 1, "left": 2, "up": 3, "none": 0, "": 0}


def validate_no_frozen_holdout_codes(stage_codes: Sequence[str]) -> None:
    """Reject any held-out gate code so evaluation splits remain uncontaminated."""
    overlap = sorted(c for c in stage_codes if c in FROZEN_HOLDOUT_CODES)
    if overlap:
        raise ValueError(
            f"Refusing to import frozen held-out gate stage(s) into training data: {overlap}"
        )


def _folder_to_code(folder: str) -> str:
    return re.sub(r"[（(][^）)]*[）)]$", "", folder.strip()).strip()


def build_catalog_skill_index(
    catalog: UnitCatalog,
) -> tuple[dict[tuple[str, int], int], dict[str, int]]:
    """Map `(char_id, skill_slot)` and fallback `char_id` to `UnitCatalog` indices."""
    cid_skill_to_ci: dict[tuple[str, int], int] = {}
    cid_fallback_ci: dict[str, int] = {}
    for ci, lo in enumerate(catalog.loadouts):
        cid = lo.operator.char_id
        cid_skill_to_ci[(cid, int(lo.skill_slot))] = ci
        cid_fallback_ci.setdefault(cid, ci)
    return cid_skill_to_ci, cid_fallback_ci


def collect_split_disjoint_guides(
    allowed_codes: Sequence[str],
    *,
    zoot_root: Path = DEFAULT_ZOOT_ROOT,
    cn_map_path: Path = DEFAULT_CN_MAP_PATH,
    repo: StageRepository | None = None,
    max_per_stage: int = 3,
    allow_all_train_splits: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """Collect non-CM, no-group pure <=4★ MAA guides strictly within `allowed_codes`."""
    validate_no_frozen_holdout_codes(allowed_codes)
    if not allow_all_train_splits:
        pass  # Caller explicitly scoped allowed_codes above; holdout guard already enforced.
    if not zoot_root.exists() or not cn_map_path.exists():
        raise FileNotFoundError(
            f"Missing MAA guide corpus ({zoot_root}) or CN operator map ({cn_map_path})."
        )

    cn_map: dict[str, dict[str, Any]] = json.loads(cn_map_path.read_text(encoding="utf-8"))
    st_repo = repo or StageRepository()
    st_repo._ensure_tables()
    assert st_repo._stage_table is not None

    sid_to_code: dict[str, str] = {}
    code_to_sid: dict[str, str] = {}
    for sid, meta in st_repo._stage_table.items():
        code = str(meta.get("code") or "").strip()
        if code:
            sid_to_code[sid] = code
            if not sid.endswith("#f#") and str(meta.get("difficulty") or "") != "FOUR_STAR":
                code_to_sid.setdefault(code, sid)

    allowed_set = set(allowed_codes)
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for fp in sorted(zoot_root.rglob("*.json")):
        try:
            doc = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(doc, dict) or int(doc.get("difficulty") or 0) == 2:
            continue
        if doc.get("groups"):
            continue

        st_name = str(doc.get("stage_name") or "").strip()
        code = sid_to_code.get(st_name) or (
            sid_to_code.get(st_name[:-5]) if st_name.endswith("_perm") else None
        )
        if code is None:
            cand = _folder_to_code(fp.parent.name)
            if cand in code_to_sid:
                code = cand
        if code not in allowed_set:
            continue

        opers = list(doc.get("opers") or [])
        actions = list(doc.get("actions") or [])
        if not opers or len(opers) > 12 or not actions:
            continue
        n_deploys = sum(1 for a in actions if str(a.get("type") or "") == "Deploy")
        if n_deploys < 1:
            continue  # Skip empty/dummy 0-deploy entries.

        parsed_ops: list[dict[str, Any]] = []
        valid = True
        seen_cids: set[str] = set()
        for op in opers:
            nm = str(op.get("name") or "").strip()
            info = cn_map.get(nm)
            if info is None or int(info["rarity"]) > 4:
                valid = False
                break
            cid = str(info["char_id"])
            if cid in seen_cids:
                continue
            seen_cids.add(cid)
            parsed_ops.append({
                "name": nm,
                "char_id": cid,
                "rarity": int(info["rarity"]),
                "skill": int(op.get("skill") or 1),
                "skill_usage": int(op.get("skill_usage") or 0),
                "skill_times": int(op.get("skill_times") or 1),
            })
        if not valid or not parsed_ops:
            continue

        guide_clicks = sum(
            1 for a in actions if str(a.get("type") or "") in ("Deploy", "Skill", "Retreat")
        )
        buckets[code].append({
            "code": code,
            "file": str(fp.relative_to(zoot_root)),
            "opers": parsed_ops,
            "actions": actions,
            "guide_clicks": guide_clicks,
        })

    out: dict[str, list[dict[str, Any]]] = {}
    cap = max(1, int(max_per_stage))
    for code, recs in buckets.items():
        recs.sort(key=lambda x: (x["guide_clicks"], len(x["opers"]), x["file"]))
        out[code] = recs[:cap]
    return out


def pad_guide_pool_to_size(
    guide: dict[str, Any],
    stage: Any,
    catalog: UnitCatalog,
    cid_skill_to_ci: dict[tuple[str, int], int],
    cid_fallback_ci: dict[str, int],
    *,
    pool_size: int = 12,
) -> tuple[list[int], dict[str, int], dict[int, dict[str, int]]] | None:
    """Resolve guide operators to `catalog` indices and pad with distinct `select_p1_squad` fillers."""
    pool_indices: list[int] = []
    used_cids: set[str] = set()
    name_to_u: dict[str, int] = {}
    u_skill_cfg: dict[int, dict[str, int]] = {}

    for op in guide["opers"]:
        cid = str(op["char_id"])
        sk = int(op["skill"])
        ci = cid_skill_to_ci.get((cid, sk))
        if ci is None and sk == 1:
            ci = cid_skill_to_ci.get((cid, 0))
        if ci is None:
            ci = cid_fallback_ci.get(cid)
        if ci is None or cid in used_cids:
            return None
        u = len(pool_indices)
        pool_indices.append(ci)
        used_cids.add(cid)
        name_to_u[op["name"]] = u
        u_skill_cfg[u] = {
            "usage": int(op["skill_usage"]),
            "times": max(1, int(op["skill_times"])),
            "casts": 0,
        }

    if len(pool_indices) < pool_size:
        fillers = catalog.select_p1_squad(stage, pool_size=pool_size)
        for ci in fillers:
            cid = catalog.char_ids[ci]
            if cid not in used_cids:
                pool_indices.append(ci)
                used_cids.add(cid)
                if len(pool_indices) >= pool_size:
                    break
    if len(pool_indices) < pool_size:
        for ci in range(catalog.size):
            cid = catalog.char_ids[ci]
            if cid not in used_cids:
                pool_indices.append(ci)
                used_cids.add(cid)
                if len(pool_indices) >= pool_size:
                    break

    return pool_indices[:pool_size], name_to_u, u_skill_cfg


def _run_on_policy_guide_attempt(
    guide: dict[str, Any],
    ps: Any,
    cat4: UnitCatalog,
    pool_indices: list[int],
    name_to_u: dict[str, int],
    u_skill_cfg_init: dict[int, dict[str, int]],
    recs: dict[str, tuple[int, int] | None],
    *,
    wait_min_sec: float,
    wait_max_sec: float,
    auto_skip_sec: float,
    max_steps: int,
) -> tuple[EpisodeOutcome, list[tuple[Any, ...]]]:
    """Execute MAA action queue inside `TacticalDeploymentEnv` and record `_RawTrans` transitions."""
    env = TacticalDeploymentEnv(
        [ps],
        cat4,
        pool_size=len(pool_indices),
        default_pool_indices=pool_indices,
        backend="cpp",
        max_tiles=40,
        max_steps=max_steps,
        wait_min_sec=wait_min_sec,
        wait_max_sec=wait_max_sec,
        auto_skip_idle_sec=auto_skip_sec,
        allow_empty_stop=True,
        guard_premature_hold=False,
        stage_levels=recs,
    )
    try:
        obs = env.reset(0, pool_indices=pool_indices)
        cur = env._cur
        nu = len(pool_indices)
        rc_to_t = {(cell.row, cell.col): i for i, cell in enumerate(cur.tiles)}
        u_cfg = {u: dict(v) for u, v in u_skill_cfg_init.items()}
        zero_pf = torch.zeros((env.max_tiles, PAIR_TILE_FEAT_DIM), dtype=torch.float32)
        zero_df = torch.zeros((4, DIR_FEAT_DIM), dtype=torch.float32)

        actions = list(guide["actions"])
        q_idx = 0
        daemon_on = False
        assert env._sess is not None
        prev_dp = float(env._sess.cur_dp)
        dp_gained = 0.0
        gate_opened_at: float | None = None
        action_wait_start: float | None = None
        last_action_end_t = 0.0
        board_rc_to_u: dict[tuple[int, int], int] = {}
        transitions: list[tuple[Any, ...]] = []
        last_res = env._sess.get_result()
        prev_kills = int(last_res.enemies_killed)

        def _record_and_step(act_id: int, t_idx: int = 0, d_idx: int = 0) -> tuple[dict[str, torch.Tensor], bool]:
            nonlocal prev_dp, dp_gained, prev_kills
            is_dep = act_id < nu
            pf = env.tile_pair_features(act_id) if is_dep else zero_pf
            df = env.dir_features(act_id, t_idx) if is_dep else zero_df
            safe_u = min(act_id, nu - 1)
            t_mask = obs["tile_action_mask"][safe_u]
            n_obs, rw, done, _ = env.step(act_id, t_idx, d_idx)
            transitions.append((obs, t_mask, pf, df, act_id, t_idx, d_idx, 0.0, 0.0, rw))
            if not done and env._sess is not None:
                res_now = env._sess.get_result()
                prev_kills = int(res_now.enemies_killed)
            if act_id < nu and env._sess is not None:
                prev_dp = float(env._sess.cur_dp)
                dp_gained = 0.0
            return n_obs, done

        def _resolve_u(act: dict[str, Any]) -> int | None:
            nm = str(act.get("name") or "").strip()
            if nm in name_to_u:
                return name_to_u[nm]
            loc = act.get("location")
            if isinstance(loc, list) and len(loc) == 2:
                return board_rc_to_u.get((int(loc[1]), int(loc[0])))
            return None

        while not env._done and len(transitions) < max_steps - 1:
            if env._obs_dirty:
                env._refresh_cpp_obs()
            now_t = float(env._sess.cur_time)
            cur_dp = float(env._sess.cur_dp)
            dp_gained += max(0.0, cur_dp - prev_dp)
            prev_dp = cur_dp

            for rc_k, u_k in list(board_rc_to_u.items()):
                if env._unit_dyn[u_k, 1] < 0.5:
                    board_rc_to_u.pop(rc_k, None)

            acted = False
            # 1) Fire automatic MAA skills if ready
            for u_i in sorted(u_cfg):
                if not env._legal_skill[u_i]:
                    continue
                cfg_u = u_cfg[u_i]
                want = (
                    daemon_on
                    or (cfg_u["usage"] == 1)
                    or (cfg_u["usage"] == 2 and cfg_u["casts"] < cfg_u["times"])
                )
                if want:
                    obs, done = _record_and_step(env.act_skill_offset + u_i)
                    cfg_u["casts"] += 1
                    acted = True
                    if done:
                        break
            if env._done:
                break

            # 2) Check queue head
            while q_idx < len(actions) and not env._done:
                a = actions[q_idx]
                atype = str(a.get("type") or "")
                if atype in ("SpeedUp", "MoveCamera", "Output", "BulletTime", "Multithreading", "CameraMoving", ""):
                    q_idx += 1
                    gate_opened_at = None
                    action_wait_start = None
                    continue
                if atype == "SkillDaemon":
                    daemon_on = True
                    q_idx += 1
                    gate_opened_at = None
                    action_wait_start = None
                    continue
                if atype == "SkillUsage":
                    u_i = _resolve_u(a)
                    if u_i is not None:
                        u_cfg[u_i]["usage"] = int(a.get("skill_usage") or 0)
                        if "skill_times" in a:
                            u_cfg[u_i]["times"] = max(1, int(a["skill_times"]))
                    q_idx += 1
                    gate_opened_at = None
                    action_wait_start = None
                    continue

                if action_wait_start is None:
                    action_wait_start = now_t
                req_kills = int(a.get("kills") or 0)
                req_costs = float(a.get("costs") or 0)
                req_dcost = float(a.get("cost_changes") or 0)
                pre_delay = float(a.get("pre_delay") or 0) / 1000.0
                rear_delay = float(a.get("rear_delay") or 0) / 1000.0

                gates_ok = (
                    prev_kills >= req_kills
                    and float(env._sess.cur_dp) + 1e-4 >= req_costs
                    and dp_gained + 1e-4 >= req_dcost
                    and now_t >= last_action_end_t - 1e-6
                )
                if not gates_ok:
                    if now_t - action_wait_start > 90.0:
                        q_idx += 1
                        gate_opened_at = None
                        action_wait_start = None
                        continue
                    break

                if gate_opened_at is None:
                    gate_opened_at = now_t
                if now_t + 1e-6 < gate_opened_at + pre_delay:
                    break

                if env._obs_dirty:
                    env._refresh_cpp_obs()
                if atype == "Deploy":
                    u_i = _resolve_u(a)
                    loc = a.get("location")
                    if u_i is None or not (isinstance(loc, list) and len(loc) == 2):
                        q_idx += 1
                        gate_opened_at = None
                        action_wait_start = None
                        continue
                    rr, cc = int(loc[1]), int(loc[0])
                    t_idx = rc_to_t.get((rr, cc))
                    if t_idx is None or not env._unit_tile_legal[u_i, t_idx]:
                        q_idx += 1
                        gate_opened_at = None
                        action_wait_start = None
                        continue
                    if env._legal_deploy[u_i] and env._tile_dyn[t_idx, 0] < 0.5:
                        d_idx = DIR_MAP.get(str(a.get("direction") or "right").lower(), 0)
                        obs, _ = _record_and_step(u_i, t_idx, d_idx)
                        board_rc_to_u[(rr, cc)] = u_i
                        last_action_end_t = now_t + rear_delay
                        gate_opened_at = None
                        action_wait_start = None
                        q_idx += 1
                        acted = True
                    break

                if atype == "Skill":
                    u_i = _resolve_u(a)
                    if u_i is None or env.catalog.templates[pool_indices[u_i]].skill_trigger == 0:
                        q_idx += 1
                        gate_opened_at = None
                        action_wait_start = None
                        continue
                    if env._legal_skill[u_i]:
                        obs, _ = _record_and_step(env.act_skill_offset + u_i)
                        u_cfg[u_i]["casts"] += 1
                        last_action_end_t = now_t + rear_delay
                        gate_opened_at = None
                        action_wait_start = None
                        q_idx += 1
                        acted = True
                    elif now_t - action_wait_start > 45.0:
                        q_idx += 1
                        gate_opened_at = None
                        action_wait_start = None
                        continue
                    break

                if atype == "Retreat":
                    u_i = _resolve_u(a)
                    if u_i is None:
                        q_idx += 1
                        gate_opened_at = None
                        action_wait_start = None
                        continue
                    if env._legal_retreat[u_i]:
                        obs, _ = _record_and_step(env.act_retreat_offset + u_i)
                        for rc_k, u_k in list(board_rc_to_u.items()):
                            if u_k == u_i:
                                board_rc_to_u.pop(rc_k, None)
                        last_action_end_t = now_t + rear_delay
                        gate_opened_at = None
                        action_wait_start = None
                        q_idx += 1
                        acted = True
                    elif now_t - action_wait_start > 45.0:
                        q_idx += 1
                        gate_opened_at = None
                        action_wait_start = None
                        continue
                    break

                q_idx += 1
                gate_opened_at = None
                action_wait_start = None

            if env._done:
                break
            if not acted:
                has_auto_pending = daemon_on or any(
                    v["usage"] == 1 or (v["usage"] == 2 and v["casts"] < v["times"])
                    for u_k, v in u_cfg.items()
                    if env._unit_dyn[u_k, 1] > 0.5
                )
                if q_idx >= len(actions) and not has_auto_pending:
                    obs, done = _record_and_step(env.act_hold_id)
                    break
                obs, done = _record_and_step(env.act_wait_id)
                if done:
                    break

        if not env._done:
            obs, _ = _record_and_step(env.act_hold_id)

        py_out = env.evaluate_current("python")
        return py_out, transitions
    finally:
        env.close()


def build_verified_maa_buffer(
    *,
    stage_specs: Sequence[str] = DEFAULT_ALLOWED_SPECS,
    out_path: Path = Path("checkpoints/zoot_easy_train_verified.elite_buf.pt"),
    report_path: Path | None = None,
    max_guides_per_stage: int = 3,
    max_total_eps: int = 160,
    max_steps_admit: int = 32,
    max_wait_frac: float = 0.50,
    zoot_root: Path = DEFAULT_ZOOT_ROOT,
    cn_map_path: Path = DEFAULT_CN_MAP_PATH,
) -> tuple[EliteStar3Buffer, dict[str, Any]]:
    """Build an exact-Python 3★-verified `EliteStar3Buffer` from split-disjoint MAA guides."""
    torch.set_num_threads(1)
    repo = StageRepository()
    codes = expand_stage_specs(stage_specs, repo=repo)
    validate_no_frozen_holdout_codes(codes)

    cat4 = UnitCatalog.from_artifacts(min_rarity=1, max_rarity=4, auto_only=False)
    cid_skill_to_ci, cid_fallback_ci = build_catalog_skill_index(cat4)
    recs = {c: v for c, v in stage_recommendations().items() if v is not None}

    guides_by_code = collect_split_disjoint_guides(
        codes,
        zoot_root=zoot_root,
        cn_map_path=cn_map_path,
        repo=repo,
        max_per_stage=max_guides_per_stage,
    )

    buf = EliteStar3Buffer(
        max_per_stage=max(1, int(max_guides_per_stage)),
        max_total_eps=max_total_eps,
        rank_mode="clicks",
    )
    per_stage_report: list[dict[str, Any]] = []
    stage_codes_in_buf: list[str] = list(codes)
    rejected_hygiene = 0

    for si, code in enumerate(codes):
        glist = guides_by_code.get(code, [])
        if not glist:
            continue
        ps_list, _ = load_prepared_stages([code], catalog=cat4, dt=0.25, max_tiles=40, warm_ranges=False)
        ps = ps_list[0]
        admitted_for_stage: list[dict[str, Any]] = []

        for g in glist:
            padded = pad_guide_pool_to_size(
                g, ps.stage, cat4, cid_skill_to_ci, cid_fallback_ci, pool_size=12
            )
            if padded is None:
                continue
            pool_indices, name_to_u, u_skill_cfg = padded

            best_py: EpisodeOutcome | None = None
            best_trs: list[tuple[Any, ...]] | None = None
            for wmin, wmax, askip, ms in (
                (1.0, 3.0, 10.0, 48),
                (0.25, 1.0, 4.0, 64),
            ):
                py_out, trs = _run_on_policy_guide_attempt(
                    g,
                    ps,
                    cat4,
                    pool_indices,
                    name_to_u,
                    u_skill_cfg,
                    recs,
                    wait_min_sec=wmin,
                    wait_max_sec=wmax,
                    auto_skip_sec=askip,
                    max_steps=ms,
                )
                if py_out.cleared and py_out.stars == 3 and py_out.leaked_count == 0 and py_out.ally_deaths == 0:
                    best_py, best_trs = py_out, trs
                    break

            if best_py is not None and best_trs is not None:
                n_steps = len(best_trs)
                wait_cnt = sum(1 for tr in best_trs if int(tr[4]) == 3 * len(pool_indices))
                if n_steps == 0 or n_steps > int(max_steps_admit) or (wait_cnt / n_steps) > float(max_wait_frac):
                    rejected_hygiene += 1
                    print(
                        f"[MAA import] {code:<7} REJECTED_HYGIENE (steps={n_steps}, wait={wait_cnt}/{n_steps}) <- {g['file']}",
                        flush=True,
                    )
                    continue
                inserted = buf.add(si, pool_indices, best_py, best_trs, min_stars=3)
                clicks = int(best_py.total_deploys + best_py.manual_skill_casts + best_py.retreat_count)
                admitted_for_stage.append({
                    "file": g["file"],
                    "guide_clicks": g["guide_clicks"],
                    "py_clicks": clicks,
                    "steps": len(best_trs),
                    "inserted": inserted,
                    "pool_char_ids": [cat4.char_ids[ci] for ci in pool_indices],
                    "guide_char_ids": [op["char_id"] for op in g["opers"]],
                })
                print(
                    f"[MAA import] {code:<7} ADMITTED 3★ (py_clk={clicks:2d}, guide_clk={g['guide_clicks']:2d}, "
                    f"steps={len(best_trs):2d}) <- {g['file']}",
                    flush=True,
                )
            else:
                print(f"[MAA import] {code:<7} REJECTED (true dangerLevel Python != 3★) <- {g['file']}", flush=True)

        if admitted_for_stage:
            best_rec = min(admitted_for_stage, key=lambda r: (r["py_clicks"], r["steps"]))
            per_stage_report.append({"code": code, "admitted": admitted_for_stage, "best": best_rec})
        del ps, ps_list
        gc.collect()

    buf.save(out_path, stage_codes_in_buf)
    report: dict[str, Any] = {
        "stage_specs": list(stage_specs),
        "total_target_stages": len(codes),
        "stages_with_guides": len(guides_by_code),
        "admitted_stages": buf.num_stages_covered,
        "admitted_episodes": buf.num_episodes,
        "rejected_hygiene": rejected_hygiene,
        "max_steps_admit": int(max_steps_admit),
        "max_wait_frac": float(max_wait_frac),
        "out_path": str(out_path),
        "per_stage": per_stage_report,
    }
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"Saved verified MAA buffer -> {out_path} ({buf.num_episodes} eps, {buf.num_stages_covered}/{len(codes)} stages)",
        flush=True,
    )
    return buf, report


def main() -> int:
    ap = argparse.ArgumentParser(description="Import exact-Python 3★-verified MAA <=4★ guides.")
    ap.add_argument("--stages", default="real:lowstar-train,real:easy-ch56")
    ap.add_argument("--max-per-stage", type=int, default=3)
    ap.add_argument("--max-total-eps", type=int, default=160)
    ap.add_argument("--max-steps-admit", type=int, default=32)
    ap.add_argument("--max-wait-frac", type=float, default=0.50)
    ap.add_argument("--out", default="checkpoints/zoot_easy_train_verified.elite_buf.pt")
    ap.add_argument("--report", default=None)
    args = ap.parse_args()
    specs = [s.strip() for s in args.stages.split(",") if s.strip()]
    build_verified_maa_buffer(
        stage_specs=specs,
        out_path=Path(args.out),
        report_path=Path(args.report) if args.report else None,
        max_guides_per_stage=args.max_per_stage,
        max_total_eps=args.max_total_eps,
        max_steps_admit=args.max_steps_admit,
        max_wait_frac=args.max_wait_frac,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
