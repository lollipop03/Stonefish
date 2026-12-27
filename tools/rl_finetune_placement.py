"""Group-relative placement-policy RL prototype (GRPO/REINFORCE-style pilot).

Uses the placement transformer's sequential softmax policy:
  - sample G layouts per (stage, squad) with log-probabilities
    (`sample_operator_placements_with_logprobs`)
  - evaluate layouts in parallel with the native Rust simulator
    (`simulate_batch_native`)
  - compute group-relative advantages from simulator reward
  - update ONLY the v2.5 hidden adapters with a KL-like L2 anchor to the BC
    checkpoint (legacy 92 keys and all I/O modules stay unchanged)

This is intentionally a small, conservative pilot tool: it validates every
rollout contract (no duplicate cells, legal buildable tiles, no fallback),
skips groups where reward variance is zero, and leaves the shipped checkpoint
untouched unless the caller explicitly evaluates and promotes the output.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.config import ARTIFACTS_DIR
from src.core.roster import RosterEntry, UserRoster
from src.ml.active_learner import RecommendedSquadMember, can_place_loadout_on_cell
from src.ml.placement_transformer import (
    V2_HIDDEN_PARAM_PREFIXES,
    PlacementExample,
    PlacementModelManager,
    load_placement_examples,
)
from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.battle_sim import (
    compute_default_deploy_order,
    compute_sim_total_score,
    extract_battle_schedule,
)
from src.sim.native_bridge import is_native_sim_available, simulate_batch_native
from src.sim.stage import StageProfile, StageRepository

DEFAULT_HOLDOUT_STAGES = {
    "tr_14", "tr_s_1", "tr_12", "tr_10", "tr_11", "tr_05", "tr_13",
    "main_07-16", "main_07-16#f#", "main_08-16", "main_08-17", "main_14-18",
    "main_16-17", "main_02-07", "main_04-04", "main_05-10", "main_06-15",
}


def _resolve_loadouts(eng: LoadoutSimilarityEngine) -> tuple[dict[str, Any], dict[str, Any]]:
    by_id = {f"{lo.operator.char_id}#S{lo.skill_slot}": lo for lo in eng.bundle.loadouts}
    by_char: dict[str, Any] = {}
    for lo in eng.bundle.loadouts:
        by_char.setdefault(lo.operator.char_id, lo)
    return by_id, by_char


def members_and_roster_from_example(
    ex: PlacementExample,
    by_id: dict[str, Any],
    by_char: dict[str, Any],
) -> tuple[list[RecommendedSquadMember], UserRoster] | None:
    entries: dict[str, RosterEntry] = {}
    members: list[RecommendedSquadMember] = []
    for u in ex.units:
        entries[u.char_id] = RosterEntry(char_id=u.char_id, phase=int(u.phase), level=int(u.level))
        if u.pre_deployed:
            return None
        lo = by_id.get(f"{u.char_id}#S{u.skill_slot}") or by_char.get(u.char_id)
        if lo is None:
            return None
        members.append(
            RecommendedSquadMember(
                loadout=lo,
                phase=int(u.phase),
                level=int(u.level),
                spec_cost=float(lo.operator.cost),
                primary_gate_idx=0,
                primary_gate_name="rl_train",
                synergy_scale=1.0,
                role_tag=u.role_tag or "근거리/딜러",
            )
        )
    if not members:
        return None
    return members, UserRoster(entries=entries)


def validate_rollout_hints(stage: StageProfile, hints: Sequence[Any], n_members: int) -> bool:
    if len(hints) != n_members:
        return False
    seen_cells: set[tuple[int, int]] = set()
    seen_chars: set[str] = set()
    rows = len(stage.tile_grid)
    cols = len(stage.tile_grid[0]) if stage.tile_grid else 0
    for h in hints:
        if bool(getattr(h, "is_token", False)) or bool(getattr(h, "pre_deployed", False)):
            return False
        cid = str(h.loadout.operator.char_id)
        if cid in seen_chars:
            return False
        seen_chars.add(cid)
        r, c = int(h.row), int(h.col)
        if (r, c) in seen_cells:
            return False
        seen_cells.add((r, c))
        if not (0 <= r < rows and 0 <= c < cols):
            return False
        ok, _ = can_place_loadout_on_cell(h.loadout, stage.tile_grid[r][c])
        if not ok:
            return False
    return True


def reward_from_result(res: Any, total_score: float) -> float:
    """Terminal reward balancing clear/stars plus calibrated score and leak/death penalties."""
    stars = int(getattr(res, "stars", 0))
    cleared = 1.0 if bool(getattr(res, "cleared", False)) else 0.0
    leaks = int(getattr(res, "leaked_count", 0))
    deaths = int(getattr(res, "ally_deaths", 0))
    return 4.0 * stars + 2.0 * cleared + 0.5 * (float(total_score) / 130.0) - 0.25 * leaks - 0.01 * deaths


def evaluate_rollout_rewards(
    stage: StageProfile,
    level_json: dict[str, Any],
    roster: UserRoster,
    rollouts: Sequence[Any],
    *,
    dt: float = 0.2,
) -> list[tuple[float, float, Any]]:
    """Evaluate rollout layouts in native Rust batch; returns (reward, total_score, sim_result)."""
    sched = extract_battle_schedule(stage, level_json)
    last_t = sched.spawns[-1].spawn_time if sched.spawns else 30.0
    full_placements = []
    for r in rollouts:
        full_placements.append(
            compute_default_deploy_order(stage, list(r.hints), level_json=level_json, roster=roster)
        )
    batches = [(full,) for full in full_placements]
    results = simulate_batch_native(
        stage,
        batches,
        level_json=level_json,
        roster=roster,
        respect_input_order=True,
        dt=float(dt),
        record_events=False,
        _schedule=sched,
    )
    out: list[tuple[float, float, Any]] = []
    for res in results:
        sc = float(compute_sim_total_score(res, last_t))
        out.append((reward_from_result(res, sc), sc, res))
    return out


def select_training_groups(
    examples: Sequence[PlacementExample],
    repo: StageRepository,
    *,
    stage_filter: set[str] | None = None,
    max_groups: int = 8,
    min_units: int = 10,
) -> list[tuple[str, str, PlacementExample, StageProfile, dict[str, Any]]]:
    """Pick unique (stage, squad) groups of large-squad non-holdout training rows."""
    groups: dict[tuple[str, tuple[Any, ...]], PlacementExample] = {}
    stage_cache: dict[str, tuple[StageProfile, dict[str, Any], str]] = {}
    for ex in examples:
        if ex.stage_id in DEFAULT_HOLDOUT_STAGES:
            continue
        if stage_filter is not None and ex.stage_id not in stage_filter:
            continue
        cards = [u for u in ex.units if not u.pre_deployed]
        if len(cards) < int(min_units):
            continue
        if any(u.pre_deployed for u in ex.units):
            continue
        squad_sig = tuple(
            sorted((u.char_id, int(u.skill_slot), int(u.phase), int(u.level), u.role_tag) for u in ex.units)
        )
        key = (ex.stage_id, squad_sig)
        if key in groups:
            continue
        groups[key] = ex
    # deterministic stage/squad order, capped to keep pilot cheap
    ordered = sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1]))
    out: list[tuple[str, str, PlacementExample, StageProfile, dict[str, Any]]] = []
    for (sid, _sig), ex in ordered:
        if sid not in stage_cache:
            try:
                st = repo.load_stage(sid)
                lvl = repo.load_level_json_for_stage(sid)
                if lvl is None:
                    stage_cache[sid] = (st, {}, "")
                else:
                    lvl_json = json.dumps(lvl, sort_keys=True, ensure_ascii=False)
                    stage_cache[sid] = (st, lvl, lvl_json)
            except Exception:
                continue
        st, lvl, lvl_json = stage_cache[sid]
        if not lvl:
            continue
        out.append((sid, json.dumps(_sig, ensure_ascii=False, sort_keys=True), ex, st, lvl))
        if max_groups > 0 and len(out) >= int(max_groups):
            break
    return out


def train_rl(
    *,
    dataset_path: Path,
    init_checkpoint: Path,
    output_path: Path,
    max_groups: int = 8,
    rollouts_per_group: int = 6,
    epochs: int = 1,
    lr: float = 2e-5,
    anchor_coef: float = 1e-3,
    temperature: float = 1.0,
    dt: float = 0.2,
    seed: int = 42,
    stage_ids: set[str] | None = None,
) -> dict[str, Any]:
    if not is_native_sim_available():
        raise RuntimeError("Native stonefish_sim is required for RL reward evaluation")
    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))
    eng = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    repo = StageRepository()
    by_id, by_char = _resolve_loadouts(eng)
    examples = load_placement_examples(dataset_path)
    groups = select_training_groups(examples, repo, stage_filter=stage_ids, max_groups=max_groups)
    if not groups:
        raise RuntimeError("No large-squad training groups selected")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(init_checkpoint, output_path)
    mgr = PlacementModelManager(output_path)
    mgr.model.train()
    # Preserve I/O contract & legacy 92 keys; RL updates only v2.5 hidden adapters.
    for name, param in mgr.model.named_parameters():
        param.requires_grad_(name.startswith(V2_HIDDEN_PARAM_PREFIXES))
    trainable = [p for p in mgr.model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("No trainable v2.5 hidden parameters found")
    ref_params = [p.detach().clone() for p in trainable]
    optimizer = torch.optim.AdamW(trainable, lr=float(lr), weight_decay=1e-2)

    history: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for ep in range(int(epochs)):
        ep_group_stats: list[dict[str, Any]] = []
        for gi, (sid, _squad_sig, ex, stage, lvl) in enumerate(groups):
            members_roster = members_and_roster_from_example(ex, by_id, by_char)
            if members_roster is None:
                continue
            members, roster = members_roster
            rollouts = mgr.sample_operator_placements_with_logprobs(
                stage,
                members,
                n_samples=int(rollouts_per_group),
                temperature=float(temperature),
                seed=int(seed) + ep * 10000 + gi * 101,
            )
            valid = [
                r for r in rollouts
                if r.fallback_steps == 0 and validate_rollout_hints(stage, r.hints, len(members))
            ]
            if len(valid) < 2:
                continue
            evals = evaluate_rollout_rewards(stage, lvl, roster, valid, dt=float(dt))
            rewards = np.asarray([x[0] for x in evals], dtype=np.float64)
            mean_r = float(rewards.mean())
            std_r = float(rewards.std())
            if std_r < 1e-6:
                ep_group_stats.append({"stage_id": sid, "rollouts": len(valid), "mean_reward": round(mean_r, 4), "std": 0.0, "skipped": "zero_variance"})
                continue
            advantages = np.clip((rewards - mean_r) / (std_r + 1e-6), -3.0, 3.0)

            optimizer.zero_grad(set_to_none=True)
            loss_terms: list[torch.Tensor] = []
            for rollout, adv in zip(valid, advantages):
                if abs(float(adv)) < 1e-6:
                    continue
                lp = mgr.policy_logprobs_for_layout(
                    stage, members, rollout.hints, temperature=float(temperature)
                )
                loss_terms.append((-float(adv)) * lp / max(1, len(rollout.hints)))
            if loss_terms:
                policy_loss = torch.stack(loss_terms).mean()
                anchor = torch.zeros_like(policy_loss)
                for p, p0 in zip(trainable, ref_params):
                    anchor = anchor + ((p - p0) ** 2).sum()
                loss = policy_loss + float(anchor_coef) * anchor
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                loss_value = float(loss.detach().item())
                grad_norm = float(torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in trainable if p.grad is not None)).item())
            else:
                loss_value = 0.0
                grad_norm = 0.0
            stats = {
                "stage_id": sid,
                "rollouts": len(valid),
                "mean_reward": round(mean_r, 4),
                "std_reward": round(std_r, 4),
                "best_reward": round(float(rewards.max()), 4),
                "mean_abs_adv": round(float(np.abs(advantages).mean()), 4),
                "loss": round(loss_value, 4),
                "grad_norm": round(grad_norm, 4),
            }
            ep_group_stats.append(stats)
            print(f"[rl] ep={ep+1} group={gi+1}/{len(groups)} {sid} n={len(valid)} mean={mean_r:.3f} best={rewards.max():.3f} loss={loss_value:.4f}", flush=True)
        history.append({"epoch": ep + 1, "groups": ep_group_stats})
    # Save checkpoint metadata? Keep trained model weights; do not overwrite shipped checkpoint unless requested.
    mgr.save()
    return {
        "output": str(output_path),
        "init_checkpoint": str(init_checkpoint),
        "dataset": str(dataset_path),
        "groups": len(groups),
        "rollouts_per_group": int(rollouts_per_group),
        "epochs": int(epochs),
        "lr": float(lr),
        "anchor_coef": float(anchor_coef),
        "temperature": float(temperature),
        "dt": float(dt),
        "seed": int(seed),
        "trainable_parameters": int(sum(p.numel() for p in trainable)),
        "trained_parameter_keys": [n for n, p in mgr.model.named_parameters() if p.requires_grad],
        "history": history,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, default=ROOT / "records" / "placement_dataset.jsonl")
    ap.add_argument("--init-checkpoint", type=Path, default=ROOT / "records" / "placement_transformer_large.pt")
    ap.add_argument("--output", type=Path, default=Path("/tmp/placement_rl.pt"))
    ap.add_argument("--max-groups", type=int, default=8)
    ap.add_argument("--rollouts-per-group", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--anchor-coef", type=float, default=1e-3)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--dt", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--stage-ids", default="", help="optional comma-separated stage_id filter")
    ap.add_argument("--report", type=Path, default=None)
    args = ap.parse_args()
    stage_filter = {s.strip() for s in args.stage_ids.split(",") if s.strip()} or None
    result = train_rl(
        dataset_path=args.dataset,
        init_checkpoint=args.init_checkpoint,
        output_path=args.output,
        max_groups=args.max_groups,
        rollouts_per_group=args.rollouts_per_group,
        epochs=args.epochs,
        lr=args.lr,
        anchor_coef=args.anchor_coef,
        temperature=args.temperature,
        dt=args.dt,
        seed=args.seed,
        stage_ids=stage_filter,
    )
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("output", "groups", "epochs", "elapsed_sec", "trainable_parameters")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
