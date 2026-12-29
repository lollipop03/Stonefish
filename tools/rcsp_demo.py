"""RCSP demo: can the learned placement critic rank squads as well as the simulator?

This wires the new `src/ml/rcsp` pieces to the real stack on a real cached stage:

  pool of operators  ->  candidate squads  ->  critic (placement value head, beam-1)
                                           ->  oracle (Rust `simulate_stage_battle`)

and then reports

* Spearman rank correlation between the critic's `predicted_clear_prob` and the simulator,
* the regret of picking squads by the critic instead of by the simulator,
* the same comparison for the "rank by individual operator score" null hypothesis,
* the semi-MDP discount/horizon the two configurations in the repo actually imply.

That is the experiment the report calls for in §13 (E7: is a critic-guided squad search
worth it, or is single-operator ranking enough?).

    python -m tools.rcsp_demo --stage main_01-07 --k 4 --pool 10 --squads 12
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

from src.ml.active_learner import RecommendedSquadMember, _classify_unit_role, create_manual_placement_hint
from src.ml.placement_transformer import get_default_placement_manager
from src.ml.rcsp import (
    SemiMdpConfig,
    SelectionConfig,
    ValueCache,
    effective_horizon_sec,
    select_squad,
    top_k_by_per_operator_score,
)
from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.battle_sim import simulate_stage_battle
from src.sim.sim_to_real_audit import _build_roster_from_squad
from src.sim.stage import StageRepository


def _spearman(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Spearman rank correlation without scipy (ties get average ranks)."""
    def ranks(values):
        order = sorted(range(len(values)), key=lambda i: values[i])
        out = [0.0] * len(values)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                out[order[k]] = avg
            i = j + 1
        return out

    rx, ry = ranks(list(xs)), ranks(list(ys))
    n = len(rx)
    if n < 2:
        return float("nan")
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else float("nan")


def _pool(eng: LoadoutSimilarityEngine, size: int, *, min_rarity: int, max_rarity: int) -> list[dict[str, Any]]:
    """Deterministic operator pool: role-diverse, rarity-bounded, char_id ordered."""
    rows: list[dict[str, Any]] = []
    for op in eng.operators:
        info = op if isinstance(op, dict) else getattr(op, "__dict__", {})
        cid = str(info.get("char_id") or "")
        rarity = int(info.get("rarity") or 0)
        if not cid or not (min_rarity <= rarity <= max_rarity):
            continue
        rows.append({"char_id": cid, "rarity": rarity, "profession": str(info.get("profession") or "")})
    rows.sort(key=lambda r: (-r["rarity"], r["char_id"]))

    picked: list[dict[str, Any]] = []
    seen_prof: dict[str, int] = {}
    for row in rows:  # one pass favouring profession diversity, then fill by rarity
        if len(picked) >= size:
            break
        if seen_prof.get(row["profession"], 0) >= 2:
            continue
        seen_prof[row["profession"]] = seen_prof.get(row["profession"], 0) + 1
        picked.append(row)
    for row in rows:
        if len(picked) >= size:
            break
        if row not in picked:
            picked.append(row)
    return picked[:size]


def _members(eng: LoadoutSimilarityEngine, char_ids: Sequence[str]) -> list[RecommendedSquadMember]:
    members: list[RecommendedSquadMember] = []
    for cid in char_ids:
        loadouts = eng.loadouts_for_operator(cid)
        if not loadouts:
            continue
        lo = loadouts[0]
        members.append(
            RecommendedSquadMember(
                loadout=lo,
                phase=int(getattr(lo.operator, "max_phase", 2)),
                level=int(getattr(lo.operator, "max_level", 90)),
                spec_cost=0.0,
                primary_gate_idx=0,
                primary_gate_name="",
                synergy_scale=1.0,
                role_tag=_classify_unit_role(lo),
            )
        )
    return members


def run(
    *,
    stage_code: str,
    k: int,
    pool_size: int,
    n_squads: int,
    seed: int,
    dt: float,
    out_path: Path,
    min_rarity: int = 4,
    max_rarity: int = 5,
) -> dict[str, Any]:
    repo = StageRepository()
    stage = repo.load_stage(stage_code)
    eng = LoadoutSimilarityEngine.from_artifacts()
    manager = get_default_placement_manager()

    pool = _pool(eng, pool_size, min_rarity=min_rarity, max_rarity=max_rarity)
    pool_ids = [row["char_id"] for row in pool]
    roster = _build_roster_from_squad([{"char_id": cid, "skill_slot": 1, "phase": 2, "level": 90} for cid in pool_ids], eng=eng)

    cache: dict[tuple[str, ...], dict[str, Any]] = {}
    started = time.perf_counter()

    def evaluate(char_ids: Sequence[str]) -> dict[str, Any]:
        """Critic (value head) + oracle (Rust sim) for one squad."""
        key = tuple(sorted(char_ids))
        if key in cache:
            return cache[key]
        members = _members(eng, key)
        record: dict[str, Any] = {"squad": list(key), "ok": False}
        if len(members) < 2:
            cache[key] = record
            return record
        beams = manager.generate_beam_operator_placements(stage, members, beam_width=1)
        if not beams:
            cache[key] = record
            return record
        beam = beams[0]
        result = simulate_stage_battle(stage, beam.hints, roster=roster, dt=dt)
        record.update(
            ok=True,
            critic_clear_prob=float(beam.predicted_clear_prob),
            critic_rank_score=float(beam.combined_rank_score),
            critic_sim_score=float(beam.predicted_sim_score),
            oracle_cleared=bool(result.cleared),
            oracle_stars=int(result.stars),
            oracle_leaks=int(result.leaked_count),
            oracle_kill_ratio=float(result.enemies_killed / result.total_enemies) if result.total_enemies else 0.0,
            n_placed=len(beam.hints),
        )
        # Lexicographic oracle score: clear > stars > fewer leaks.
        record["oracle_score"] = (
            (1000.0 if result.cleared else 0.0) + 100.0 * int(result.stars) - 10.0 * int(result.leaked_count)
        )
        cache[key] = record
        return record

    # --- candidate squads: critic-greedy, oracle-greedy, per-operator top-k, random ---
    critic_selection = select_squad(
        lambda squad: evaluate(squad).get("critic_clear_prob", -1.0),
        pool_ids,
        SelectionConfig(cardinality=k, max_rounds=2, seed=seed),
    )
    oracle_selection = select_squad(
        lambda squad: evaluate(squad).get("oracle_score", -1e9),
        pool_ids,
        SelectionConfig(cardinality=k, max_rounds=0, seed=seed),  # greedy only: sims are expensive
    )

    alone: dict[str, float] = {}
    for cid in pool_ids:
        rec = evaluate([cid])
        alone[cid] = rec.get("oracle_score", -1e9)
    per_op_topk = top_k_by_per_operator_score(alone, k)

    rng = random.Random(seed)
    random_squads: list[tuple[str, ...]] = []
    for _ in range(n_squads):
        pick = tuple(sorted(rng.sample(pool_ids, k)))
        if pick not in random_squads:
            random_squads.append(pick)

    for squad in [critic_selection.selected, oracle_selection.selected, per_op_topk, *random_squads]:
        evaluate(squad)

    rows = [rec for rec in cache.values() if rec.get("ok")]
    if not rows:
        raise RuntimeError("no squad produced a placement - check the stage id and pool")

    xs = [r["critic_clear_prob"] for r in rows]
    ys = [r["oracle_score"] for r in rows]
    rho = _spearman(xs, ys)
    best_oracle = max(rows, key=lambda r: r["oracle_score"])
    best_critic = max(rows, key=lambda r: r["critic_clear_prob"])
    critic_choice = cache[critic_selection.selected]
    per_op_choice = cache[per_op_topk]

    def pick(squad):
        return {
            "squad": list(squad),
            "oracle_score": cache[squad]["oracle_score"],
            "cleared": cache[squad]["oracle_cleared"],
            "stars": cache[squad]["oracle_stars"],
            "critic_clear_prob": round(cache[squad]["critic_clear_prob"], 4),
        }

    semi = SemiMdpConfig(gamma_sec=0.999, lam=0.95)
    report = {
        "stage": stage.stage_id,
        "k": k,
        "pool_size": len(pool_ids),
        "pool": pool,
        "squads_evaluated": len(rows),
        "elapsed_sec": round(time.perf_counter() - started, 1),
        "critic": {
            "model": "records/placement_transformer.pt via PlacementModelManager (beam 1)",
            "spearman_critic_vs_oracle": round(rho, 4),
            "top1_agreement": best_critic["squad"] == best_oracle["squad"],
            "regret_vs_best_evaluated": cache[tuple(best_oracle["squad"])]["oracle_score"]
            - critic_choice["oracle_score"],
        },
        "selections": {
            "critic_greedy_swap": {**pick(critic_selection.selected), "evals": critic_selection.evaluations},
            "oracle_greedy": {**pick(oracle_selection.selected), "evals": oracle_selection.evaluations},
            "per_operator_topk": pick(per_op_topk),
        },
        "best_evaluated": {**pick(tuple(best_oracle["squad"])), "critic_clear_prob": round(best_oracle["critic_clear_prob"], 4)},
        "random_baseline": {
            "n": len(random_squads),
            "clear_rate": round(sum(1 for s in random_squads if cache[s]["oracle_cleared"]) / max(len(random_squads), 1), 4),
            "mean_oracle_score": round(sum(cache[s]["oracle_score"] for s in random_squads) / max(len(random_squads), 1), 3),
        },
        "semi_mdp": {
            "ppo_config": semi.describe(0.25 * 4),
            "native_bridge_config": semi.describe((1.0 / 30.0) * 15),
            "note": "same gamma per step would mean a 2x different horizon; gamma_sec keeps it fixed",
        },
        "rows": rows,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Critic vs simulator squad ranking demo (RCSP).")
    parser.add_argument("--stage", default="main_01-07")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--pool", type=int, default=10)
    parser.add_argument("--squads", type=int, default=10, help="random squads for coverage")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dt", type=float, default=0.2)
    parser.add_argument("--min-rarity", type=int, default=4)
    parser.add_argument("--max-rarity", type=int, default=5)
    parser.add_argument("--out", default="artifacts/rcsp_demo.json")
    args = parser.parse_args(argv)

    report = run(
        stage_code=args.stage,
        k=args.k,
        pool_size=args.pool,
        n_squads=args.squads,
        seed=args.seed,
        dt=args.dt,
        out_path=Path(args.out),
        min_rarity=args.min_rarity,
        max_rarity=args.max_rarity,
    )
    slim = {k: v for k, v in report.items() if k != "rows"}
    print(json.dumps(slim, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
