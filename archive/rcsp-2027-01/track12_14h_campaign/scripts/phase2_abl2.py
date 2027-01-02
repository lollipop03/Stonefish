"""Phase 2 Ablation 2: Matched Wall-Clock Comparison of
  - Exp 2A: Hybrid Rewind ReST-EM (Filtered BC w/ WAIT downweight + KL anchor) + Short KL-PPO (6 cycles)
  - Exp 2B: Pure Fixed Co-Evolution KL-PPO continuation (matched wall-clock updates)
Uses the winning pool sampler from Ablation 1, starts cleanly from identical `ppo@425` (2A) /
continues Ablation 1 winner (2B) so total training wall-clock is matched apples-to-apples on val=70!
"""

from __future__ import annotations

import copy
import gc
import json
import os
import random
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

os.chdir("/content/Stonefish")
sys.path.insert(0, "/content/Stonefish")

from src.core.roster import UserRoster
from src.ml.rcsp.coevolution import (
    EvolutionarySquadArchive,
    SquadKey,
    StageT0CriticCache,
    _canonical_squad,
)
from src.ml.rcsp.pool_and_eval import StageOpRetriever, paired_mcnemar
from src.ml.rcsp.rewind_trainer import Track12V2Trainer, V2TrainConfig
from src.ml.rcsp.tile_observation import GRID_H, GRID_W
from src.ml.rcsp.track1_models import OpFeatureTable, Track1SquadCritic, build_stage_ctx_vec
from src.ml.rl_model import TacticalTransformer
from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.stage import StageRepository

# Reuse exact evaluation helpers from phase2_abl1
sys.path.insert(0, "/content")
from phase2_abl1 import composite_score, evaluate_val  # type: ignore


def main() -> None:
    t_all = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    abl1 = json.loads(Path("/content/phase2_abl1_report.json").read_text())
    winner_name = abl1["winner"]
    win_mode = abl1["winner_pool_mode"]
    win_hcap = int(abl1["winner_human_pool_cap"])
    win_train_sec = float(abl1["ablation1"][winner_name]["train_sec"])
    win_sec_per_upd = max(4.0, float(abl1["ablation1"][winner_name]["sec_per_update"]))
    ev_base = json.loads(Path("/content/val70_base_ppo425.json").read_text())
    print(f"[ABL2] device={device} | Abl1 winner={winner_name} (mode={win_mode}, hcap={win_hcap}, {win_sec_per_upd:.2f}s/upd)", flush=True)

    with zipfile.ZipFile("/content/data_bundle.zip") as z:
        raw_unions = json.loads(z.read("human_unions.json"))
        splits = json.loads(z.read("eval_splits.json"))
    zs_blob = json.loads(Path("/content/zero_shot_split.json").read_text())
    train_ops = frozenset(zs_blob["train_ops"])
    zero_shot_ops = frozenset(zs_blob["zero_shot_ops"])
    excluded_keys = frozenset((str(c), int(s)) for c, s in zs_blob["excluded_error_keys"])
    all_clean_ops = train_ops | zero_shot_ops

    human_unions: dict[str, list[tuple[str, int]]] = {}
    human_seeds: dict[str, list[SquadKey]] = defaultdict(list)
    for sid, blob in raw_unions.items():
        if isinstance(blob, dict):
            human_unions[sid] = [(str(c), int(s)) for c, s in blob.get("union", [])]
            for sq in blob.get("seeds", []):
                human_seeds[sid].append(_canonical_squad([(str(c), int(s)) for c, s in sq]))
        else:
            human_unions[sid] = [(str(c), int(s)) for c, s in blob]

    repo = StageRepository()
    eng = LoadoutSimilarityEngine.from_artifacts()
    roster = UserRoster()
    critic_cache = StageT0CriticCache(eng, max_units=24)
    retriever_all = StageOpRetriever(eng, critic_cache, allowed_ops=all_clean_ops, excluded_keys=excluded_keys)
    retriever_train = StageOpRetriever(eng, critic_cache, allowed_ops=train_ops, excluded_keys=excluded_keys)
    op_table = OpFeatureTable(retriever_all, critic_cache)

    # Load cached val & train upstream squads cleanly
    val_raw = json.loads(Path("/content/val_upstream_cache.json").read_text())
    tr_raw = json.loads(Path("/content/train_upstream_cache.json").read_text())

    arch_tmp = EvolutionarySquadArchive(critic_cache, squad_size=12, elite_cap=4)
    rng_val = random.Random(2027)
    zs_seen: set[str] = set()
    all_zs_keys: list[tuple[str, int]] = []
    for ent in retriever_all._entries:
        if ent["char_id"] in zero_shot_ops and ent["char_id"] not in zs_seen:
            zs_seen.add(ent["char_id"])
            all_zs_keys.append(ent["key"])

    val_items: list[dict[str, Any]] = []
    for sid in splits["val_stages"]:
        if sid not in val_raw:
            continue
        try:
            st = repo.load_stage(sid)
            lj = repo.load_level_json_for_stage(st.stage_id)
            if lj is None:
                continue
            ctx = critic_cache.get_stage_ctx(st, lj)
            p48 = retriever_all.retrieve(st, lj, k_total=48, k_budget=16)
            sq_ps = _canonical_squad([(str(c), int(s)) for c, s in val_raw[sid]["pure_spec"]])
            sq_cf = _canonical_squad([(str(c), int(s)) for c, s in val_raw[sid]["comfort_full"]])
            legal_zs = [k for k in all_zs_keys if critic_cache.is_legal_on_stage(k, ctx)]
            sq_zs = arch_tmp._role_balanced_draw(legal_zs, rng_val) if len(legal_zs) >= 12 else _canonical_squad(legal_zs)
            val_items.append({
                "stage_id": sid, "stage": st, "level_json": lj, "ctx": ctx,
                "stage_ctx_vec": build_stage_ctx_vec(ctx, retriever_all, st, lj),
                "blind_pool_48": p48, "pure_spec": sq_ps, "comfort_full": sq_cf, "zero_shot_squad": sq_zs,
                "cal_rand": _canonical_squad(rng_val.sample(p48, min(12, len(p48)))),
                "cal_neg": arch_tmp.build_negative_squad(p48, rng_val),
            })
        except Exception:
            continue

    train_stage_objs: dict[str, tuple[Any, dict[str, Any]]] = {}
    upstream_train_squads: dict[str, dict[str, SquadKey]] = {}
    for sid in tr_raw:
        try:
            st = repo.load_stage(sid)
            lj = repo.load_level_json_for_stage(st.stage_id)
            if lj is None:
                continue
            train_stage_objs[sid] = (st, lj)
            upstream_train_squads[sid] = {
                k: _canonical_squad([(str(c), int(s)) for c, s in v]) for k, v in tr_raw[sid].items()
            }
        except Exception:
            continue
    print(f"[ABL2-DATA] val={len(val_items)} train={len(train_stage_objs)}", flush=True)

    base_model, _ = TacticalTransformer.load_checkpoint(Path("records/tactical_transformer.pt"))
    base_model.to(device).eval()

    is_gpu = torch.cuda.is_available()
    n_cycles = 6 if is_gpu else 4
    n_harv_per_cyc = 28 if is_gpu else 24
    n_ppo_per_cyc = 8 if is_gpu else 6
    eval_cycles = (3, 6) if is_gpu else (2, 4)

    # =========================================================================
    # EXP 2A: Hybrid Rewind ReST-EM + Short KL-PPO
    # =========================================================================
    print(
        f"\n================ exp2a_rewind_rest_em ({n_cycles} cycles x ({n_harv_per_cyc} harv + {n_ppo_per_cyc} PPO), mode={win_mode}) ================",
        flush=True,
    )
    t_rew = time.perf_counter()
    m_rew = copy.deepcopy(base_model).to(device)
    m_ref = copy.deepcopy(base_model).to(device).eval()
    c_rew = Track1SquadCritic(d_model=64, n_heads=4, n_layers=2).to(device)
    cfg_rew = V2TrainConfig(
        pool_mode=win_mode,
        human_pool_cap=win_hcap,
        rewind_retries=6,
        rewind_temp=0.90,
        distill_lr=1.0e-4,
        distill_kl_coef=0.15,
        distill_wait_weight=0.35,
        distill_epochs=2,
        seed=101,
    )
    trainer_rew = Track12V2Trainer(
        m_rew, m_ref, c_rew,
        train_stage_objs=train_stage_objs,
        upstream_train_squads=upstream_train_squads,
        human_unions=human_unions,
        human_seeds=human_seeds,
        allowed_ops=train_ops,
        excluded_keys=excluded_keys,
        repo=repo, eng=eng, critic_cache=critic_cache, retriever=retriever_train, op_table=op_table,
        cfg=cfg_rew, device=device,
    )
    rew_cycles: list[dict[str, Any]] = []
    best_rew_score = -1.0
    best_rew_ev: dict[str, Any] = {}
    for cyc in range(1, n_cycles + 1):
        c_log = trainer_rew.run_rewind_rest_em_cycle(
            n_harvest_episodes=n_harv_per_cyc,
            ppo_updates_after=n_ppo_per_cyc,
            total_ppo_hint=n_cycles * n_ppo_per_cyc,
        )
        rew_cycles.append(c_log)
        print(
            f"  [exp2a cyc {cyc}/{n_cycles}] ({c_log['elapsed_sec']}s) "
            f"harv_det={c_log['harvest_det_3star']:.3f} -> harv_rew={c_log['harvest_rew_3star']:.3f} "
            f"(+{c_log['new_trajs']} trajs, keys={c_log['active_traj_keys']}) | "
            f"BC ce={c_log['bc_stats']['ce']:.3f} kl={c_log['bc_stats']['kl_ref']:.4f}",
            flush=True,
        )
        if cyc in eval_cycles:
            ev_c = evaluate_val(f"exp2a_cyc{cyc}", m_rew, c_rew, val_items, critic_cache, op_table, repo, eng, roster, device)
            sc_c = round(composite_score(ev_c), 4)
            c_log["eval_score"] = sc_c
            c_log["eval_summary"] = {k: v for k, v in ev_c.items() if not k.startswith("pass_")}
            if sc_c > best_rew_score:
                best_rew_score = sc_c
                best_rew_ev = ev_c
                m_rew.save_checkpoint(Path("/content/exp2a_rewind_best.pt"), extra={"cyc": cyc, "score": sc_c})
                torch.save(c_rew.state_dict(), "/content/exp2a_rewind_best_critic.pt")
    # Subtract eval time inside loop to measure PURE training wall-clock
    eval_in_loop = sum(c.get("eval_summary", {}).get("elapsed_sec", 0.0) for c in rew_cycles)
    rew_pure_train_sec = round(max(1.0, (time.perf_counter() - t_rew) - eval_in_loop), 1)
    ev_rew = best_rew_ev
    verified_all = list(trainer_rew.verified_3star_records)
    del trainer_rew, m_rew, m_ref, c_rew
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # =========================================================================
    # EXP 2B: Matched Wall-Clock Pure PPO Continuation from Ablation 1 Winner!
    # =========================================================================
    max_extra = 90 if is_gpu else 35
    min_extra = 30 if is_gpu else 20
    extra_upds = min(max_extra, max(min_extra, int(round((rew_pure_train_sec - win_train_sec) / win_sec_per_upd))))
    total_ppo_upds = 50 + extra_upds
    print(f"\n================ exp2b_pure_ppo (+{extra_upds} upd -> {total_ppo_upds} total to match {rew_pure_train_sec}s) ================", flush=True)
    m_ppo, _ = TacticalTransformer.load_checkpoint(Path(f"/content/{winner_name}.pt"))
    m_ppo.to(device)
    m_ref2 = copy.deepcopy(base_model).to(device).eval()
    c_ppo = Track1SquadCritic(d_model=64, n_heads=4, n_layers=2).to(device)
    c_ppo.load_state_dict(torch.load(f"/content/{winner_name}_critic.pt", map_location=device))
    cfg_ppo = V2TrainConfig(pool_mode=win_mode, human_pool_cap=win_hcap, lr=4.5e-5, seed=202)
    trainer_ppo = Track12V2Trainer(
        m_ppo, m_ref2, c_ppo,
        train_stage_objs=train_stage_objs,
        upstream_train_squads=upstream_train_squads,
        human_unions=human_unions,
        human_seeds=human_seeds,
        allowed_ops=train_ops,
        excluded_keys=excluded_keys,
        repo=repo, eng=eng, critic_cache=critic_cache, retriever=retriever_train, op_table=op_table,
        cfg=cfg_ppo, device=device,
    )
    t_p2 = time.perf_counter()
    for u in range(1, extra_upds + 1):
        row = trainer_ppo.run_ppo_update(total_updates_hint=extra_upds)
        if u == 1 or u % 10 == 0 or u == extra_upds:
            print(
                f"  [exp2b_ppo] upd {50+u}/{total_ppo_upds} | kl={row['kl_ref']:.4f} ent={row['ent']:.3f} "
                f"inv={row['invalid']} c_bce={row['critic']['bce']:.3f} c_rk={row['critic']['rank']:.3f}",
                flush=True,
            )
    ppo_total_train_sec = round(win_train_sec + (time.perf_counter() - t_p2), 1)
    ev_ppo = evaluate_val("exp2b_pure_ppo", m_ppo, c_ppo, val_items, critic_cache, op_table, repo, eng, roster, device)
    sc_ppo = round(composite_score(ev_ppo), 4)
    m_ppo.save_checkpoint(Path("/content/exp2b_pure_ppo.pt"), extra={"upds": total_ppo_upds, "score": sc_ppo})
    torch.save(c_ppo.state_dict(), "/content/exp2b_pure_ppo_critic.pt")
    verified_all.extend(trainer_ppo.verified_3star_records)

    mcn = {
        "rew_vs_base_pure": paired_mcnemar(ev_base["pass_pure_det"], ev_rew["pass_pure_det"]),
        "rew_vs_base_comf": paired_mcnemar(ev_base["pass_comf_det"], ev_rew["pass_comf_det"]),
        "rew_vs_base_zs": paired_mcnemar(ev_base["pass_zs_det"], ev_rew["pass_zs_det"]),
        "rew_vs_base_blind": paired_mcnemar(ev_base["pass_blind_det"], ev_rew["pass_blind_det"]),
        "ppo_vs_base_pure": paired_mcnemar(ev_base["pass_pure_det"], ev_ppo["pass_pure_det"]),
        "ppo_vs_base_comf": paired_mcnemar(ev_base["pass_comf_det"], ev_ppo["pass_comf_det"]),
        "ppo_vs_base_zs": paired_mcnemar(ev_base["pass_zs_det"], ev_ppo["pass_zs_det"]),
        "ppo_vs_base_blind": paired_mcnemar(ev_base["pass_blind_det"], ev_ppo["pass_blind_det"]),
        "ppo_vs_rew_pure": paired_mcnemar(ev_ppo["pass_pure_det"], ev_rew["pass_pure_det"]),
        "ppo_vs_rew_comf": paired_mcnemar(ev_ppo["pass_comf_det"], ev_rew["pass_comf_det"]),
        "ppo_vs_rew_zs": paired_mcnemar(ev_ppo["pass_zs_det"], ev_rew["pass_zs_det"]),
        "ppo_vs_rew_blind": paired_mcnemar(ev_ppo["pass_blind_det"], ev_rew["pass_blind_det"]),
    }
    print(f"\n[ABL2-MCNEMAR] {json.dumps(mcn, indent=2)}", flush=True)

    report = {
        "abl1_winner": winner_name,
        "pool_mode": win_mode,
        "exp2a_rewind_rest_em": {
            "pure_train_sec": rew_pure_train_sec,
            "composite_score": best_rew_score,
            "eval": {k: v for k, v in ev_rew.items() if not k.startswith("pass_")},
            "cycles": rew_cycles,
        },
        "exp2b_pure_ppo_matched": {
            "total_updates": total_ppo_upds,
            "pure_train_sec": ppo_total_train_sec,
            "composite_score": sc_ppo,
            "eval": {k: v for k, v in ev_ppo.items() if not k.startswith("pass_")},
        },
        "mcnemar": mcn,
        "winner": "exp2a_rewind_rest_em" if best_rew_score >= sc_ppo else "exp2b_pure_ppo_matched",
        "n_verified_3star": len(verified_all),
        "elapsed_sec": round(time.perf_counter() - t_all, 1),
    }
    Path("/content/phase2_abl2_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    Path("/content/abl2_verified_squads.json").write_text(json.dumps(verified_all), encoding="utf-8")
    print(f"\n[ABL2_DONE] winner={report['winner']} (rew={best_rew_score:.4f} vs ppo={sc_ppo:.4f}) | elapsed={report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
