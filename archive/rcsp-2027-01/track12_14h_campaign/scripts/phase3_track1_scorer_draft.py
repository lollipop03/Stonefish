"""Phase 3A: Train & Evaluate Learned 400->48 `StageOpScorer` + `AutoregressiveDraftPolicy`
strictly on training-stage verified 3* squads (ZERO val/test or zero-shot op leakage!),
and benchmark Track 1 blind 400-op pipelines on val=70:
  - R1: Physics-only Retriever (400 -> 48) + Decoupled Constrained Critic+GA
  - R2: Learned StageOpScorer Retriever (400 -> 48) + Decoupled Constrained Critic+GA
  - R3: Learned Retriever + Autoregressive Pointer Draft (48 -> 12)
  - R4: Learned Retriever + Constrained Critic+GA Top-3 Sim Verification + Adaptive Expansion (48 -> 80)
"""

from __future__ import annotations

import json
import math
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
import torch.nn.functional as F

os.chdir("/content/Stonefish")
sys.path.insert(0, "/content/Stonefish")

from src.core.roster import UserRoster
from src.ml.rcsp.coevolution import SquadKey, StageT0CriticCache, _canonical_squad
from src.ml.rcsp.pool_and_eval import StageOpRetriever, candidate_recall_at_k, paired_mcnemar
from src.ml.rcsp.rewind_prune import build_tactical_env_and_builder, rewind_search_episode
from src.ml.rcsp.track1_models import (
    AutoregressiveDraftPolicy,
    OpFeatureTable,
    StageOpScorer,
    Track1SquadCritic,
    build_stage_ctx_vec,
    select_squad_constrained_ga,
)
from src.ml.rl_model import TacticalTransformer
from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.stage import StageRepository


def train_stage_op_scorer(
    scorer: StageOpScorer,
    stage_positives: dict[str, list[SquadKey]],  # train stages ONLY!
    train_stage_profs: dict[str, torch.Tensor],
    retriever_train: StageOpRetriever,
    critic_cache: StageT0CriticCache,
    train_stage_ctxs: dict[str, Any],
    op_table: OpFeatureTable,
    device: torch.device,
    *,
    epochs: int = 35,
    lr: float = 1.5e-3,
    seed: int = 42,
) -> dict[str, Any]:
    """Train `(stage_vec, op_vec) -> relevance` via weighted BCE + per-stage InfoNCE."""
    t0 = time.perf_counter()
    rng = random.Random(seed)
    scorer.to(device)
    opt = torch.optim.AdamW(scorer.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.1)

    # Precompute per-stage legal candidate ops & positive sets (weighted higher for low-star 3* ops!)
    stage_data: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for sid, sqs in sorted(stage_positives.items()):
        if sid not in train_stage_profs or not sqs:
            continue
        ctx = train_stage_ctxs[sid]
        pos_counts: dict[str, float] = defaultdict(float)
        for sq in sqs:
            avg_r = sum(op_table.rarity.get(k, 4) for k in sq) / max(1, len(sq))
            # Slightly higher weight for lower-rarity verified 3* squads
            sq_w = 1.0 + max(0.0, (5.5 - avg_r) * 0.35)
            for cid, _slot in sq:
                pos_counts[cid] += sq_w
        if not pos_counts:
            continue
        # Deduplicate one representative entry per legal training operator
        by_op: dict[str, dict[str, Any]] = {}
        for ent in retriever_train._entries:
            if not critic_cache.is_legal_on_stage(ent["key"], ctx):
                continue
            cid = ent["char_id"]
            if cid not in by_op:
                by_op[cid] = ent
        cids = sorted(by_op.keys())
        if len(cids) < 20:
            continue
        of_mat = torch.stack([op_table.get_feat(by_op[c]["key"]) for c in cids])  # (N_op, 28)
        y_vec = torch.tensor([1.0 if c in pos_counts else 0.0 for c in cids], dtype=torch.float32)
        w_vec = torch.tensor([min(3.0, 1.0 + 0.25 * pos_counts[c]) if c in pos_counts else 0.25 for c in cids], dtype=torch.float32)
        if float(y_vec.sum().item()) < 3.0:
            continue
        stage_data.append((train_stage_profs[sid], of_mat, y_vec, w_vec))

    if not stage_data:
        return {"n_stages": 0, "loss": 0.0, "elapsed_sec": 0.0}

    last_loss = 0.0
    for _ep in range(epochs):
        scorer.train()
        rng.shuffle(stage_data)
        tot_l = 0.0
        for st_v, of_m, y_v, w_v in stage_data:
            sv = st_v.to(device)
            of = of_m.to(device)
            y = y_v.to(device)
            w = w_v.to(device)
            logits = scorer(sv, of)
            bce = (F.binary_cross_entropy_with_logits(logits, y, reduction="none") * w).sum() / w.sum().clamp_min(1.0)
            # Soft multi-positive InfoNCE over all legal ops on this stage
            log_sm = F.log_softmax(logits, dim=0)
            pos_m = y > 0.5
            nce = -(log_sm[pos_m]).mean()
            loss = bce + 0.25 * nce
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(scorer.parameters(), 1.0)
            opt.step()
            tot_l += float(loss.item())
        sched.step()
        last_loss = tot_l / max(1, len(stage_data))
    return {
        "n_stages": len(stage_data),
        "final_loss": round(last_loss, 4),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }


def train_autoregressive_draft(
    draft: AutoregressiveDraftPolicy,
    verified_examples: list[tuple[str, SquadKey]],  # train stages ONLY!
    train_stage_ctxs_vec: dict[str, torch.Tensor],
    train_pools: dict[str, list[tuple[str, int]]],
    op_table: OpFeatureTable,
    device: torch.device,
    *,
    epochs: int = 25,
    lr: float = 1.2e-3,
    allow_stop: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Distill `AutoregressiveDraftPolicy` via order-randomized Teacher-Forcing BC on verified 3* squads."""
    t0 = time.perf_counter()
    rng = random.Random(seed)
    draft.to(device)
    opt = torch.optim.AdamW(draft.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.1)

    # Build training tuples where every squad op is ensured inside the 48-op pool
    items: list[tuple[torch.Tensor, list[tuple[str, int]], list[int]]] = []
    for sid, sq in verified_examples:
        if sid not in train_stage_ctxs_vec or sid not in train_pools or len(sq) < 4:
            continue
        base_pool = list(train_pools[sid])
        pool_map = {k[0]: i for i, k in enumerate(base_pool)}
        # Inject any missing verified op replacing the tail so pool size stays 48
        for k in sq:
            if k[0] not in pool_map:
                if len(base_pool) >= 48:
                    # Replace a non-squad op from the end
                    sq_cids = {c for c, _ in sq}
                    for ri in range(len(base_pool) - 1, -1, -1):
                        if base_pool[ri][0] not in sq_cids:
                            del pool_map[base_pool[ri][0]]
                            base_pool[ri] = k
                            pool_map[k[0]] = ri
                            break
                else:
                    pool_map[k[0]] = len(base_pool)
                    base_pool.append(k)
        idxs = [pool_map[k[0]] for k in sq if k[0] in pool_map]
        if len(idxs) >= 4:
            items.append((train_stage_ctxs_vec[sid], base_pool, idxs))

    if not items:
        return {"n_examples": 0, "loss": 0.0, "elapsed_sec": 0.0}

    last_loss = 0.0
    for _ep in range(epochs):
        draft.train()
        rng.shuffle(items)
        tot_l = 0.0
        n_steps = 0
        for st_v, pool, idxs in items:
            n_cand = len(pool)
            order = list(idxs)
            rng.shuffle(order)
            cf = torch.stack([op_table.get_feat(k) for k in pool]).unsqueeze(0).to(device)
            cv = torch.ones((1, n_cand), dtype=torch.bool, device=device)
            sc = st_v.unsqueeze(0).to(device)
            h_st, h_c = draft.encode_pool(sc, cf, cv)
            picked = torch.zeros((1, n_cand), dtype=torch.bool, device=device)
            ep_loss = torch.zeros((), dtype=torch.float32, device=device)
            n_t = 0
            for t, target_idx in enumerate(order[:12]):
                sf = torch.tensor([[t / 12.0]], dtype=torch.float32, device=device)
                logits = draft.step_logits(h_st, h_c, cv, picked, sf, allow_stop=allow_stop)
                # Multi-target set loss: reward picking ANY remaining target op (order-invariant set loss!)
                rem = [ix for ix in order[t:] if not bool(picked[0, ix])]
                if not rem:
                    break
                log_p = F.log_softmax(logits[0], dim=0)
                # LogSumExp over remaining valid target ops -> exact set-permutation-invariant NLL!
                lse_rem = torch.logsumexp(log_p[rem], dim=0)
                ep_loss = ep_loss - lse_rem
                picked[0, target_idx] = True
                n_t += 1
            if allow_stop and len(order) < 12 and len(order) >= 4:
                sf = torch.tensor([[len(order) / 12.0]], dtype=torch.float32, device=device)
                logits = draft.step_logits(h_st, h_c, cv, picked, sf, allow_stop=True)
                ep_loss = ep_loss + F.cross_entropy(logits, torch.tensor([n_cand], dtype=torch.long, device=device))
                n_t += 1
            if n_t > 0:
                loss = ep_loss / n_t
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(draft.parameters(), 1.0)
                opt.step()
                tot_l += float(loss.item())
                n_steps += 1
        sched.step()
        last_loss = tot_l / max(1, n_steps)
    return {
        "n_examples": len(items),
        "final_loss": round(last_loss, 4),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
