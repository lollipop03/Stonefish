"""Decoupled Track 1 neural models (zero interference with Track 2 TacticalTransformer):
  1. `Track1SquadCritic`: fast Stage+Squad Set-Transformer P(3*) predictor with
     RecencyCriticBuffer (FIFO 512, half-life 20 updates), same-stage pairwise ranking loss,
     held-out temperature/bias recalibration, and constrained GA selection (`P(3*) >= tau` -> min rarity).
  2. `StageOpScorer`: lightweight `(stage, op)` relevance scorer for learned 400 -> 48 retrieval.
  3. `AutoregressiveDraftPolicy`: set-conditioned `N -> <=12` Pointer Draft (+ optional STOP)
     distilled from simulator-verified & pruned 3* squads.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.ml.rcsp.coevolution import (
    EvolutionarySquadArchive,
    SquadKey,
    StageT0CriticCache,
    _EliteEntry,
    _StageT0Ctx,
    _canonical_squad,
)
from src.ml.rcsp.pool_and_eval import StageOpRetriever
from src.ml.rl_model import UNIT_STATIC_DIM

STAGE_PROF_DIM = 12
TILE_SUM_DIM = 14  # mean(7) + max(7) of tile_static cols [2..9)
STAGE_CTX_DIM = STAGE_PROF_DIM + TILE_SUM_DIM  # 26
OP_FEAT_DIM = UNIT_STATIC_DIM + 4  # 28: unit_static(24) + [rarity/6, is_arts, can_hit_air, is_aoe]
SQUAD_SUM_DIM = 10  # [k/12, n_dp/4, n_heal/4, n_block/4, n_ranged/6, n_arts/4, n_aoe/4, n_manual/6, avg_cost/30, avg_rarity/6]


def build_stage_ctx_vec(
    ctx: _StageT0Ctx,
    retriever: StageOpRetriever,
    stage: Any,
    level_json: dict[str, Any] | None,
) -> torch.Tensor:
    """Compact 26-d stage descriptor combining enemy schedule stats + static tile summary."""
    prof = retriever.get_stage_profile(stage, level_json)
    pvec = retriever.stage_feature_vec(prof)  # (12,)
    valid = ctx.tile_valid
    if bool(valid.any()):
        t_sub = ctx.tiles_t0[valid, 2:9]  # (Nt, 7)
        t_mean = t_sub.mean(dim=0)
        t_max = t_sub.max(dim=0).values
    else:
        t_mean = torch.zeros((7,), dtype=torch.float32)
        t_max = torch.zeros((7,), dtype=torch.float32)
    return torch.cat([pvec, t_mean, t_max], dim=0)


class OpFeatureTable:
    """Precomputed 28-d feature lookup for every catalog loadout `(char_id, skill_slot)`."""

    def __init__(self, retriever: StageOpRetriever, critic_cache: StageT0CriticCache) -> None:
        self.cache = critic_cache
        self.feats: dict[tuple[str, int], torch.Tensor] = {}
        self.rarity: dict[tuple[str, int], int] = {}
        self.flags: dict[tuple[str, int], tuple[float, float, float, float, float, float, float, float]] = {}
        for ent in retriever._entries:
            key = ent["key"]
            extra = torch.tensor(
                [
                    float(ent["rarity"]) / 6.0,
                    1.0 if ent["is_arts"] else 0.0,
                    1.0 if ent["can_hit_air"] else 0.0,
                    1.0 if ent["is_aoe"] else 0.0,
                ],
                dtype=torch.float32,
            )
            self.feats[key] = torch.cat([ent["unit_static"], extra], dim=0)
            self.rarity[key] = int(ent["rarity"])
            self.flags[key] = (
                1.0 if ent["dp_gen"] > 0.0 else 0.0,
                1.0 if ent["is_heal"] else 0.0,
                1.0 if (not ent["is_ranged"] and ent["block"] >= 2.0) else 0.0,
                1.0 if ent["is_ranged"] else 0.0,
                1.0 if ent["is_arts"] else 0.0,
                1.0 if ent["is_aoe"] else 0.0,
                1.0 if ent["is_manual"] else 0.0,
                float(ent["cost"]),
            )

    def get_feat(self, key: tuple[str, int]) -> torch.Tensor:
        f = self.feats.get(key)
        if f is not None:
            return f
        m = self.cache.get_meta(key)
        if m is not None:
            extra = torch.tensor([m.rarity / 6.0, 0.0, 1.0 if m.is_ranged else 0.0, 0.0], dtype=torch.float32)
            return torch.cat([m.unit_static, extra], dim=0)
        return torch.zeros((OP_FEAT_DIM,), dtype=torch.float32)

    def encode_squad(
        self,
        squad: Sequence[tuple[str, int]],
        max_k: int = 12,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(op_feats[max_k, 28], op_valid[max_k], summary[10])`."""
        op_f = torch.zeros((max_k, OP_FEAT_DIM), dtype=torch.float32)
        op_v = torch.zeros((max_k,), dtype=torch.bool)
        k = min(len(squad), max_k)
        s_dp = s_hl = s_bl = s_rg = s_ar = s_ao = s_mn = s_cost = s_rar = 0.0
        for i in range(k):
            key = squad[i]
            op_f[i] = self.get_feat(key)
            op_v[i] = True
            fl = self.flags.get(key)
            if fl is not None:
                s_dp += fl[0]
                s_hl += fl[1]
                s_bl += fl[2]
                s_rg += fl[3]
                s_ar += fl[4]
                s_ao += fl[5]
                s_mn += fl[6]
                s_cost += fl[7]
            s_rar += float(self.rarity.get(key, 4))
        denom = max(1, k)
        summ = torch.tensor(
            [
                k / 12.0,
                s_dp / 4.0,
                s_hl / 4.0,
                s_bl / 4.0,
                s_rg / 6.0,
                s_ar / 4.0,
                s_ao / 4.0,
                s_mn / 6.0,
                (s_cost / denom) / 30.0,
                (s_rar / denom) / 6.0,
            ],
            dtype=torch.float32,
        )
        return op_f, op_v, summ


class Track1SquadCritic(nn.Module):
    """Standalone decoupled Stage+Squad Set-Transformer predicting calibrated `P(3* | stage, squad)`."""

    def __init__(self, d_model: int = 64, n_heads: int = 4, n_layers: int = 2) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.stage_proj = nn.Sequential(
            nn.Linear(STAGE_CTX_DIM, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.op_proj = nn.Sequential(
            nn.Linear(OP_FEAT_DIM, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.head = nn.Sequential(
            nn.Linear(d_model * 3 + SQUAD_SUM_DIM, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        # Held-out Platt calibration parameters (not updated by main optimizer)
        self.register_buffer("cal_temp", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("cal_bias", torch.tensor(0.0, dtype=torch.float32))

    def forward(
        self,
        stage_ctx: torch.Tensor,  # (B, STAGE_CTX_DIM)
        op_feats: torch.Tensor,   # (B, K, OP_FEAT_DIM)
        op_valid: torch.Tensor,   # (B, K) bool
        squad_sum: torch.Tensor,  # (B, SQUAD_SUM_DIM)
    ) -> torch.Tensor:
        bsz = stage_ctx.size(0)
        st_tok = self.stage_proj(stage_ctx).unsqueeze(1)  # (B, 1, d)
        op_tok = self.op_proj(op_feats)  # (B, K, d)
        seq = torch.cat([st_tok, op_tok], dim=1)  # (B, 1+K, d)
        st_v = torch.ones((bsz, 1), dtype=torch.bool, device=op_valid.device)
        pad_mask = ~torch.cat([st_v, op_valid], dim=1)  # True = padded
        out = self.encoder(seq, src_key_padding_mask=pad_mask)
        st_out = out[:, 0]
        u_out = out[:, 1:]
        m_f = op_valid.float().unsqueeze(-1)
        u_mean = (u_out * m_f).sum(dim=1) / m_f.sum(dim=1).clamp_min(1.0)
        u_max = u_out.masked_fill(~op_valid.unsqueeze(-1), -1e4).max(dim=1).values
        u_max = torch.where(op_valid.any(dim=1, keepdim=True), u_max, torch.zeros_like(u_max))
        feat = torch.cat([st_out, u_mean, u_max, squad_sum], dim=-1)
        return self.head(feat).squeeze(-1)

    def calibrated_probs(self, raw_logits: torch.Tensor) -> torch.Tensor:
        t = self.cal_temp.clamp(0.25, 4.0)
        return torch.sigmoid(raw_logits / t + self.cal_bias)

    def fit_calibration(self, raw_logits: Sequence[float], labels: Sequence[float]) -> tuple[float, float]:
        """Fit Platt temperature & bias on recent held-out validation pairs."""
        if len(raw_logits) < 16:
            return float(self.cal_temp.item()), float(self.cal_bias.item())
        dev = self.cal_temp.device
        x = torch.tensor(raw_logits, dtype=torch.float32, device=dev)
        y = torch.tensor(labels, dtype=torch.float32, device=dev)
        log_t = nn.Parameter(torch.zeros((), dtype=torch.float32, device=dev))
        b = nn.Parameter(torch.zeros((), dtype=torch.float32, device=dev))
        opt = torch.optim.Adam([log_t, b], lr=0.05)
        for _ in range(160):
            opt.zero_grad()
            t = torch.exp(log_t).clamp(0.35, 3.0)
            nll = F.binary_cross_entropy_with_logits(x / t + b, y)
            reg = 0.03 * (log_t.pow(2) + b.pow(2))
            (nll + reg).backward()
            opt.step()
        with torch.no_grad():
            self.cal_temp.copy_(torch.exp(log_t).clamp(0.35, 3.0))
            self.cal_bias.copy_(b.clamp(-1.5, 1.5))
        return float(self.cal_temp.item()), float(self.cal_bias.item())

    @torch.inference_mode()
    def score_squads(
        self,
        stage_ctx_vec: torch.Tensor,
        squads: Sequence[Sequence[tuple[str, int]]],
        op_table: OpFeatureTable,
        device: torch.device,
    ) -> tuple[list[float], list[float]]:
        """Return `(calibrated_probs, raw_logits)` for a batch of candidate squads on one stage."""
        if not squads:
            return [], []
        was_train = self.training
        self.eval()
        try:
            op_fs, op_vs, sums = [], [], []
            for sq in squads:
                f, v, s = op_table.encode_squad(sq, max_k=12)
                op_fs.append(f)
                op_vs.append(v)
                sums.append(s)
            bsz = len(squads)
            st_b = stage_ctx_vec.unsqueeze(0).expand(bsz, -1).to(device)
            of_b = torch.stack(op_fs).to(device)
            ov_b = torch.stack(op_vs).to(device)
            sm_b = torch.stack(sums).to(device)
            logits = self.forward(st_b, of_b, ov_b, sm_b)
            probs = self.calibrated_probs(logits)
            return probs.cpu().tolist(), logits.cpu().tolist()
        finally:
            if was_train:
                self.train()


@dataclass
class CriticEntry:
    stage_id: str
    stage_ctx: torch.Tensor
    op_feats: torch.Tensor
    op_valid: torch.Tensor
    squad_sum: torch.Tensor
    y_star3: float
    update_idx: int
    source: str


class RecencyCriticBuffer:
    """FIFO buffer (default 512) with exponential recency weighting & same-stage pair sampling."""

    def __init__(self, maxlen: int = 512, half_life_updates: float = 20.0) -> None:
        self.buf: deque[CriticEntry] = deque(maxlen=int(maxlen))
        self.half_life = max(1.0, float(half_life_updates))

    def __len__(self) -> int:
        return len(self.buf)

    def append(
        self,
        stage_id: str,
        stage_ctx: torch.Tensor,
        squad: Sequence[tuple[str, int]],
        op_table: OpFeatureTable,
        *,
        y_star3: float,
        update_idx: int,
        source: str = "coev",
    ) -> None:
        of, ov, sm = op_table.encode_squad(squad, max_k=12)
        self.buf.append(
            CriticEntry(
                stage_id=str(stage_id),
                stage_ctx=stage_ctx.detach().cpu(),
                op_feats=of,
                op_valid=ov,
                squad_sum=sm,
                y_star3=float(y_star3),
                update_idx=int(update_idx),
                source=str(source),
            )
        )

    def train_critic_steps(
        self,
        critic: Track1SquadCritic,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        *,
        cur_update: int,
        steps: int = 4,
        batch_size: int = 64,
        pair_weight: float = 0.30,
        pair_max_age_diff: int = 30,
        rng: random.Random | None = None,
    ) -> dict[str, float]:
        if len(self.buf) < 16:
            return {"bce": 0.0, "rank": 0.0, "n_pairs": 0.0}
        r = rng or random.Random(cur_update)
        items = list(self.buf)
        # Index same-stage pos/neg for pairwise ranking
        by_stage_pos: dict[str, list[CriticEntry]] = defaultdict(list)
        by_stage_neg: dict[str, list[CriticEntry]] = defaultdict(list)
        for it in items:
            if it.y_star3 >= 0.5:
                by_stage_pos[it.stage_id].append(it)
            else:
                by_stage_neg[it.stage_id].append(it)
        pair_pool: list[tuple[CriticEntry, CriticEntry]] = []
        for sid, poss in by_stage_pos.items():
            negs = by_stage_neg.get(sid)
            if not negs:
                continue
            for p in poss:
                for n in negs:
                    if abs(p.update_idx - n.update_idx) <= pair_max_age_diff:
                        pair_pool.append((p, n))

        critic.train()
        tot_bce = tot_rk = 0.0
        n_done = 0
        for _ in range(steps):
            samp = r.sample(items, min(batch_size, len(items)))
            st_b = torch.stack([x.stage_ctx for x in samp]).to(device)
            of_b = torch.stack([x.op_feats for x in samp]).to(device)
            ov_b = torch.stack([x.op_valid for x in samp]).to(device)
            sm_b = torch.stack([x.squad_sum for x in samp]).to(device)
            y_b = torch.tensor([x.y_star3 for x in samp], dtype=torch.float32, device=device)
            w_b = torch.tensor(
                [0.5 ** (max(0, cur_update - x.update_idx) / self.half_life) for x in samp],
                dtype=torch.float32,
                device=device,
            )
            w_b = w_b / w_b.mean().clamp_min(1e-6)

            logits = critic(st_b, of_b, ov_b, sm_b)
            bce = (F.binary_cross_entropy_with_logits(logits, y_b, reduction="none") * w_b).mean()

            rk_loss = torch.zeros((), dtype=torch.float32, device=device)
            if pair_pool and pair_weight > 0.0:
                ps = r.sample(pair_pool, min(32, len(pair_pool)))
                p_list = [x[0] for x in ps]
                n_list = [x[1] for x in ps]
                all_p = p_list + n_list
                lp_all = critic(
                    torch.stack([x.stage_ctx for x in all_p]).to(device),
                    torch.stack([x.op_feats for x in all_p]).to(device),
                    torch.stack([x.op_valid for x in all_p]).to(device),
                    torch.stack([x.squad_sum for x in all_p]).to(device),
                )
                m = len(ps)
                diff = lp_all[:m] - lp_all[m:]
                # Smooth logistic margin ranking loss (margin=0.5)
                rk_loss = F.softplus(0.5 - diff).mean()

            loss = bce + pair_weight * rk_loss
            if torch.isfinite(loss):
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                optimizer.step()
                tot_bce += float(bce.item())
                tot_rk += float(rk_loss.item())
                n_done += 1
        return {
            "bce": round(tot_bce / max(1, n_done), 4),
            "rank": round(tot_rk / max(1, n_done), 4),
            "n_pairs": float(len(pair_pool)),
        }


def select_squad_constrained_ga(
    critic: Track1SquadCritic,
    stage_ctx_vec: torch.Tensor,
    stage_id: str,
    pool: Sequence[tuple[str, int]],
    critic_cache: StageT0CriticCache,
    op_table: OpFeatureTable,
    device: torch.device,
    *,
    squad_size: int = 12,
    prob_threshold: float = 0.72,
    alpha_star_fallback: float = 0.04,
    rounds: int = 3,
    pop_size: int = 40,
    top_k_return: int = 4,
    seed: int = 0,
) -> tuple[SquadKey, list[tuple[SquadKey, dict[str, float]]]]:
    """Constrained GA squad selection using decoupled Track1SquadCritic:
    Among candidates with calibrated `P(3*) >= prob_threshold`, minimize rarity `(n6, n5, n4, star_sum)`.
    Otherwise maximize `P(3*) - alpha_star_fallback * (star_sum / 72)`.
    Returns `(best_squad, top_k_diverse_candidates)`.
    """
    rng = random.Random(seed)
    tmp_arch = EvolutionarySquadArchive(critic_cache, squad_size=squad_size, elite_cap=10)
    all_scored: dict[SquadKey, dict[str, float]] = {}

    def _rarity_tuple(sq: Sequence[tuple[str, int]]) -> tuple[int, int, int, int]:
        n6 = n5 = n4 = ss = 0
        for k in sq:
            r = op_table.rarity.get(k, 4)
            ss += r
            if r >= 6:
                n6 += 1
            elif r == 5:
                n5 += 1
            elif r == 4:
                n4 += 1
        return (n6, n5, n4, ss)

    def _rank_key(sq: SquadKey, info: dict[str, float]) -> tuple[int, tuple[int, int, int, int], float]:
        p = info["star3_prob"]
        rt = _rarity_tuple(sq)
        if p >= prob_threshold:
            # Feasible: prefer lower rarity counts, tie-break higher prob
            return (1, (-rt[0], -rt[1], -rt[2], -rt[3]), p)
        # Infeasible: maximize prob (mild rarity tie-breaker)
        return (0, (0, 0, 0, 0), p - alpha_star_fallback * (rt[3] / 72.0))

    for _r in range(max(1, int(rounds))):
        cands = tmp_arch.propose_candidates(stage_id, pool, frozenset(), n_candidates=pop_size, rng=rng)
        if not cands:
            break
        probs, logits = critic.score_squads(stage_ctx_vec, cands, op_table, device)
        round_scored = []
        for sq, p, lg in zip(cands, probs, logits):
            ss = critic_cache.star_sum(sq)
            info = {"star3_prob": float(p), "logit": float(lg), "star_sum": float(ss)}
            all_scored[sq] = info
            round_scored.append((sq, info))
        round_scored.sort(key=lambda x: _rank_key(x[0], x[1]), reverse=True)
        tmp_arch.elites[stage_id] = [
            _EliteEntry(
                squad=sq, cleared=False, stars=0, leaks=0,
                star_sum=int(info["star_sum"]),
                fitness=float(info["star3_prob"]) - 0.01 * float(info["star_sum"]),
            )
            for sq, info in round_scored[:10]
        ]

    if not all_scored:
        return (), []
    ranked_all = sorted(all_scored.items(), key=lambda x: _rank_key(x[0], x[1]), reverse=True)
    # Build top_k diverse list (Jaccard < 0.75 from already chosen)
    top_k: list[tuple[SquadKey, dict[str, float]]] = []
    for sq, info in ranked_all:
        if len(top_k) >= top_k_return:
            break
        s_set = {c for c, _ in sq}
        if any(len(s_set & {c for c, _ in prev_sq}) / max(1, len(s_set | {c for c, _ in prev_sq})) > 0.75 for prev_sq, _ in top_k):
            continue
        top_k.append((sq, info))
    return ranked_all[0][0], top_k


class StageOpScorer(nn.Module):
    """Lightweight `(stage_vec, op_vec) -> relevance logit` scorer for learned 400 -> 48 retrieval."""

    def __init__(self, d_hidden: int = 64) -> None:
        super().__init__()
        self.stage_net = nn.Sequential(nn.Linear(STAGE_PROF_DIM, d_hidden), nn.LayerNorm(d_hidden), nn.GELU())
        self.op_net = nn.Sequential(nn.Linear(OP_FEAT_DIM, d_hidden), nn.LayerNorm(d_hidden), nn.GELU())
        self.mlp = nn.Sequential(
            nn.Linear(d_hidden * 3, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, 1),
        )

    def forward(self, stage_vec: torch.Tensor, op_feats: torch.Tensor) -> torch.Tensor:
        """`stage_vec`: `(B, 12)` or `(12,)`, `op_feats`: `(B, 28)`."""
        if stage_vec.dim() == 1:
            stage_vec = stage_vec.unsqueeze(0).expand(op_feats.size(0), -1)
        hs = self.stage_net(stage_vec)
        ho = self.op_net(op_feats)
        return self.mlp(torch.cat([hs, ho, hs * ho], dim=-1)).squeeze(-1)

    @torch.inference_mode()
    def make_scorer_fn(self, op_table: OpFeatureTable, device: torch.device):
        self.eval()
        def _fn(st_vec: torch.Tensor, legal_ents: list[dict[str, Any]]) -> list[float]:
            of = torch.stack([op_table.get_feat(e["key"]) for e in legal_ents]).to(device)
            sv = st_vec.to(device)
            logits = self.forward(sv, of)
            # Standardize to comparable scale with physics_score (~0..3)
            return (torch.sigmoid(logits) * 3.0).cpu().tolist()
        return _fn


class AutoregressiveDraftPolicy(nn.Module):
    """Set-conditioned Autoregressive Pointer Draft Policy (`N_cand -> <=12` with optional STOP)."""

    def __init__(self, d_model: int = 64, n_heads: int = 4) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.stage_proj = nn.Sequential(nn.Linear(STAGE_CTX_DIM, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.op_proj = nn.Sequential(nn.Linear(OP_FEAT_DIM, d_model), nn.LayerNorm(d_model), nn.GELU())
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=0.05, activation="gelu", batch_first=True, norm_first=True,
        )
        self.cand_encoder = nn.TransformerEncoder(enc_layer, num_layers=1)
        self.query_proj = nn.Sequential(
            nn.Linear(d_model * 3 + 1, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.key_proj = nn.Linear(d_model, d_model, bias=False)
        self.stop_vec = nn.Parameter(torch.zeros(d_model))

    def encode_pool(self, stage_ctx: torch.Tensor, cand_feats: torch.Tensor, cand_valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = stage_ctx.size(0)
        st = self.stage_proj(stage_ctx).unsqueeze(1)
        op = self.op_proj(cand_feats)
        seq = torch.cat([st, op], dim=1)
        pad = ~torch.cat([torch.ones((bsz, 1), dtype=torch.bool, device=cand_valid.device), cand_valid], dim=1)
        out = self.cand_encoder(seq, src_key_padding_mask=pad)
        return out[:, 0], out[:, 1:]  # (B, d), (B, N, d)

    def step_logits(
        self,
        h_stage: torch.Tensor,      # (B, d)
        h_cand: torch.Tensor,       # (B, N, d)
        cand_valid: torch.Tensor,   # (B, N) bool
        picked_mask: torch.Tensor,  # (B, N) bool
        step_frac: torch.Tensor,    # (B, 1)
        allow_stop: bool = False,
    ) -> torch.Tensor:
        pm_f = picked_mask.float().unsqueeze(-1)
        sel_mean = (h_cand * pm_f).sum(dim=1) / pm_f.sum(dim=1).clamp_min(1.0)
        sel_max = h_cand.masked_fill(~picked_mask.unsqueeze(-1), -1e4).max(dim=1).values
        sel_max = torch.where(picked_mask.any(dim=1, keepdim=True), sel_max, torch.zeros_like(sel_max))
        q = self.query_proj(torch.cat([h_stage, sel_mean, sel_max, step_frac], dim=-1))  # (B, d)
        k = self.key_proj(h_cand)  # (B, N, d)
        logits = torch.einsum("bd,bnd->bn", q, k) / math.sqrt(self.d_model)
        avail = cand_valid & (~picked_mask)
        logits = logits.masked_fill(~avail, -1e9)
        if allow_stop:
            stop_l = torch.einsum("bd,d->b", q, self.stop_vec).unsqueeze(1) / math.sqrt(self.d_model)
            # Only allow STOP after at least 4 ops are picked
            can_stop = picked_mask.sum(dim=1, keepdim=True) >= 4
            stop_l = stop_l.masked_fill(~can_stop, -1e9)
            logits = torch.cat([logits, stop_l], dim=1)
        return logits

    @torch.inference_mode()
    def draft_squad(
        self,
        stage_ctx_vec: torch.Tensor,
        pool: Sequence[tuple[str, int]],
        op_table: OpFeatureTable,
        device: torch.device,
        *,
        max_k: int = 12,
        allow_stop: bool = False,
        deterministic: bool = True,
        temperature: float = 1.0,
    ) -> SquadKey:
        if not pool:
            return ()
        self.eval()
        n = len(pool)
        cf = torch.stack([op_table.get_feat(k) for k in pool]).unsqueeze(0).to(device)
        cv = torch.ones((1, n), dtype=torch.bool, device=device)
        sc = stage_ctx_vec.unsqueeze(0).to(device)
        h_st, h_c = self.encode_pool(sc, cf, cv)
        picked = torch.zeros((1, n), dtype=torch.bool, device=device)
        chosen: list[tuple[str, int]] = []
        used_cids: set[str] = set()
        for t in range(min(max_k, n)):
            sf = torch.tensor([[t / 12.0]], dtype=torch.float32, device=device)
            logits = self.step_logits(h_st, h_c, cv, picked, sf, allow_stop=allow_stop)
            if deterministic:
                act = int(logits.argmax(dim=-1).item())
            else:
                probs = F.softmax(logits / max(0.05, temperature), dim=-1)
                act = int(torch.multinomial(probs, 1).item())
            if allow_stop and act == n:
                break
            if act >= n or bool(picked[0, act]):
                break
            picked[0, act] = True
            cid, slot = pool[act]
            if cid not in used_cids:
                used_cids.add(cid)
                chosen.append((cid, slot))
        return _canonical_squad(chosen)
