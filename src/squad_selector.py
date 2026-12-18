"""Autoregressive SquadSelectorTransformer for structured-obs 12-operator P1 squad selection."""

from __future__ import annotations

import argparse
import gc
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.level_policy import stage_recommendations
from src.maa_importer import (
    DEFAULT_CN_MAP_PATH,
    DEFAULT_ZOOT_ROOT,
    FROZEN_HOLDOUT_CODES,
    build_catalog_skill_index,
    collect_split_disjoint_guides,
    pad_guide_pool_to_size,
    validate_no_frozen_holdout_codes,
)
from src.rl_env import (
    TacticalDeploymentEnv,
    UnitCatalog,
    catalog_with_levels,
    expand_stage_specs,
    load_prepared_stages,
)
from src.rl_model import RMSNorm, SpatialEncoderBlock, TacticalTransformer
from src.rl_train import _run_batched_eval_tasks
from src.stage import StageProfile, StageRepository

STAGE_FEAT_DIM = 19
ENEMY_FEAT_DIM = 14
UNIT_FEAT_DIM = 26
MAX_SQ_ENEMIES = 16


@dataclass(frozen=True)
class SquadSelectorConfig:
    d_model: int = 48
    n_heads: int = 4
    n_layers: int = 2
    dim_ff: int = 96
    max_enemies: int = MAX_SQ_ENEMIES
    stage_dim: int = STAGE_FEAT_DIM
    enemy_dim: int = ENEMY_FEAT_DIM
    unit_dim: int = UNIT_FEAT_DIM
    pool_size: int = 12
    dropout: float = 0.05


def extract_stage_squad_features(
    stage: StageProfile,
    danger_level: tuple[int, int] | None = None,
    *,
    max_enemies: int = MAX_SQ_ENEMIES,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build structured-obs-only stage `(19,)` and top-K enemy `(16, 14)` tensors (no text)."""
    es = stage.enemies
    ts = stage.tiles
    tot_e = max(1.0, float(es.total_enemies))
    tot_tiles = max(1.0, float(ts.total_tiles))
    ph, lv = danger_level if danger_level is not None else (1, 50)
    has_no_dp_regen = 1.0 if stage.cost_increase_time > 20.0 else 0.0

    stage_vec = np.array(
        [
            min(2.0, stage.initial_cost / 30.0),
            min(2.0, stage.max_cost / 99.0),
            min(2.0, 1.0 / max(0.2, stage.cost_increase_time)),
            has_no_dp_regen,
            min(2.0, stage.character_limit / 12.0),
            min(2.0, stage.max_life_point / 10.0),
            ts.melee_tiles / tot_tiles,
            ts.ranged_tiles / tot_tiles,
            ts.all_buildable_tiles / tot_tiles,
            ts.hazard_tiles / tot_tiles,
            min(2.0, math.log1p(tot_e) / 5.0),
            es.aerial_count / tot_e,
            1.0 if es.boss_count > 0 else 0.0,
            es.elite_count / tot_e,
            es.ranged_enemy_count / tot_e,
            es.stealth_count / tot_e,
            min(2.0, es.p90_def / 1200.0),
            min(1.5, es.p90_res / 100.0),
            0.5 * (float(ph) / 2.0) + 0.5 * (float(lv) / 90.0),
        ],
        dtype=np.float32,
    )

    e_feats = np.zeros((max_enemies, ENEMY_FEAT_DIM), dtype=np.float32)
    e_valid = np.zeros((max_enemies,), dtype=bool)

    ranked = sorted(
        es.entries,
        key=lambda e: (
            3.0 if e.level_type == "BOSS" else (2.0 if e.level_type == "ELITE" else 1.0)
        )
        * max(1, int(e.count))
        * (e.max_hp + e.atk),
        reverse=True,
    )
    for i, e in enumerate(ranked[:max_enemies]):
        e_valid[i] = True
        e_feats[i] = np.array(
            [
                min(2.0, math.log1p(e.max_hp) / 12.0),
                min(2.0, e.atk / 1500.0),
                min(2.0, e.defense / 1200.0),
                min(1.0, e.magic_resistance / 100.0),
                min(2.0, e.move_speed / 2.0),
                min(2.0, 1.0 / max(0.2, e.base_attack_time)),
                min(2.0, max(1, int(e.count)) / 20.0),
                1.0 if e.motion == "FLY" else 0.0,
                1.0 if e.apply_way in ("RANGED", "ALL") else 0.0,
                1.0 if e.level_type == "ELITE" else 0.0,
                1.0 if e.level_type == "BOSS" else 0.0,
                1.0 if e.deals_arts else 0.0,
                1.0 if e.is_stealth else 0.0,
                min(1.5, float(e.block_cost) / 3.0),
            ],
            dtype=np.float32,
        )

    return (
        torch.from_numpy(stage_vec),
        torch.from_numpy(e_feats),
        torch.from_numpy(e_valid),
    )


def extract_catalog_unit_features(catalog: UnitCatalog) -> torch.Tensor:
    """Build `(N_cat, 26)` structured features reflecting exact map-level scaled `catalog.templates`."""
    feats = np.zeros((catalog.size, UNIT_FEAT_DIM), dtype=np.float32)
    for i, (lo, tpl) in enumerate(zip(catalog.loadouts, catalog.templates)):
        prof = str(lo.operator.profession).upper()
        base_dps = (tpl.base_atk * max(1, tpl.base_hits) * max(1, tpl.base_targets)) / max(0.25, tpl.base_interval)
        sk_dps = (tpl.skill_atk * max(1, tpl.skill_hits) * max(1, tpl.skill_targets)) / max(0.25, tpl.skill_interval)
        peak_dps = max(base_dps, sk_dps)
        feats[i] = np.array(
            [
                min(2.0, tpl.cost / 25.0),
                tpl.rarity / 4.0,
                min(2.0, tpl.max_hp / 3500.0),
                min(2.0, tpl.defense / 800.0),
                min(1.5, tpl.skill_defense / 1200.0),
                min(1.0, tpl.res / 50.0),
                min(1.5, tpl.block_cnt / 3.0),
                min(1.5, tpl.skill_block_cnt / 3.0),
                min(2.5, math.log1p(peak_dps) / 8.0),
                1.0 if tpl.base_dmg_type == 2 or tpl.skill_dmg_type == 2 else 0.0,
                1.0 if max(tpl.base_targets, tpl.skill_targets) >= 2 or max(tpl.base_splash, tpl.skill_splash) > 0.1 else 0.0,
                min(1.5, tpl.skill_dp_gain / 15.0),
                min(1.5, tpl.dp_on_kill),
                1.0 if tpl.can_hit_air else 0.0,
                1.0 if tpl.air_priority else 0.0,
                1.0 if catalog.is_healer[i] else 0.0,
                1.0 if catalog.is_hybrid_healer[i] else 0.0,
                1.0 if catalog.is_ranged[i] else 0.0,
                1.0 if tpl.is_fast_redeploy else 0.0,
                1.0 if tpl.skill_trigger == 0 else (0.5 if tpl.skill_trigger == 1 else 0.0),
                1.0 if prof == "PIONEER" else 0.0,
                1.0 if prof == "WARRIOR" else 0.0,
                1.0 if prof == "TANK" else 0.0,
                1.0 if prof == "SNIPER" else 0.0,
                1.0 if prof == "CASTER" else 0.0,
                1.0 if prof in ("MEDIC", "SUPPORT", "SPECIAL") else 0.0,
            ],
            dtype=np.float32,
        )
    return torch.from_numpy(feats)


def catalog_char_id_codes(catalog: UnitCatalog) -> torch.Tensor:
    """Assign deterministic integer group IDs per `char_id` for duplicate-operator masking."""
    cid_to_code: dict[str, int] = {}
    codes = np.zeros((catalog.size,), dtype=np.int64)
    for i, cid in enumerate(catalog.char_ids):
        if cid not in cid_to_code:
            cid_to_code[cid] = len(cid_to_code)
        codes[i] = cid_to_code[cid]
    return torch.from_numpy(codes)


class _CrossAttentionBlock(nn.Module):
    """Pre-LN multi-head cross-attention + SwiGLU FFN updating candidate units against stage tokens."""

    def __init__(self, d_model: int, n_heads: int, dim_ff: int) -> None:
        super().__init__()
        self.norm_q = RMSNorm(d_model)
        self.norm_kv = RMSNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, bias=False, batch_first=True)
        self.norm_ff = RMSNorm(d_model)
        hid = max(16, int(round(dim_ff * 2.0 / 3.0 / 8.0)) * 8)
        self.ff1 = nn.Linear(d_model, hid * 2, bias=False)
        self.ff2 = nn.Linear(hid, d_model, bias=False)

    def forward(
        self,
        q_tokens: torch.Tensor,         # (B, Nu, D)
        kv_tokens: torch.Tensor,        # (B, Ls, D)
        kv_valid: torch.Tensor,         # (B, Ls) bool
    ) -> torch.Tensor:
        q = self.norm_q(q_tokens)
        kv = self.norm_kv(kv_tokens)
        attn_out, _ = self.attn(q, kv, kv, key_padding_mask=~kv_valid, need_weights=False)
        x = q_tokens + attn_out
        h = self.ff1(self.norm_ff(x))
        a, b = h.chunk(2, dim=-1)
        return x + self.ff2(F.silu(a) * b)


class SquadSelectorTransformer(nn.Module):
    """Encoder + cross-attention + autoregressive 12-slot pointer network with `char_id` dedup."""

    def __init__(self, cfg: SquadSelectorConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or SquadSelectorConfig()
        d = self.cfg.d_model

        self.stage_proj = nn.Sequential(
            nn.Linear(self.cfg.stage_dim, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.enemy_proj = nn.Sequential(
            nn.Linear(self.cfg.enemy_dim, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.unit_proj = nn.Sequential(
            nn.Linear(self.cfg.unit_dim, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.stage_enc = nn.ModuleList(
            [
                SpatialEncoderBlock(d, self.cfg.n_heads, self.cfg.dim_ff, use_spatial_bias=False, ffn_type="swiglu")
                for _ in range(self.cfg.n_layers)
            ]
        )
        self.cand_cross = _CrossAttentionBlock(d, self.cfg.n_heads, self.cfg.dim_ff)
        self.cand_norm = RMSNorm(d)

        self.slot_emb = nn.Embedding(max(16, self.cfg.pool_size), d)
        self.ctx_norm = RMSNorm(d * 3)
        self.query_proj = nn.Sequential(
            nn.Linear(d * 3, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.drop = nn.Dropout(self.cfg.dropout)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def encode_stage_and_candidates(
        self,
        stage_feat: torch.Tensor,   # (B, 19)
        enemy_feats: torch.Tensor,  # (B, E, 14)
        enemy_valid: torch.Tensor,  # (B, E) bool
        unit_feats: torch.Tensor,   # (B, N, 26)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = stage_feat.shape[0]
        s_tok = self.stage_proj(stage_feat).unsqueeze(1)  # (B, 1, D)
        e_tok = self.enemy_proj(enemy_feats)              # (B, E, D)
        seq = torch.cat([s_tok, e_tok], dim=1)
        seq_valid = torch.cat(
            [torch.ones((B, 1), dtype=torch.bool, device=enemy_valid.device), enemy_valid],
            dim=1,
        )
        for blk in self.stage_enc:
            seq = blk(seq, seq_valid, None)
        s_summary = seq[:, 0, :]  # (B, D)

        u_tok = self.drop(self.unit_proj(unit_feats))
        u_ctx = self.cand_norm(self.cand_cross(u_tok, seq, seq_valid))
        return s_summary, u_ctx

    def step_logits(
        self,
        slot_idx: int,
        stage_summary: torch.Tensor,  # (B, D)
        chosen_sum: torch.Tensor,     # (B, D)
        chosen_cnt: float,
        cand_emb: torch.Tensor,       # (B, N, D)
        avail_mask: torch.Tensor,     # (B, N) bool
    ) -> torch.Tensor:
        B = stage_summary.shape[0]
        sl = self.slot_emb.weight[slot_idx].unsqueeze(0).expand(B, -1)
        ch_mean = chosen_sum / max(1.0, chosen_cnt)
        q_in = self.ctx_norm(torch.cat([sl, stage_summary, ch_mean], dim=-1))
        q = self.query_proj(q_in)  # (B, D)
        scale = 1.0 / math.sqrt(self.cfg.d_model)
        logits = torch.einsum("bd,bnd->bn", q, cand_emb) * scale
        return logits.masked_fill(~avail_mask, -1e9)

    def set_log_likelihood_loss(
        self,
        stage_feat: torch.Tensor,      # (B, 19)
        enemy_feats: torch.Tensor,     # (B, E, 14)
        enemy_valid: torch.Tensor,     # (B, E)
        unit_feats: torch.Tensor,      # (B, N, 26)
        char_id_codes: torch.Tensor,   # (N,) int64
        target_sets: torch.Tensor,     # (B, K) int64
        weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Order-invariant autoregressive remaining-set cross-entropy with hard `char_id` dedup."""
        B, N, _ = unit_feats.shape
        K = int(target_sets.shape[1])
        s_summary, cand_emb = self.encode_stage_and_candidates(stage_feat, enemy_feats, enemy_valid, unit_feats)

        avail = torch.ones((B, N), dtype=torch.bool, device=unit_feats.device)
        rem_target = torch.zeros((B, N), dtype=torch.bool, device=unit_feats.device)
        rem_target.scatter_(1, target_sets, True)

        chosen_sum = torch.zeros_like(s_summary)
        total_nll = torch.zeros((B,), dtype=torch.float32, device=unit_feats.device)
        b_idx = torch.arange(B, device=unit_feats.device)

        for t in range(K):
            logits = self.step_logits(t, s_summary, chosen_sum, float(t), cand_emb, avail)
            log_denom = torch.logsumexp(logits, dim=-1)
            tgt_logits = logits.masked_fill(~(rem_target & avail), -1e9)
            log_num = torch.logsumexp(tgt_logits, dim=-1)
            total_nll = total_nll + (log_denom - log_num)

            # Follow the model's highest-scoring remaining target item (order-invariant teacher forcing)
            pick = tgt_logits.argmax(dim=-1)
            chosen_sum = chosen_sum + cand_emb[b_idx, pick]
            pick_cids = char_id_codes[pick].unsqueeze(1)
            avail = avail & (char_id_codes.unsqueeze(0) != pick_cids)
            rem_target[b_idx, pick] = False

        if weights is not None:
            w = weights.to(total_nll.dtype)
            return (total_nll * w).sum() / w.sum().clamp_min(1e-6)
        return total_nll.mean()

    def sequence_log_prob_and_entropy(
        self,
        stage_feat: torch.Tensor,      # (B, 19)
        enemy_feats: torch.Tensor,     # (B, E, 14)
        enemy_valid: torch.Tensor,     # (B, E)
        unit_feats: torch.Tensor,      # (B, N, 26)
        char_id_codes: torch.Tensor,   # (N,) int64
        chosen_seqs: torch.Tensor,     # (B, K) int64
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute exact differentiable sequence log-prob and mean step entropy for REINFORCE."""
        B, N, _ = unit_feats.shape
        K = int(chosen_seqs.shape[1])
        s_summary, cand_emb = self.encode_stage_and_candidates(stage_feat, enemy_feats, enemy_valid, unit_feats)
        avail = torch.ones((B, N), dtype=torch.bool, device=unit_feats.device)
        chosen_sum = torch.zeros_like(s_summary)
        total_lp = torch.zeros((B,), dtype=torch.float32, device=unit_feats.device)
        total_ent = torch.zeros((B,), dtype=torch.float32, device=unit_feats.device)
        b_idx = torch.arange(B, device=unit_feats.device)

        for t in range(K):
            logits = self.step_logits(t, s_summary, chosen_sum, float(t), cand_emb, avail)
            log_probs_t = F.log_softmax(logits, dim=-1)
            safe_lp = log_probs_t.masked_fill(~avail, 0.0)
            probs_t = torch.exp(safe_lp) * avail.to(logits.dtype)
            step_ent = -(probs_t * safe_lp).sum(dim=-1)

            pick = chosen_seqs[:, t]
            total_lp = total_lp + log_probs_t[b_idx, pick]
            total_ent = total_ent + step_ent
            chosen_sum = chosen_sum + cand_emb[b_idx, pick]
            pick_cids = char_id_codes[pick].unsqueeze(1)
            avail = avail & (char_id_codes.unsqueeze(0) != pick_cids)

        return total_lp, total_ent / float(max(1, K))

    @torch.inference_mode()
    def select_squad(
        self,
        stage: StageProfile,
        catalog: UnitCatalog,
        *,
        danger_level: tuple[int, int] | None = None,
        pool_size: int = 12,
        deterministic: bool = True,
        temperature: float = 0.75,
        rng: np.random.Generator | None = None,
    ) -> list[int]:
        """Autoregressively pick `pool_size` distinct-operator catalog indices from structured obs only."""
        self.eval()
        dev = next(self.parameters()).device
        k_req = min(int(pool_size), int(catalog.unique_char_count))
        sf, ef, ev = extract_stage_squad_features(stage, danger_level, max_enemies=self.cfg.max_enemies)
        uf = extract_catalog_unit_features(catalog)
        cid_codes = catalog_char_id_codes(catalog).to(dev)

        s_summary, cand_emb = self.encode_stage_and_candidates(
            sf.unsqueeze(0).to(dev),
            ef.unsqueeze(0).to(dev),
            ev.unsqueeze(0).to(dev),
            uf.unsqueeze(0).to(dev),
        )
        avail = torch.ones((1, catalog.size), dtype=torch.bool, device=dev)
        chosen_sum = torch.zeros_like(s_summary)
        selected: list[int] = []

        for t in range(k_req):
            if not bool(avail.any().item()):
                break
            logits = self.step_logits(t, s_summary, chosen_sum, float(t), cand_emb, avail)[0]
            if deterministic or temperature <= 1e-4:
                pick_i = int(logits.argmax().item())
            else:
                probs = F.softmax(logits / max(1e-3, float(temperature)), dim=-1).cpu().numpy()
                probs = np.where(np.isfinite(probs), np.maximum(0.0, probs), 0.0)
                s_p = float(probs.sum())
                if s_p <= 0.0:
                    pick_i = int(logits.argmax().item())
                else:
                    probs /= s_p
                    r = rng if rng is not None else np.random.default_rng()
                    pick_i = int(r.choice(catalog.size, p=probs))
            selected.append(pick_i)
            chosen_sum = chosen_sum + cand_emb[:, pick_i, :]
            avail = avail & (cid_codes.unsqueeze(0) != cid_codes[pick_i])

        return selected

    def save_checkpoint(self, path: Path, extra: dict[str, Any] | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "stonefish-squad-xfmr-v1",
            "cfg": asdict(self.cfg),
            "state_dict": self.state_dict(),
            "extra": dict(extra or {}),
        }
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, tmp)
        tmp.replace(path)

    @classmethod
    def load_checkpoint(cls, path: Path) -> tuple["SquadSelectorTransformer", dict[str, Any]]:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        cfg = SquadSelectorConfig(**ckpt["cfg"])
        model = cls(cfg)
        model.load_state_dict(ckpt["state_dict"])
        return model, dict(ckpt.get("extra") or {})


def _build_phase_a_examples(
    codes: Sequence[str],
    cat4: UnitCatalog,
    recs: dict[str, tuple[int, int] | None],
    *,
    zoot_report_path: Path | None = None,
    zoot_root: Path = DEFAULT_ZOOT_ROOT,
    cn_map_path: Path = DEFAULT_CN_MAP_PATH,
    pool_size: int = 12,
) -> list[dict[str, Any]]:
    validate_no_frozen_holdout_codes(codes)
    repo = StageRepository()
    st_by_code: dict[str, StageProfile] = {}
    for c in codes:
        prof = repo.load_stage(c)
        if prof.is_hard_predefined or prof.is_predefined:
            continue
        if prof.enemies.total_enemies <= 0 or prof.tiles.total_deployable <= 0:
            continue
        st_by_code[prof.code] = prof

    admitted_files: set[str] = set()
    if zoot_report_path is not None and zoot_report_path.exists():
        rep = json.loads(zoot_report_path.read_text(encoding="utf-8"))
        for row in rep.get("per_stage", []):
            for ad in row.get("admitted", []):
                admitted_files.add(str(ad.get("file") or ""))

    cid_skill_to_ci, cid_fallback_ci = build_catalog_skill_index(cat4)
    guides_by_code = collect_split_disjoint_guides(
        codes,
        zoot_root=zoot_root,
        cn_map_path=cn_map_path,
        repo=repo,
        max_per_stage=3,
    )

    ladder_cats: dict[tuple[int, int], torch.Tensor] = {}
    examples: list[dict[str, Any]] = []

    for code in codes:
        st_prof = st_by_code.get(code)
        if st_prof is None:
            continue
        dl = recs.get(code)
        key_dl = dl if dl is not None else (-1, -1)
        if key_dl not in ladder_cats:
            scaled_cat = cat4 if dl is None else catalog_with_levels(cat4, dl[0], dl[1])
            ladder_cats[key_dl] = extract_catalog_unit_features(scaled_cat)

        sf, ef, ev = extract_stage_squad_features(st_prof, dl)
        uf = ladder_cats[key_dl]

        added_guide = False
        for g in guides_by_code.get(code, ()):
            padded = pad_guide_pool_to_size(
                g, st_prof, cat4, cid_skill_to_ci, cid_fallback_ci, pool_size=pool_size
            )
            if padded is None:
                continue
            pool_indices, _, _ = padded
            if len(pool_indices) != pool_size:
                continue
            is_adm = g["file"] in admitted_files
            examples.append({
                "code": code,
                "stage_feat": sf,
                "enemy_feats": ef,
                "enemy_valid": ev,
                "unit_feats": uf,
                "target": torch.tensor(pool_indices, dtype=torch.long),
                "weight": 3.0 if is_adm else 1.0,
                "source": "maa_admitted" if is_adm else "maa_guide",
            })
            added_guide = True

        # Ensure every training map has a heuristic baseline squad anchor too
        p1_pool = cat4.select_p1_squad(st_prof, pool_size=pool_size, archetype="auto")
        if len(p1_pool) == pool_size:
            examples.append({
                "code": code,
                "stage_feat": sf,
                "enemy_feats": ef,
                "enemy_valid": ev,
                "unit_feats": uf,
                "target": torch.tensor(p1_pool, dtype=torch.long),
                "weight": 0.6 if added_guide else 1.2,
                "source": "p1_auto",
            })

    del st_by_code
    gc.collect()
    return examples


def _train_on_examples(
    model: SquadSelectorTransformer,
    examples: Sequence[dict[str, Any]],
    char_id_codes: torch.Tensor,
    *,
    epochs: int,
    lr: float,
    batch_size: int = 16,
    seed: int = 42,
) -> float:
    if not examples or epochs <= 0:
        return 0.0
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    rng = np.random.default_rng(seed)
    last_loss = 0.0
    n = len(examples)
    for _ in range(epochs):
        perm = rng.permutation(n)
        ep_loss = 0.0
        steps = 0
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            sf = torch.stack([examples[i]["stage_feat"] for i in idx])
            ef = torch.stack([examples[i]["enemy_feats"] for i in idx])
            ev = torch.stack([examples[i]["enemy_valid"] for i in idx])
            uf = torch.stack([examples[i]["unit_feats"] for i in idx])
            tg = torch.stack([examples[i]["target"] for i in idx])
            wt = torch.tensor([examples[i]["weight"] for i in idx], dtype=torch.float32)

            opt.zero_grad(set_to_none=True)
            loss = model.set_log_likelihood_loss(sf, ef, ev, uf, char_id_codes, tg, wt)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
            steps += 1
        last_loss = ep_loss / max(1, steps)
    return last_loss


def train_squad_selector(
    *,
    train_specs: Sequence[str] = ("real:lowstar-train", "real:easy-ch56"),
    imitation_extra_specs: Sequence[str] = ("real:hard-train",),
    policy_checkpoint: Path | None = None,
    zoot_report_path: Path | None = None,
    out_path: Path = Path("checkpoints/v4_squad_xfmr.best.pt"),
    phase_a_epochs: int = 75,
    phase_b_rounds: int = 2,
    samples_per_stage: int = 3,
    seed: int = 44,
) -> SquadSelectorTransformer:
    """Train `SquadSelectorTransformer` on split-disjoint guides + simulator closed-loop ReST-EM."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    repo = StageRepository()
    core_codes = expand_stage_specs(train_specs, repo=repo)
    validate_no_frozen_holdout_codes(core_codes)
    extra_codes = [
        c for c in expand_stage_specs(imitation_extra_specs, repo=repo) if c not in FROZEN_HOLDOUT_CODES
    ]
    all_imitation_codes = list(dict.fromkeys(list(core_codes) + extra_codes))
    validate_no_frozen_holdout_codes(all_imitation_codes)

    cat4 = UnitCatalog.from_artifacts(min_rarity=1, max_rarity=4, auto_only=False)
    recs = {c: v for c, v in stage_recommendations().items() if v is not None}
    cid_codes = catalog_char_id_codes(cat4)

    model = SquadSelectorTransformer()
    print(
        f"SquadSelectorTransformer params={model.num_parameters:,} (~{model.num_parameters*4/1024:.1f} KB fp32)",
        flush=True,
    )

    examples = _build_phase_a_examples(
        all_imitation_codes,
        cat4,
        recs,
        zoot_report_path=zoot_report_path,
        pool_size=12,
    )
    print(f"[Squad Phase A] Built {len(examples)} split-disjoint imitation examples across {len(all_imitation_codes)} stages", flush=True)
    loss_a = _train_on_examples(model, examples, cid_codes, epochs=phase_a_epochs, lr=2.5e-3, seed=seed)
    print(f"[Squad Phase A] Done epochs={phase_a_epochs} final_loss={loss_a:.4f}", flush=True)

    # Best-known squad per stage for Phase B closed-loop simulator ReST-EM
    if policy_checkpoint is not None and policy_checkpoint.exists() and phase_b_rounds > 0:
        tac_model, _ = TacticalTransformer.load_checkpoint(policy_checkpoint)
        tac_model.eval()
        tr_stages, _ = load_prepared_stages(core_codes, catalog=cat4, dt=0.25, max_tiles=40, warm_ranges=False)
        env = TacticalDeploymentEnv(
            tr_stages,
            cat4,
            pool_size=12,
            backend="cpp",
            max_tiles=40,
            max_steps=36,
            guard_premature_hold=True,
            use_p1_squad=False,
            stage_levels=recs,
        )
        try:
            best_by_si: dict[int, tuple[tuple, list[int], dict[str, Any]]] = {}
            core_feat_cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
            scaled_cache: dict[tuple[int, int], UnitCatalog] = {}

            def _cat_for_code(c: str) -> tuple[UnitCatalog, tuple[int, int] | None]:
                dl = recs.get(c)
                if dl is None:
                    return cat4, None
                if dl not in scaled_cache:
                    scaled_cache[dl] = catalog_with_levels(cat4, dl[0], dl[1])
                return scaled_cache[dl], dl

            for si, ps in enumerate(tr_stages):
                sc_cat, dl = _cat_for_code(ps.stage.code)
                sf, ef, ev = extract_stage_squad_features(ps.stage, dl)
                uf = extract_catalog_unit_features(sc_cat)
                core_feat_cache[si] = (sf, ef, ev, uf)

            def _score_out(o) -> tuple:
                clk = int(o.total_deploys + o.manual_skill_casts + o.retreat_count)
                return (
                    int(o.stars),
                    1 if o.cleared else 0,
                    -clk if o.stars == 3 else 0,
                    -(o.leaked_count + o.ally_deaths),
                    float(o.enemies_killed / max(1, o.total_enemies)),
                    float(o.reward),
                )

            # Seed Phase B with p1_squad baseline evaluations on the core stages
            seed_pools = [cat4.select_p1_squad(ps.stage, pool_size=12, archetype="auto") for ps in tr_stages]
            seed_outs = _run_batched_eval_tasks(
                tac_model,
                env,
                [(si, seed_pools[si]) for si in range(len(tr_stages))],
                deterministic=True,
                temperature=1.0,
                verify_backend=None,
                batch_size=12,
            )
            for si, (ps, o_b) in enumerate(zip(tr_stages, seed_outs)):
                p_base = seed_pools[si]
                sf, ef, ev_t, uf = core_feat_cache[si]
                best_by_si[si] = (
                    _score_out(o_b),
                    list(p_base),
                    {
                        "code": ps.stage.code,
                        "stage_feat": sf,
                        "enemy_feats": ef,
                        "enemy_valid": ev_t,
                        "unit_feats": uf,
                        "target": torch.tensor(p_base, dtype=torch.long),
                        "weight": 3.0 if o_b.stars == 3 else 1.0,
                        "source": "phase_b_seed",
                    },
                )

            for r_i in range(1, phase_b_rounds + 1):
                batch_tasks: list[tuple[int, list[int]]] = []
                batch_is_greedy: list[bool] = []
                for si, ps in enumerate(tr_stages):
                    sc_cat, dl = _cat_for_code(ps.stage.code)
                    cands: list[tuple[list[int], bool]] = [
                        (
                            model.select_squad(ps.stage, sc_cat, danger_level=dl, pool_size=12, deterministic=True),
                            True,
                        )
                    ]
                    seen_sigs = {tuple(sorted(cands[0][0]))}
                    for _ in range(samples_per_stage * 2):
                        if len(cands) >= 1 + samples_per_stage:
                            break
                        cand = model.select_squad(
                            ps.stage, sc_cat, danger_level=dl, pool_size=12, deterministic=False, temperature=0.8, rng=rng
                        )
                        sg = tuple(sorted(cand))
                        if sg not in seen_sigs:
                            seen_sigs.add(sg)
                            cands.append((cand, False))
                    for cand, is_g in cands:
                        batch_tasks.append((si, cand))
                        batch_is_greedy.append(is_g)

                round_outs = _run_batched_eval_tasks(
                    tac_model,
                    env,
                    batch_tasks,
                    deterministic=True,
                    temperature=1.0,
                    verify_backend=None,
                    batch_size=12,
                )
                s3_greedy = 0
                clr_greedy = 0
                improved = 0
                for (si, cand), is_greedy, oc in zip(batch_tasks, batch_is_greedy, round_outs):
                    if is_greedy:
                        s3_greedy += int(oc.stars == 3)
                        clr_greedy += int(oc.cleared)
                    sc = _score_out(oc)
                    if sc > best_by_si[si][0]:
                        improved += 1
                        sf, ef, ev_t, uf = core_feat_cache[si]
                        best_by_si[si] = (
                            sc,
                            list(cand),
                            {
                                "code": tr_stages[si].stage.code,
                                "stage_feat": sf,
                                "enemy_feats": ef,
                                "enemy_valid": ev_t,
                                "unit_feats": uf,
                                "target": torch.tensor(cand, dtype=torch.long),
                                "weight": 4.0 if oc.stars == 3 else (2.0 if oc.cleared else 1.0),
                                "source": f"phase_b_r{r_i}",
                            },
                        )

                mix_examples = list(examples) + [v[2] for v in best_by_si.values()]
                loss_b = _train_on_examples(model, mix_examples, cid_codes, epochs=30, lr=1.2e-3, seed=seed + r_i)
                best_s3 = sum(1 for v in best_by_si.values() if v[0][0] == 3)
                print(
                    f"[Squad Phase B R{r_i}/{phase_b_rounds}] greedy_K1 3★={s3_greedy}/{len(tr_stages)} clr={clr_greedy}/{len(tr_stages)} "
                    f"| improved={improved} | elite_3★={best_s3}/{len(tr_stages)} | loss={loss_b:.4f}",
                    flush=True,
                )
        finally:
            env.close()

    model.eval()
    model.save_checkpoint(
        out_path,
        extra={
            "train_specs": list(train_specs),
            "imitation_specs": list(imitation_extra_specs),
            "policy_checkpoint": str(policy_checkpoint) if policy_checkpoint else None,
            "seed": seed,
        },
    )
    print(f"Saved SquadSelectorTransformer -> {out_path} ({out_path.stat().st_size/1024:.1f} KB)", flush=True)
    return model


def train_squad_selector_rl(
    *,
    init_squad_ckpt: Path = Path("checkpoints/v4_squad_xfmr.best.pt"),
    policy_ckpt: Path = Path("checkpoints/v4_p1_4star_s1.best.pt"),
    out_path: Path = Path("checkpoints/v5_squad_xfmr_rl.best.pt"),
    train_specs: Sequence[str] = ("real:lowstar-train", "real:easy-ch56"),
    hard_train_cap: int = 16,
    rl_rounds: int = 3,
    samples_per_stage: int = 4,
    pg_epochs: int = 4,
    lr: float = 6.0e-4,
    ent_coef: float = 0.015,
    anchor_coef: float = 0.30,
    batch_size: int = 16,
    seed: int = 44,
) -> tuple[SquadSelectorTransformer, dict[str, Any]]:
    """Train `SquadSelectorTransformer` directly with baseline-normalized policy-gradient RL."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    repo = StageRepository()
    core_codes = [c for c in expand_stage_specs(train_specs, repo=repo) if c not in FROZEN_HOLDOUT_CODES]
    hard_extra: list[str] = []
    if int(hard_train_cap) > 0:
        hard_extra = [
            c for c in expand_stage_specs(["real:hard-train"], repo=repo) if c not in FROZEN_HOLDOUT_CODES
        ][: int(hard_train_cap)]
    all_codes = list(dict.fromkeys(core_codes + hard_extra))
    validate_no_frozen_holdout_codes(all_codes)

    cat4 = UnitCatalog.from_artifacts(min_rarity=1, max_rarity=4, auto_only=False)
    recs = {c: v for c, v in stage_recommendations().items() if v is not None}
    cid_codes = catalog_char_id_codes(cat4)

    model, _ = SquadSelectorTransformer.load_checkpoint(init_squad_ckpt)
    tac_model, _ = TacticalTransformer.load_checkpoint(policy_ckpt)
    tac_model.eval()

    tr_stages, _ = load_prepared_stages(all_codes, catalog=cat4, dt=0.25, max_tiles=40, warm_ranges=False)
    env = TacticalDeploymentEnv(
        tr_stages,
        cat4,
        pool_size=12,
        backend="cpp",
        max_tiles=40,
        max_steps=36,
        guard_premature_hold=True,
        use_p1_squad=False,
        stage_levels=recs,
    )

    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_metric = (-1, -1, -1e9)
    round_logs: list[dict[str, Any]] = []

    def _reward_fn(o: Any) -> float:
        clk = float(o.total_deploys + o.manual_skill_casts + o.retreat_count)
        kr = float(o.enemies_killed / max(1, o.total_enemies))
        return (
            4.0 * float(o.stars == 3)
            + 1.5 * float(o.stars == 2)
            + 0.6 * float(o.cleared)
            + 0.5 * kr
            - 0.04 * clk * float(o.stars == 3)
            - 0.15 * float(o.leaked_count + o.ally_deaths)
        )

    try:
        scaled_cache: dict[tuple[int, int], UnitCatalog] = {}
        feat_cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}

        def _cat_for(code: str) -> tuple[UnitCatalog, tuple[int, int] | None]:
            dl = recs.get(code)
            if dl is None:
                return cat4, None
            if dl not in scaled_cache:
                scaled_cache[dl] = catalog_with_levels(cat4, dl[0], dl[1])
            return scaled_cache[dl], dl

        for si, ps in enumerate(tr_stages):
            sc_cat, dl = _cat_for(ps.stage.code)
            sf, ef, ev = extract_stage_squad_features(ps.stage, dl)
            uf = extract_catalog_unit_features(sc_cat)
            feat_cache[si] = (sf, ef, ev, uf)

        elite_by_si: dict[int, tuple[float, list[int]]] = {}
        # Initialize elites with deterministic p1_auto seeds
        seed_tasks = [
            (si, cat4.select_p1_squad(ps.stage, pool_size=12, archetype="auto"))
            for si, ps in enumerate(tr_stages)
        ]
        seed_outs = _run_batched_eval_tasks(
            tac_model, env, seed_tasks, deterministic=True, temperature=1.0, verify_backend=None, batch_size=12
        )
        for (si, pool), oc in zip(seed_tasks, seed_outs):
            elite_by_si[si] = (_reward_fn(oc), list(pool))

        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)

        for r_idx in range(1, max(1, int(rl_rounds)) + 1):
            model.eval()
            batch_tasks: list[tuple[int, list[int]]] = []
            task_is_greedy: list[bool] = []
            for si, ps in enumerate(tr_stages):
                sc_cat, dl = _cat_for(ps.stage.code)
                g_pool = model.select_squad(ps.stage, sc_cat, danger_level=dl, pool_size=12, deterministic=True)
                cands: list[tuple[list[int], bool]] = [(g_pool, True)]
                seen = {tuple(sorted(g_pool))}
                for _ in range(samples_per_stage * 2):
                    if len(cands) >= 1 + samples_per_stage:
                        break
                    s_pool = model.select_squad(
                        ps.stage, sc_cat, danger_level=dl, pool_size=12, deterministic=False, temperature=0.85, rng=rng
                    )
                    sg = tuple(sorted(s_pool))
                    if sg not in seen:
                        seen.add(sg)
                        cands.append((s_pool, False))
                for p, is_g in cands:
                    batch_tasks.append((si, p))
                    task_is_greedy.append(is_g)

            outs = _run_batched_eval_tasks(
                tac_model, env, batch_tasks, deterministic=True, temperature=1.0, verify_backend=None, batch_size=12
            )

            by_si_rollouts: dict[int, list[tuple[list[int], float]]] = {si: [] for si in range(len(tr_stages))}
            greedy_s3 = 0
            greedy_clr = 0
            greedy_rews: list[float] = []
            for (si, pool), is_g, oc in zip(batch_tasks, task_is_greedy, outs):
                rew = _reward_fn(oc)
                by_si_rollouts[si].append((pool, rew))
                if rew > elite_by_si[si][0]:
                    elite_by_si[si] = (rew, list(pool))
                if is_g:
                    greedy_s3 += int(oc.stars == 3)
                    greedy_clr += int(oc.cleared)
                    greedy_rews.append(rew)

            mean_g_rew = float(np.mean(greedy_rews)) if greedy_rews else 0.0
            cur_metric = (greedy_s3, greedy_clr, round(mean_g_rew, 4))
            if cur_metric >= best_metric:
                best_metric = cur_metric
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            pg_records: list[tuple[int, list[int], float]] = []
            for si, items in by_si_rollouts.items():
                if not items:
                    continue
                rews = np.array([rw for _, rw in items], dtype=np.float32)
                mu = float(rews.mean())
                sig = max(0.25, float(rews.std()))
                for pool, rw in items:
                    if len(pool) == 12:
                        adv = float(np.clip((rw - mu) / sig, -3.0, 3.0))
                        pg_records.append((si, pool, adv))

            elite_records = [
                (si, pool) for si, (erw, pool) in elite_by_si.items() if len(pool) == 12 and erw > 0.5
            ]

            model.train()
            last_loss = 0.0
            last_ent = 0.0
            for _ in range(max(1, int(pg_epochs))):
                perm = rng.permutation(len(pg_records))
                for s in range(0, len(perm), batch_size):
                    idx = perm[s : s + batch_size]
                    sf = torch.stack([feat_cache[pg_records[i][0]][0] for i in idx])
                    ef = torch.stack([feat_cache[pg_records[i][0]][1] for i in idx])
                    ev = torch.stack([feat_cache[pg_records[i][0]][2] for i in idx])
                    uf = torch.stack([feat_cache[pg_records[i][0]][3] for i in idx])
                    tg = torch.tensor([pg_records[i][1] for i in idx], dtype=torch.long)
                    adv_t = torch.tensor([pg_records[i][2] for i in idx], dtype=torch.float32)

                    seq_lp, seq_ent = model.sequence_log_prob_and_entropy(sf, ef, ev, uf, cid_codes, tg)
                    pg_loss = -(adv_t * seq_lp).mean() - float(ent_coef) * seq_ent.mean()

                    if elite_records and float(anchor_coef) > 0.0:
                        e_idx = rng.choice(len(elite_records), size=min(len(elite_records), batch_size), replace=False)
                        esf = torch.stack([feat_cache[elite_records[i][0]][0] for i in e_idx])
                        eef = torch.stack([feat_cache[elite_records[i][0]][1] for i in e_idx])
                        eev = torch.stack([feat_cache[elite_records[i][0]][2] for i in e_idx])
                        euf = torch.stack([feat_cache[elite_records[i][0]][3] for i in e_idx])
                        etg = torch.tensor([elite_records[i][1] for i in e_idx], dtype=torch.long)
                        anc_loss = model.set_log_likelihood_loss(esf, eef, eev, euf, cid_codes, etg)
                        loss = pg_loss + float(anchor_coef) * anc_loss
                    else:
                        loss = pg_loss

                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    last_loss = float(loss.item())
                    last_ent = float(seq_ent.mean().item())

            rec = {
                "round": r_idx,
                "n_stages": len(tr_stages),
                "greedy_3star": greedy_s3,
                "greedy_clear": greedy_clr,
                "mean_greedy_reward": round(mean_g_rew, 3),
                "loss": round(last_loss, 4),
                "entropy": round(last_ent, 3),
            }
            round_logs.append(rec)
            print(
                f"[Squad RL R{r_idx}/{rl_rounds}] greedy 3★={greedy_s3}/{len(tr_stages)} "
                f"clr={greedy_clr}/{len(tr_stages)} rew={mean_g_rew:.3f} ent={last_ent:.3f} loss={last_loss:.4f}",
                flush=True,
            )

        # Final greedy evaluation after last PG update
        model.eval()
        fin_tasks = [
            (
                si,
                model.select_squad(ps.stage, _cat_for(ps.stage.code)[0], danger_level=_cat_for(ps.stage.code)[1], pool_size=12, deterministic=True),
            )
            for si, ps in enumerate(tr_stages)
        ]
        fin_outs = _run_batched_eval_tasks(
            tac_model, env, fin_tasks, deterministic=True, temperature=1.0, verify_backend=None, batch_size=12
        )
        fin_s3 = sum(1 for o in fin_outs if o.stars == 3)
        fin_clr = sum(1 for o in fin_outs if o.cleared)
        fin_rew = float(np.mean([_reward_fn(o) for o in fin_outs])) if fin_outs else 0.0
        if (fin_s3, fin_clr, round(fin_rew, 4)) >= best_metric:
            best_metric = (fin_s3, fin_clr, round(fin_rew, 4))
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(
            f"[Squad RL Final] greedy 3★={fin_s3}/{len(tr_stages)} clr={fin_clr}/{len(tr_stages)} "
            f"rew={fin_rew:.3f} (best={best_metric})",
            flush=True,
        )
    finally:
        env.close()

    model.load_state_dict(best_state)
    model.eval()
    info = {
        "train_specs": list(train_specs),
        "hard_train_cap": int(hard_train_cap),
        "init_squad_ckpt": str(init_squad_ckpt),
        "policy_ckpt": str(policy_ckpt),
        "best_metric": list(best_metric),
        "rounds": round_logs,
        "seed": int(seed),
    }
    model.save_checkpoint(out_path, extra=info)
    print(f"Saved RL SquadSelectorTransformer -> {out_path} ({out_path.stat().st_size/1024:.1f} KB)", flush=True)
    return model, info


def main() -> int:
    ap = argparse.ArgumentParser(description="Train autoregressive SquadSelectorTransformer.")
    ap.add_argument("--train-specs", default="real:lowstar-train,real:easy-ch56")
    ap.add_argument("--imitation-extra", default="real:hard-train")
    ap.add_argument("--policy", default=None, help="TacticalTransformer checkpoint for Phase B simulator ReST-EM.")
    ap.add_argument("--zoot-report", default=None, help="Optional zoot_import_report.json to upweight verified guides.")
    ap.add_argument("--out", default="checkpoints/v4_squad_xfmr.best.pt")
    ap.add_argument("--phase-a-epochs", type=int, default=75)
    ap.add_argument("--phase-b-rounds", type=int, default=2)
    ap.add_argument("--samples-per-stage", type=int, default=3)
    ap.add_argument("--seed", type=int, default=44)
    args = ap.parse_args()

    train_squad_selector(
        train_specs=[s.strip() for s in args.train_specs.split(",") if s.strip()],
        imitation_extra_specs=[s.strip() for s in args.imitation_extra.split(",") if s.strip()],
        policy_checkpoint=Path(args.policy) if args.policy else None,
        zoot_report_path=Path(args.zoot_report) if args.zoot_report else None,
        out_path=Path(args.out),
        phase_a_epochs=args.phase_a_epochs,
        phase_b_rounds=args.phase_b_rounds,
        samples_per_stage=args.samples_per_stage,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
