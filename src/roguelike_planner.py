"""Arknights Integrated Strategies (Roguelike) encounter features, DAG simulator, and planners.

Models each 5-floor IS run as a Slay-the-Spire-style layered directed acyclic graph (DAG)
backed by official `roguelike_topic_table.json` stages, Emergency (`FOUR_STAR`) runes,
Ascension (`N0..N15+`) scaling, and collectible relics from `src/roguelike.py`.

Supports plugging any encounter risk-reward surrogate (static heuristic, Ridge/Logistic,
Random Forest with epistemic uncertainty `predict_with_std`, Extra-Trees, GBDT, or PyTorch
MLP/DeepSets) into:
  - `random`, `greedy_safe`, `greedy_greed`, `myopic_ev` baselines
  - `dag_dp`: cross-floor + within-floor backward-induction Bellman DAG DP over discretized
    `(eff_lp, hope, ingots, power)` states, with optional risk-aversion (`risk_gamma`) and
    Random-Forest epistemic-uncertainty penalty (`unc_beta`).
  - `mcts`: stochastic online UCT rollouts over the same floor DAG and transition model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Protocol, Sequence

import numpy as np

from src.fast_sim import PackedAllyTemplate
from src.roguelike import (
    RoguelikeDifficultyMod,
    RoguelikeRelicAggregate,
    RoguelikeRelicInfo,
    RoguelikeStageInfo,
    RoguelikeTable,
    aggregate_relic_buffs,
)
from src.stage import StageProfile

IS_ENCOUNTER_FEAT_NAMES: tuple[str, ...] = (
    # Stage & scaling (20)
    "floor_norm",
    "is_emergency",
    "is_boss",
    "grade_norm",
    "hp_mult",
    "atk_mult",
    "def_mult",
    "log_total_enemies",
    "aerial_ratio",
    "elite_ratio",
    "has_boss",
    "ranged_enemy_ratio",
    "stealth_ratio",
    "arts_ratio",
    "log_max_hp",
    "log_max_atk",
    "p90_def_norm",
    "p90_res_norm",
    "dp_tightness",
    "char_limit_norm",
    # Map geometry (4)
    "melee_tile_ratio",
    "ranged_tile_ratio",
    "route_count_norm",
    "early_rush_norm",
    # Drafted squad (12)
    "squad_size_norm",
    "e2_ratio",
    "e2_count_norm",
    "avg_rarity_norm",
    "six_star_norm",
    "cnt_vanguard",
    "cnt_defender",
    "cnt_medic",
    "cnt_sniper",
    "cnt_caster",
    "cnt_guard_spec",
    "squad_log_dps_hp",
    # Relics & matchup interaction (6)
    "relic_atk_pct",
    "relic_hp_pct",
    "relic_def_pct",
    "relic_aspd_norm",
    "relic_enemy_debuff",
    "power_vs_threat",
)
IS_ENCOUNTER_FEAT_DIM = len(IS_ENCOUNTER_FEAT_NAMES)

BASE_RECRUIT_HOPE: dict[int, int] = {1: 0, 2: 0, 3: 0, 4: 2, 5: 3, 6: 6}
BASE_PROMOTE_HOPE: dict[int, int] = {1: 0, 2: 0, 3: 0, 4: 1, 5: 2, 6: 3}

NODE_TYPES: tuple[str, ...] = (
    "COMBAT",
    "EMERGENCY",
    "WISH",
    "SAFEHOUSE",
    "TRADER",
    "ENCOUNTER",
    "BOSS",
)


@dataclass(frozen=True)
class DraftedOp:
    """One operator slot inside an IS run draft (`phase`: 1 = E1, 2 = E2)."""

    cat_idx: int
    char_id: str
    name: str
    rarity: int
    profession: str  # PIONEER, TANK, MEDIC, SNIPER, CASTER, WARRIOR, SPECIAL, SUPPORT
    base_hp: float
    base_atk: float
    base_def: float
    base_interval: float
    cost: float
    can_hit_air: bool
    is_healer: bool
    is_dp_gen: bool
    phase: int = 1


def apply_draft_and_relics_to_template(
    tpl: PackedAllyTemplate,
    *,
    phase: int,
    profession: str,
    relics: RoguelikeRelicAggregate | None = None,
) -> PackedAllyTemplate:
    """Scale an E2 `PackedAllyTemplate` for IS E1/E2 promotion and aggregated relic buffs."""
    hp_s = 1.0 if phase >= 2 else 0.76
    atk_s = 1.0 if phase >= 2 else 0.78
    def_s = 1.0 if phase >= 2 else 0.82
    aspd_add = 0.0
    cost_add = 0.0
    res_add = 0.0
    regen_add = 0.0
    init_sp_add = 0.0
    resp_add = 0.0
    if relics is not None:
        bm = relics.ally_multipliers_for(profession)
        hp_s *= max(0.35, float(bm.get("hp_mult", 1.0)))
        atk_s *= max(0.35, float(bm.get("atk_mult", 1.0)))
        def_s *= max(0.35, float(bm.get("def_mult", 1.0)))
        aspd_add = float(bm.get("aspd_add", 0.0))
        cost_add = float(relics.cost_add)
        res_add = float(relics.res_add)
        regen_add = float(relics.hp_regen_add)
        init_sp_add = float(relics.init_sp_add)
        resp_add = float(relics.respawn_add)
    aspd_mult = max(0.3, min(3.5, (100.0 + aspd_add) / 100.0))
    return replace(
        tpl,
        cost=max(1.0, tpl.cost + cost_add),
        max_hp=max(200.0, tpl.max_hp * hp_s),
        defense=max(0.0, tpl.defense * def_s),
        skill_defense=max(0.0, tpl.skill_defense * def_s),
        res=max(0.0, min(95.0, tpl.res + res_add)),
        skill_res=max(0.0, min(95.0, tpl.skill_res + res_add)),
        base_atk=max(10.0, tpl.base_atk * atk_s),
        skill_atk=max(10.0, tpl.skill_atk * atk_s),
        base_interval=max(0.20, tpl.base_interval / aspd_mult),
        skill_interval=max(0.20, tpl.skill_interval / aspd_mult),
        hp_regen=tpl.hp_regen + regen_add,
        skill_hp_regen=tpl.skill_hp_regen + regen_add,
        init_sp=min(max(0.0, tpl.sp_cost), tpl.init_sp + init_sp_add) if tpl.sp_cost > 0 else tpl.init_sp,
        respawn_time=max(5.0, tpl.respawn_time + resp_add),
    )


def compute_squad_power_index(
    squad: Sequence[DraftedOp],
    relics: RoguelikeRelicAggregate | None = None,
) -> float:
    """Scalar proxy (roughly in `[0, 14]`) for drafted IS squad + relic combat strength."""
    if not squad:
        return 0.0
    total = 0.0
    profs: set[str] = set()
    has_heal = False
    has_air = False
    has_dp = False
    for op in squad:
        profs.add(op.profession)
        has_heal = has_heal or op.is_healer
        has_air = has_air or op.can_hit_air
        has_dp = has_dp or op.is_dp_gen
        ph_m = 1.0 if op.phase >= 2 else 0.72
        rar_m = 0.48 + 0.11 * op.rarity
        atk_m = hp_m = 1.0
        aspd = 0.0
        if relics is not None:
            bm = relics.ally_multipliers_for(op.profession)
            atk_m = max(0.35, float(bm.get("atk_mult", 1.0)))
            hp_m = max(0.35, float(bm.get("hp_mult", 1.0)))
            aspd = float(bm.get("aspd_add", 0.0))
        eff_dps = (op.base_atk * atk_m * max(0.3, (100.0 + aspd) / 100.0)) / max(0.35, op.base_interval)
        eff_bulk = math.sqrt(max(200.0, op.base_hp * hp_m) / 2000.0)
        total += ph_m * rar_m * (0.55 + 0.45 * min(2.2, eff_dps / 650.0) * min(1.8, eff_bulk))
    syn = (0.35 if has_heal else 0.0) + (0.30 if has_air else 0.0) + (0.25 if has_dp else 0.0) + 0.08 * len(profs)
    debuff_bonus = 0.0
    if relics is not None:
        debuff_bonus = (
            1.8 * max(0.0, 1.0 - relics.enemy_hp_mult)
            + 1.6 * max(0.0, 1.0 - relics.enemy_atk_mult)
            + 1.0 * max(0.0, 1.0 - relics.enemy_def_mult)
            + 0.35 * relics.deploy_limit_add
        )
    # Diminishing returns beyond ~9 active operators due to deployment limit
    eff_cnt_scale = 1.0 if len(squad) <= 8 else (8.0 + 0.45 * (len(squad) - 8)) / len(squad)
    return float(max(0.0, total * eff_cnt_scale + syn + debuff_bonus))


def stage_static_summary(stage: StageProfile) -> np.ndarray:
    """Compact 17-float unscaled summary of an IS stage (before grade/squad)."""
    e = stage.enemies
    t = stage.tiles
    tot = max(1.0, float(e.total_enemies))
    return np.array(
        [
            math.log1p(tot) / 4.8,
            e.aerial_count / tot,
            e.elite_count / tot,
            1.0 if e.boss_count > 0 else 0.0,
            e.ranged_enemy_count / tot,
            e.stealth_count / tot,
            e.arts_enemy_count / tot,
            math.log1p(max(0.0, e.max_hp)) / 11.5,
            math.log1p(max(0.0, e.max_atk)) / 8.5,
            min(2.0, e.p90_def / 1500.0),
            min(1.0, e.p90_res / 100.0),
            max(0.0, min(1.0, (20.0 - stage.initial_cost) / 20.0)),
            min(1.5, stage.character_limit / 10.0),
            float(t.melee_ratio),
            float(t.ranged_ratio),
            min(2.0, stage.route_count / 20.0),
            min(2.0, e.early_rush_count / 10.0),
        ],
        dtype=np.float32,
    )


def build_encounter_features(
    stage_vec: np.ndarray,
    *,
    floor: int,
    is_emergency: bool,
    is_boss: bool,
    grade: int,
    hp_mult: float,
    atk_mult: float,
    def_mult: float,
    squad: Sequence[DraftedOp],
    relics: RoguelikeRelicAggregate | None = None,
) -> np.ndarray:
    """Build the `IS_ENCOUNTER_FEAT_DIM`-dim tabular vector for `(stage, mod, squad, relics)`."""
    n = max(1, len(squad))
    sz = float(len(squad))
    e2_cnt = sum(1 for o in squad if o.phase >= 2)
    avg_rar = sum(o.rarity for o in squad) / n if squad else 0.0
    six_cnt = sum(1 for o in squad if o.rarity >= 6)
    c_van = sum(1 for o in squad if o.profession == "PIONEER") / 3.0
    c_def = sum(1 for o in squad if o.profession == "TANK") / 3.0
    c_med = sum(1 for o in squad if o.profession == "MEDIC") / 3.0
    c_sni = sum(1 for o in squad if o.profession == "SNIPER") / 3.0
    c_cas = sum(1 for o in squad if o.profession in ("CASTER", "SUPPORT")) / 3.0
    c_grd = sum(1 for o in squad if o.profession in ("WARRIOR", "SPECIAL")) / 4.0
    pwr = compute_squad_power_index(squad, relics)

    r_atk = float(relics.atk_pct) if relics is not None else 0.0
    r_hp = float(relics.hp_pct) if relics is not None else 0.0
    r_def = float(relics.def_pct) if relics is not None else 0.0
    r_aspd = (float(relics.aspd_add) / 50.0) if relics is not None else 0.0
    r_deb = (
        (1.0 - relics.enemy_hp_mult) + (1.0 - relics.enemy_atk_mult) + (1.0 - relics.enemy_def_mult)
        if relics is not None
        else 0.0
    )
    threat = (
        1.2
        + 1.15 * floor
        + (1.45 if is_emergency else 0.0)
        + (2.40 if is_boss else 0.0)
        + 0.18 * grade
        + 1.3 * (hp_mult - 1.0)
        + 1.3 * (atk_mult - 1.0)
        + 0.6 * float(stage_vec[7])  # log_max_hp
        + 0.6 * float(stage_vec[8])  # log_max_atk
    )
    ratio = math.log((pwr + 0.8) / max(0.5, threat))

    out = np.empty((IS_ENCOUNTER_FEAT_DIM,), dtype=np.float32)
    out[0] = floor / 5.0
    out[1] = 1.0 if is_emergency else 0.0
    out[2] = 1.0 if is_boss else 0.0
    out[3] = grade / 15.0
    out[4] = hp_mult
    out[5] = atk_mult
    out[6] = def_mult
    out[7:24] = stage_vec[:17]
    out[24] = sz / 12.0
    out[25] = e2_cnt / n if squad else 0.0
    out[26] = e2_cnt / 8.0
    out[27] = avg_rar / 6.0
    out[28] = six_cnt / 6.0
    out[29] = c_van
    out[30] = c_def
    out[31] = c_med
    out[32] = c_sni
    out[33] = c_cas
    out[34] = c_grd
    out[35] = math.log1p(pwr) / 2.6
    out[36] = r_atk
    out[37] = r_hp
    out[38] = r_def
    out[39] = r_aspd
    out[40] = r_deb
    out[41] = ratio
    return out


# ------------------------------------------------------------------ Risk Prediction Interface
@dataclass(frozen=True)
class EncounterRisk:
    """Predicted outcome distribution for one IS combat/emergency/boss node."""

    p_clear: float
    p_noleak: float
    exp_lp_loss: float  # conditional / unconditional expected leak count >= 0
    uncertainty: float = 0.0  # epistemic std (e.g. across Random Forest trees)


class RiskPredictor(Protocol):
    def predict_one(self, x: np.ndarray) -> EncounterRisk: ...


class HeuristicRiskPredictor:
    """Simple analytic logistic baseline mapping `power_vs_threat` to clear probability & LP loss."""

    def __init__(self, scale: float = 2.6, shift: float = 0.25) -> None:
        self.scale = float(scale)
        self.shift = float(shift)

    def predict_one(self, x: np.ndarray) -> EncounterRisk:
        ratio = float(x[41])
        is_boss = float(x[2]) > 0.5
        z_clr = self.scale * (ratio + self.shift - (0.18 if is_boss else 0.0))
        p_clr = 1.0 / (1.0 + math.exp(-max(-18.0, min(18.0, z_clr))))
        p_nl = 1.0 / (1.0 + math.exp(-max(-18.0, min(18.0, z_clr - 0.85))))
        exp_loss = max(0.0, (1.0 - p_nl) * (3.2 if is_boss else 2.2) + (1.0 - p_clr) * 2.5)
        return EncounterRisk(p_clear=p_clr, p_noleak=min(p_clr, p_nl), exp_lp_loss=exp_loss, uncertainty=0.0)


class EnsembleRiskPredictor:
    """Wraps fitted clear-prob, no-leak-prob, and LP-loss estimators (RF / ExtraTrees / GBDT / Linear / MLP)."""

    def __init__(self, clear_model: Any, noleak_model: Any, loss_model: Any) -> None:
        self.clear_model = clear_model
        self.noleak_model = noleak_model
        self.loss_model = loss_model
        self._has_std = hasattr(clear_model, "predict_with_std")

    def predict_one(self, x: np.ndarray) -> EncounterRisk:
        x2 = x[None, :] if x.ndim == 1 else x
        if self._has_std:
            pm, ps = self.clear_model.predict_with_std(x2)
            p_clr = float(np.clip(pm[0], 0.01, 0.99))
            unc = float(ps[0])
        else:
            p_clr = float(np.clip(self.clear_model.predict(x2)[0], 0.01, 0.99))
            unc = 0.0
        p_nl = float(np.clip(self.noleak_model.predict(x2)[0], 0.0, p_clr))
        loss = float(max(0.0, self.loss_model.predict(x2)[0]))
        return EncounterRisk(p_clear=p_clr, p_noleak=p_nl, exp_lp_loss=loss, uncertainty=unc)


# ------------------------------------------------------------------ Layered Floor DAG Structure
@dataclass(frozen=True)
class ISStageCatalogItem:
    stage_id: str
    code: str
    topic_id: str
    floor: int
    is_emergency: bool
    is_boss: bool
    hp_mult: float
    atk_mult: float
    def_mult: float
    stage_vec: np.ndarray


@dataclass(frozen=True)
class DAGNode:
    node_id: int
    floor: int
    col: int
    lane: int
    kind: str  # COMBAT | EMERGENCY | WISH | SAFEHOUSE | TRADER | ENCOUNTER | BOSS
    stage_item: ISStageCatalogItem | None = None
    next_ids: tuple[int, ...] = ()


@dataclass(frozen=True)
class FloorDAG:
    floor: int
    num_cols: int
    nodes: tuple[DAGNode, ...]
    start_ids: tuple[int, ...]

    def by_id(self, nid: int) -> DAGNode:
        return self.nodes[nid]


def build_floor_dag(
    floor: int,
    stage_buckets: dict[tuple[int, str], list[ISStageCatalogItem]],
    rng: np.random.Generator,
) -> FloorDAG:
    """Generate one authentic Slay-the-Spire / Arknights IS layered DAG for `floor` (1..5)."""
    has_boss = floor in (3, 5)
    body_cols = 4 if floor in (1, 2) else 5
    if floor == 1:
        kind_weights = [0.40, 0.16, 0.12, 0.08, 0.10, 0.14]
    elif floor in (2, 3):
        kind_weights = [0.34, 0.24, 0.12, 0.10, 0.10, 0.10]
    else:
        kind_weights = [0.28, 0.28, 0.12, 0.12, 0.10, 0.10]
    body_kinds = ("COMBAT", "EMERGENCY", "WISH", "SAFEHOUSE", "TRADER", "ENCOUNTER")

    def _pick_stage(fl: int, tag: str) -> ISStageCatalogItem:
        pool = stage_buckets.get((fl, tag)) or stage_buckets.get((max(1, fl - 1), tag)) or stage_buckets.get((fl, "N"))
        if not pool:
            pool = next(iter(stage_buckets.values()))
        return pool[int(rng.integers(0, len(pool)))]

    col_nodes: list[list[dict[str, Any]]] = []
    nid_counter = 0
    for c in range(body_cols):
        n_lanes = 2 if (c == 0 and floor == 1) else (3 if int(rng.random() < 0.78) else 2)
        layer: list[dict[str, Any]] = []
        used_kinds: set[str] = set()
        for ln in range(n_lanes):
            if c == 0:
                kind = "COMBAT" if ln == 0 else ("EMERGENCY" if (floor >= 2 and ln == 1) else "ENCOUNTER")
            elif has_boss and c == body_cols - 1:
                kind = ("SAFEHOUSE", "TRADER", "WISH")[ln % 3]
            else:
                kind = str(rng.choice(body_kinds, p=kind_weights))
                if kind in used_kinds and n_lanes == 3 and rng.random() < 0.55:
                    kind = str(rng.choice(body_kinds, p=kind_weights))
            used_kinds.add(kind)
            st_item = None
            if kind == "COMBAT":
                st_item = _pick_stage(floor, "N")
            elif kind == "EMERGENCY":
                st_item = _pick_stage(floor, "E")
            layer.append({"id": nid_counter, "col": c, "lane": ln, "kind": kind, "stage": st_item, "next": set()})
            nid_counter += 1
        col_nodes.append(layer)

    if has_boss:
        col_nodes.append(
            [{"id": nid_counter, "col": body_cols, "lane": 0, "kind": "BOSS", "stage": _pick_stage(floor, "B"), "next": set()}]
        )
        nid_counter += 1

    # Wire forward planar-like adjacency ensuring every node has >=1 outgoing and >=1 incoming edge
    for c in range(len(col_nodes) - 1):
        cur_l = col_nodes[c]
        nxt_l = col_nodes[c + 1]
        m_cur, m_nxt = len(cur_l), len(nxt_l)
        in_deg = [0] * m_nxt
        for i, src in enumerate(cur_l):
            cands = [j for j in range(m_nxt) if abs((j + 0.5) / m_nxt - (i + 0.5) / m_cur) <= 0.56]
            if not cands:
                cands = [min(m_nxt - 1, int(round(i * (m_nxt - 1) / max(1, m_cur - 1))))]
            k_out = 1 if len(cands) == 1 else (2 if rng.random() < 0.68 else len(cands))
            chosen = sorted(int(x) for x in rng.choice(cands, size=min(k_out, len(cands)), replace=False))
            for j in chosen:
                src["next"].add(nxt_l[j]["id"])
                in_deg[j] += 1
        for j, d in enumerate(in_deg):
            if d == 0:
                best_i = min(range(m_cur), key=lambda i: abs((j + 0.5) / m_nxt - (i + 0.5) / m_cur))
                cur_l[best_i]["next"].add(nxt_l[j]["id"])

    flat: list[DAGNode] = []
    for layer in col_nodes:
        for nd in layer:
            flat.append(
                DAGNode(
                    node_id=nd["id"],
                    floor=floor,
                    col=nd["col"],
                    lane=nd["lane"],
                    kind=nd["kind"],
                    stage_item=nd["stage"],
                    next_ids=tuple(sorted(nd["next"])),
                )
            )
    return FloorDAG(
        floor=floor,
        num_cols=len(col_nodes),
        nodes=tuple(flat),
        start_ids=tuple(nd["id"] for nd in col_nodes[0]),
    )


def generate_is_run_dags(
    stage_buckets: dict[tuple[int, str], list[ISStageCatalogItem]],
    seed: int,
    num_floors: int = 5,
) -> tuple[FloorDAG, ...]:
    rng = np.random.default_rng(seed)
    return tuple(build_floor_dag(fl, stage_buckets, rng) for fl in range(1, num_floors + 1))


# ------------------------------------------------------------------ Exact Backward-Induction DAG DP
@dataclass(frozen=True)
class DPConfig:
    max_lp: int = 12
    hope_bins: tuple[int, ...] = (0, 2, 4, 6, 9, 13)
    ingot_bins: tuple[int, ...] = (0, 5, 10, 16, 24)
    power_bins: tuple[float, ...] = (1.5, 3.0, 4.5, 6.0, 7.5, 9.0, 10.8, 12.6)
    risk_gamma: float = 1.0  # >1.0 penalizes LP dips / encourages survival margin
    unc_beta: float = 0.0    # subtracts `unc_beta * rf_std` from predicted clear prob (epistemic pessimism)
    score_tie_weight: float = 0.015


def _bin_idx(val: float, grid: Sequence[float]) -> int:
    best = 0
    best_d = abs(val - grid[0])
    for i in range(1, len(grid)):
        d = abs(val - grid[i])
        if d < best_d:
            best = i
            best_d = d
    return best


def _lp_loss_outcomes(
    risk: EncounterRisk,
    lp_eff: int,
    *,
    unc_beta: float = 0.0,
    is_boss: bool = False,
) -> tuple[tuple[float, int], ...]:
    """Convert `(p_clear, p_noleak, exp_lp_loss, unc)` into a 3-point `(prob, new_lp)` distribution."""
    if lp_eff <= 0:
        return ((1.0, 0),)
    p_clr = max(0.01, min(0.99, risk.p_clear - unc_beta * risk.uncertainty))
    p_nl = max(0.0, min(p_clr, risk.p_noleak - unc_beta * risk.uncertainty))
    p_part = max(0.0, p_clr - p_nl)
    p_fail = max(0.0, 1.0 - p_clr)
    cond_loss = max(1.0, risk.exp_lp_loss / max(0.15, 1.0 - p_nl)) if p_nl < 0.99 else 1.0
    d_part = max(1, min(lp_eff - 1, int(round(cond_loss)))) if lp_eff > 1 else 1
    d_fail = lp_eff if (is_boss or cond_loss >= lp_eff - 0.5) else min(lp_eff, max(3, int(math.ceil(cond_loss + 2.0))))
    agg: dict[int, float] = {}
    for pr, nlp in ((p_nl, lp_eff), (p_part, max(0, lp_eff - d_part)), (p_fail, max(0, lp_eff - d_fail))):
        if pr > 1e-9:
            agg[nlp] = agg.get(nlp, 0.0) + pr
    return tuple(agg.items())


class CrossFloorDAGDPPlanner:
    """Backward-induction Bellman DP over the full 5-floor IS resource & node DAG."""

    def __init__(
        self,
        predictor: RiskPredictor,
        rep_stages: dict[tuple[int, str], ISStageCatalogItem],
        base_proto_squad: Sequence[DraftedOp],
        *,
        grade: int,
        cfg: DPConfig | None = None,
    ) -> None:
        self.predictor = predictor
        self.rep_stages = rep_stages
        self.base_proto_squad = tuple(base_proto_squad)
        self.grade = int(grade)
        self.cfg = cfg or DPConfig()
        self._risk_cache: dict[tuple[str, int], EncounterRisk] = {}
        self._floor_entry_v = self._solve_macro_floor_values()

    def _proto_risk(self, item: ISStageCatalogItem, power_val: float, bonus_pwr: float = 0.0) -> EncounterRisk:
        eff_p = max(0.8, power_val + bonus_pwr)
        ck = (item.stage_id, int(round(eff_p * 20.0)))
        hit = self._risk_cache.get(ck)
        if hit is not None:
            return hit
        # Map scalar power bucket onto a proportional synthetic squad slice for surrogate evaluation
        k = max(2, min(len(self.base_proto_squad), int(round(2.0 + eff_p * 0.78))))
        e2_n = max(0, min(k, int(round((eff_p - 2.6) * 0.82))))
        sq = tuple(
            replace(self.base_proto_squad[i], phase=(2 if i < e2_n else 1))
            for i in range(k)
        )
        raw_p = max(0.8, compute_squad_power_index(sq))
        relic_scale = max(0.0, (eff_p - raw_p) * 0.085)
        pseudo_rel = RoguelikeRelicAggregate(
            topic_id=item.topic_id,
            atk_pct=relic_scale,
            hp_pct=relic_scale * 0.85,
            def_pct=relic_scale * 0.65,
            aspd_add=relic_scale * 38.0,
        )
        x = build_encounter_features(
            item.stage_vec,
            floor=item.floor,
            is_emergency=item.is_emergency,
            is_boss=item.is_boss,
            grade=self.grade,
            hp_mult=item.hp_mult,
            atk_mult=item.atk_mult,
            def_mult=item.def_mult,
            squad=sq,
            relics=pseudo_rel,
        )
        rk = self.predictor.predict_one(x)
        self._risk_cache[ck] = rk
        return rk

    def _apply_hope_spend_bin(self, hi: int, pi: int) -> tuple[int, int]:
        c = self.cfg
        hope = c.hope_bins[hi]
        pwr = c.power_bins[pi]
        # Spend available Hope on recruitment / E2 upgrade proxy (6★ ≈ 6 Hope for +1.35 power, E2 ≈ 3 Hope for +0.95)
        if hope >= 6:
            hope -= 6
            pwr += 1.35
        elif hope >= 3:
            hope -= 3
            pwr += 0.90
        return _bin_idx(hope, c.hope_bins), _bin_idx(pwr, c.power_bins)

    def _eval_node_backup(
        self,
        kind: str,
        stage_item: ISStageCatalogItem | None,
        v_next: np.ndarray,
        *,
        power_offset: float = 0.0,
    ) -> np.ndarray:
        c = self.cfg
        n_lp = c.max_lp + 1
        n_h = len(c.hope_bins)
        n_i = len(c.ingot_bins)
        n_p = len(c.power_bins)
        v_cur = np.zeros_like(v_next)
        if kind in ("COMBAT", "EMERGENCY", "BOSS") and stage_item is not None:
            is_em = kind == "EMERGENCY"
            is_b = kind == "BOSS"
            dh = 5 if is_b else (4 if is_em else 2)
            di = 6 if is_b else (5 if is_em else 3)
            dp_rel = 1.65 if is_b else (0.95 if is_em else 0.30)  # relic + ticket equity
            lp_heal = 2 if is_b else 0
            bonus_sc = c.score_tie_weight * (2.5 if is_b else (1.2 if is_em else 0.4))
            for pi, pval in enumerate(c.power_bins):
                rk = self._proto_risk(stage_item, pval, bonus_pwr=power_offset)
                for lp in range(1, n_lp):
                    outs = _lp_loss_outcomes(rk, lp, unc_beta=c.unc_beta, is_boss=is_b)
                    for hi, hval in enumerate(c.hope_bins):
                        hi2, pi2 = self._apply_hope_spend_bin(_bin_idx(hval + dh, c.hope_bins), _bin_idx(pval + dp_rel, c.power_bins))
                        for ii, ival in enumerate(c.ingot_bins):
                            ii2 = _bin_idx(ival + di, c.ingot_bins)
                            ii2_nl = _bin_idx(ival + di + (1 if not is_b else 0), c.ingot_bins)
                            ev = 0.0
                            for pr, nlp in outs:
                                if nlp <= 0:
                                    continue
                                nlp_h = min(c.max_lp, nlp + lp_heal)
                                j_i = ii2_nl if nlp == lp else ii2
                                ev += pr * (v_next[nlp_h, hi2, j_i, pi2] + bonus_sc)
                            v_cur[lp, hi, ii, pi] = ev
        elif kind == "WISH":
            for pi, pval in enumerate(c.power_bins):
                pi2 = _bin_idx(pval + 0.78, c.power_bins)
                v_cur[1:, :, :, pi] = v_next[1:, :, :, pi2] + c.score_tie_weight * 0.45
        elif kind == "SAFEHOUSE":
            for lp in range(1, n_lp):
                lp_rest = min(c.max_lp, lp + 4)
                lp_sh = min(c.max_lp, lp + 2)
                for pi, pval in enumerate(c.power_bins):
                    pi_e2 = _bin_idx(pval + 0.92, c.power_bins)
                    v_cur[lp, :, :, pi] = np.maximum(
                        np.maximum(v_next[lp_rest, :, :, pi], v_next[lp_sh, :, :, pi]),
                        v_next[lp, :, :, pi_e2],
                    )
        elif kind == "TRADER":
            for lp in range(1, n_lp):
                lp_buy = min(c.max_lp, lp + 3)
                for hi, hval in enumerate(c.hope_bins):
                    hi_buy = _bin_idx(hval + 3, c.hope_bins)
                    for ii, ival in enumerate(c.ingot_bins):
                        for pi, pval in enumerate(c.power_bins):
                            best = v_next[lp, hi, ii, pi]
                            if ival >= 10:
                                ii_r = _bin_idx(ival - 10, c.ingot_bins)
                                pi_r = _bin_idx(pval + 0.85, c.power_bins)
                                best = max(best, v_next[lp, hi, ii_r, pi_r])
                            if ival >= 6:
                                ii_h = _bin_idx(ival - 6, c.ingot_bins)
                                best = max(best, v_next[lp, hi_buy, ii_h, pi], v_next[lp_buy, hi, ii_h, pi])
                            v_cur[lp, hi, ii, pi] = best
        else:  # ENCOUNTER
            for lp in range(1, n_lp):
                lp_risk = max(1, lp - 1)
                lp_sh = min(c.max_lp, lp + 2)
                for hi, hval in enumerate(c.hope_bins):
                    hi_g = _bin_idx(hval + 2, c.hope_bins)
                    for ii, ival in enumerate(c.ingot_bins):
                        ii_g = _bin_idx(ival + 4, c.ingot_bins)
                        for pi, pval in enumerate(c.power_bins):
                            pi_r = _bin_idx(pval + 0.72, c.power_bins)
                            v_cur[lp, hi, ii, pi] = (
                                0.45 * v_next[lp, hi_g, ii_g, pi]
                                + 0.30 * max(v_next[lp, hi, ii, pi], v_next[lp_risk, hi, ii, pi_r])
                                + 0.25 * v_next[lp_sh, hi, ii, pi]
                            )
        return v_cur

    def _solve_macro_floor_values(self) -> dict[int, np.ndarray]:
        """Precompute continuation value table at entry of each floor `1..6` (`6` = victory)."""
        c = self.cfg
        shape = (c.max_lp + 1, len(c.hope_bins), len(c.ingot_bins), len(c.power_bins))
        term = np.zeros(shape, dtype=np.float64)
        for lp in range(1, c.max_lp + 1):
            # Concave survival utility if risk_gamma > 1.0 (prefers keeping LP buffer alive)
            term[lp, :, :, :] = (lp / float(c.max_lp)) ** (max(0.0, c.risk_gamma - 1.0) * 0.35)
        entry_v: dict[int, np.ndarray] = {6: term}
        v_after = term
        for fl in range(5, 0, -1):
            v = v_after
            if fl in (3, 5):
                b_item = self.rep_stages.get((fl, "B"))
                v = self._eval_node_backup("BOSS", b_item, v)
            n_steps = 4 if fl in (1, 2) else 5
            n_item = self.rep_stages.get((fl, "N"))
            e_item = self.rep_stages.get((fl, "E"))
            for _ in range(n_steps):
                vn = self._eval_node_backup("COMBAT", n_item, v)
                ve = self._eval_node_backup("EMERGENCY", e_item, v)
                vw = self._eval_node_backup("WISH", None, v)
                vs = self._eval_node_backup("SAFEHOUSE", None, v)
                vt = self._eval_node_backup("TRADER", None, v)
                v = 0.35 * np.maximum(vn, ve) + 0.35 * np.maximum(vn, vw) + 0.30 * np.maximum(vs, vt)
            entry_v[fl] = v
            v_after = v
        return entry_v

    def solve_floor(self, dag: FloorDAG) -> dict[int, np.ndarray]:
        """Exact backward induction over every node of the realized `FloorDAG`."""
        v_exit = self._floor_entry_v.get(dag.floor + 1, self._floor_entry_v[6])
        v_node: dict[int, np.ndarray] = {}
        for nd in sorted(dag.nodes, key=lambda x: (-x.col, x.node_id)):
            if not nd.next_ids:
                v_after = v_exit
            else:
                v_after = v_node[nd.next_ids[0]]
                for cid in nd.next_ids[1:]:
                    v_after = np.maximum(v_after, v_node[cid])
            v_node[nd.node_id] = self._eval_node_backup(nd.kind, nd.stage_item, v_after)
        return v_node

    def query_value(
        self,
        table: np.ndarray,
        lp_eff: int,
        hope: int,
        ingots: int,
        power: float,
    ) -> float:
        c = self.cfg
        li = max(0, min(c.max_lp, int(lp_eff)))
        hi = _bin_idx(hope, c.hope_bins)
        ii = _bin_idx(ingots, c.ingot_bins)
        pi = _bin_idx(power, c.power_bins)
        return float(table[li, hi, ii, pi])


def _choose_draft_action(
    hope: int,
    squad: list[DraftedOp],
    offer: Sequence[DraftedOp],
    relics: RoguelikeRelicAggregate,
    *,
    policy: str,
    rng: np.random.Generator,
) -> tuple[int, list[DraftedOp]]:
    """Recruit or E2-promote one operator from `offer` given available `hope` & relic discounts."""
    owned_ids = {o.char_id: idx for idx, o in enumerate(squad)}
    cands: list[tuple[float, int, str, DraftedOp]] = []
    cur_p = compute_squad_power_index(squad, relics)
    for op in offer:
        if op.char_id in owned_ids:
            idx = owned_ids[op.char_id]
            if squad[idx].phase >= 2:
                continue
            base_h = BASE_PROMOTE_HOPE.get(op.rarity, 2)
            cost_h = max(0, base_h + dict(relics.promote_hope_delta).get((op.rarity, op.profession), 0))
            if cost_h <= hope:
                trial = list(squad)
                trial[idx] = replace(trial[idx], phase=2)
                gain = compute_squad_power_index(trial, relics) - cur_p
                cands.append((gain / max(0.8, 0.4 + cost_h * 0.28), cost_h, "promote", op))
        else:
            if len(squad) >= 12:
                continue
            base_h = BASE_RECRUIT_HOPE.get(op.rarity, 2)
            cost_h = max(0, base_h + dict(relics.recruit_hope_delta).get((op.rarity, op.profession), 0))
            if cost_h <= hope:
                init_ph = 2 if (op.rarity, op.profession) in relics.direct_promote_scopes else 1
                new_op = replace(op, phase=init_ph)
                gain = compute_squad_power_index([*squad, new_op], relics) - cur_p
                cands.append((gain / max(0.8, 0.5 + cost_h * 0.22), cost_h, "recruit", new_op))
    if not cands:
        return hope, squad
    if policy == "random":
        _, ch, act, op = cands[int(rng.integers(0, len(cands)))]
    else:
        _, ch, act, op = max(cands, key=lambda x: x[0])
    out = list(squad)
    if act == "promote":
        out[owned_ids[op.char_id]] = replace(out[owned_ids[op.char_id]], phase=2)
    else:
        out.append(op)
    return hope - ch, out


def _mcts_choose_node(
    dag: FloorDAG,
    cand_ids: Sequence[int],
    *,
    lp_eff: int,
    hope: int,
    ingots: int,
    power: float,
    dp_helper: CrossFloorDAGDPPlanner,
    rng: np.random.Generator,
    n_sims: int = 96,
) -> int:
    """Stochastic UCT rollouts over the remaining floor DAG with cross-floor leaf values."""
    if len(cand_ids) == 1:
        return int(cand_ids[0])
    v_exit = dp_helper._floor_entry_v.get(dag.floor + 1, dp_helper._floor_entry_v[6])
    c = dp_helper.cfg
    counts = np.zeros(len(cand_ids), dtype=np.float64)
    totals = np.zeros(len(cand_ids), dtype=np.float64)

    def _sim_from(start_nid: int) -> float:
        cur_id = start_nid
        lp, hp, ig, pw = lp_eff, hope, ingots, power
        bonus = 0.0
        while True:
            nd = dag.by_id(cur_id)
            if nd.kind in ("COMBAT", "EMERGENCY", "BOSS") and nd.stage_item is not None:
                is_em = nd.kind == "EMERGENCY"
                is_b = nd.kind == "BOSS"
                rk = dp_helper._proto_risk(nd.stage_item, pw)
                outs = _lp_loss_outcomes(rk, lp, unc_beta=c.unc_beta, is_boss=is_b)
                u = float(rng.random())
                acc = 0.0
                nlp = outs[-1][1]
                for pr, lv in outs:
                    acc += pr
                    if u <= acc:
                        nlp = lv
                        break
                if nlp <= 0:
                    return 0.0
                if nlp == lp and not is_b:
                    ig += 1
                lp = min(c.max_lp, nlp + (2 if is_b else 0))
                hp += 5 if is_b else (4 if is_em else 2)
                ig += 6 if is_b else (5 if is_em else 3)
                pw += 1.65 if is_b else (0.95 if is_em else 0.30)
                if hp >= 6:
                    hp -= 6
                    pw += 1.35
                elif hp >= 3:
                    hp -= 3
                    pw += 0.90
                bonus += c.score_tie_weight * (2.5 if is_b else (1.2 if is_em else 0.4))
            elif nd.kind == "WISH":
                pw += 0.78
                bonus += c.score_tie_weight * 0.45
            elif nd.kind == "SAFEHOUSE":
                if lp <= 5:
                    lp = min(c.max_lp, lp + 4)
                else:
                    pw += 0.92
            elif nd.kind == "TRADER":
                if ig >= 10:
                    ig -= 10
                    pw += 0.85
                elif ig >= 6 and lp <= 5:
                    ig -= 6
                    lp = min(c.max_lp, lp + 3)
                elif ig >= 6:
                    ig -= 6
                    hp += 3
            else:
                r = float(rng.random())
                if r < 0.45:
                    hp += 2
                    ig += 4
                elif r < 0.75 and lp > 2:
                    lp -= 1
                    pw += 0.72
                else:
                    lp = min(c.max_lp, lp + 2)
            if not nd.next_ids:
                return dp_helper.query_value(v_exit, lp, hp, ig, pw) + bonus
            cur_id = int(nd.next_ids[int(rng.integers(0, len(nd.next_ids)))])

    for s_i in range(n_sims):
        if s_i < len(cand_ids):
            arm = s_i
        else:
            ucb = (totals / counts) + 0.45 * np.sqrt(math.log(s_i + 1.0) / counts)
            arm = int(np.argmax(ucb))
        totals[arm] += _sim_from(int(cand_ids[arm]))
        counts[arm] += 1.0
    return int(cand_ids[int(np.argmax(totals / np.maximum(1.0, counts)))])


@dataclass
class RunResult:
    won: bool
    reached_floor: int
    end_lp: int
    end_shield: int
    relic_count: int
    combats_cleared: int
    emergencies_cleared: int
    bosses_cleared: int
    score: float
    plan_ms: float


CombatOracle = Callable[[ISStageCatalogItem, Sequence[DraftedOp], RoguelikeRelicAggregate, np.random.Generator], tuple[bool, int]]


def simulate_is_run(
    dags: Sequence[FloorDAG],
    *,
    topic_id: str,
    table: RoguelikeTable,
    grade: int,
    op_pool: Sequence[DraftedOp],
    starter_squad: Sequence[DraftedOp],
    relic_pool: Sequence[RoguelikeRelicInfo],
    oracle: CombatOracle,
    policy: str,
    predictor: RiskPredictor | None = None,
    dp_planner: CrossFloorDAGDPPlanner | None = None,
    mcts_sims: int = 96,
    init_lp: int = 10,
    init_hope: int = 4,
    init_ingots: int = 6,
    event_seed: int = 0,
) -> RunResult:
    """Execute one paired 5-floor IS run using common-random-number `event_seed`."""
    import time

    rng = np.random.default_rng(event_seed)
    max_lp = 12
    lp = init_lp
    shield = 1
    hope = init_hope
    ingots = init_ingots
    squad = list(starter_squad)
    relic_ids: list[str] = []
    combats = emergencies = bosses = 0
    plan_sec = 0.0
    relic_cache: RoguelikeRelicAggregate = aggregate_relic_buffs(table, topic_id, (), ingots=ingots, grade=grade)

    def _refresh_relics() -> None:
        nonlocal relic_cache
        relic_cache = aggregate_relic_buffs(table, topic_id, relic_ids, ingots=ingots, grade=grade)

    def _grant_relic() -> None:
        if not relic_pool:
            return
        owned = set(relic_ids)
        avail = [r for r in relic_pool if r.relic_id not in owned]
        pick = (avail if avail else relic_pool)[int(rng.integers(0, len(avail) if avail else len(relic_pool)))]
        relic_ids.append(pick.relic_id)
        _refresh_relics()

    def _offer_ticket() -> None:
        nonlocal hope, squad
        k = min(4, len(op_pool))
        idxs = rng.choice(len(op_pool), size=k, replace=False)
        offer = [op_pool[int(i)] for i in idxs]
        hope, squad = _choose_draft_action(hope, squad, offer, relic_cache, policy=policy, rng=rng)

    def _pick_next(dag: FloorDAG, cands: tuple[int, ...], floor_v: dict[int, np.ndarray] | None) -> int:
        nonlocal plan_sec
        if len(cands) == 1:
            return cands[0]
        t0 = time.perf_counter()
        lp_eff = min(max_lp, lp + shield)
        pwr = compute_squad_power_index(squad, relic_cache)
        if policy == "random":
            choice = int(cands[int(rng.integers(0, len(cands)))])
        elif policy == "greedy_safe":
            prio = {"SAFEHOUSE": 0 if lp < 8 else 2, "WISH": 1, "TRADER": 2, "ENCOUNTER": 3, "COMBAT": 4, "EMERGENCY": 5, "BOSS": 6}
            choice = min(cands, key=lambda nid: prio.get(dag.by_id(nid).kind, 4))
        elif policy == "greedy_greed":
            prio = {"EMERGENCY": 0, "COMBAT": 1, "WISH": 2, "TRADER": 3, "ENCOUNTER": 4, "SAFEHOUSE": 5, "BOSS": 6}
            choice = min(cands, key=lambda nid: prio.get(dag.by_id(nid).kind, 4))
        elif policy == "myopic_ev" and predictor is not None:
            def _sc(nid: int) -> float:
                nd = dag.by_id(nid)
                if nd.kind in ("COMBAT", "EMERGENCY", "BOSS") and nd.stage_item is not None:
                    st = nd.stage_item
                    x = build_encounter_features(
                        st.stage_vec, floor=st.floor, is_emergency=st.is_emergency, is_boss=st.is_boss,
                        grade=grade, hp_mult=st.hp_mult, atk_mult=st.atk_mult, def_mult=st.def_mult,
                        squad=squad, relics=relic_cache,
                    )
                    rk = predictor.predict_one(x)
                    rew = 3.2 if nd.kind == "EMERGENCY" else 1.7
                    pen = (1.0 - rk.p_clear) * (10.0 if lp_eff <= 4 else 5.5) + 0.85 * rk.exp_lp_loss
                    return rk.p_clear * rew - pen
                return {"WISH": 1.65, "SAFEHOUSE": 2.4 if lp <= 5 else 1.55, "TRADER": 1.85 if ingots >= 10 else 0.7, "ENCOUNTER": 1.15}.get(nd.kind, 0.5)
            choice = max(cands, key=_sc)
        elif policy == "dag_dp" and dp_planner is not None and floor_v is not None:
            choice = max(cands, key=lambda nid: dp_planner.query_value(floor_v[nid], lp_eff, hope, ingots, pwr))
        elif policy == "mcts" and dp_planner is not None:
            choice = _mcts_choose_node(dag, cands, lp_eff=lp_eff, hope=hope, ingots=ingots, power=pwr, dp_helper=dp_planner, rng=rng, n_sims=mcts_sims)
        else:
            choice = int(cands[0])
        plan_sec += time.perf_counter() - t0
        return choice

    for dag in dags:
        t0 = time.perf_counter()
        floor_v = dp_planner.solve_floor(dag) if (policy == "dag_dp" and dp_planner is not None) else None
        plan_sec += time.perf_counter() - t0
        cur_id = _pick_next(dag, dag.start_ids, floor_v)
        while True:
            nd = dag.by_id(cur_id)
            if nd.kind in ("COMBAT", "EMERGENCY", "BOSS") and nd.stage_item is not None:
                cleared, leaks = oracle(nd.stage_item, squad, relic_cache, rng)
                if not cleared:
                    return RunResult(
                        won=False, reached_floor=dag.floor, end_lp=0, end_shield=0,
                        relic_count=len(relic_ids), combats_cleared=combats,
                        emergencies_cleared=emergencies, bosses_cleared=bosses,
                        score=float(dag.floor * 60 + combats * 25 + emergencies * 55 + bosses * 160 + len(relic_ids) * 18),
                        plan_ms=plan_sec * 1000.0,
                    )
                rem = max(0, int(leaks))
                abs_sh = min(shield, rem)
                shield -= abs_sh
                lp -= (rem - abs_sh)
                if lp <= 0:
                    return RunResult(
                        won=False, reached_floor=dag.floor, end_lp=0, end_shield=shield,
                        relic_count=len(relic_ids), combats_cleared=combats,
                        emergencies_cleared=emergencies, bosses_cleared=bosses,
                        score=float(dag.floor * 60 + combats * 25 + emergencies * 55 + bosses * 160 + len(relic_ids) * 18),
                        plan_ms=plan_sec * 1000.0,
                    )
                if nd.kind == "BOSS":
                    bosses += 1
                    hope += 5
                    ingots += 6
                    lp = min(max_lp, lp + 2)
                    _grant_relic()
                    _grant_relic()
                    _offer_ticket()
                elif nd.kind == "EMERGENCY":
                    emergencies += 1
                    hope += 4
                    ingots += 5 + (1 if leaks == 0 else 0)
                    _grant_relic()
                    _offer_ticket()
                else:
                    combats += 1
                    hope += 2
                    ingots += 3 + (1 if leaks == 0 else 0)
                    _refresh_relics()
                    _offer_ticket()
            elif nd.kind == "WISH":
                _grant_relic()
            elif nd.kind == "SAFEHOUSE":
                e1_idxs = [i for i, o in enumerate(squad) if o.phase < 2]
                if policy == "dag_dp" and dp_planner is not None and floor_v is not None and nd.next_ids:
                    v_after = floor_v[nd.next_ids[0]]
                    for cid in nd.next_ids[1:]:
                        v_after = np.maximum(v_after, floor_v[cid])
                    pwr = compute_squad_power_index(squad, relic_cache)
                    v_rest = dp_planner.query_value(v_after, min(max_lp, lp + shield + 4), hope, ingots, pwr)
                    v_sh = dp_planner.query_value(v_after, min(max_lp, lp + shield + 2), hope, ingots, pwr)
                    v_e2 = -1.0
                    best_i = -1
                    for ei in e1_idxs:
                        tr = list(squad)
                        tr[ei] = replace(tr[ei], phase=2)
                        vv = dp_planner.query_value(v_after, min(max_lp, lp + shield), hope, ingots, compute_squad_power_index(tr, relic_cache))
                        if vv > v_e2:
                            v_e2 = vv
                            best_i = ei
                    if best_i >= 0 and v_e2 >= max(v_rest, v_sh):
                        squad[best_i] = replace(squad[best_i], phase=2)
                    elif v_rest >= v_sh:
                        lp = min(max_lp, lp + 4)
                    else:
                        shield += 2
                elif lp <= 5 or not e1_idxs:
                    lp = min(max_lp, lp + 4)
                else:
                    best_i = max(e1_idxs, key=lambda i: (squad[i].rarity, squad[i].base_atk))
                    squad[best_i] = replace(squad[best_i], phase=2)
            elif nd.kind == "TRADER":
                if ingots >= 10:
                    ingots -= 10
                    _grant_relic()
                if ingots >= 6:
                    if lp <= 5:
                        ingots -= 6
                        lp = min(max_lp, lp + 3)
                    else:
                        ingots -= 6
                        hope += 3
                    _refresh_relics()
            else:  # ENCOUNTER
                roll = float(rng.random())
                if roll < 0.45:
                    hope += 2
                    ingots += 4
                    _refresh_relics()
                elif roll < 0.75:
                    if lp > 2 and policy != "greedy_safe":
                        lp -= 1
                        _grant_relic()
                else:
                    shield += 2

            if not nd.next_ids:
                break
            cur_id = _pick_next(dag, nd.next_ids, floor_v)

    return RunResult(
        won=True,
        reached_floor=len(dags),
        end_lp=lp,
        end_shield=shield,
        relic_count=len(relic_ids),
        combats_cleared=combats,
        emergencies_cleared=emergencies,
        bosses_cleared=bosses,
        score=float(500 + combats * 25 + emergencies * 55 + bosses * 160 + len(relic_ids) * 18 + (lp + shield) * 10),
        plan_ms=plan_sec * 1000.0,
    )
