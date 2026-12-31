"""Hybrid stage-to-loadout & squad recommendation engine.

Combines two complementary, fully explainable scoring layers:
  1. Physics & Tactical Fit (`physics_score`): evaluates every `(operator, skill)` loadout
     directly against the target stage's tiles, DP economy, and actual enemy DEF/RES/threat
     distributions using Stonefish's verified combat engine (`src/combat.py`). Works with
     zero clear records (cold start).
  2. Learned Clear-Record Model (`learned_score`): learns from real clear squads stored in
     `ClearRecordStore` via three signals:
       a) Direct stage clear frequency (weighted by 3★, core tag, challenge mode, low-op count)
       b) Loadout-vector substitute generalization in Stonefish's 5-axis loadout space
       c) Cross-stage transfer learning via stage feature vector cosine similarity

As more clear records are added, the adaptive blend weight `alpha` smoothly shifts from
0.0 (pure physics) up to 0.65 (clear-data sharpened), while preserving physics as an anchor.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from src.ml.clear_records import ClearRecord, ClearRecordStore
from src.operators.combat import evaluate_loadout_cycle
from src.operators.loadout import LoadoutSimilarityEngine, OperatorLoadout
from src.sim.stage import StageProfile, StageRepository


@dataclass(frozen=True)
class LoadoutRecommendation:
    """Single recommended `(operator, equipped_skill)` loadout for a target stage."""

    loadout: OperatorLoadout
    total_score: float
    physics_score: float
    learned_score: float
    learned_blend_alpha: float
    primary_role: str
    live_single_dps: float
    live_multi_dps: float
    reasons: list[str]


@dataclass(frozen=True)
class StageRecommendationReport:
    """Full recommendation output: stage analysis, ranked loadouts, and balanced squad."""

    stage: StageProfile
    clear_record_count_direct: int
    clear_record_count_total: int
    learned_blend_alpha: float
    top_loadouts: list[LoadoutRecommendation]
    recommended_squad: list[LoadoutRecommendation]


def _classify_tactical_role(lo: OperatorLoadout) -> str:
    f = lo.features
    op = lo.operator
    if f["cap_dp_gen"] >= 0.5 and op.profession == "PIONEER":
        return "코스트/초반"
    if f["active_is_heal"] >= 0.5 or f["hybrid_healer"] >= 0.5 or op.profession == "MEDIC":
        return "치유/유지"
    if (f["active_block"] + f["token_block"]) >= 3.0 and (
        op.profession == "TANK" or f["active_def"] >= 700.0 or f["token_hp"] >= 4000.0
    ):
        return "저지/탱킹"
    if f["cap_buff_support"] >= 0.5 or f["cap_debuff"] >= 0.5 or f["cap_slow"] >= 0.5:
        if op.profession == "SUPPORT" and f["combined_cycle_dps"] < 650.0:
            return "지원/디버프"
    if f["active_is_true"] >= 0.5 or f["active_is_elemental"] >= 0.5 or f["active_is_arts"] >= 0.5:
        return "마법/트루 딜"
    if f["is_ranged"] >= 0.5 or f["air_priority"] >= 0.5:
        return "원거리/대공"
    return "근거리/화력"


def _sigmoid01(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-12.0, min(12.0, x))))


class StageRecommender:
    """Hybrid physics + clear-record learning recommender for Arknights stages."""

    def __init__(
        self,
        loadout_engine: LoadoutSimilarityEngine,
        *,
        clear_store: ClearRecordStore | None = None,
        stage_repo: StageRepository | None = None,
    ):
        self.loadout_engine = loadout_engine
        self.clear_store = clear_store or ClearRecordStore()
        self.stage_repo = stage_repo or StageRepository()

    def _score_physics_all(
        self, stage: StageProfile
    ) -> tuple[np.ndarray, list[tuple[float, float, list[str]]]]:
        """Evaluate every loadout against the stage's real tiles and enemy waves."""
        loadouts = self.loadout_engine.bundle.loadouts
        t = stage.tiles
        e = stage.enemies
        tot_e = max(1, e.total_enemies)

        # Stage demand signals in [0, 1]
        aerial_need = min(1.0, (e.aerial_count / tot_e) * 2.5 + (0.25 if stage.fly_route_count > 0 else 0.0))
        swarm_need = min(1.0, (e.peak_spawn_rate / 1.5) * 0.6 + (e.total_enemies / 80.0) * 0.4)
        boss_need = 1.0 if e.boss_count > 0 else min(0.7, e.elite_count / max(1.0, tot_e * 0.25))
        dp_need = min(1.0, max(0.0, (16.0 - stage.initial_cost) / 16.0) * 0.5 + min(1.0, e.early_rush_count / 8.0) * 0.5)
        heal_need = min(
            1.0,
            (e.ranged_enemy_count / tot_e) * 1.2
            + (e.max_atk / 1800.0) * 0.4
            + (0.4 if t.hazard_tiles >= 4 else 0.0),
        )
        stealth_need = 1.0 if e.stealth_count > 0 else 0.0
        hole_need = min(1.0, (t.hole_tiles / 2.0)) if e.light_enemy_count >= 3 else 0.0
        elem_need = 1.0 if e.elemental_enemy_count > 0 else 0.0
        dual_tank_need = min(1.0, (e.dual_tank_count / max(1, e.boss_count + e.elite_count or tot_e)) * 1.5)
        high_def_need = min(1.0, max(0.0, (e.p90_def - 450.0) / 800.0))
        high_res_need = min(1.0, max(0.0, (e.p90_res - 30.0) / 40.0))

        # Two representative enemy benchmarks directly from THIS stage's real enemies:
        # 1) Typical mob (avg DEF/RES), 2) Tough threat (p90 DEF/RES, weighted toward boss max if present)
        mob_def, mob_res = e.avg_def, e.avg_res
        tough_def = max(e.p90_def, 0.7 * e.max_def) if e.boss_count > 0 else e.p90_def
        tough_res = max(e.p90_res, 0.7 * e.max_res) if e.boss_count > 0 else e.p90_res

        raw_scores = np.zeros(len(loadouts), dtype=np.float64)
        meta_out: list[tuple[float, float, list[str]]] = []

        for idx, lo in enumerate(loadouts):
            op = lo.operator
            f = lo.features
            reasons: list[str] = []

            # 1. Live combat performance against THIS stage's actual enemy DEF/RES
            cyc_mob = evaluate_loadout_cycle(
                op, skill_slot=lo.skill_slot, enemy_def=mob_def, enemy_res=mob_res
            )
            cyc_tough = evaluate_loadout_cycle(
                op, skill_slot=lo.skill_slot, enemy_def=tough_def, enemy_res=tough_res
            )

            eff_single_dps = 0.45 * cyc_mob.combined_cycle_dps + 0.55 * cyc_tough.combined_cycle_dps
            eff_multi_dps = 0.55 * cyc_mob.cycle_multi_dps + 0.45 * cyc_tough.cycle_multi_dps
            # On-deploy finite-duration skills (sp_cost==0, e.g. Fast-Redeploy Executors) must retreat
            # and wait respawn_time to trigger again; reflect real redeploy duty cycle in sustained DPS
            # while preserving full active burst_dps for helidrop assassinations.
            if (
                lo.skill is not None
                and lo.skill.sp_cost == 0
                and lo.skill.duration > 0.0
                and not lo.skill.is_infinite
            ):
                redeploy_duty = lo.skill.duration / (lo.skill.duration + max(8.0, float(op.respawn_time)))
                eff_single_dps *= redeploy_duty
                eff_multi_dps *= redeploy_duty
            tok_multi = (
                cyc_tough.token.cycle_dps * 2.0
                if (cyc_tough.token and cyc_tough.token.can_attack)
                else 0.0
            )
            eff_multi_dps = max(eff_multi_dps, eff_single_dps + tok_multi * 0.5)
            burst_dps = 0.65 * cyc_tough.active.single_target_dps + 0.35 * (
                cyc_tough.token.active_dps if cyc_tough.token and cyc_tough.token.can_attack else 0.0
            )

            # Power-scaled offensive contribution (preserves clear separation between 500 vs 2500+ DPS carries)
            off_score = 0.0
            if f["active_is_heal"] < 0.5:
                s_norm = min(1.0, max(0.0, eff_single_dps) / 2600.0) ** 0.58
                m_norm = min(1.0, max(0.0, eff_multi_dps) / 8500.0) ** 0.55
                b_norm = min(1.0, max(0.0, burst_dps) / 5200.0) ** 0.55
                off_score += 0.38 * s_norm
                off_score += (0.16 + 0.16 * swarm_need) * m_norm
                off_score += (0.14 + 0.18 * boss_need) * b_norm

            # Damage-type matchup clarity (only rewarded if loadout actually outputs meaningful DPS/shred)
            if dual_tank_need >= 0.25 and (f["active_is_true"] >= 0.5 or f["active_is_elemental"] >= 0.5):
                off_score += 0.22 * dual_tank_need
                reasons.append("고방어·고마저 돌파(트루/원소)")
            elif high_def_need >= 0.35 and (
                f["active_is_arts"] >= 0.5
                or f["active_is_true"] >= 0.5
                or f["enemy_def_shred"] >= 0.5
            ):
                off_score += 0.12 * high_def_need
                reasons.append(f"고방어 적(DEF {tough_def:.0f}) 대응")
            elif high_res_need >= 0.35 and (
                (f["active_is_arts"] < 0.5 and f["active_is_heal"] < 0.5 and eff_single_dps >= 700.0)
                or f["enemy_res_shred"] >= 0.5
            ):
                off_score += 0.10 * high_res_need
                reasons.append(f"고마저 적(RES {tough_res:.0f}) 대응")

            # 2. Terrain & deployment tile fit
            terrain_score = 0.0
            is_ranged = f["is_ranged"] >= 0.5
            can_high = f["high_ground_melee"] >= 0.5
            if is_ranged:
                if t.ranged_tiles + t.all_buildable_tiles == 0:
                    terrain_score -= 0.45
                else:
                    terrain_score += 0.10 * t.ranged_ratio
            else:
                if t.melee_tiles + t.all_buildable_tiles == 0 and not can_high:
                    terrain_score -= 0.45
                else:
                    terrain_score += 0.10 * t.melee_ratio
            if can_high and t.melee_ratio < 0.35:
                terrain_score += 0.08
                reasons.append("고지대 겸용 배치 유리")

            # 3. Aerial threat handling
            aerial_score = 0.0
            if aerial_need >= 0.15:
                if f["ground_only_attack"] >= 0.5:
                    aerial_score -= 0.26 * aerial_need
                elif f["air_priority"] >= 0.5 or f["can_takeoff"] >= 0.5:
                    aerial_score += 0.26 * aerial_need
                    reasons.append(f"공중 적({e.aerial_count}기) 대공 특화")
                elif is_ranged and f["active_is_heal"] < 0.5:
                    aerial_score += 0.16 * aerial_need
                    reasons.append(f"공중 적({e.aerial_count}기) 원거리 대응")
                elif op.sub_profession_id == "lord":
                    aerial_score += 0.08 * aerial_need

            # 4. Survivability, blocking, and healing fit
            sustain_score = 0.0
            eff_blk = max(f["active_block"], f["inactive_block"]) + f["token_block"]
            if swarm_need >= 0.35 and eff_blk >= 2.0 and not is_ranged:
                sustain_score += 0.10 * swarm_need * min(1.0, eff_blk / 3.0)
                if eff_blk >= 3.0:
                    reasons.append(f"다수 저지({int(eff_blk)}저지) 라인 유지")

            if f["active_is_heal"] >= 0.5:
                # Pure healer: healing throughput replaces offensive score
                heal_pow = min(1.0, max(0.0, cyc_mob.cycle_multi_dps) / 1400.0) ** 0.58
                sustain_score += (0.34 + 0.38 * heal_need) * heal_pow
                if heal_need >= 0.30:
                    reasons.append("아군 유지/치유 필요")
                if elem_need > 0 and f["cap_elemental_heal"] >= 0.5:
                    sustain_score += 0.25
                    reasons.append("원소 손상 회복 특화")
                if e.arts_enemy_count > 0 and f["active_res"] >= 15.0:
                    sustain_score += 0.07
            elif f["hybrid_healer"] >= 0.5:
                # Hybrid damage+heal (e.g., Incantation Medic, Guardian): additive bonus without double-counting
                sustain_score += 0.10 + 0.12 * heal_need
                if heal_need >= 0.35:
                    reasons.append("공격·치유 겸용 유지력")
                if elem_need > 0 and f["cap_elemental_heal"] >= 0.5:
                    sustain_score += 0.22
                    reasons.append("원소 손상 회복 특화")
            else:
                if e.max_atk >= 1000.0 and not is_ranged:
                    surv_idx = min(
                        1.0,
                        (f["active_hp"] + f["token_hp"] * 0.7) / 6000.0 * 0.55
                        + (f["active_def"] + f["token_def"] * 0.5) / 1200.0 * 0.45,
                    )
                    sustain_score += 0.12 * surv_idx
                    if surv_idx >= 0.65:
                        reasons.append(f"고화력 적(최대 ATK {e.max_atk:.0f}) 탱킹")

            # 5. DP economy, early rush, and special stage gimmick counters
            utility_score = 0.0
            if (
                dp_need >= 0.30
                and op.profession == "PIONEER"
                and f["cap_dp_gen"] >= 0.5
                and f["ongoing_dp_drain"] < 0.5
            ):
                utility_score += 0.18 * dp_need
                reasons.append("초반 코스트 수급/전개")
            elif dp_need >= 0.50 and f["ongoing_dp_drain"] >= 0.5:
                utility_score -= 0.08 * dp_need
            if (
                dp_need >= 0.35
                and f["first_cast_sec"] <= 10.0
                and f["cost"] <= 15.0
                and f["ongoing_dp_drain"] < 0.5
            ):
                utility_score += 0.07 * dp_need
                if "초반 코스트 수급/전개" not in reasons:
                    reasons.append("저코스트·빠른 초동")
            if stealth_need > 0 and f["cap_stealth_reveal"] >= 0.5:
                utility_score += 0.24
                reasons.append(f"은신 적({e.stealth_count}기) 감지")
            if e.silenceable_enemy_count > 0 and f.get("cap_silence", 0.0) >= 0.5:
                utility_score += 0.18
                reasons.append(f"침묵 가능 적({e.silenceable_enemy_count}기) 무력화")
            if hole_need > 0 and f["cap_shift"] >= 0.5:
                utility_score += 0.24 * hole_need
                reasons.append(f"낙사 구멍({t.hole_tiles}칸) 강제이동")
            if boss_need >= 0.5 and (f["cap_debuff"] >= 0.5 or f["cap_buff_support"] >= 0.5):
                utility_score += 0.08 * boss_need
                reasons.append("보스/엘리트 버프·디버프")
            if e.cc_vulnerable_elite_ratio >= 0.5 and (
                f["cap_crowd_control"] >= 0.5 or f["cap_slow"] >= 0.5
            ):
                utility_score += 0.05
            if f["has_combat_summon"] >= 0.5 and stage.character_limit <= 8:
                utility_score += 0.06
                reasons.append("배치 상한 압박 완화(소환수)")

            total = off_score + terrain_score + aerial_score + sustain_score + utility_score
            raw_scores[idx] = total

            if not reasons:
                if eff_multi_dps >= 2000.0:
                    reasons.append("높은 광역 사이클 화력")
                elif eff_single_dps >= 900.0:
                    reasons.append("높은 단일 사이클 화력")
                else:
                    reasons.append("안정적 기본 스탯 적합")
            meta_out.append((round(eff_single_dps, 1), round(eff_multi_dps, 1), reasons[:3]))

        # Normalize physics scores smoothly to [0, 1] via rank/z-score logistic scaling
        mean = float(np.mean(raw_scores))
        std = float(np.std(raw_scores)) or 1.0
        norm_scores = np.array([_sigmoid01((float(v) - mean) / std) for v in raw_scores], dtype=np.float64)
        return norm_scores, meta_out

    def _score_learned_from_clears(
        self,
        stage: StageProfile,
        records: list[ClearRecord],
        contributor_weights: dict[str, float] | None = None,
    ) -> tuple[np.ndarray, float, int, dict[int, list[str]]]:
        """Learn loadout affinity from actual trusted clear records (direct + substitute + cross-stage transfer)."""
        from src.ml.clear_records import sanitize_contributor_id

        bundle = self.loadout_engine.bundle
        n_lo = len(bundle.loadouts)
        id_to_idx = {lid: i for i, lid in enumerate(bundle.loadout_ids)}
        learned = np.zeros(n_lo, dtype=np.float64)
        learned_reasons: dict[int, list[str]] = {}
        cw_map = contributor_weights or {}

        if not records:
            return learned, 0.0, 0, learned_reasons

        target_stage_vec = stage.to_feature_vector()
        direct_count = 0
        effective_evidence = 0.0

        # Accumulate weighted clear presence & loadout-vector similarity transfer
        direct_weights = np.zeros(n_lo, dtype=np.float64)
        direct_hits = np.zeros(n_lo, dtype=np.int32)
        transfer_weights = np.zeros(n_lo, dtype=np.float64)

        for rec in records:
            is_direct = (
                rec.stage_id.lower() == stage.stage_id.lower()
                or rec.stage_code.lower() == stage.code.lower()
            )
            stage_sim = 1.0
            if is_direct:
                direct_count += 1
            else:
                # Cross-stage transfer via stage feature vector similarity
                try:
                    other_stage = self.stage_repo.load_stage(rec.stage_id)
                    stage_sim = float(np.clip(np.dot(target_stage_vec, other_stage.to_feature_vector()), 0.0, 1.0))
                except Exception:
                    stage_sim = 0.0
                if stage_sim < 0.70:
                    continue
                stage_sim = (stage_sim ** 3) * 0.45  # dampen transfer relative to direct clears

            cid_norm = sanitize_contributor_id(rec.contributor_id, fallback="local")
            c_w = float(cw_map.get(cid_norm, cw_map.get(rec.contributor_id, 1.0)))
            if c_w <= 0.0:
                continue
            q_w = rec.quality_weight() * stage_sim * c_w
            effective_evidence += q_w

            for member in rec.squad:
                m_idx = id_to_idx.get(member.loadout_id)
                if m_idx is None:
                    continue
                m_w = q_w
                if is_direct:
                    direct_weights[m_idx] += m_w
                    direct_hits[m_idx] += 1
                else:
                    transfer_weights[m_idx] += m_w

        if effective_evidence <= 1e-6:
            return learned, 0.0, direct_count, learned_reasons

        # 1) Direct + cross-stage empirical clear frequency score
        emp_raw = direct_weights + transfer_weights
        max_emp = float(np.max(emp_raw)) if np.max(emp_raw) > 0 else 1.0
        emp_norm = emp_raw / max_emp

        # 2) Substitute generalization via Stonefish's 5-axis loadout cosine similarity
        #    If loadout A cleared the stage, loadouts with high 5-axis similarity to A get boosted!
        seed_indices = np.where(emp_raw > 0)[0]
        sub_norm = np.zeros(n_lo, dtype=np.float64)
        if len(seed_indices) > 0:
            vecs = bundle.vectors_full
            # Compute similarity of every loadout to every clear-squad seed loadout
            sims = vecs @ vecs[seed_indices].T  # shape (N, K)
            sims = np.maximum(0.0, sims) ** 3  # sharpen toward genuinely similar tactical substitutes
            seed_w = emp_norm[seed_indices]
            # Weighted max/top-2 affinity so specialists match their closest clear-squad prototype
            weighted_sims = sims * seed_w[None, :]
            sub_raw = np.max(weighted_sims, axis=1)
            max_sub = float(np.max(sub_raw)) if np.max(sub_raw) > 0 else 1.0
            sub_norm = sub_raw / max_sub

        # Combine direct empirical signal (65%) + vector substitute generalization (35%)
        learned = 0.65 * emp_norm + 0.35 * sub_norm

        for idx in range(n_lo):
            if direct_hits[idx] > 0:
                learned_reasons[idx] = [f"실제 클리어 기록 {int(direct_hits[idx])}건 사용"]
            elif transfer_weights[idx] > 0.05:
                learned_reasons[idx] = ["유사 스테이지 클리어 기록 반영"]
            elif sub_norm[idx] >= 0.55:
                learned_reasons[idx] = ["클리어 편성 핵심 대원 대체 후보"]

        # Adaptive blend alpha: 0 when no evidence, ramps smoothly to max 0.65 as clear data grows
        alpha = min(0.65, effective_evidence / (effective_evidence + 3.5))
        return learned, round(alpha, 4), direct_count, learned_reasons

    def _build_balanced_squad(
        self,
        stage: StageProfile,
        ranked: list[LoadoutRecommendation],
        squad_size: int = 12,
    ) -> list[LoadoutRecommendation]:
        """Greedily select a diverse squad (1 skill per operator) covering required tactical roles."""
        e = stage.enemies
        tot_e = max(1, e.total_enemies)
        desired_quotas: dict[str, int] = {
            "코스트/초반": 2 if (stage.initial_cost <= 12 or e.early_rush_count >= 5) else 1,
            "치유/유지": 2 if (e.ranged_enemy_count / tot_e >= 0.15 or stage.tiles.hazard_tiles >= 4 or e.max_atk >= 1000) else 1,
            "저지/탱킹": 2 if (stage.tiles.melee_ratio >= 0.35 and e.total_enemies >= 20) else 1,
            "원거리/대공": 2 if (e.aerial_count > 0 or stage.tiles.ranged_ratio >= 0.5) else 1,
            "마법/트루 딜": 2 if (e.p90_def >= 600 or e.boss_count > 0) else 1,
            "근거리/화력": 2,
            "지원/디버프": 1,
        }

        chosen: list[LoadoutRecommendation] = []
        used_chars: set[str] = set()
        role_counts: dict[str, int] = {}

        # Pass 1: satisfy essential role quotas using highest-scoring loadouts per role
        for role, quota in desired_quotas.items():
            for rec in ranked:
                if role_counts.get(role, 0) >= quota or len(chosen) >= squad_size:
                    break
                cid = rec.loadout.operator.char_id
                if cid in used_chars or rec.primary_role != role:
                    continue
                chosen.append(rec)
                used_chars.add(cid)
                role_counts[role] = role_counts.get(role, 0) + 1

        # Pass 2: fill remaining slots with highest overall scores (unique operators)
        for rec in ranked:
            if len(chosen) >= squad_size:
                break
            cid = rec.loadout.operator.char_id
            if cid in used_chars:
                continue
            chosen.append(rec)
            used_chars.add(cid)

        chosen.sort(key=lambda r: r.total_score, reverse=True)
        return chosen

    def recommend(
        self,
        stage_or_query: StageProfile | str,
        *,
        top_k: int = 15,
        squad_size: int = 12,
        unique_operators: bool = True,
    ) -> StageRecommendationReport:
        """Compute hybrid recommendations and a balanced squad for a stage."""
        stage = (
            stage_or_query
            if isinstance(stage_or_query, StageProfile)
            else self.stage_repo.load_stage(stage_or_query)
        )
        records, c_weights = self.clear_store.load_for_training()
        phys_scores, phys_meta = self._score_physics_all(stage)
        learn_scores, alpha, direct_cnt, learn_reasons = self._score_learned_from_clears(
            stage, records, contributor_weights=c_weights
        )
        final_scores = (1.0 - alpha) * phys_scores + alpha * learn_scores

        loadouts = self.loadout_engine.bundle.loadouts
        order = np.argsort(-final_scores)

        all_ranked: list[LoadoutRecommendation] = []
        seen_ops: set[str] = set()
        for idx in order:
            idx_int = int(idx)
            lo = loadouts[idx_int]
            cid = lo.operator.char_id
            if unique_operators and cid in seen_ops:
                continue
            seen_ops.add(cid)
            s_dps, m_dps, p_reasons = phys_meta[idx_int]
            combined_reasons = [*(learn_reasons.get(idx_int, [])), *p_reasons][:3]
            all_ranked.append(
                LoadoutRecommendation(
                    loadout=lo,
                    total_score=round(float(final_scores[idx_int]), 4),
                    physics_score=round(float(phys_scores[idx_int]), 4),
                    learned_score=round(float(learn_scores[idx_int]), 4),
                    learned_blend_alpha=alpha,
                    primary_role=_classify_tactical_role(lo),
                    live_single_dps=s_dps,
                    live_multi_dps=m_dps,
                    reasons=combined_reasons,
                )
            )

        squad = self._build_balanced_squad(stage, all_ranked, squad_size=squad_size)
        return StageRecommendationReport(
            stage=stage,
            clear_record_count_direct=direct_cnt,
            clear_record_count_total=len(records),
            learned_blend_alpha=alpha,
            top_loadouts=all_ranked[:top_k],
            recommended_squad=squad,
        )
