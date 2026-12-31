"""Directional & Distance Relative Self-Attention Next-Operator Synergy Transformer.

Converts three tactical modalities into unified tokens:
  1. Multi-scale Stage Pattern tokens (3x3 + 4x3 motifs from `src/map_patterns.py`)
  2. Stage Enemy & Terrain Threat tokens (from `src/squad_transformer.py`)
  3. Seed Squad Operator tokens (12-axis stage capability + talent/trait/faction synergy profile)

Applies a Directional & Distance Relative Self-Attention encoder where every operator pair
`(i -> j)` injects an explicit 16-dimensional relative bias combining:
  - Capability-space direction (cosine complementarity) & distance
  - 2D Battlefield spatial direction (`cos`/`sin` bearing relative to facing), distance & range overlap
  - Directed Talent / Trait / Faction synergies (Abyssal, Sui, Kazimierz, Rhine, SP auras,
    Vanguard init-SP, passive regen for unhealables, DEF/RES shred, Fragile, Elemental, Sleep)

Uses a zero-initialized residual Pointer Head on top of an interpretable physics + talent
prior so cold-start inference is immediately tactically coherent and unseen new operators
generalize zero-shot through their loadout feature embeddings.

Headless-safe: pure PyTorch + NumPy, zero PyQt5 dependency.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.ml.clear_records import ClearPlacement, ClearRecord
from src.core.config import SYNERGY_MODEL_FILE
from src.core.geometry import DIR_VECTORS
from src.ml.pattern_placement_prior import (
    MOTIF_SLOT_FEAT_DIM,
    PatternPlacementPriorTable,
    get_default_pattern_placement_prior,
    index_stage_motif_slots,
    primary_motif_for_placement,
)
from src.operators.loadout import LoadoutSimilarityEngine, OperatorLoadout
from src.sim.map_patterns import (
    DEFAULT_CODEBOOK_K,
    DEFAULT_CODEBOOK_K_4X3,
    MapPatternCodebook,
    MapPatternReconstruction,
)
from src.sim.relational_patterns import (
    GLOBAL_TOPO_DIM,
    MAX_REL_PATTERN_TOKENS,
    OP_GEO_DIM,
    REL_GEO_MATCH_DIM,
    REL_PATTERN_TOKEN_DIM,
    OperatorGeoProfile,
    StageRelationalSummary,
    build_global_topology_token,
    build_relational_pattern_tokens,
    compute_rel_geo_match,
    extract_operator_geo_profile,
    extract_stage_relational_summary,
)
from src.core.ranges import get_loadout_range_offsets, project_range_to_grid
from src.core.roster import EffectiveOperatorSpec, UserRoster, resolve_operator_spec, roster_from_clear_squad
from src.ml.squad_transformer import (
    CAP_AXIS_KR,
    CAP_AXIS_NAMES,
    CAP_DIM,
    STAGE_TOKEN_DIM,
    build_stage_physics_context,
    compute_loadout_stage_capabilities,
)
from src.sim.stage import StageProfile

PATTERN_TOKEN_DIM = 16  # [is_4x3, share, tfidf, idf_norm, 12-axis motif affinity]
MAX_PATTERN_TOKENS = 8
OP_TOKEN_DIM = 24  # [12-axis stage cap, 12-dim talent/trait synergy features]
PAIR_REL_DIM = 16  # [4 capability dir/dist, 6 spatial dir/dist/overlap, 6 talent/trait match]
AUX_NUM_MOTIFS = DEFAULT_CODEBOOK_K + DEFAULT_CODEBOOK_K_4X3  # 40 (24 3x3 + 16 4x3)

# Korean / English faction tag patterns found in Arknights talent/skill descriptions
_FACTION_TEXT_MAP: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("abyssal", ("어비설 헌터스", "어비설", "abyssal hunter")),
    ("sui", ("[쉐이]", "쉐이", "sui")),
    ("kazimierz", ("카시미어", "kazimierz")),
    ("rhine", ("라인 랩", "rhine lab")),
    ("karlan", ("카란 무역", "쉐라그", "karlan", "kjerag")),
    ("lgd", ("용문근위국", "용문", "l.g.d", "lungmen")),
    ("blacksteel", ("블랙스틸", "blacksteel")),
    ("glasgow", ("글래스고", "glasgow")),
    ("babel", ("바벨", "babel")),
    ("laterano", ("라테라노", "산크타", "laterano", "sankta")),
    ("egir", ("에기르", "aegir", "egir")),
    ("ursus", ("우르수스", "ursus")),
    ("siracusa", ("시라쿠사", "siracusa")),
    ("victoria", ("빅토리아", "victoria")),
    ("yan", ("염국", "yan")),
    ("rhodes", ("로도스 아일랜드", "rhodes island")),
    ("rim", ("리무 빌리턴", "rim billiton")),
    ("minos", ("미노스", "minos")),
    ("iberia", ("이베리아", "iberia")),
    ("sargon", ("사르곤", "sargon")),
    ("higashi", ("극동", "higashi")),
    ("sami", ("사미", "sami")),
    ("leithanien", ("라이타니엔", "leithanien")),
    ("pinus", ("피누스 실베스트리스", "pinus sylvestris")),
    ("sweep", ("s.w.e.e.p", "sweep")),
    ("rainbow", ("레인보우", "rainbow")),
)

_FACTION_LABEL_KR: dict[str, str] = {
    "abyssal": "어비설 헌터스",
    "sui": "쉐이",
    "kazimierz": "카시미어",
    "rhine": "라인 랩",
    "karlan": "카란/쉐라그",
    "lgd": "용문근위국",
    "blacksteel": "블랙스틸",
    "glasgow": "글래스고",
    "babel": "바벨",
    "laterano": "라테라노",
    "egir": "에기르",
    "ursus": "우르수스",
    "siracusa": "시라쿠사",
    "victoria": "빅토리아",
    "yan": "염국",
    "rhodes": "로도스 아일랜드",
    "pinus": "피누스 실베스트리스",
}

_PROF_TEXT_MAP: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("PIONEER", ("[뱅가드]", "뱅가드", "vanguard")),
    ("WARRIOR", ("[가드]", "가드", "guard")),
    ("TANK", ("[디펜더]", "디펜더", "defender")),
    ("SNIPER", ("[스나이퍼]", "스나이퍼", "sniper")),
    ("CASTER", ("[캐스터]", "캐스터", "caster")),
    ("MEDIC", ("[메딕]", "메딕", "medic")),
    ("SUPPORT", ("[서포터]", "서포터", "supporter")),
    ("SPECIAL", ("[스페셜리스트]", "스페셜리스트", "specialist")),
)

_PROF_LABEL_KR: dict[str, str] = {
    "PIONEER": "뱅가드",
    "WARRIOR": "가드",
    "TANK": "디펜더",
    "SNIPER": "스나이퍼",
    "CASTER": "캐스터",
    "MEDIC": "메딕",
    "SUPPORT": "서포터",
    "SPECIAL": "스페셜리스트",
}

_ALLY_BUFF_HINT_RE = re.compile(
    r"(모든|편성|배치|아군|주변|범위 내).*?(회복|증가|감소|초기\s*sp|sp|공격력|공격 속도|방어력|최대\s*hp|코스트|가호|저항|격려)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class OperatorSynergyProfile:
    """Structured Provider/Receiver talent, trait, and faction synergy profile for one loadout."""

    loadout_id: str
    char_id: str
    profession: str
    sub_profession_id: str
    factions: frozenset[str]
    # Provider signals (what this unit offers teammates)
    buff_factions: frozenset[str]
    buff_professions: frozenset[str]
    sp_auto_aura: float = 0.0
    sp_init_vanguard: float = 0.0
    sp_attack_aura: float = 0.0
    sp_defensive_aura: float = 0.0
    sp_targeted_battery: float = 0.0
    passive_regen_unhealable: float = 0.0
    ally_atk_aspd_buff: float = 0.0
    fragile_debuff: float = 0.0
    phys_def_shred: float = 0.0
    arts_res_shred: float = 0.0
    elemental_kinds: frozenset[str] = frozenset()
    sleep_enabler: float = 0.0
    ally_protection: float = 0.0
    # Receiver signals (what this unit benefits from)
    needs_auto_sp: float = 0.0
    needs_attack_sp: float = 0.0
    needs_defensive_sp: float = 0.0
    cannot_be_healed: float = 0.0
    is_phys_dps: float = 0.0
    is_arts_dps: float = 0.0
    is_burst_dps: float = 0.0
    is_high_cost: float = 0.0
    is_dp_generator: float = 0.0
    # Compact 12-dim numeric summary for neural token encoding
    summary_vec: np.ndarray = field(default_factory=lambda: np.zeros(12, dtype=np.float32))


def extract_synergy_profile(loadout: OperatorLoadout) -> OperatorSynergyProfile:
    """Extract structured talent, trait, skill & faction synergy tags for one `OperatorLoadout`."""
    op = loadout.operator
    f = loadout.features

    factions_set: set[str] = set()
    for fid in (op.nation_id, op.group_id, op.team_id):
        if fid and fid.strip():
            factions_set.add(fid.strip().lower())
    # Special case: Skadi the Corrupting Heart / Abyssal Hunters also reference abyssal in talents
    if op.group_id.lower() == "abyssal":
        factions_set.add("egir")

    talent_texts = [t.description for t in op.talents if t.description]
    skill_text = ""
    if loadout.skill_slot > 0:
        for s in op.skills:
            if s.slot == loadout.skill_slot:
                skill_text = s.description or ""
                break
    trait_text = op.trait_description or ""
    combined_ally_text = "\n".join([*talent_texts, skill_text])
    all_text = "\n".join([*talent_texts, skill_text, trait_text])
    low_ally = combined_ally_text.lower()
    low_all = all_text.lower()

    # 1. Faction & profession conditional talent buffs (must co-occur with ally-buff wording)
    buff_factions: set[str] = set()
    buff_professions: set[str] = set()
    for sentence in re.split(r"[\n\.]+", combined_ally_text):
        s_low = sentence.lower()
        if not s_low.strip():
            continue
        # Skip enemy-only race clauses (e.g., "[살카즈] 적에게 받는 대미지 감소")
        if ("적에게" in sentence or "적으로부터" in sentence) and "아군" not in sentence and "오퍼레이터" not in sentence:
            continue
        has_ally_effect = bool(_ALLY_BUFF_HINT_RE.search(sentence)) or (
            "오퍼레이터" in sentence and any(k in sentence for k in ("+", "증가", "회복", "감소", "SP", "sp"))
        )
        if not has_ally_effect:
            continue
        for f_code, keywords in _FACTION_TEXT_MAP:
            if any(kw in s_low for kw in keywords):
                buff_factions.add(f_code)
        for p_code, keywords in _PROF_TEXT_MAP:
            if any(kw in s_low for kw in keywords):
                buff_professions.add(p_code)

    # 2. SP batteries (auto, vanguard initial, attack-sp, defensive-sp, targeted)
    sp_auto_aura = 1.0 if (
        ("sp 자연 회복 속도" in low_ally)
        or (re.search(r"모든\s*(아군|오퍼레이터).*?sp\s*\+", low_ally) and "공격" not in low_ally and "피격" not in low_ally)
    ) else 0.0
    sp_init_vanguard = 1.0 if ("초기 sp" in low_ally and "PIONEER" in buff_professions) else 0.0
    sp_attack_aura = 1.0 if ("공격/피격 회복" in low_ally or ("공격 회복" in low_ally and "sp" in low_ally and "모든" in low_ally)) else 0.0
    sp_defensive_aura = 1.0 if ("공격/피격 회복" in low_ally or ("피격 회복" in low_ally and "sp" in low_ally)) else 0.0
    sp_targeted_battery = 1.0 if (
        ("회복시킬 때마다" in low_ally and "sp" in low_ally)
        or ("아군 유닛" in low_ally and "sp" in low_ally and ("회복" in low_ally or "+" in low_ally))
    ) else 0.0

    # 3. Passive regen that works on unhealable allies (Bards, Perfumer, Shu sowing, Angelina)
    passive_regen = 0.0
    if op.sub_profession_id == "bard":
        passive_regen = 1.0
    elif (
        ("초당 모든 아군" in low_ally and "hp" in low_ally)
        or ("초당 hp" in low_ally and ("파종" in low_ally or "모든 아군" in low_ally or "주변" in low_ally))
    ):
        passive_regen = 0.9

    # 4. Ally ATK / ASPD / Inspiration buff
    ally_atk_aspd = 0.0
    if op.sub_profession_id == "bard" or "격려" in low_ally:
        ally_atk_aspd = 1.0
    elif (
        ("아군" in low_ally or "오퍼레이터" in low_ally)
        and any(k in low_ally for k in ("공격력 +", "공격력+", "공격 속도 +", "공격 속도+"))
        and "자신의 공격력" not in low_ally
    ):
        ally_atk_aspd = 0.85
    elif float(f.get("cap_buff_support", 0.0)) >= 0.5:
        ally_atk_aspd = 0.5

    # 5. Debuffs: Fragile, Physical DEF shred, Arts RES shred
    fragile = 1.0 if ("취약" in low_all or "받는 대미지" in low_ally) else 0.0
    phys_shred = 1.0 if (
        float(f.get("enemy_def_shred", 0.0)) >= 0.5
        or bool(re.search(r"방어력\s*[-−]\s*\d+|방어력.*?감소", low_all))
    ) else 0.0
    arts_shred = 1.0 if (
        float(f.get("enemy_res_shred", 0.0)) >= 0.5
        or bool(re.search(r"마법\s*저항\s*[-−]\s*\d+|마법\s*저항.*?감소|받는\s*마법\s*대미지", low_all))
    ) else 0.0

    # 6. Elemental damage type & Sleep & Protection
    elem_kinds: set[str] = set()
    if "쇠약 손상" in low_all or "necrosis" in low_all:
        elem_kinds.add("necrosis")
    if "소작 손상" in low_all or "burn" in low_all:
        elem_kinds.add("burn")
    if "신경 손상" in low_all or "nervous" in low_all:
        elem_kinds.add("nervous")

    sleep_enabler = 1.0 if "수면" in low_all else 0.0
    ally_protection = 1.0 if (
        op.sub_profession_id == "therapist"
        or ("가호" in low_ally)
        or ("아군" in low_ally and any(k in low_ally for k in ("방어력 +", "마법 저항 +", "저항")))
    ) else 0.0

    # 7. Receiver properties
    is_atk_sp = float(f.get("is_attack_sp", 0.0))
    is_def_sp = float(f.get("is_defensive_sp", 0.0))
    sp_cost = float(f.get("sp_cost", 0.0))
    needs_auto_sp = float(
        np.clip((sp_cost - 12.0) / 38.0, 0.0, 1.0)
        if (is_atk_sp < 0.5 and is_def_sp < 0.5 and float(f.get("is_passive", 0.0)) < 0.5 and sp_cost >= 15.0)
        else 0.0
    )
    cannot_be_healed = 1.0 if (
        float(f.get("cannot_be_healed", 0.0)) >= 0.5
        or op.sub_profession_id in ("unyield", "musha", "reaper")
        or float(f.get("self_hp_drain", 0.0)) >= 0.5
    ) else 0.0

    comb_dps = float(f.get("combined_cycle_dps", 0.0))
    act_dps = float(f.get("active_multi_dps", 0.0))
    is_arts = float(f.get("active_is_arts", 0.0)) >= 0.5
    is_true = float(f.get("active_is_true", 0.0)) >= 0.5
    is_heal = float(f.get("active_is_heal", 0.0)) >= 0.5
    dps_strength = float(np.clip(comb_dps / 1400.0, 0.0, 1.0)) if not is_heal else 0.0
    burst_strength = float(np.clip(act_dps / 2600.0, 0.0, 1.0)) if not is_heal else 0.0

    is_phys_dps = dps_strength if (not is_arts and not is_true) else 0.0
    is_arts_dps = dps_strength if is_arts else 0.0
    is_high_cost = float(np.clip((float(op.cost) - 16.0) / 18.0, 0.0, 1.0))
    is_dp_gen = 1.0 if float(f.get("cap_dp_gen", 0.0)) >= 0.5 else 0.0

    summary = np.array(
        [
            1.0 if buff_factions else 0.0,
            1.0 if buff_professions else 0.0,
            max(sp_auto_aura, sp_init_vanguard, sp_attack_aura, sp_defensive_aura, sp_targeted_battery),
            passive_regen,
            ally_atk_aspd,
            fragile,
            phys_shred,
            arts_shred,
            1.0 if elem_kinds else 0.0,
            cannot_be_healed,
            needs_auto_sp,
            max(is_phys_dps, is_arts_dps, burst_strength),
        ],
        dtype=np.float32,
    )

    return OperatorSynergyProfile(
        loadout_id=loadout.loadout_id,
        char_id=op.char_id,
        profession=op.profession,
        sub_profession_id=op.sub_profession_id,
        factions=frozenset(factions_set),
        buff_factions=frozenset(buff_factions),
        buff_professions=frozenset(buff_professions),
        sp_auto_aura=sp_auto_aura,
        sp_init_vanguard=sp_init_vanguard,
        sp_attack_aura=sp_attack_aura,
        sp_defensive_aura=sp_defensive_aura,
        sp_targeted_battery=sp_targeted_battery,
        passive_regen_unhealable=passive_regen,
        ally_atk_aspd_buff=ally_atk_aspd,
        fragile_debuff=fragile,
        phys_def_shred=phys_shred,
        arts_res_shred=arts_shred,
        elemental_kinds=frozenset(elem_kinds),
        sleep_enabler=sleep_enabler,
        ally_protection=ally_protection,
        needs_auto_sp=needs_auto_sp,
        needs_attack_sp=is_atk_sp,
        needs_defensive_sp=is_def_sp,
        cannot_be_healed=cannot_be_healed,
        is_phys_dps=is_phys_dps,
        is_arts_dps=is_arts_dps,
        is_burst_dps=burst_strength,
        is_high_cost=is_high_cost,
        is_dp_generator=is_dp_gen,
        summary_vec=summary,
    )


def compute_directed_pair_relation(
    src_lo: OperatorLoadout,
    dst_lo: OperatorLoadout,
    src_cap: np.ndarray,
    dst_cap: np.ndarray,
    src_prof: OperatorSynergyProfile,
    dst_prof: OperatorSynergyProfile,
    *,
    src_place: tuple[int, int, int] | None = None,  # (row, col, direction)
    dst_place: tuple[int, int, int] | None = None,
    stage: StageProfile | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Compute the 16-dim directional/distance/talent relative synergy vector `src -> dst` + KR reasons."""
    reasons: list[str] = []

    # --- 1) Capability-space direction & distance (4 dims) ---
    n_src = float(np.linalg.norm(src_cap)) + 1e-6
    n_dst = float(np.linalg.norm(dst_cap)) + 1e-6
    cap_cos = float(np.clip(np.dot(src_cap, dst_cap) / (n_src * n_dst), -1.0, 1.0))
    cap_dist = float(np.clip(np.linalg.norm(dst_cap - src_cap) / math.sqrt(CAP_DIM), 0.0, 2.0))
    comp = float(np.mean(np.maximum(0.0, dst_cap - src_cap)))
    cost_delta = float(np.clip((dst_lo.operator.cost - src_lo.operator.cost) / 35.0, -1.0, 1.0))

    # --- 2) Battlefield 2D spatial direction & distance (6 dims) ---
    has_sp = 0.0
    sp_dist_norm = 0.0
    rel_cos = 0.0
    rel_sin = 0.0
    face_align = 0.0
    range_overlap = 0.0

    if src_place is not None and dst_place is not None:
        has_sp = 1.0
        r1, c1, d1 = src_place
        r2, c2, d2 = dst_place
        dr = float(r2 - r1)
        dc = float(c2 - c1)
        dist = math.hypot(dr, dc)
        sp_dist_norm = float(min(1.0, dist / 8.0))

        # Facing unit vectors in `geometry.DIR_VECTORS`: (d_col, d_row) -> Right=(1,0), Down=(0,1)
        f1_c, f1_r = DIR_VECTORS[int(d1) % 4]
        f2_c, f2_r = DIR_VECTORS[int(d2) % 4]
        face_align = float(f1_c * f2_c + f1_r * f2_r)

        if dist > 1e-6:
            u_r, u_c = dr / dist, dc / dist
            # Bearing relative to src's facing direction (cos = ahead/behind, sin = right/left)
            rel_cos = float(np.clip(f1_c * u_c + f1_r * u_r, -1.0, 1.0))
            rel_sin = float(np.clip(f1_c * u_r - f1_r * u_c, -1.0, 1.0))

        # Exact range overlap / ally tile coverage when stage grid is available
        if stage is not None and stage.tile_grid:
            rows = len(stage.tile_grid)
            cols = len(stage.tile_grid[0]) if rows else 0
            base_off1, skill_off1, _, _ = get_loadout_range_offsets(src_lo)
            base_off2, skill_off2, _, _ = get_loadout_range_offsets(dst_lo)
            cells1 = set(project_range_to_grid(r1, c1, d1, base_off1, rows, cols)) | set(
                project_range_to_grid(r1, c1, d1, skill_off1, rows, cols)
            )
            cells2 = set(project_range_to_grid(r2, c2, d2, base_off2, rows, cols)) | set(
                project_range_to_grid(r2, c2, d2, skill_off2, rows, cols)
            )
            union_sz = max(1, len(cells1 | cells2))
            jaccard = len(cells1 & cells2) / float(union_sz)
            covers_ally = 1.0 if (r2, c2) in cells1 else 0.0
            range_overlap = float(min(1.0, 0.55 * jaccard + 0.45 * covers_ally))
            if covers_ally > 0.5 and (src_lo.operator.profession in ("MEDIC", "SUPPORT") or src_prof.passive_regen_unhealable > 0.5):
                reasons.append(f"전장 지원 범위 커버(거리 {dist:.1f}칸)")
            elif jaccard >= 0.25:
                reasons.append(f"화력 사거리 교차(거리 {dist:.1f}칸)")

    # --- 3) Directed Talent / Trait / Faction synergies (6 dims, symmetric-checked for mutual pair!) ---
    # Faction talent synergy (e.g. Gladiia -> Abyssal Hunters, Shu -> Sui)
    shared_f_a2b = src_prof.buff_factions & dst_prof.factions
    shared_f_b2a = dst_prof.buff_factions & src_prof.factions
    faction_match = 0.0
    if shared_f_a2b:
        faction_match += 1.0
        lbl = _FACTION_LABEL_KR.get(next(iter(shared_f_a2b)), next(iter(shared_f_a2b)))
        reasons.append(f"진영 재능 시너지([{lbl}])")
    if shared_f_b2a:
        faction_match += 0.85
        if not shared_f_a2b:
            lbl = _FACTION_LABEL_KR.get(next(iter(shared_f_b2a)), next(iter(shared_f_b2a)))
            reasons.append(f"진영 재능 버프 수혜([{lbl}])")
    faction_match = min(1.5, faction_match)

    # Profession talent synergy (e.g. Bagpipe -> Vanguard, Elysium -> Sniper, Suzuran -> Supporter)
    prof_match = 0.0
    if dst_prof.profession in src_prof.buff_professions:
        prof_match += 0.9
        reasons.append(f"직군 재능 시너지([{_PROF_LABEL_KR.get(dst_prof.profession, dst_prof.profession)}])")
    if src_prof.profession in dst_prof.buff_professions:
        prof_match += 0.85
        if prof_match < 1.5:
            reasons.append(f"직군 버프 제공([{_PROF_LABEL_KR.get(src_prof.profession, src_prof.profession)}])")
    prof_match = min(1.5, prof_match)

    # SP battery synergy
    sp_match = 0.0
    if src_prof.sp_init_vanguard > 0.5 and dst_prof.profession == "PIONEER":
        sp_match = max(sp_match, 1.0)
        reasons.append("뱅가드 초기 SP 가속")
    if dst_prof.sp_init_vanguard > 0.5 and src_prof.profession == "PIONEER":
        sp_match = max(sp_match, 1.0)
        reasons.append("뱅가드 초기 SP 시너지")
    if (src_prof.sp_auto_aura > 0.5 and dst_prof.needs_auto_sp >= 0.35) or (
        dst_prof.sp_auto_aura > 0.5 and src_prof.needs_auto_sp >= 0.35
    ):
        sp_match = max(sp_match, 0.85)
        reasons.append("SP 자연 회복 오라 시너지")
    if (src_prof.sp_attack_aura > 0.5 and dst_prof.needs_attack_sp >= 0.5) or (
        dst_prof.sp_attack_aura > 0.5 and src_prof.needs_attack_sp >= 0.5
    ):
        sp_match = max(sp_match, 0.95)
        reasons.append("공격 회복 SP 가속")
    if (src_prof.sp_defensive_aura > 0.5 and dst_prof.needs_defensive_sp >= 0.5) or (
        dst_prof.sp_defensive_aura > 0.5 and src_prof.needs_defensive_sp >= 0.5
    ):
        sp_match = max(sp_match, 0.95)
        reasons.append("피격 회복 SP 가속")
    if (src_prof.sp_targeted_battery > 0.5 and dst_prof.is_burst_dps >= 0.4) or (
        dst_prof.sp_targeted_battery > 0.5 and src_prof.is_burst_dps >= 0.4
    ):
        sp_match = max(sp_match, 0.70)
        reasons.append("SP 충전 지원 시너지")

    # Unhealable + Passive Regen synergy (Mudrock / Penance + Skadi Alt / Perfumer / Shu)
    heal_unheal = 0.0
    if (src_prof.passive_regen_unhealable >= 0.5 and dst_prof.cannot_be_healed >= 0.5) or (
        dst_prof.passive_regen_unhealable >= 0.5 and src_prof.cannot_be_healed >= 0.5
    ):
        heal_unheal = 1.0
        reasons.append("치료 불가 아군 지속 치유(도트 힐) 시너지")

    # Damage amplification: DEF shred + Phys DPS, RES shred + Arts DPS, Fragile/ATK buff + Burst DPS
    amp_match = 0.0
    if (src_prof.arts_res_shred > 0.5 and dst_prof.is_arts_dps >= 0.35) or (
        dst_prof.arts_res_shred > 0.5 and src_prof.is_arts_dps >= 0.35
    ):
        amp_match += 0.85
        reasons.append("마법 저항 감소·마딜 증폭")
    if (src_prof.phys_def_shred > 0.5 and dst_prof.is_phys_dps >= 0.35) or (
        dst_prof.phys_def_shred > 0.5 and src_prof.is_phys_dps >= 0.35
    ):
        amp_match += 0.80
        reasons.append("물리 방어 감소·물딜 증폭")
    if (src_prof.fragile_debuff > 0.5 and dst_prof.is_burst_dps >= 0.40) or (
        dst_prof.fragile_debuff > 0.5 and src_prof.is_burst_dps >= 0.40
    ):
        amp_match += 0.75
        reasons.append("취약 디버프·폭딜 증폭")
    if (src_prof.ally_atk_aspd_buff >= 0.7 and dst_prof.is_burst_dps >= 0.40) or (
        dst_prof.ally_atk_aspd_buff >= 0.7 and src_prof.is_burst_dps >= 0.40
    ):
        amp_match += 0.65
        reasons.append("격려/공격력 버프 시너지")
    if (src_prof.is_dp_generator > 0.5 and dst_prof.is_high_cost >= 0.45) or (
        dst_prof.is_dp_generator > 0.5 and src_prof.is_high_cost >= 0.45
    ):
        amp_match += 0.40
        reasons.append("초반 코스트 공급 → 고코스트 전개")
    amp_match = min(1.5, amp_match)

    # Elemental injury chain or Sleep combo
    elem_sleep = 0.0
    shared_elem = src_prof.elemental_kinds & dst_prof.elemental_kinds
    if shared_elem:
        elem_sleep += 1.0
        el_name = {"necrosis": "쇠약", "burn": "소작", "nervous": "신경"}.get(next(iter(shared_elem)), "원소")
        reasons.append(f"{el_name} 원소 손상 연계")
    if src_prof.sleep_enabler > 0.5 and dst_prof.sleep_enabler > 0.5:
        elem_sleep += 0.85
        reasons.append("수면 상태 연계 시너지")
    elem_sleep = min(1.5, elem_sleep)

    rel_vec = np.array(
        [
            cap_cos,
            cap_dist,
            comp,
            cost_delta,
            has_sp,
            sp_dist_norm,
            rel_cos,
            rel_sin,
            face_align,
            range_overlap,
            faction_match,
            prof_match,
            sp_match,
            heal_unheal,
            amp_match,
            elem_sleep,
        ],
        dtype=np.float32,
    )
    # Deduplicate reasons while preserving order
    unique_reasons = list(dict.fromkeys(reasons))
    return rel_vec, unique_reasons


def build_pattern_tokens(recon: MapPatternReconstruction | None) -> tuple[np.ndarray, np.ndarray]:
    """Convert 3x3 + 4x3 `MapPatternReconstruction` into `(MAX_PATTERN_TOKENS, PATTERN_TOKEN_DIM)` + mask."""
    arr = np.zeros((MAX_PATTERN_TOKENS, PATTERN_TOKEN_DIM), dtype=np.float32)
    mask = np.ones((MAX_PATTERN_TOKENS,), dtype=bool)  # True = padded
    if recon is None or not recon.dominant_motifs:
        # Emit one neutral token so cross-attention never sees an all-masked sequence
        arr[0, 1] = 1.0
        arr[0, 4:] = 0.25
        mask[0] = False
        return arr, mask

    for idx, share in enumerate(recon.dominant_motifs[:MAX_PATTERN_TOKENS]):
        m = share.motif
        arr[idx, 0] = 1.0 if m.scale_label == "4×3" else 0.0
        arr[idx, 1] = float(share.share_ratio)
        arr[idx, 2] = float(share.tfidf_weight)
        arr[idx, 3] = min(1.0, float(m.idf_weight) / 5.0)
        arr[idx, 4:] = m.axis_affinity[:12]
        mask[idx] = False
    return arr, mask


# ------------------------------------------------------------------ Neural Directional/Distance Self-Attention
class DirectionalRelAttentionLayer(nn.Module):
    """Multi-Head Self-Attention with directional/distance/talent pairwise relative bias."""

    def __init__(self, d_model: int = 48, n_heads: int = 4, dropout: float = 0.10):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.rel_bias = nn.Sequential(
            nn.Linear(PAIR_REL_DIM, d_model),
            nn.GELU(),
            nn.Linear(d_model, n_heads),
        )
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,  # (B, L, D)
        rel_pair: torch.Tensor,  # (B, L, L, PAIR_REL_DIM)
        key_padding_mask: torch.Tensor | None = None,  # (B, L) True = pad
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # (B, H, L, Dh)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # (B, H, L, L)
        bias = self.rel_bias(rel_pair).permute(0, 3, 1, 2)  # (B, H, L, L)
        logits = logits + bias

        if key_padding_mask is not None:
            logits = logits.masked_fill(key_padding_mask[:, None, None, :], -1e9)

        attn = torch.softmax(logits, dim=-1)
        attn_out = torch.matmul(self.drop(attn), v).transpose(1, 2).reshape(bsz, seq_len, self.d_model)
        x = x + self.drop(self.out_proj(attn_out))
        x = x + self.ffn(self.norm2(x))
        return x, attn


class DirectionalSynergyTransformer(nn.Module):
    """Multi-token (Stage Patterns + Enemies + Seed Squad) Next-Operator Pointer Transformer."""

    def __init__(self, *, d_model: int = 48, n_heads: int = 4, dropout: float = 0.12):
        super().__init__()
        self.d_model = d_model
        self.pattern_in = nn.Sequential(nn.Linear(PATTERN_TOKEN_DIM, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.rel_pattern_in = nn.Sequential(nn.Linear(REL_PATTERN_TOKEN_DIM, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.global_topo_in = nn.Sequential(nn.Linear(GLOBAL_TOPO_DIM, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.rel_ctx_scale = nn.Parameter(torch.full((1,), 0.15))
        self.enemy_in = nn.Sequential(nn.Linear(STAGE_TOKEN_DIM, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.op_in = nn.Sequential(nn.Linear(OP_TOKEN_DIM, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.op_geo_in = nn.Linear(OP_GEO_DIM, d_model)

        self.squad_rel_layer1 = DirectionalRelAttentionLayer(d_model, n_heads, dropout)
        self.squad_rel_layer2 = DirectionalRelAttentionLayer(d_model, n_heads, dropout)

        # Cross-attention: seed squad attends over [3x3/4x3 Patterns + Track B Rel Patterns + Track C Global Topo + Enemies]
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.cross_norm = nn.LayerNorm(d_model)
        self.next_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.03)

        # Zero-initialized residual pointer projections so cold start == clean physics + talent prior!
        self.ctx_proj = nn.Linear(d_model, d_model)
        self.cand_proj = nn.Linear(d_model, d_model)
        self.pair_res_head = nn.Linear(PAIR_REL_DIM, 1)
        self.motif_slot_head = nn.Linear(MOTIF_SLOT_FEAT_DIM, 1)
        self.rel_geo_match_head = nn.Linear(REL_GEO_MATCH_DIM, 1)
        # Auxiliary placement-motif prediction head: predicts which 3x3/4x3 motif the target op stands on
        self.aux_motif_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, AUX_NUM_MOTIFS),
        )
        nn.init.zeros_(self.op_geo_in.weight)
        nn.init.zeros_(self.op_geo_in.bias)
        nn.init.zeros_(self.ctx_proj.weight)
        nn.init.zeros_(self.ctx_proj.bias)
        nn.init.zeros_(self.pair_res_head.weight)
        nn.init.zeros_(self.pair_res_head.bias)
        nn.init.zeros_(self.motif_slot_head.weight)
        nn.init.zeros_(self.motif_slot_head.bias)
        nn.init.zeros_(self.rel_geo_match_head.weight)
        nn.init.zeros_(self.rel_geo_match_head.bias)

    def forward(
        self,
        pattern_tokens: torch.Tensor,  # (B, P, PATTERN_TOKEN_DIM)
        pattern_mask: torch.Tensor,  # (B, P) True = pad
        enemy_tokens: torch.Tensor,  # (B, E, STAGE_TOKEN_DIM)
        enemy_mask: torch.Tensor,  # (B, E) True = pad
        seed_tokens: torch.Tensor,  # (B, S, OP_TOKEN_DIM)
        seed_rel: torch.Tensor,  # (B, S, S, PAIR_REL_DIM)
        seed_mask: torch.Tensor,  # (B, S) True = pad
        cand_tokens: torch.Tensor,  # (B, C, OP_TOKEN_DIM)
        seed_to_cand_rel: torch.Tensor,  # (B, C, PAIR_REL_DIM) pooled mean rel from seed -> cand
        prior_scores: torch.Tensor,  # (B, C) physics + talent/trait prior
        cand_motif_feats: torch.Tensor | None = None,  # (B, C, MOTIF_SLOT_FEAT_DIM)
        *,
        rel_pattern_tokens: torch.Tensor | None = None,  # (B, R, REL_PATTERN_TOKEN_DIM)
        rel_pattern_mask: torch.Tensor | None = None,  # (B, R) True = pad
        global_topo_token: torch.Tensor | None = None,  # (B, 1, GLOBAL_TOPO_DIM)
        global_topo_mask: torch.Tensor | None = None,  # (B, 1) True = pad
        seed_geo: torch.Tensor | None = None,  # (B, S, OP_GEO_DIM)
        cand_geo: torch.Tensor | None = None,  # (B, C, OP_GEO_DIM)
        cand_rel_geo_match: torch.Tensor | None = None,  # (B, C, REL_GEO_MATCH_DIM)
        return_aux_motif: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = pattern_tokens.size(0)
        h_pat = self.pattern_in(pattern_tokens)
        h_en = self.enemy_in(enemy_tokens)
        kv_parts = [h_pat]
        mask_parts = [pattern_mask]
        if rel_pattern_tokens is not None and rel_pattern_mask is not None:
            kv_parts.append(self.rel_pattern_in(rel_pattern_tokens) * self.rel_ctx_scale)
            mask_parts.append(rel_pattern_mask)
        if global_topo_token is not None and global_topo_mask is not None:
            kv_parts.append(self.global_topo_in(global_topo_token) * self.rel_ctx_scale)
            mask_parts.append(global_topo_mask)
        kv_parts.append(h_en)
        mask_parts.append(enemy_mask)
        ctx_kv = torch.cat(kv_parts, dim=1)  # (B, P(+R+1)+E, D)
        ctx_mask = torch.cat(mask_parts, dim=1)

        h_seed = self.op_in(seed_tokens)
        if seed_geo is not None:
            h_seed = h_seed + self.op_geo_in(seed_geo)
        h_seed, attn_w = self.squad_rel_layer1(h_seed, seed_rel, key_padding_mask=seed_mask)
        h_seed, attn_w = self.squad_rel_layer2(h_seed, seed_rel, key_padding_mask=seed_mask)

        # Pool valid seed tokens + learnable next-operator query, then cross-attend to stage context
        valid_f = (~seed_mask).float().unsqueeze(-1)  # (B, S, 1)
        pooled_seed = (h_seed * valid_f).sum(dim=1, keepdim=True) / valid_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        q_next = self.next_query.expand(bsz, -1, -1) + pooled_seed
        ca_out, _ = self.cross_attn(q_next, ctx_kv, ctx_kv, key_padding_mask=ctx_mask, need_weights=False)
        q_ctx = self.cross_norm(q_next + ca_out).squeeze(1)  # (B, D)

        h_cand = self.op_in(cand_tokens)  # (B, C, D)
        if cand_geo is not None:
            h_cand = h_cand + self.op_geo_in(cand_geo)
        dot_res = torch.bmm(self.cand_proj(h_cand), self.ctx_proj(q_ctx).unsqueeze(-1)).squeeze(-1) / math.sqrt(self.d_model)
        pair_res = self.pair_res_head(seed_to_cand_rel).squeeze(-1)
        if cand_motif_feats is not None:
            motif_res = self.motif_slot_head(cand_motif_feats).squeeze(-1)
        else:
            motif_res = 0.0
        if cand_rel_geo_match is not None:
            rel_geo_res = self.rel_geo_match_head(cand_rel_geo_match).squeeze(-1)
        else:
            rel_geo_res = 0.0
        residual = torch.tanh(dot_res + pair_res + motif_res + rel_geo_res) * 3.0
        out_logits = prior_scores + residual
        if return_aux_motif:
            aux_in = torch.cat([q_ctx, h_cand[:, 0, :]], dim=-1)  # (B, 2D) for positive candidate 0
            aux_motif_logits = self.aux_motif_head(aux_in)  # (B, AUX_NUM_MOTIFS)
            return out_logits, attn_w, aux_motif_logits
        return out_logits, attn_w


# ------------------------------------------------------------------ High-Level Predictor & Trainer
@dataclass(frozen=True)
class NextOperatorSuggestion:
    """One ranked next-operator recommendation with decomposed physics, talent, and attention scores."""

    loadout: OperatorLoadout
    phase: int
    level: int
    total_score: float
    probability: float
    stage_gap_score: float
    talent_synergy_score: float
    spatial_synergy_score: float
    neural_residual: float
    synergy_reasons: list[str]
    best_partner_name: str = ""
    pattern_placement_score: float = 0.0
    recommended_motif_name: str = ""


@dataclass(frozen=True)
class SynergyTrainingSummary:
    """Summary returned after Masked Set Completion training on `ClearRecord`s."""

    epochs: int
    records_used: int
    masked_samples: int
    final_loss: float
    top5_recall: float
    mrr: float
    model_path: str


def _compute_physics_and_talent_prior(
    stage_gap_weights: np.ndarray,  # (12,) normalized remaining stage demands
    cand_cap: np.ndarray,  # (12,)
    cand_spec: EffectiveOperatorSpec,
    seed_caps: Sequence[np.ndarray],
    pair_rels: Sequence[np.ndarray],
    seed_names: Sequence[str],
    pair_reasons_list: Sequence[list[str]],
) -> tuple[float, float, float, list[str], str]:
    """Compute interpretable `(stage_gap_score, talent_score, spatial_score, reasons, best_partner)`."""
    # 1. Stage unmet-demand coverage (normalized by spec cost^0.35 so low-spec utility isn't buried)
    gap_score = float(np.dot(cand_cap, stage_gap_weights)) / (max(1.0, cand_spec.spec_cost) ** 0.35)

    # 2. Aggregate directional/distance & talent synergies across seed squadmates
    best_partner = ""
    best_partner_score = -1e9
    best_reasons: list[str] = []
    talent_sum = 0.0
    spatial_sum = 0.0
    redundancy_pen = 0.0

    for idx, rel in enumerate(pair_rels):
        cap_cos = float(rel[0])
        comp = float(rel[2])
        has_sp = float(rel[4])
        range_ov = float(rel[9])
        faction_m = float(rel[10])
        prof_m = float(rel[11])
        sp_m = float(rel[12])
        unheal_m = float(rel[13])
        amp_m = float(rel[14])
        elem_m = float(rel[15])

        # Penalize near-identical role overlap unless strong faction/elemental synergy justifies it
        if cap_cos > 0.90 and faction_m < 0.5 and elem_m < 0.5:
            redundancy_pen += 0.25 * (cap_cos - 0.90) / 0.10

        t_sc = (
            1.35 * faction_m
            + 1.05 * prof_m
            + 0.95 * sp_m
            + 1.10 * unheal_m
            + 0.70 * amp_m
            + 0.95 * elem_m
            + 0.20 * comp
        )
        sp_sc = (0.75 * range_ov) if has_sp > 0.5 else 0.0
        talent_sum += t_sc
        spatial_sum += sp_sc

        if (t_sc + sp_sc) > best_partner_score:
            best_partner_score = t_sc + sp_sc
            best_partner = seed_names[idx] if idx < len(seed_names) else ""
            best_reasons = list(pair_reasons_list[idx])

    n_seed = max(1, len(pair_rels))
    # Max-dominant pooling over partners so a strong 1-to-1 synergy isn't diluted by a large seed squad
    talent_score = 0.65 * max(0.0, best_partner_score - (spatial_sum / n_seed)) + 0.35 * (talent_sum / n_seed) - redundancy_pen
    spatial_score = spatial_sum / n_seed

    if not best_reasons and gap_score >= 0.45:
        top_ax = int(np.argmax(cand_cap * stage_gap_weights))
        best_reasons = [f"스테이지 부족 축 보완({CAP_AXIS_KR[CAP_AXIS_NAMES[top_ax]]})"]

    return gap_score, talent_score, spatial_score, best_reasons[:3], best_partner


class SynergyModelManager:
    """Manages `DirectionalSynergyTransformer` inference, Masked Set training & checkpoint persistence."""

    def __init__(
        self,
        loadout_engine: LoadoutSimilarityEngine,
        *,
        model_path: Path = SYNERGY_MODEL_FILE,
        pattern_prior: PatternPlacementPriorTable | None = None,
        use_pattern_prior: bool = True,
        use_relational_patterns: bool = False,
    ) -> None:
        self.loadout_engine = loadout_engine
        self.model_path = Path(model_path)
        self.model = DirectionalSynergyTransformer()
        self.trained_samples: int = 0
        self._explicit_pattern_prior = pattern_prior
        self._use_pattern_prior = bool(use_pattern_prior)
        self._use_relational_patterns = bool(use_relational_patterns)
        self._profiles: dict[str, OperatorSynergyProfile] = {
            lo.loadout_id: extract_synergy_profile(lo) for lo in loadout_engine.bundle.loadouts
        }
        self._geo_profiles: dict[str, OperatorGeoProfile] = {
            lo.loadout_id: extract_operator_geo_profile(lo) for lo in loadout_engine.bundle.loadouts
        }
        self._by_loadout_id: dict[str, OperatorLoadout] = {
            lo.loadout_id: lo for lo in loadout_engine.bundle.loadouts
        }
        self.load_if_exists()

    def _active_pattern_prior(self) -> PatternPlacementPriorTable | None:
        if not self._use_pattern_prior:
            return None
        if self._explicit_pattern_prior is not None:
            return self._explicit_pattern_prior if self._explicit_pattern_prior.is_populated else None
        tbl = get_default_pattern_placement_prior()
        return tbl if (tbl is not None and tbl.is_populated) else None

    def profile_for(self, loadout: OperatorLoadout) -> OperatorSynergyProfile:
        prof = self._profiles.get(loadout.loadout_id)
        if prof is None:
            prof = extract_synergy_profile(loadout)
            self._profiles[loadout.loadout_id] = prof
        return prof

    def geo_profile_for(self, loadout: OperatorLoadout) -> OperatorGeoProfile:
        gprof = self._geo_profiles.get(loadout.loadout_id)
        if gprof is None:
            gprof = extract_operator_geo_profile(loadout)
            self._geo_profiles[loadout.loadout_id] = gprof
        return gprof

    def save(self) -> None:
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "trained_samples": self.trained_samples,
                "d_model": self.model.d_model,
            },
            self.model_path,
        )

    def load_if_exists(self) -> bool:
        if not self.model_path.exists():
            return False
        try:
            ckpt = torch.load(self.model_path, map_location="cpu", weights_only=True)
            self.model.load_state_dict(ckpt["state_dict"], strict=False)
            self.trained_samples = int(ckpt.get("trained_samples", 0))
            return True
        except Exception:
            return False

    def _build_stage_gap_weights(
        self,
        stage: StageProfile,
        seed_caps: Sequence[np.ndarray],
        recon: MapPatternReconstruction | None,
    ) -> np.ndarray:
        ctx = build_stage_physics_context(stage)
        # Base demand from active simplex gates + 3x3/4x3 map pattern axis prior
        demand = np.sum(ctx.gate_w_phys * ctx.gate_demand[:, None], axis=0).astype(np.float32)
        if recon is not None:
            pat_ax = recon.inferred_axis_prior.astype(np.float32)
            pat_norm = pat_ax / max(1e-6, float(pat_ax.sum()))
            dem_norm = demand / max(1e-6, float(demand.sum()))
            demand = 0.65 * dem_norm + 0.35 * pat_norm
        else:
            demand = demand / max(1e-6, float(demand.sum()))

        if seed_caps:
            covered = np.sum(seed_caps, axis=0)
            demand = demand / (1.0 + 0.85 * covered)
        return (demand / max(1e-6, float(demand.sum()))).astype(np.float32)

    def suggest_next_operators(
        self,
        stage: StageProfile,
        seed_loadouts: Sequence[OperatorLoadout],
        *,
        codebook: MapPatternCodebook | None = None,
        roster: UserRoster | None = None,
        seed_placements: Mapping[str, tuple[int, int, int]] | None = None,
        top_k: int = 10,
        unique_operators: bool = True,
    ) -> list[NextOperatorSuggestion]:
        """Predict top-K next operators given stage 3x3/4x3 patterns, enemies, and seed squad."""
        active_roster = roster or UserRoster()
        recon = codebook.reconstruct_map(stage) if codebook is not None else None
        ctx = build_stage_physics_context(stage)
        pat_tokens, pat_mask = build_pattern_tokens(recon)
        rel_summary = (
            extract_stage_relational_summary(stage) if self._use_relational_patterns else None
        )
        rel_pat_tokens, rel_pat_mask = build_relational_pattern_tokens(rel_summary)
        g_topo_token, g_topo_mask = build_global_topology_token(rel_summary)

        seed_char_ids = {lo.operator.char_id for lo in seed_loadouts}
        seed_specs = [resolve_operator_spec(lo.operator, active_roster) for lo in seed_loadouts]
        seed_caps = [
            compute_loadout_stage_capabilities(lo, stage, sp)
            for lo, sp in zip(seed_loadouts, seed_specs)
        ]
        seed_profs = [self.profile_for(lo) for lo in seed_loadouts]
        seed_geos = [self.geo_profile_for(lo) for lo in seed_loadouts]
        seed_names = [lo.operator.name for lo in seed_loadouts]
        place_map = dict(seed_placements or {})

        gap_w = self._build_stage_gap_weights(stage, seed_caps, recon)

        # Build seed tokens & pairwise seed->seed directional/distance relation matrix
        n_seed = max(1, len(seed_loadouts))
        seed_tok_arr = np.zeros((n_seed, OP_TOKEN_DIM), dtype=np.float32)
        seed_geo_arr = np.zeros((n_seed, OP_GEO_DIM), dtype=np.float32)
        seed_rel_arr = np.zeros((n_seed, n_seed, PAIR_REL_DIM), dtype=np.float32)
        seed_mask_arr = np.zeros((n_seed,), dtype=bool)

        if seed_loadouts:
            for i, (lo_i, cap_i, prof_i, geo_i) in enumerate(
                zip(seed_loadouts, seed_caps, seed_profs, seed_geos)
            ):
                seed_tok_arr[i, :CAP_DIM] = cap_i
                seed_tok_arr[i, CAP_DIM:] = prof_i.summary_vec
                seed_geo_arr[i] = geo_i.geo_vec
                for j, (lo_j, cap_j, prof_j) in enumerate(zip(seed_loadouts, seed_caps, seed_profs)):
                    if i == j:
                        continue
                    rel_ij, _ = compute_directed_pair_relation(
                        lo_i,
                        lo_j,
                        cap_i,
                        cap_j,
                        prof_i,
                        prof_j,
                        src_place=place_map.get(lo_i.operator.char_id),
                        dst_place=place_map.get(lo_j.operator.char_id),
                        stage=stage,
                    )
                    seed_rel_arr[i, j] = rel_ij
        else:
            seed_mask_arr[0] = False

        # Score all available candidate loadouts in roster
        cands: list[OperatorLoadout] = []
        cand_specs: list[EffectiveOperatorSpec] = []
        cand_tok_list: list[np.ndarray] = []
        cand_geo_list: list[np.ndarray] = []
        cand_rel_list: list[np.ndarray] = []
        cand_motif_list: list[np.ndarray] = []
        cand_rel_match_list: list[np.ndarray] = []
        prior_list: list[float] = []
        decomp_list: list[tuple[float, float, float, float, str, list[str], str]] = []

        pat_prior_tbl = self._active_pattern_prior()
        stage_tile_idx = (
            index_stage_motif_slots(codebook, stage)
            if (codebook is not None and pat_prior_tbl is not None)
            else None
        )
        occupied_tiles = {(int(r), int(c)) for (r, c, _d) in place_map.values()}

        spec_cache: dict[str, EffectiveOperatorSpec] = {}
        for lo in self.loadout_engine.bundle.loadouts:
            cid = lo.operator.char_id
            if cid in seed_char_ids:
                continue
            sp = spec_cache.get(cid)
            if sp is None:
                sp = resolve_operator_spec(lo.operator, active_roster)
                spec_cache[cid] = sp
            if not sp.available:
                continue

            cap_c = compute_loadout_stage_capabilities(lo, stage, sp)
            prof_c = self.profile_for(lo)
            geo_c = self.geo_profile_for(lo)

            pair_rels: list[np.ndarray] = []
            pair_reasons: list[list[str]] = []
            for lo_s, cap_s, prof_s in zip(seed_loadouts, seed_caps, seed_profs):
                rel_sc, reas = compute_directed_pair_relation(
                    lo_s,
                    lo,
                    cap_s,
                    cap_c,
                    prof_s,
                    prof_c,
                    src_place=place_map.get(lo_s.operator.char_id),
                    dst_place=place_map.get(cid),
                    stage=stage,
                )
                pair_rels.append(rel_sc)
                pair_reasons.append(reas)

            gap_sc, tal_sc, sp_sc, reasons, best_partner = _compute_physics_and_talent_prior(
                gap_w, cap_c, sp, seed_caps, pair_rels, seed_names, pair_reasons
            )
            pat_pl_sc = 0.0
            rec_motif_name = ""
            motif_feat = np.zeros(MOTIF_SLOT_FEAT_DIM, dtype=np.float32)
            if stage_tile_idx is not None and pat_prior_tbl is not None:
                pat_aff = pat_prior_tbl.score_operator_for_stage(
                    lo, stage, stage_tile_idx, occupied_tiles=occupied_tiles
                )
                pat_pl_sc = 0.45 * max(0.0, pat_aff.best_score) + 0.25 * max(0.0, pat_aff.top3_mean_score)
                motif_feat = pat_aff.feature_vec
                rec_motif_name = pat_aff.best_motif_name_kr
                if pat_aff.reason_kr:
                    reasons = ([pat_aff.reason_kr] + reasons)[:3]

            rel_match_vec, rel_reasons = compute_rel_geo_match(rel_summary, geo_c)
            rel_prior_boost = float(
                0.18 * rel_match_vec[0]
                + 0.14 * rel_match_vec[1]
                + 0.18 * rel_match_vec[2]
                + 0.05 * rel_match_vec[3]
            )
            if rel_reasons:
                reasons = (rel_reasons[:1] + reasons)[:3]

            prior_total = (
                1.60 * gap_sc
                + 1.00 * tal_sc
                + 0.65 * sp_sc
                + 0.70 * pat_pl_sc
                + rel_prior_boost
            )

            tok = np.concatenate([cap_c, prof_c.summary_vec]).astype(np.float32)
            mean_rel = (
                np.mean(pair_rels, axis=0).astype(np.float32)
                if pair_rels
                else np.zeros(PAIR_REL_DIM, dtype=np.float32)
            )

            cands.append(lo)
            cand_specs.append(sp)
            cand_tok_list.append(tok)
            cand_geo_list.append(geo_c.geo_vec)
            cand_rel_list.append(mean_rel)
            cand_motif_list.append(motif_feat)
            cand_rel_match_list.append(rel_match_vec)
            prior_list.append(prior_total)
            decomp_list.append((gap_sc, tal_sc, sp_sc, pat_pl_sc, rec_motif_name, reasons, best_partner))

        if not cands:
            return []

        self.model.eval()
        with torch.no_grad():
            extra_kw: dict[str, torch.Tensor] = {}
            if self._use_relational_patterns:
                extra_kw = {
                    "rel_pattern_tokens": torch.from_numpy(rel_pat_tokens).unsqueeze(0),
                    "rel_pattern_mask": torch.from_numpy(rel_pat_mask).unsqueeze(0),
                    "global_topo_token": torch.from_numpy(g_topo_token).unsqueeze(0),
                    "global_topo_mask": torch.from_numpy(g_topo_mask).unsqueeze(0),
                    "seed_geo": torch.from_numpy(seed_geo_arr).unsqueeze(0),
                    "cand_geo": torch.from_numpy(np.stack(cand_geo_list, axis=0)).unsqueeze(0),
                    "cand_rel_geo_match": torch.from_numpy(np.stack(cand_rel_match_list, axis=0)).unsqueeze(0),
                }
            scores_t, _ = self.model(
                torch.from_numpy(pat_tokens).unsqueeze(0),
                torch.from_numpy(pat_mask).unsqueeze(0),
                torch.from_numpy(ctx.stage_tokens).unsqueeze(0),
                torch.from_numpy(ctx.token_mask).unsqueeze(0),
                torch.from_numpy(seed_tok_arr).unsqueeze(0),
                torch.from_numpy(seed_rel_arr).unsqueeze(0),
                torch.from_numpy(seed_mask_arr).unsqueeze(0),
                torch.from_numpy(np.stack(cand_tok_list, axis=0)).unsqueeze(0),
                torch.from_numpy(np.stack(cand_rel_list, axis=0)).unsqueeze(0),
                torch.tensor(prior_list, dtype=torch.float32).unsqueeze(0),
                torch.from_numpy(np.stack(cand_motif_list, axis=0)).unsqueeze(0),
                **extra_kw,
            )
            scores_np = scores_t.squeeze(0).numpy()
            probs_np = torch.softmax(scores_t.squeeze(0), dim=-1).numpy()

        order = np.argsort(-scores_np)
        out: list[NextOperatorSuggestion] = []
        seen_ops: set[str] = set()
        for idx_np in order:
            idx = int(idx_np)
            lo = cands[idx]
            if unique_operators and lo.operator.char_id in seen_ops:
                continue
            seen_ops.add(lo.operator.char_id)
            gap_sc, tal_sc, sp_sc, pat_pl_sc, rec_motif_name, reasons, best_partner = decomp_list[idx]
            total_sc = float(scores_np[idx])
            neural_res = total_sc - float(prior_list[idx])
            out.append(
                NextOperatorSuggestion(
                    loadout=lo,
                    phase=cand_specs[idx].phase,
                    level=cand_specs[idx].level,
                    total_score=round(total_sc, 4),
                    probability=round(float(probs_np[idx]), 4),
                    stage_gap_score=round(gap_sc, 4),
                    talent_synergy_score=round(tal_sc, 4),
                    spatial_synergy_score=round(sp_sc, 4),
                    neural_residual=round(neural_res, 4),
                    synergy_reasons=reasons,
                    best_partner_name=best_partner,
                    pattern_placement_score=round(pat_pl_sc, 4),
                    recommended_motif_name=rec_motif_name,
                )
            )
            if len(out) >= top_k:
                break
        return out

    def train_from_records(
        self,
        records: Sequence[ClearRecord],
        stage_lookup: Mapping[str, StageProfile],
        *,
        codebook: MapPatternCodebook | None = None,
        epochs: int = 25,
        lr: float = 2e-3,
        max_negatives: int = 36,
        seed: int = 42,
        save: bool = True,
    ) -> SynergyTrainingSummary:
        """Train via Masked Set Completion on cleared `ClearRecord`s (using spatial placements when present)."""
        rng = np.random.default_rng(seed)
        roster = UserRoster()
        all_loadouts = self.loadout_engine.bundle.loadouts

        # Build masked training examples: (stage_ctx, pat_tokens, seed_subset -> held_out_member + negatives)
        samples: list[dict] = []
        records_used = 0
        recon_cache: dict[str, MapPatternReconstruction | None] = {}
        rel_summary_cache: dict[str, StageRelationalSummary | None] = {}
        ctx_cache: dict[str, object] = {}
        tile_idx_cache: dict[str, dict] = {}
        pat_prior_tbl = self._active_pattern_prior()

        for rec in records:
            if not rec.cleared or len(rec.squad) < 2:
                continue
            st = stage_lookup.get(rec.stage_id) or stage_lookup.get(rec.stage_code.lower())
            if st is None:
                continue
            squad_los: list[OperatorLoadout] = []
            for mem in rec.squad:
                lo = self._by_loadout_id.get(mem.loadout_id)
                if lo is not None:
                    squad_los.append(lo)
            if len(squad_los) < 2:
                continue
            records_used += 1

            if st.stage_id not in recon_cache:
                recon_cache[st.stage_id] = codebook.reconstruct_map(st) if codebook is not None else None
                rel_summary_cache[st.stage_id] = (
                    extract_stage_relational_summary(st) if self._use_relational_patterns else None
                )
                ctx_cache[st.stage_id] = build_stage_physics_context(st)
                if codebook is not None:
                    tile_idx_cache[st.stage_id] = index_stage_motif_slots(codebook, st)
            recon = recon_cache[st.stage_id]
            rel_sum = rel_summary_cache[st.stage_id]
            ctx = ctx_cache[st.stage_id]
            st_tile_idx = tile_idx_cache.get(st.stage_id)
            pat_tok, pat_mask = build_pattern_tokens(recon)
            rel_pat_tok, rel_pat_mask = build_relational_pattern_tokens(rel_sum)
            g_topo_tok, g_topo_mask = build_global_topology_token(rel_sum)

            place_map: dict[str, tuple[int, int, int]] = {
                p.char_id: (p.row, p.col, p.direction) for p in rec.placements
            }
            sq_char_ids = {lo.operator.char_id for lo in squad_los}
            neg_pool = [lo for lo in all_loadouts if lo.operator.char_id not in sq_char_ids]
            if not neg_pool:
                continue

            rec_roster = roster_from_clear_squad(rec.squad)

            # Leave-one-out + subset masking expands each clear record into multiple training samples
            for target_idx in range(len(squad_los)):
                target_lo = squad_los[target_idx]
                seed_los = [lo for i, lo in enumerate(squad_los) if i != target_idx]
                neg_idx = rng.choice(len(neg_pool), size=min(max_negatives, len(neg_pool)), replace=False)
                cand_los = [target_lo] + [neg_pool[int(i)] for i in neg_idx]

                seed_specs = [resolve_operator_spec(lo.operator, rec_roster) for lo in seed_los]
                seed_caps = [compute_loadout_stage_capabilities(lo, st, sp) for lo, sp in zip(seed_los, seed_specs)]
                seed_profs = [self.profile_for(lo) for lo in seed_los]
                seed_names = [lo.operator.name for lo in seed_los]
                gap_w = self._build_stage_gap_weights(st, seed_caps, recon)

                seed_occ = {
                    (place_map[lo.operator.char_id][0], place_map[lo.operator.char_id][1])
                    for lo in seed_los
                    if lo.operator.char_id in place_map
                }

                # Ground-truth canonical motif_id where `target_lo` was actually placed (for aux head)
                target_motif_id = -1
                if st_tile_idx is not None and target_lo.operator.char_id in place_map:
                    tr, tc, _td = place_map[target_lo.operator.char_id]
                    target_motif_id = primary_motif_for_placement(st_tile_idx, tr, tc, prefer_4x3=True)

                s_len = len(seed_los)
                s_tok = np.zeros((s_len, OP_TOKEN_DIM), dtype=np.float32)
                s_geo = np.zeros((s_len, OP_GEO_DIM), dtype=np.float32)
                s_rel = np.zeros((s_len, s_len, PAIR_REL_DIM), dtype=np.float32)
                s_mask = np.zeros((s_len,), dtype=bool)
                for i in range(s_len):
                    s_tok[i, :CAP_DIM] = seed_caps[i]
                    s_tok[i, CAP_DIM:] = seed_profs[i].summary_vec
                    s_geo[i] = self.geo_profile_for(seed_los[i]).geo_vec
                    for j in range(s_len):
                        if i == j:
                            continue
                        r_ij, _ = compute_directed_pair_relation(
                            seed_los[i],
                            seed_los[j],
                            seed_caps[i],
                            seed_caps[j],
                            seed_profs[i],
                            seed_profs[j],
                            src_place=place_map.get(seed_los[i].operator.char_id),
                            dst_place=place_map.get(seed_los[j].operator.char_id),
                            stage=st,
                        )
                        s_rel[i, j] = r_ij

                c_toks: list[np.ndarray] = []
                c_geos: list[np.ndarray] = []
                c_rels: list[np.ndarray] = []
                c_motifs: list[np.ndarray] = []
                c_rel_matches: list[np.ndarray] = []
                c_priors: list[float] = []
                for c_lo in cand_los:
                    c_sp = resolve_operator_spec(c_lo.operator, rec_roster)
                    c_cap = compute_loadout_stage_capabilities(c_lo, st, c_sp)
                    c_prof = self.profile_for(c_lo)
                    c_geo = self.geo_profile_for(c_lo)
                    prels = []
                    preas = []
                    for lo_s, cap_s, prof_s in zip(seed_los, seed_caps, seed_profs):
                        r_sc, reas = compute_directed_pair_relation(
                            lo_s,
                            c_lo,
                            cap_s,
                            c_cap,
                            prof_s,
                            c_prof,
                            src_place=place_map.get(lo_s.operator.char_id),
                            dst_place=None,  # Match real inference: candidates are unplaced!
                            stage=st,
                        )
                        prels.append(r_sc)
                        preas.append(reas)
                    g_sc, t_sc, sp_sc, _, _ = _compute_physics_and_talent_prior(
                        gap_w, c_cap, c_sp, seed_caps, prels, seed_names, preas
                    )
                    pat_pl_sc = 0.0
                    m_feat = np.zeros(MOTIF_SLOT_FEAT_DIM, dtype=np.float32)
                    if st_tile_idx is not None and pat_prior_tbl is not None:
                        p_aff = pat_prior_tbl.score_operator_for_stage(
                            c_lo, st, st_tile_idx, occupied_tiles=seed_occ
                        )
                        pat_pl_sc = 0.45 * max(0.0, p_aff.best_score) + 0.25 * max(0.0, p_aff.top3_mean_score)
                        m_feat = p_aff.feature_vec
                    rm_vec, _ = compute_rel_geo_match(rel_sum, c_geo)
                    rm_prior = float(
                        0.18 * rm_vec[0]
                        + 0.14 * rm_vec[1]
                        + 0.18 * rm_vec[2]
                        + 0.05 * rm_vec[3]
                    )
                    c_toks.append(np.concatenate([c_cap, c_prof.summary_vec]).astype(np.float32))
                    c_geos.append(c_geo.geo_vec)
                    c_rels.append(np.mean(prels, axis=0).astype(np.float32))
                    c_motifs.append(m_feat)
                    c_rel_matches.append(rm_vec)
                    c_priors.append(
                        1.60 * g_sc + 1.00 * t_sc + 0.65 * sp_sc + 0.70 * pat_pl_sc + rm_prior
                    )

                samples.append(
                    {
                        "pat_tok": torch.from_numpy(pat_tok).unsqueeze(0),
                        "pat_mask": torch.from_numpy(pat_mask).unsqueeze(0),
                        "rel_pat_tok": torch.from_numpy(rel_pat_tok).unsqueeze(0),
                        "rel_pat_mask": torch.from_numpy(rel_pat_mask).unsqueeze(0),
                        "g_topo_tok": torch.from_numpy(g_topo_tok).unsqueeze(0),
                        "g_topo_mask": torch.from_numpy(g_topo_mask).unsqueeze(0),
                        "en_tok": torch.from_numpy(ctx.stage_tokens).unsqueeze(0),
                        "en_mask": torch.from_numpy(ctx.token_mask).unsqueeze(0),
                        "s_tok": torch.from_numpy(s_tok).unsqueeze(0),
                        "s_geo": torch.from_numpy(s_geo).unsqueeze(0),
                        "s_rel": torch.from_numpy(s_rel).unsqueeze(0),
                        "s_mask": torch.from_numpy(s_mask).unsqueeze(0),
                        "c_tok": torch.from_numpy(np.stack(c_toks, axis=0)).unsqueeze(0),
                        "c_geo": torch.from_numpy(np.stack(c_geos, axis=0)).unsqueeze(0),
                        "c_rel": torch.from_numpy(np.stack(c_rels, axis=0)).unsqueeze(0),
                        "c_motif": torch.from_numpy(np.stack(c_motifs, axis=0)).unsqueeze(0),
                        "c_rel_match": torch.from_numpy(np.stack(c_rel_matches, axis=0)).unsqueeze(0),
                        "prior": torch.tensor(c_priors, dtype=torch.float32).unsqueeze(0),
                        "target_motif_id": target_motif_id,
                        "weight": float(rec.quality_weight()),
                    }
                )

        if not samples:
            return SynergyTrainingSummary(
                epochs=0,
                records_used=0,
                masked_samples=0,
                final_loss=0.0,
                top5_recall=0.0,
                mrr=0.0,
                model_path=str(self.model_path),
            )

        torch.manual_seed(seed)
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=2e-2)
        target_zero = torch.zeros(1, dtype=torch.long)
        final_loss = 0.0

        self.model.train()
        for _ep in range(max(1, epochs)):
            perm = rng.permutation(len(samples))
            ep_loss = 0.0
            for idx in perm:
                smp = samples[int(idx)]
                opt.zero_grad()
                extra_kw = (
                    {
                        "rel_pattern_tokens": smp["rel_pat_tok"],
                        "rel_pattern_mask": smp["rel_pat_mask"],
                        "global_topo_token": smp["g_topo_tok"],
                        "global_topo_mask": smp["g_topo_mask"],
                        "seed_geo": smp["s_geo"],
                        "cand_geo": smp["c_geo"],
                        "cand_rel_geo_match": smp["c_rel_match"],
                    }
                    if self._use_relational_patterns
                    else {}
                )
                logits, _, aux_motif_logits = self.model(
                    smp["pat_tok"],
                    smp["pat_mask"],
                    smp["en_tok"],
                    smp["en_mask"],
                    smp["s_tok"],
                    smp["s_rel"],
                    smp["s_mask"],
                    smp["c_tok"],
                    smp["c_rel"],
                    smp["prior"],
                    smp["c_motif"],
                    return_aux_motif=True,
                    **extra_kw,
                )
                loss = F.cross_entropy(logits, target_zero) * smp["weight"]
                t_mid = int(smp["target_motif_id"])
                if 0 <= t_mid < AUX_NUM_MOTIFS:
                    t_mid_t = torch.tensor([t_mid], dtype=torch.long)
                    loss = loss + 0.25 * F.cross_entropy(aux_motif_logits, t_mid_t) * smp["weight"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.5)
                opt.step()
                ep_loss += float(loss.item())
            final_loss = ep_loss / len(samples)

        # Evaluate Top-5 recall & MRR over masked samples
        self.model.eval()
        hits5 = 0
        mrr_sum = 0.0
        with torch.no_grad():
            for smp in samples:
                extra_kw = (
                    {
                        "rel_pattern_tokens": smp["rel_pat_tok"],
                        "rel_pattern_mask": smp["rel_pat_mask"],
                        "global_topo_token": smp["g_topo_tok"],
                        "global_topo_mask": smp["g_topo_mask"],
                        "seed_geo": smp["s_geo"],
                        "cand_geo": smp["c_geo"],
                        "cand_rel_geo_match": smp["c_rel_match"],
                    }
                    if self._use_relational_patterns
                    else {}
                )
                logits, _ = self.model(
                    smp["pat_tok"],
                    smp["pat_mask"],
                    smp["en_tok"],
                    smp["en_mask"],
                    smp["s_tok"],
                    smp["s_rel"],
                    smp["s_mask"],
                    smp["c_tok"],
                    smp["c_rel"],
                    smp["prior"],
                    smp["c_motif"],
                    **extra_kw,
                )
                ranked = torch.argsort(logits.squeeze(0), descending=True).tolist()
                rank = ranked.index(0) + 1
                if rank <= 5:
                    hits5 += 1
                mrr_sum += 1.0 / rank

        self.trained_samples = len(samples)
        if save:
            self.save()

        return SynergyTrainingSummary(
            epochs=max(1, epochs),
            records_used=records_used,
            masked_samples=len(samples),
            final_loss=round(final_loss, 4),
            top5_recall=round(hits5 / len(samples), 4),
            mrr=round(mrr_sum / len(samples), 4),
            model_path=str(self.model_path),
        )
