"""Layer 3 declarative override registry for unique talent+skill synergy mechanics.

While Layer 1 (automated `blackboard` + description parsing) covers ~95% of all skills
across updates, a small set of iconic operators combine talent triggers, chain spawns,
channeling beams, merged higher-form summons, or multi-stage overload mechanics that
cannot be inferred from generic blackboard keys alone.

Every entry here is purely intrinsic (zero assumed enemy stats) and respects the
verified Arknights damage rules (enemy DEF, RES, Fragile, Elemental Fragility, 5% floor)
when evaluated dynamically in `src/combat.py`.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.operators.combat import DamageType


@dataclass(frozen=True)
class SkillSpecialOverride:
    """Declarative combat override for a single `skill_id`."""

    note: str
    # Optional custom active combat calculation mode:
    # - "STANDARD_MOD": apply atk_pct/atk_scale/hit_count/max_targets/damage_type overrides
    # - "CHANNEL_DPS": active DPS = (atk * channel_atk_ratio_per_sec) mitigated per tick
    # - "BURST_OVER_DURATION": deals `burst_hits` hits of `burst_atk_scale * atk` over `duration_override`
    # - "WANG_S3_STONES": Wang S3 (20 ammo x 380% AoE Arts stones via Talent 1 4-tile chain spawn)
    mode: str = "STANDARD_MOD"
    damage_type: DamageType | None = None
    atk_pct_override: float | None = None
    atk_scale_override: float | None = None
    hit_count_override: int | None = None
    max_targets_override: int | None = None
    duration_override: float | None = None
    channel_tick_scale: float = 0.0
    channel_tick_interval: float = 1.0
    burst_hits: int = 0
    burst_atk_scale: float = 0.0
    # Token / Summon synergy overrides (e.g. Ling S3 Higher Form merged dragon, Wang S3 stones)
    token_hp_mult: float = 1.0
    token_atk_mult: float = 1.0
    token_def_mult: float = 1.0
    token_block_override: int | None = None
    token_bonus_arts_dps_from_op_ratio: float = 0.0


SKILL_SPECIAL_OVERRIDES: dict[str, SkillSpecialOverride] = {
    # 왕 S3 (천하겁): 공격 중지 + 20발 탄약 장전, 바둑돌 배치 시 제1재능으로 주변 4칸 3개 추가 연쇄 배치
    # 총 20개 바둑돌 × 380% 광역 마법 대미지 (약 10초 동안 20발 소모, 50초 충전 -> 60초 주기)
    "skchr_wang_3": SkillSpecialOverride(
        note="탄약 20발 × 380% 광역 마법 바둑돌 연쇄 배치 (제1재능 주변 4칸 추가 배치 반영)",
        mode="WANG_S3_STONES",
        damage_type="ARTS",
        duration_override=10.0,
        burst_hits=20,
        burst_atk_scale=3.8,
        max_targets_override=4,
    ),
    # 르무엔 S3 (예포 - 강제적인 추모): 0.5초마다 5발 조준(2.5초) 후 종료 시 450%(중심)/300%(광역) 폭격
    "skchr_lemuen_3": SkillSpecialOverride(
        note="0.5초×5발 조준 후 450% 물리 폭격 (광역 3타겟)",
        mode="BURST_OVER_DURATION",
        damage_type="PHYSICAL",
        duration_override=2.5,
        burst_hits=5,
        burst_atk_scale=4.5,
        max_targets_override=3,
    ),
    # 로고스 S2 (제유): 0.5초마다 75% -> 5초간 225%(3배)까지 점진 상승, 20초 평균 206.25%/0.5초
    "skchr_logos_2": SkillSpecialOverride(
        note="0.5초당 75%→225% 채널링 빔 (20초 평균 206.25%/0.5초)",
        mode="CHANNEL_DPS",
        damage_type="ARTS",
        channel_tick_scale=2.0625,
        channel_tick_interval=0.5,
        max_targets_override=1,
    ),
    # 텍사스 디 오메르토사 S3 (맹렬한 검의 비): 배치 즉시 165%×2 + 8초간 1초마다 130% (최대 4명)
    "skchr_texas2_3": SkillSpecialOverride(
        note="배치 즉시 165%×2 + 8초간 초당 130% 광역 마법 (4타겟)",
        mode="CHANNEL_DPS",
        damage_type="ARTS",
        channel_tick_scale=1.7125,  # (2*1.65 + 8*1.30) / 8s
        channel_tick_interval=1.0,
        max_targets_override=4,
    ),
    # 호시구마 더 브리처 S3 (지옥변상): 본구간 2연타 + 수동종료 후 11초 불사 4연타 (가중 평균 3연타)
    "skchr_hsgma2_3": SkillSpecialOverride(
        note="본구간 2연타 + 종료 후 11초 불사 4연타 반영",
        mode="STANDARD_MOD",
        damage_type="ARTS",
        atk_pct_override=2.3,
        hit_count_override=3,
        max_targets_override=3,
    ),
    # 사리아 S3 (칼슘화): 공격 중지 대신 범위 내 모든 아군에게 초당 공격력 35% 광역 치유 + 마법취약 55%
    "skchr_demkni_3": SkillSpecialOverride(
        note="초당 공격력 35% 광역 치유 (6인) + 마법 취약 55%",
        mode="CHANNEL_DPS",
        damage_type="HEAL",
        channel_tick_scale=0.35,
        channel_tick_interval=1.0,
        max_targets_override=6,
    ),
    # 스카디 더 커럽팅 하트 S3 ('밀물, 썰물'): 본체 + 시본 중첩 시 초당 공격력 70%×2 광역 트루 DoT
    "skchr_skadi2_3": SkillSpecialOverride(
        note="본체+시본 중첩 초당 140% 광역 트루 대미지",
        mode="CHANNEL_DPS",
        damage_type="TRUE",
        channel_tick_scale=1.40,
        channel_tick_interval=1.0,
        max_targets_override=6,
    ),
    # 쏜즈 더 로드스타 S2 (해일 분해): 연금 유닛 15초간 초당 180% 광역 마법 DoT
    "skchr_thorn2_2": SkillSpecialOverride(
        note="15초간 초당 180% 마법 광역 DoT 영역",
        mode="CHANNEL_DPS",
        damage_type="ARTS",
        duration_override=15.0,
        channel_tick_scale=1.80,
        channel_tick_interval=1.0,
        max_targets_override=4,
    ),
    # 혼 S3 (최종 방어선): 전반 +70% / 후반 과부하 +140% -> 시간 평균 +105%
    "skchr_horn_3": SkillSpecialOverride(
        note="과부하 구간(+140%) 포함 평균 공격력 +105%",
        mode="STANDARD_MOD",
        atk_pct_override=1.05,
        max_targets_override=3,
    ),
    # 위셔델 S1 (국부적 청산): 주타격 100% + 여진 3회×120% = 460% 광역 강타
    "skchr_wisdel_1": SkillSpecialOverride(
        note="주타격 + 120% 여진 3회 광역 강타",
        mode="STANDARD_MOD",
        damage_type="PHYSICAL",
        atk_scale_override=1.15,  # 4 hits x 1.15 = 4.60x total
        hit_count_override=4,
        max_targets_override=3,
    ),
    # 위셔델 S2 (가득한 복수심): 과부하 80%×4연사 반영
    "skchr_wisdel_2": SkillSpecialOverride(
        note="과부하 80%×4연사 반영",
        mode="STANDARD_MOD",
        damage_type="PHYSICAL",
        atk_pct_override=0.35,
        atk_scale_override=0.80,
        hit_count_override=4,
        max_targets_override=3,
    ),
    # 링 S3 (나 자신이 되다): 소환물 합병 상급 형태(스탯 강화, 4저지) + 0.5초당 링 공격력 20% 마법 오라
    "skchr_ling_3": SkillSpecialOverride(
        note="상급 합체 용(HP 1.8배·ATK 1.6배·DEF 1.6배·4저지) + 초당 40% 마법 오라",
        mode="STANDARD_MOD",
        token_hp_mult=1.8,
        token_atk_mult=1.6,
        token_def_mult=1.6,
        token_block_override=4,
        token_bonus_arts_dps_from_op_ratio=0.40,
    ),
    # 울피아누스 S3 (개척해야 할 길): 발동 시 1회 닻 투척(160% 광역·6초 기절·이동) 후 25초간 +260% 근접 2타깃(저지 수) 평타
    "skchr_ulpia_3": SkillSpecialOverride(
        note="발동 시 1회 닻 투척(160% 광역·6초 기절·이동) + 25초간 공격력 +260% 근접 2타깃 평타",
        mode="STANDARD_MOD",
        damage_type="PHYSICAL",
        atk_pct_override=2.60,
        atk_scale_override=1.0,
        max_targets_override=2,
    ),
    # 염호룡 오키드 S2 (비상 노려쏘기): 4.2초간 180%×12발 + 착륙 300% 광역 = 24.6배/4.2초
    "skchr_orchd2_2": SkillSpecialOverride(
        note="이륙 3+4+5발(180%) + 착륙 300% 광역 폭격",
        mode="BURST_OVER_DURATION",
        damage_type="PHYSICAL",
        duration_override=4.2,
        burst_hits=13,
        burst_atk_scale=1.89,
        max_targets_override=3,
    ),
    # 데겐블레허 S3 (귀무): 3초간 10회 × 235% 광역 물리 참격(최대 6인) + 끌어당김 + 막타 330%
    "skchr_blkkgt_3": SkillSpecialOverride(
        note="3초간 10회×245% 광역 물리 참격(6타겟) + 즉시 끌어당김",
        mode="BURST_OVER_DURATION",
        damage_type="PHYSICAL",
        duration_override=3.0,
        burst_hits=10,
        burst_atk_scale=2.45,
        max_targets_override=6,
    ),
    # 塔露拉 S3 (char_4247_oxi): 36초간 2.67초마다 5행 전방 화염파동 채널링 (ATK+140%, 250% 마법 광역)
    "skchr_oxi_3": SkillSpecialOverride(
        note="36초간 2.67초마다 전방 5행 화염파동 채널링(공+140%, 250% 마법 광역)",
        mode="CHANNEL_DPS",
        damage_type="ARTS",
        atk_pct_override=1.4,
        channel_tick_scale=2.5,
        channel_tick_interval=2.67,
        max_targets_override=6,
    ),
    # 结城理 S3 (char_4217_makoto): 20초 페르소나(<替身>) 상태, T1 공+85%, 230% 마법/약점 4타겟
    "skchr_makoto_3": SkillSpecialOverride(
        note="20초 페르소나(<替身>) 상태 (T1 공+85%, 230% 마법 4타겟, 오르페우스 2저지+힐)",
        mode="STANDARD_MOD",
        damage_type="ARTS",
        atk_pct_override=0.85,
        atk_scale_override=2.3,
        max_targets_override=4,
        duration_override=20.0,
    ),
}
