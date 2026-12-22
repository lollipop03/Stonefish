import React, { useEffect, useState } from "react";
import {
  api,
  type CombatCompareResponse,
  type LoadoutCompareResponse,
  type OperatorDetail,
  type OperatorItem,
  type SimilarLoadoutsResponse,
} from "../api/client";
import { getEnumUrlParam, getUrlParam, updateUrlParams } from "../utils/urlState";
import { SurfaceLabView } from "./SurfaceLabView";

const GROUP_KR: Record<string, string> = {
  offense: "화력",
  survivability: "생존",
  utility: "운영",
  skill: "스킬",
  role: "직군",
};

const PROFESSIONS = [
  { id: "ALL", label: "전체 직군" },
  { id: "PIONEER", label: "뱅가드" },
  { id: "WARRIOR", label: "가드" },
  { id: "TANK", label: "디펜더" },
  { id: "SNIPER", label: "스나이퍼" },
  { id: "CASTER", label: "캐스터" },
  { id: "MEDIC", label: "메딕" },
  { id: "SUPPORT", label: "서포터" },
  { id: "SPECIAL", label: "스페셜리스트" },
];

const FEATURE_KR: Record<string, string> = {
  inactive_single_dps: "평시(비활성) 단일 DPS",
  inactive_multi_dps: "평시(비활성) 다수 DPS",
  active_atk_per_hit: "활성 타당 ATK",
  active_single_dps: "활성 단일 DPS",
  active_multi_dps: "활성 다수 DPS",
  cycle_single_dps: "사이클 평균 단일 DPS",
  cycle_multi_dps: "사이클 평균 다수 DPS",
  token_cycle_dps: "소환물 사이클 DPS",
  combined_cycle_dps: "본체+소환물 합산 DPS",
  skill_dps_dependency: "스킬 화력 의존도",
  off_skill_disabled: "비활성 시 공격불가",
  active_interval: "활성 공격 간격(초)",
  hit_count: "연사/드론 타수",
  max_targets: "동시 타겟 수",
  active_range_tiles: "활성 사거리 칸 수",
  range_lateral_width: "좌우 커버 폭",
  range_back_reach: "후방 사거리",
  range_has_blind_spot: "근접 사각지대 여부",
  active_is_arts: "활성 마법 속성",
  active_is_true: "활성 트루 속성",
  active_is_elemental: "활성 원소 속성",
  active_is_heal: "활성 치유 속성",
  stops_attacking: "스킬 중 공격중지",
  ground_only_attack: "지상 적 한정 공격",
  air_priority: "대공 우선/이륙",
  charge_storage: "공격 에너지 저장",
  active_hp: "활성 체력 (HP)",
  inactive_def: "평시 방어력 (DEF)",
  active_def: "활성 방어력 (DEF)",
  inactive_res: "평시 마법저항 (RES)",
  active_res: "활성 마법저항 (RES)",
  inactive_block: "평시 저지 수",
  active_block: "활성 저지 수",
  token_hp: "소환물/장치 HP",
  token_def: "소환물/장치 DEF",
  token_res: "소환물/장치 RES",
  token_block: "소환물/장치 저지 수",
  taunt_level: "도발 수치",
  cannot_be_healed: "아군 치유 불가",
  trait_self_hps: "특성 평타 자힐 (HPS)",
  trait_evasion: "특성 상시 회피율",
  has_substitute: "대역 교체 불사",
  self_hp_drain: "지속 자해",
  cost: "배치 코스트",
  respawn_time: "재배치 시간(초)",
  dps_per_cost: "코스트당 사이클 DPS",
  hp_per_cost: "코스트당 활성 HP",
  is_ranged: "원거리 여부",
  rarity: "레어도 (★)",
  ongoing_dp_drain: "초당 지속 코스트 소모",
  dp_refund_ratio: "퇴각 시 코스트 반환율",
  high_ground_melee: "고지대 배치 가능",
  can_takeoff: "이륙 가능",
  uses_deployed_unit: "소환/장치/함정 지원",
  token_cost: "소환물/함정 코스트",
  has_combat_summon: "전투 소환수 보유",
  has_trap_token: "함정/지뢰 보유",
  has_support_device: "지원 장치 보유",
  sp_cost: "스킬 소모 SP",
  init_sp_ratio: "초기 SP 비율",
  first_cast_sec: "첫 발동 대기(초)",
  cycle_sec: "1사이클 주기(초)",
  active_duration_sec: "유효 지속시간(초)",
  uptime: "스킬 가동률",
  max_charge: "최대 스택 수",
  range_expansion: "사거리 확장 칸 수",
  elemental_injury_dps: "원소 손상 누적 (EPS)",
  has_zone_dot: "영역/채널링 DoT",
  has_overcharge: "차지/과부하 2단계",
  has_stacking_ramp: "스택/점진 증감",
  has_chain_spawn: "연쇄/합체/추가배치",
  has_execute: "처형/즉사 효과",
  max_hp: "최대 HP",
  hp: "HP",
  atk: "공격력 (ATK)",
  defense: "방어력 (DEF)",
  magic_resistance: "마법저항 (RES)",
  block_cnt: "저지 수",
  base_attack_time: "기본 공격 간격(초)",
};

const SKILL_TYPE_KR: Record<string, string> = {
  AUTO: "자동 발동",
  MANUAL: "수동 발동",
  PASSIVE: "패시브",
};

const SP_TYPE_KR: Record<string, string> = {
  INCREASE_WITH_TIME: "자연 회복",
  INCREASE_WHEN_ATTACK: "공격 회복",
  INCREASE_WHEN_TAKEN_DAMAGE: "피격 회복",
  "8": "패시브",
};

function formatFeatureName(key: string): string {
  return FEATURE_KR[key] || key.replace(/_/g, " ");
}

function formatDuration(sec: number, skillType: string): string {
  if (skillType === "PASSIVE" || sec < 0) return "패시브/무한";
  if (sec === 0) return "즉발";
  return `지속 ${sec}s`;
}

function formatSimilarityPct(sim: number, advancedMode = false): string {
  const pct = sim * 100;
  if (!advancedMode && pct < 0) return "역할 다름";
  if (Math.abs(pct) < 0.05) return "0.0%";
  return `${pct.toFixed(1)}%`;
}

type SubTab = "similar" | "compare" | "combat" | "kit" | "surface";

export const OperatorLabView: React.FC<{ advancedMode?: boolean }> = ({
  advancedMode = false,
}) => {
  const [query, setQuery] = useState("");
  const [profession, setProfession] = useState("ALL");
  const [rarityFilter, setRarityFilter] = useState<string>("ALL");
  const [ops, setOps] = useState<OperatorItem[]>([]);
  const [loadingOps, setLoadingOps] = useState(true);
  const [selectedOp, setSelectedOp] = useState<OperatorItem | null>(null);
  const [skillSlot, setSkillSlot] = useState<number>(3);
  const [subTab, setSubTab] = useState<SubTab>(() =>
    getEnumUrlParam("sub", ["similar", "compare", "combat", "kit", "surface"] as const, "similar")
  );

  // Similarity controls (unified profession filter: ALL | SAME | DIFF | PIONEER...)
  const [mode, setMode] = useState<string>("full");
  const [weights, setWeights] = useState<Record<string, number>>({
    offense: 1.0,
    survivability: 1.0,
    utility: 1.0,
    skill: 1.0,
    role: 1.0,
  });
  const [resultProfFilter, setResultProfFilter] = useState<string>("ALL");
  const [matchRarity, setMatchRarity] = useState<string>("ALL");
  const [excludeSame, setExcludeSame] = useState<boolean>(true);
  const [simRes, setSimRes] = useState<SimilarLoadoutsResponse | null>(null);
  const [loadingSim, setLoadingSim] = useState(false);

  // Pair Compare & Combat Compare target B
  const [targetQuery, setTargetQuery] = useState("실버애쉬");
  const [targetSkill, setTargetSkill] = useState<number>(3);
  const [compareRes, setCompareRes] = useState<LoadoutCompareResponse | null>(null);
  const [loadingCompare, setLoadingCompare] = useState(false);

  // Combat DPS params
  const [enemyDef, setEnemyDef] = useState(400);
  const [enemyRes, setEnemyRes] = useState(20);
  const [fragilePct, setFragilePct] = useState(0);
  const [elemFragilePct, setElemFragilePct] = useState(0);
  const [combatRes, setCombatRes] = useState<CombatCompareResponse | null>(null);
  const [loadingCombat, setLoadingCombat] = useState(false);

  // Operator full kit detail
  const [kitDetail, setKitDetail] = useState<OperatorDetail | null>(null);
  const [loadingKit, setLoadingKit] = useState(false);

  const [banner, setBanner] = useState<{ kind: "ok" | "error" | "info"; text: string } | null>(
    null
  );

  useEffect(() => {
    let alive = true;
    setLoadingOps(true);
    const rarNum = rarityFilter === "ALL" ? undefined : Number(rarityFilter);
    api
      .operators(query, profession, 500, rarNum)
      .then((res) => {
        if (!alive) return;
        setOps(res.items);
        if (!selectedOp && res.items.length > 0) {
          const savedOpId = getUrlParam("op");
          const initial =
            (savedOpId && res.items.find((it) => it.char_id === savedOpId)) || res.items[0];
          setSelectedOp(initial);
          setSkillSlot(initial.skills.length ? initial.skills[initial.skills.length - 1].slot : 0);
        }
      })
      .catch(() => {})
      .finally(() => {
        if (alive) setLoadingOps(false);
      });
    return () => {
      alive = false;
    };
  }, [query, profession, rarityFilter]);

  useEffect(() => {
    updateUrlParams({
      sub: subTab,
      op: selectedOp?.char_id || undefined,
      ...(subTab !== "surface" ? { mode: null } : {}),
    });
  }, [subTab, selectedOp?.char_id]);

  // Fetch similarity
  useEffect(() => {
    if (!selectedOp || subTab !== "similar") return;
    let alive = true;
    setLoadingSim(true);
    const isDiff = resultProfFilter === "DIFF";
    const apiProf =
      resultProfFilter === "SAME"
        ? selectedOp.profession
        : resultProfFilter === "ALL" || isDiff
        ? undefined
        : resultProfFilter;

    api
      .similarLoadoutsPost({
        query: selectedOp.char_id,
        skill_slot: skillSlot,
        top_k: isDiff ? 30 : 15,
        mode,
        custom_weights: mode === "custom" ? weights : undefined,
        profession: apiProf,
        rarity: matchRarity === "ALL" ? null : Number(matchRarity),
        exclude_same_operator: excludeSame,
      })
      .then((res) => {
        if (!alive) return;
        if (isDiff) {
          setSimRes({
            ...res,
            matches: res.matches
              .filter((m) => m.profession !== selectedOp.profession)
              .slice(0, 15),
          });
        } else {
          setSimRes(res);
        }
      })
      .catch((e) => {
        if (alive) setBanner({ kind: "error", text: String(e) });
      })
      .finally(() => {
        if (alive) setLoadingSim(false);
      });
    return () => {
      alive = false;
    };
  }, [selectedOp, skillSlot, subTab, mode, weights, resultProfFilter, matchRarity, excludeSame]);

  // Fetch full kit
  useEffect(() => {
    if (!selectedOp || subTab !== "kit") return;
    let alive = true;
    setLoadingKit(true);
    api
      .operatorDetail(selectedOp.char_id)
      .then((d) => {
        if (alive) setKitDetail(d);
      })
      .catch((e) => {
        if (alive) setBanner({ kind: "error", text: String(e) });
      })
      .finally(() => {
        if (alive) setLoadingKit(false);
      });
    return () => {
      alive = false;
    };
  }, [selectedOp, subTab]);

  const runPairCompare = async (overrideTarget?: string, overrideSkill?: number) => {
    if (!selectedOp) return;
    const qb = (overrideTarget ?? targetQuery).trim();
    if (!qb) return;
    const sb = overrideSkill ?? targetSkill;
    setLoadingCompare(true);
    setBanner(null);
    try {
      const res = await api.compareLoadouts({
        query_a: selectedOp.char_id,
        skill_a: skillSlot,
        query_b: qb,
        skill_b: sb > 0 ? sb : undefined,
      });
      setCompareRes(res);
    } catch (e) {
      setBanner({ kind: "error", text: String(e) });
    } finally {
      setLoadingCompare(false);
    }
  };

  const runCombatCompare = async (overrideTarget?: string, overrideSkill?: number) => {
    if (!selectedOp) return;
    const qb = (overrideTarget ?? targetQuery).trim();
    if (!qb) return;
    const sb = overrideSkill ?? targetSkill;
    setLoadingCombat(true);
    setBanner(null);
    try {
      const res = await api.compareCombat({
        query_a: selectedOp.char_id,
        skill_a: skillSlot,
        query_b: qb,
        skill_b: sb,
        enemy_def: enemyDef,
        enemy_res: enemyRes,
        fragile_pct: fragilePct,
        elemental_fragile_pct: elemFragilePct,
      });
      setCombatRes(res);
    } catch (e) {
      setBanner({ kind: "error", text: String(e) });
    } finally {
      setLoadingCombat(false);
    }
  };

  useEffect(() => {
    if (selectedOp && subTab === "compare" && targetQuery.trim()) {
      void runPairCompare();
    }
  }, [selectedOp, skillSlot, subTab]);

  useEffect(() => {
    if (selectedOp && subTab === "combat" && targetQuery.trim()) {
      void runCombatCompare();
    }
  }, [selectedOp, skillSlot, subTab, enemyDef, enemyRes, fragilePct, elemFragilePct]);

  const jumpCompare = (name: string, sk: number, dest: "compare" | "combat") => {
    setTargetQuery(name);
    setTargetSkill(sk);
    setSubTab(dest);
    if (dest === "compare") {
      void runPairCompare(name, sk);
    } else {
      void runCombatCompare(name, sk);
    }
  };

  return (
    <div className="split-2">
      {/* Left: Operator Picker */}
      <div className="sf-panel scroll-col" style={{ gap: 8 }}>
        <div className="panel-heading" style={{ marginBottom: 0 }}>
          <h3 className="panel-title">오퍼레이터 목록</h3>
          <span className="panel-sub">{loadingOps ? "로딩..." : `${ops.length}명`}</span>
        </div>
        <input
          className="sf-input"
          placeholder="이름·초성·진영 검색 (예: ㅅㅂㅇㅅ, abyssal)..."
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
        <div style={{ display: "grid", gridTemplateColumns: "1fr 84px", gap: 6 }}>
          <select
            className="sf-select"
            value={profession}
            onChange={(e) => setProfession(e.target.value)}
          >
            {PROFESSIONS.map((p) => (
              <option key={p.id} value={p.id}>
                {p.label}
              </option>
            ))}
          </select>
          <select
            className="sf-select"
            value={rarityFilter}
            onChange={(e) => setRarityFilter(e.target.value)}
          >
            <option value="ALL">전체 ★</option>
            <option value="6">6★</option>
            <option value="5">5★</option>
            <option value="4">4★</option>
            <option value="3">3★</option>
          </select>
        </div>

        <div className="scroll-list">
          {loadingOps && ops.length === 0 ? (
            <>
              <div className="skeleton-card" style={{ height: 48 }} />
              <div className="skeleton-card" style={{ height: 48 }} />
              <div className="skeleton-card" style={{ height: 48 }} />
              <div className="skeleton-card" style={{ height: 48 }} />
            </>
          ) : ops.length === 0 ? (
            <div className="panel-sub" style={{ padding: 12 }}>
              검색 조건에 맞는 오퍼레이터가 없습니다.
            </div>
          ) : (
            ops.map((op) => (
              <div
                key={op.char_id}
                className={`list-card ${selectedOp?.char_id === op.char_id ? "selected" : ""}`}
                onClick={() => {
                  setSelectedOp(op);
                  setSkillSlot(op.skills.length ? op.skills[op.skills.length - 1].slot : 0);
                }}
              >
                <div className="op-info-col">
                  <div className="op-name-line">
                    <span className={`rarity-${op.rarity}`}>{op.rarity}★</span>
                    <b title={op.name}>{op.name}</b>
                  </div>
                  <div
                    style={{
                      fontSize: 10.5,
                      color: "var(--text-muted)",
                      overflow: "hidden",
                      textOverflow: "ellipsis",
                      whiteSpace: "nowrap",
                    }}
                  >
                    {op.sub_profession_name} {op.group_id ? `· ${op.group_id}` : ""}
                  </div>
                </div>
                <span className="tag-chip">DP {op.cost}</span>
              </div>
            ))
          )}
        </div>
      </div>

      {/* Right: Multi-tab Analysis Panel */}
      <div className="sf-panel scroll-col" style={{ gap: 10 }}>
        {selectedOp ? (
          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              gap: 10,
              flexWrap: "wrap",
            }}
          >
            <div style={{ display: "flex", alignItems: "center", gap: 10, minWidth: 0 }}>
              {selectedOp.avatar_url && (
                <img
                  src={api.assetUrl(selectedOp.avatar_url) || undefined}
                  alt={selectedOp.name}
                  style={{
                    width: 44,
                    height: 44,
                    borderRadius: 0,
                    border: "1px solid rgba(250,204,21,0.45)",
                    objectFit: "cover",
                    flexShrink: 0,
                  }}
                />
              )}
              <div style={{ minWidth: 0 }}>
                <h3 className="panel-title" style={{ fontSize: 16, flexWrap: "wrap" }}>
                  <span className={`rarity-${selectedOp.rarity}`}>{selectedOp.rarity}★</span>{" "}
                  {selectedOp.name}{" "}
                  <span style={{ color: "var(--text-muted)", fontWeight: 500, fontSize: 12 }}>
                    {selectedOp.sub_profession_name}
                    {selectedOp.nation_id ? ` · ${selectedOp.nation_id}` : ""}
                    {selectedOp.group_id ? ` / ${selectedOp.group_id}` : ""}
                  </span>
                </h3>
                <div className="panel-sub" style={{ marginTop: 2 }}>
                  HP {selectedOp.max_hp} · ATK {selectedOp.atk} · DEF {selectedOp.defense} · RES{" "}
                  {selectedOp.magic_resistance} · 저지 {selectedOp.block_cnt} · 코스트{" "}
                  {selectedOp.cost} · 공속 {selectedOp.base_attack_time}s
                </div>
              </div>
            </div>
            {subTab !== "surface" && (
              <div style={{ display: "flex", gap: 5, flexWrap: "wrap" }}>
                {selectedOp.skills.length === 0 ? (
                  <span className="tag-chip">기본 공격</span>
                ) : (
                  selectedOp.skills.map((sk) => (
                    <button
                      key={sk.slot}
                      className={`sf-btn sm ${skillSlot === sk.slot ? "primary" : ""}`}
                      onClick={() => setSkillSlot(sk.slot)}
                    >
                      S{sk.slot} {sk.name}
                    </button>
                  ))
                )}
              </div>
            )}
          </div>
        ) : (
          <div className="panel-sub">오퍼레이터 목록을 불러오는 중...</div>
        )}

        <div className="subtab-bar">
          <button
            className={`subtab-btn ${subTab === "similar" ? "active" : ""}`}
            onClick={() => setSubTab("similar")}
          >
            {advancedMode ? "5축 로드아웃 유사도" : "비슷한 오퍼·스킬"}
          </button>
          <button
            className={`subtab-btn ${subTab === "compare" ? "active" : ""}`}
            onClick={() => setSubTab("compare")}
          >
            1:1 상세 비교
          </button>
          <button
            className={`subtab-btn ${subTab === "combat" ? "active" : ""}`}
            onClick={() => setSubTab("combat")}
          >
            {advancedMode ? "실전 전투 DPS 계산기" : "실전 DPS 계산기"}
          </button>
          <button
            className={`subtab-btn ${subTab === "kit" ? "active" : ""}`}
            onClick={() => setSubTab("kit")}
          >
            {advancedMode ? "오퍼레이터 상세 킷" : "오퍼 상세 정보"}
          </button>
          <button
            className={`subtab-btn ${subTab === "surface" ? "active" : ""}`}
            onClick={() => setSubTab("surface")}
          >
            {advancedMode ? "육성 면/점 매칭" : "스탯 대체 오퍼"}
          </button>
        </div>

        {subTab !== "kit" && subTab !== "surface" && (
          <div className="spec-basis-bar">
            <b>스펙 계산 기준:</b>
            <span>2정예화 만렙 · 스킬 3마스터리(M3) · 신뢰도 100% · 모듈 보너스 반영</span>
          </div>
        )}

        {banner && (
          <div className={`status-banner ${banner.kind === "info" ? "" : banner.kind}`}>
            {banner.text}
          </div>
        )}

        {/* TAB 1: Similar Loadouts + 5-axis sliders */}
        {subTab === "similar" && (
          <div className="scroll-col" style={{ flex: 1, gap: 10 }}>
            <div className="toolbar-box" style={{ flexDirection: "column", alignItems: "stretch" }}>
              <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
                <select
                  className="sf-select"
                  value={mode}
                  onChange={(e) => setMode(e.target.value)}
                >
                  <option value="full">전체 5축 균형</option>
                  <option value="stats">스탯 중심</option>
                  <option value="custom">커스텀 5축 가중치</option>
                  <option value="offense">화력 단일 축</option>
                  <option value="survivability">생존 단일 축</option>
                  <option value="utility">운영 단일 축</option>
                  <option value="skill">스킬 단일 축</option>
                  <option value="role">직군 단일 축</option>
                </select>
                <select
                  className="sf-select"
                  value={resultProfFilter}
                  onChange={(e) => setResultProfFilter(e.target.value)}
                >
                  <option value="ALL">결과 직군: 전체</option>
                  <option value="SAME">같은 직군만</option>
                  <option value="DIFF">다른 직군만</option>
                  {PROFESSIONS.filter((p) => p.id !== "ALL").map((p) => (
                    <option key={p.id} value={p.id}>
                      결과: {p.label}
                    </option>
                  ))}
                </select>
                <select
                  className="sf-select"
                  value={matchRarity}
                  onChange={(e) => setMatchRarity(e.target.value)}
                >
                  <option value="ALL">결과: 전체 ★</option>
                  <option value="6">결과: 6★</option>
                  <option value="5">결과: 5★</option>
                  <option value="4">결과: 4★</option>
                </select>
                <label className="sf-check">
                  <input
                    type="checkbox"
                    checked={excludeSame}
                    onChange={(e) => setExcludeSame(e.target.checked)}
                  />
                  동일 오퍼 제외
                </label>
                {(advancedMode || mode === "custom") && (
                  <button
                    className="sf-btn sm"
                    onClick={() => {
                      setMode("full");
                      setWeights({
                        offense: 1.0,
                        survivability: 1.0,
                        utility: 1.0,
                        skill: 1.0,
                        role: 1.0,
                      });
                    }}
                  >
                    가중치 초기화
                  </button>
                )}
                {loadingSim && (
                  <span className="sf-pill">
                    <span className="spinner-inline" /> 계산 중...
                  </span>
                )}
              </div>

              {(advancedMode || mode === "custom") && (
                <div style={{ display: "grid", gridTemplateColumns: "repeat(5, 1fr)", gap: 8 }}>
                  {Object.entries(GROUP_KR).map(([gk, label]) => (
                    <div key={gk}>
                      <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10.5 }}>
                        <span style={{ color: "var(--text-muted)" }}>{label} 가중</span>
                        <span style={{ color: "#fde047", fontWeight: 700 }}>
                          {weights[gk].toFixed(1)}
                        </span>
                      </div>
                      <input
                        className="sf-range"
                        type="range"
                        min={0}
                        max={3}
                        step={0.1}
                        value={weights[gk]}
                        style={{ width: "100%" }}
                        onChange={(e) => {
                          setMode("custom");
                          setWeights((prev) => ({ ...prev, [gk]: Number(e.target.value) }));
                        }}
                      />
                    </div>
                  ))}
                </div>
              )}
            </div>

            <div className="scroll-list">
              {loadingSim && !simRes ? (
                <>
                  <div className="skeleton-card" />
                  <div className="skeleton-card" />
                  <div className="skeleton-card" />
                </>
              ) : (
                simRes?.matches.map((m, idx) => (
                  <div
                    key={m.loadout_id}
                    className="list-card"
                    style={{
                      flexDirection: "column",
                      alignItems: "stretch",
                      gap: 6,
                      cursor: "default",
                    }}
                  >
                    <div
                      style={{
                        display: "flex",
                        justifyContent: "space-between",
                        alignItems: "center",
                        gap: 8,
                        flexWrap: "wrap",
                      }}
                    >
                      <div className="op-info-col">
                        <span style={{ color: "#fde047", fontWeight: 800, marginRight: 6 }}>
                          #{idx + 1}
                        </span>
                        <span className={`rarity-${m.rarity}`}>{m.rarity}★</span> <b>{m.name}</b>{" "}
                        <span className="tag-chip">
                          S{m.skill_slot} {m.skill_name}
                        </span>
                      </div>
                      <div style={{ display: "flex", alignItems: "center", gap: 6, flexShrink: 0 }}>
                        <span style={{ fontWeight: 800, color: "#fde047", fontSize: 12 }}>
                          유사도 {formatSimilarityPct(m.similarity, advancedMode)} · DPS {m.cycle_single_dps}
                        </span>
                        <button
                          className="sf-btn sm"
                          onClick={() => jumpCompare(m.name, m.skill_slot, "compare")}
                        >
                          1:1 비교
                        </button>
                        <button
                          className="sf-btn sm"
                          onClick={() => jumpCompare(m.name, m.skill_slot, "combat")}
                        >
                          DPS 비교
                        </button>
                      </div>
                    </div>
                    <div style={{ display: "grid", gridTemplateColumns: "repeat(5, 1fr)", gap: 6 }}>
                      {Object.entries(GROUP_KR).map(([gk, glabel]) => {
                        const v = Math.max(0, m.group_similarities[gk] || 0);
                        return (
                          <div key={gk}>
                            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10 }}>
                              <span style={{ color: "var(--text-muted)" }}>{glabel}</span>
                              <span style={{ color: "#fef9c3" }}>{(v * 100).toFixed(0)}%</span>
                            </div>
                            <div className="bar-track" style={{ marginTop: 2 }}>
                              <div
                                className="bar-fill"
                                style={{ width: `${Math.min(100, v * 100)}%` }}
                              />
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                ))
              )}
            </div>
          </div>
        )}

        {/* TAB 2: 1:1 Loadout Compare */}
        {subTab === "compare" && (
          <div className="scroll-col" style={{ flex: 1, gap: 10 }}>
            <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
              <span className="panel-sub">비교 대상 B:</span>
              <input
                className="sf-input"
                value={targetQuery}
                onChange={(e) => setTargetQuery(e.target.value)}
                onKeyDown={(e) => e.key === "Enter" && runPairCompare()}
                placeholder="오퍼레이터 이름 (예: 실버애쉬, 무에나)..."
                style={{ width: 200 }}
              />
              <select
                className="sf-select"
                value={targetSkill}
                onChange={(e) => setTargetSkill(Number(e.target.value))}
              >
                <option value={0}>자동(최고 스킬)</option>
                <option value={1}>S1</option>
                <option value={2}>S2</option>
                <option value={3}>S3</option>
              </select>
              <button
                className="sf-btn primary"
                disabled={loadingCompare}
                onClick={() => runPairCompare()}
              >
                {loadingCompare ? "비교 중..." : "1:1 비교 실행"}
              </button>
            </div>

            {compareRes && (
              <div className="scroll-list" style={{ gap: 10 }}>
                <div className="stat-grid">
                  <div className="stat-box">
                    <div className="stat-label">오퍼레이터 A</div>
                    <div className="stat-value" style={{ fontSize: 14 }}>
                      {compareRes.source.name} S{compareRes.source.skill_slot}
                    </div>
                  </div>
                  <div className="stat-box">
                    <div className="stat-label">오퍼레이터 B</div>
                    <div className="stat-value" style={{ fontSize: 14 }}>
                      {compareRes.target.name} S{compareRes.target.skill_slot}
                    </div>
                  </div>
                  <div
                    className="stat-box"
                    title={`코사인 유사도 ${(compareRes.similarity_full * 100).toFixed(1)}% (음수일수록 역할·스탯 방향이 반대)`}
                  >
                    <div className="stat-label">
                      {advancedMode ? "종합 유사도 (코사인)" : "종합 유사도"}
                    </div>
                    <div className="stat-value">
                      {formatSimilarityPct(compareRes.similarity_full, advancedMode)}
                    </div>
                  </div>
                  <div
                    className="stat-box"
                    title={`순수 스탯 코사인 유사도 ${(compareRes.similarity_stats * 100).toFixed(1)}%`}
                  >
                    <div className="stat-label">
                      {advancedMode ? "스탯 유사도 (코사인)" : "스탯 유사도"}
                    </div>
                    <div className="stat-value">
                      {formatSimilarityPct(compareRes.similarity_stats, advancedMode)}
                    </div>
                  </div>
                </div>

                <div style={{ display: "grid", gridTemplateColumns: "repeat(5, 1fr)", gap: 8 }}>
                  {Object.entries(GROUP_KR).map(([gk, glabel]) => {
                    const v = Math.max(0, compareRes.group_similarities[gk] || 0);
                    return (
                      <div key={gk} className="stat-box">
                        <div className="stat-label">{glabel} 유사도</div>
                        <div className="stat-value" style={{ fontSize: 14 }}>
                          {(v * 100).toFixed(1)}%
                        </div>
                        <div className="bar-track" style={{ marginTop: 4 }}>
                          <div
                            className="bar-fill"
                            style={{ width: `${Math.min(100, v * 100)}%` }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>

                {Object.entries(compareRes.feature_diffs).map(([grp, rows]) => (
                  <div
                    key={grp}
                    style={{
                      border: "1px solid rgba(250,204,21,0.16)",
                      padding: 8,
                    }}
                  >
                    <div style={{ fontWeight: 800, color: "#fde047", marginBottom: 6 }}>
                      {GROUP_KR[grp] || grp} 세부 지표 비교
                    </div>
                    <table className="sf-table">
                      <thead>
                        <tr>
                          <th>지표</th>
                          <th>{compareRes.source.name}</th>
                          <th>{compareRes.target.name}</th>
                          <th>차이 (B - A)</th>
                        </tr>
                      </thead>
                      <tbody>
                        {rows.slice(0, 10).map((r) => (
                          <tr key={r.feature}>
                            <td title={r.feature}>{formatFeatureName(r.feature)}</td>
                            <td>{r.a}</td>
                            <td>{r.b}</td>
                            <td
                              style={{
                                color:
                                  r.diff > 0
                                    ? "#4ade80"
                                    : r.diff < 0
                                    ? "#fb7185"
                                    : "var(--text-muted)",
                                fontWeight: 700,
                              }}
                            >
                              {r.diff > 0 ? `+${r.diff}` : r.diff}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {/* TAB 3: Combat DPS Calculator */}
        {subTab === "combat" && (
          <div className="scroll-col" style={{ flex: 1, gap: 10 }}>
            <div className="toolbar-box" style={{ flexDirection: "column", alignItems: "stretch" }}>
              <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
                <span className="panel-sub">비교 대상 B:</span>
                <input
                  className="sf-input"
                  value={targetQuery}
                  onChange={(e) => setTargetQuery(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && runCombatCompare()}
                  style={{ width: 180 }}
                />
                <select
                  className="sf-select"
                  value={targetSkill}
                  onChange={(e) => setTargetSkill(Number(e.target.value))}
                >
                  <option value={0}>자동</option>
                  <option value={1}>S1</option>
                  <option value={2}>S2</option>
                  <option value={3}>S3</option>
                </select>
                <button
                  className="sf-btn primary"
                  disabled={loadingCombat}
                  onClick={() => runCombatCompare()}
                >
                  {loadingCombat ? "계산 중..." : "DPS 재계산"}
                </button>
              </div>
              <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 10 }}>
                <div>
                  <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11 }}>
                    <span style={{ color: "var(--text-muted)" }}>적 방어력 (DEF)</span>
                    <b style={{ color: "#fde047" }}>{enemyDef}</b>
                  </div>
                  <input
                    className="sf-range"
                    type="range"
                    min={0}
                    max={3000}
                    step={50}
                    value={enemyDef}
                    style={{ width: "100%" }}
                    onChange={(e) => setEnemyDef(Number(e.target.value))}
                  />
                </div>
                <div>
                  <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11 }}>
                    <span style={{ color: "var(--text-muted)" }}>적 마법저항 (RES)</span>
                    <b style={{ color: "#fde047" }}>{enemyRes}</b>
                  </div>
                  <input
                    className="sf-range"
                    type="range"
                    min={0}
                    max={95}
                    step={5}
                    value={enemyRes}
                    style={{ width: "100%" }}
                    onChange={(e) => setEnemyRes(Number(e.target.value))}
                  />
                </div>
                <div>
                  <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11 }}>
                    <span style={{ color: "var(--text-muted)" }}>취약 (%)</span>
                    <b style={{ color: "#fde047" }}>{fragilePct}%</b>
                  </div>
                  <input
                    className="sf-range"
                    type="range"
                    min={0}
                    max={100}
                    step={5}
                    value={fragilePct}
                    style={{ width: "100%" }}
                    onChange={(e) => setFragilePct(Number(e.target.value))}
                  />
                </div>
                <div>
                  <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11 }}>
                    <span style={{ color: "var(--text-muted)" }}>원소 취약 (%)</span>
                    <b style={{ color: "#fde047" }}>{elemFragilePct}%</b>
                  </div>
                  <input
                    className="sf-range"
                    type="range"
                    min={0}
                    max={100}
                    step={5}
                    value={elemFragilePct}
                    style={{ width: "100%" }}
                    onChange={(e) => setElemFragilePct(Number(e.target.value))}
                  />
                </div>
              </div>
            </div>

            {combatRes && (
              <div className="scroll-list">
                <table className="sf-table">
                  <thead>
                    <tr>
                      <th>전투 지표</th>
                      <th>
                        A: {combatRes.a.loadout.name} S{combatRes.a.loadout.skill_slot} (
                        {combatRes.a.damage_type})
                      </th>
                      <th>
                        B: {combatRes.b.loadout.name} S{combatRes.b.loadout.skill_slot} (
                        {combatRes.b.damage_type})
                      </th>
                      <th>우위</th>
                    </tr>
                  </thead>
                  <tbody>
                    {[
                      ["스킬 유효 공격력", combatRes.a.active_atk, combatRes.b.active_atk],
                      ["타격당 데미지", combatRes.a.hit_damage, combatRes.b.hit_damage],
                      ["스킬 단일 DPS", combatRes.a.active_single_dps, combatRes.b.active_single_dps],
                      ["스킬 광역 DPS", combatRes.a.active_multi_dps, combatRes.b.active_multi_dps],
                      [
                        "비활성 단일 DPS",
                        combatRes.a.inactive_single_dps,
                        combatRes.b.inactive_single_dps,
                      ],
                      ["사이클 단일 DPS", combatRes.a.cycle_single_dps, combatRes.b.cycle_single_dps],
                      ["사이클 광역 DPS", combatRes.a.cycle_multi_dps, combatRes.b.cycle_multi_dps],
                      [
                        "종합 사이클 DPS",
                        combatRes.a.combined_cycle_dps,
                        combatRes.b.combined_cycle_dps,
                      ],
                    ].map(([label, va, vb]) => {
                      const na = Number(va);
                      const nb = Number(vb);
                      const win =
                        Math.abs(na - nb) < 0.5
                          ? "동등"
                          : na > nb
                          ? `A +${(na - nb).toFixed(1)}`
                          : `B +${(nb - na).toFixed(1)}`;
                      return (
                        <tr key={String(label)}>
                          <td>{label}</td>
                          <td
                            style={{
                              fontWeight: na >= nb ? 800 : 400,
                              color: na >= nb ? "#fde047" : undefined,
                            }}
                          >
                            {na.toFixed(1)}
                          </td>
                          <td
                            style={{
                              fontWeight: nb >= na ? 800 : 400,
                              color: nb >= na ? "#fde047" : undefined,
                            }}
                          >
                            {nb.toFixed(1)}
                          </td>
                          <td style={{ color: na >= nb ? "#4ade80" : "#fb923c", fontWeight: 700 }}>
                            {win}
                          </td>
                        </tr>
                      );
                    })}
                    <tr>
                      <td>공격 간격 / 가동률</td>
                      <td>
                        {combatRes.a.attack_interval}s / {(combatRes.a.uptime * 100).toFixed(0)}%
                      </td>
                      <td>
                        {combatRes.b.attack_interval}s / {(combatRes.b.uptime * 100).toFixed(0)}%
                      </td>
                      <td className="panel-sub">
                        {combatRes.a.archetype} vs {combatRes.b.archetype}
                      </td>
                    </tr>
                    <tr>
                      <td>초동 / 사이클(초)</td>
                      <td>
                        {combatRes.a.first_cast_sec}s / {combatRes.a.cycle_sec}s
                      </td>
                      <td>
                        {combatRes.b.first_cast_sec}s / {combatRes.b.cycle_sec}s
                      </td>
                      <td />
                    </tr>
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}

        {/* TAB 4: Full Operator Kit */}
        {subTab === "kit" && (
          <div className="scroll-list" style={{ gap: 10 }}>
            {loadingKit || !kitDetail ? (
              <div className="empty-state-box">
                <span className="spinner-inline" />
                <div className="empty-state-desc">오퍼레이터 상세 정보 로딩 중...</div>
              </div>
            ) : (
              <>
                <div className="stat-box">
                  <div className="stat-label">특성 (Trait)</div>
                  <div style={{ marginTop: 4, lineHeight: 1.5 }}>
                    {kitDetail.trait_description || "-"}
                  </div>
                  {kitDetail.tags.length > 0 && (
                    <div style={{ display: "flex", flexWrap: "wrap", gap: 5, marginTop: 6 }}>
                      {kitDetail.tags.map((t) => (
                        <span key={t} className="tag-chip">
                          {t}
                        </span>
                      ))}
                    </div>
                  )}
                </div>

                <div className="stat-box">
                  <div className="stat-label">재능 (Talents)</div>
                  <div style={{ display: "flex", flexDirection: "column", gap: 6, marginTop: 6 }}>
                    {kitDetail.talents.map((t, i) => (
                      <div key={i}>
                        <b style={{ color: "#fde047" }}>{t.name}</b>
                        <div style={{ fontSize: 12, color: "#d6d3d1", marginTop: 2 }}>
                          {t.description}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="stat-box">
                  <div className="stat-label">스킬 상세 (Skills)</div>
                  <div style={{ display: "flex", flexDirection: "column", gap: 8, marginTop: 6 }}>
                    {kitDetail.skills.map((s) => (
                      <div
                        key={s.slot}
                        style={{
                          padding: 8,
                          border: "1px solid rgba(250,204,21,0.18)",
                        }}
                      >
                        <div
                          style={{
                            display: "flex",
                            justifyContent: "space-between",
                            gap: 8,
                            flexWrap: "wrap",
                          }}
                        >
                          <b style={{ color: "#fde047" }}>
                            S{s.slot}. {s.name}
                          </b>
                          <span className="panel-sub">
                            SP {s.init_sp}/{s.sp_cost} · {formatDuration(s.duration, s.skill_type)} ·{" "}
                            {SKILL_TYPE_KR[s.skill_type] || s.skill_type} (
                            {SP_TYPE_KR[s.sp_type] || s.sp_type})
                          </span>
                        </div>
                        <div style={{ fontSize: 12, marginTop: 4, lineHeight: 1.45 }}>
                          {s.description}
                        </div>
                        {s.sim_summary && (
                          <div
                            style={{
                              marginTop: 5,
                              fontSize: 10.5,
                              color: "#7dd3fc",
                              display: "flex",
                              flexWrap: "wrap",
                              gap: 6,
                              alignItems: "center",
                            }}
                          >
                            <span>⚙ 시뮬 해석: {s.sim_summary}</span>
                            {s.sim_audit_issues?.map((iss, idx) => (
                              <span
                                key={idx}
                                className="tag-chip"
                                style={{
                                  fontSize: 10,
                                  color: iss.severity === "error" ? "#fca5a5" : "#fcd34d",
                                  borderColor:
                                    iss.severity === "error"
                                      ? "rgba(239,68,68,0.5)"
                                      : "rgba(245,158,11,0.45)",
                                }}
                                title={iss.message}
                              >
                                ⚠ {iss.message}
                              </span>
                            ))}
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                </div>

                {kitDetail.modules.module_count > 0 && (
                  <div className="stat-box">
                    <div className="stat-label">
                      모듈 보너스 ({kitDetail.modules.module_names.length || kitDetail.modules.module_count}개)
                    </div>
                    <div style={{ marginTop: 4, fontSize: 12 }}>
                      {kitDetail.modules.module_names.join(", ")} — HP +{kitDetail.modules.bonus_hp},
                      ATK +{kitDetail.modules.bonus_atk}, DEF +{kitDetail.modules.bonus_def}, RES +
                      {kitDetail.modules.bonus_res}, ASPD +{kitDetail.modules.bonus_aspd}
                    </div>
                  </div>
                )}

                {kitDetail.phases.length > 0 && (
                  <div className="stat-box">
                    <div className="stat-label" style={{ marginBottom: 6 }}>
                      정예화별 스탯 성장 구간
                    </div>
                    <table className="sf-table">
                      <thead>
                        <tr>
                          <th>정예화</th>
                          <th>최대 Lv</th>
                          <th>HP</th>
                          <th>ATK</th>
                          <th>DEF</th>
                          <th>코스트 / 저지</th>
                        </tr>
                      </thead>
                      <tbody>
                        {kitDetail.phases.map((p) => (
                          <tr key={p.phase}>
                            <td>E{p.phase}</td>
                            <td>{p.max_level}</td>
                            <td>
                              {p.min_hp} ~ {p.max_hp}
                            </td>
                            <td>
                              {p.min_atk} ~ {p.max_atk}
                            </td>
                            <td>
                              {p.min_def} ~ {p.max_def}
                            </td>
                            <td>
                              {p.cost} / {p.block_cnt}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}

                {kitDetail.tokens.length > 0 && (
                  <div className="stat-box">
                    <div className="stat-label">소환물 (Tokens)</div>
                    {kitDetail.tokens.map((tk) => (
                      <div key={tk.token_id} style={{ marginTop: 4, fontSize: 12 }}>
                        <b style={{ color: "#fde047" }}>{tk.name}</b> ({tk.kind}) — HP {tk.max_hp} ·
                        ATK {tk.atk} · DEF {tk.defense} · DP {tk.cost} · 저지 {tk.block_cnt}
                      </div>
                    ))}
                  </div>
                )}
              </>
            )}
          </div>
        )}

        {/* TAB 5: Integrated Growth Surface / Point Matching */}
        {subTab === "surface" && (
          <SurfaceLabView embeddedOperator={selectedOp} advancedMode={advancedMode} />
        )}
      </div>
    </div>
  );
};
