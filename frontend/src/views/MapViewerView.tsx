import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  api,
  type ActiveLearningQueryItem,
  type BattleEvolutionResponse,
  type BattleSimResult,
  type CustomSquadEvalResponse,
  type DiscoveredClearVariant,
  type EvolutionMode,
  type MineTimingValue,
  type MinSpecResponse,
  type MotifShare,
  type OperatorItem,
  type PatternOnlyResponse,
  type PlacementHint,
  type RedeploySpec,
  type SimplexGateEval,
  type StageDetailResponse,
  type StageEnemyDetail,
  type StageGalleryResponse,
  type StageListItem,
  type TileCell,
  type UnitSpecOverride,
} from "../api/client";
import {
  TacticalMapCanvas,
  type DangerDisplayMode,
  type RangeDisplayMode,
} from "../components/TacticalMapCanvas";
import { getEnumUrlParam, getUrlParam, updateUrlParams } from "../utils/urlState";

const STAGE_TYPES = [
  { id: "ALL", label: "전체" },
  { id: "MAIN", label: "메인" },
  { id: "SUB", label: "서브" },
  { id: "DAILY", label: "물자/칩" },
  { id: "ACTIVITY", label: "이벤트" },
  { id: "ROGUELIKE", label: "통합전략" },
];

const SYM_COLOR: Record<string, string> = {
  M: "#7a8185",
  R: "#d6d3d1",
  A: "#2dd4bf",
  F: "#52585d",
  W: "#18181b",
  H: "#0ea5e9",
  X: "#ef4444",
  B: "#facc15",
  P: "#ec4899",
};

const MINI_TILE_COLOR: Record<string, string> = {
  S: "#ef4444",
  E: "#38bdf8",
  R: "#cbd5e1",
  M: "#64748b",
  A: "#2dd4bf",
  H: "#09090c",
  W: "#0284c7",
  F: "#475569",
  X: "#1e232a",
};

const DIR_LABELS = ["→ 우", "↓ 하", "← 좌", "↑ 상"];

interface TileNote {
  id: string;
  tag: string;
  text: string;
  createdAt: string;
}

interface CustomSquadUnit {
  char_id: string;
  name: string;
  skill_slot: number;
  rarity: number;
  phase: number;
  level: number;
}

type RightTab = "ai" | "patterns" | "active" | "enemies";

export interface IncomingIsContext {
  grade: number;
  relicIds: string[];
  ingots: number;
}

interface Props {
  initialStageId?: string;
  incomingSquad?: string[];
  incomingIsContext?: IncomingIsContext;
  onConsumeIncoming?: () => void;
  advancedMode?: boolean;
}

export const MapViewerView: React.FC<Props> = ({
  initialStageId,
  incomingSquad,
  incomingIsContext,
  onConsumeIncoming,
  advancedMode = false,
}) => {
  const [stageListOpen, setStageListOpen] = useState(true);
  const [restrictOwned, setRestrictOwned] = useState(false);
  const [ownedCount, setOwnedCount] = useState(0);
  const [viewMode, setViewMode] = useState<"detail" | "gallery">(() =>
    getEnumUrlParam("view", ["detail", "gallery"] as const, "detail")
  );
  const [query, setQuery] = useState("");
  const [stageType, setStageType] = useState("ALL");
  const [stages, setStages] = useState<StageListItem[]>([]);
  const [stageTotal, setStageTotal] = useState(0);
  const [loadingMoreStages, setLoadingMoreStages] = useState(false);
  const [galleryPage, setGalleryPage] = useState(1);
  const [galleryData, setGalleryData] = useState<StageGalleryResponse | null>(null);

  const [selectedStageId, setSelectedStageId] = useState(
    () => initialStageId || getUrlParam("stage") || "main_01-07"
  );
  const [isGrade, setIsGrade] = useState<number>(incomingIsContext?.grade || 0);
  const [isRelicIds, setIsRelicIds] = useState<string[]>(incomingIsContext?.relicIds || []);
  const [isIngots, setIsIngots] = useState<number>(incomingIsContext?.ingots || 0);

  const [detail, setDetail] = useState<StageDetailResponse | null>(null);
  const [loadingStage, setLoadingStage] = useState(false);

  const [rightTab, setRightTab] = useState<RightTab>(() =>
    getEnumUrlParam("sub", ["ai", "patterns", "active", "enemies"] as const, "ai")
  );
  const [showDanger, setShowDanger] = useState(false);
  const [showRoutes, setShowRoutes] = useState(true);
  const [showCoords, setShowCoords] = useState(false);
  const [rangeMode, setRangeMode] = useState<RangeDisplayMode>("smart");
  const [isometric3D, setIsometric3D] = useState(true);
  const [activeMotif, setActiveMotif] = useState<MotifShare | null>(null);

  // AI Squad, Simplex Gate Eval & Placements
  const [minSpec, setMinSpec] = useState<MinSpecResponse | null>(null);
  const [squadEval, setSquadEval] = useState<CustomSquadEvalResponse | null>(null);
  const [patternRec, setPatternRec] = useState<PatternOnlyResponse | null>(null);
  const [squad, setSquad] = useState<CustomSquadUnit[]>([]);
  const [placements, setPlacements] = useState<PlacementHint[]>([]);
  const [busyMsg, setBusyMsg] = useState<string>("");
  const [banner, setBanner] = useState<{ kind: "ok" | "error" | "info"; text: string } | null>(
    null
  );

  // Add operator to custom squad
  const [opSearch, setOpSearch] = useState("");
  const [opSearchRes, setOpSearchRes] = useState<OperatorItem[]>([]);

  // Squad recommendation constraints (max squad size + required operators + exploration temperature)
  const [maxSquadSize, setMaxSquadSize] = useState<number>(12);
  const [recTemperature, setRecTemperature] = useState<number>(0.35);
  const [requiredOps, setRequiredOps] = useState<
    { char_id: string; name: string; skill_slot: number; skill_slots: number[] }[]
  >([]);
  const [reqOpSearch, setReqOpSearch] = useState("");
  const [reqOpSearchRes, setReqOpSearchRes] = useState<OperatorItem[]>([]);

  // Manual Placement Mode
  const [manualMode, setManualMode] = useState(false);
  const [manualUnitIdx, setManualUnitIdx] = useState(0);
  const [manualDir, setManualDir] = useState(0);

  // Battle Simulation & Playback + Event Timeline
  const [verifyWithSim, setVerifyWithSim] = useState(true);
  const [challengeMode, setChallengeMode] = useState(false);
  const [dangerMode, setDangerMode] = useState<DangerDisplayMode>("combined");
  const [respectInputOrder, setRespectInputOrder] = useState(true);
  const [lockedRcs, setLockedRcs] = useState<string[]>([]);
  const [editingRedeployRc, setEditingRedeployRc] = useState<string | null>(null);
  const [simResult, setSimResult] = useState<BattleSimResult | null>(null);
  const [evoResult, setEvoResult] = useState<BattleEvolutionResponse | null>(null);
  const [activeEvoClearIdx, setActiveEvoClearIdx] = useState(0);
  const [simSkillTimings, setSimSkillTimings] = useState<Record<string, string>>({});
  const [simRetreatPolicies, setSimRetreatPolicies] = useState<Record<string, string>>({});
  const [simRedeploySpecs, setSimRedeploySpecs] = useState<Record<string, RedeploySpec>>({});
  const [simMineTimings, setSimMineTimings] = useState<Record<string, MineTimingValue>>({});
  const [simUnitSpecs, setSimUnitSpecs] = useState<Record<string, UnitSpecOverride>>({});
  const [evoMode, setEvoMode] = useState<EvolutionMode>("placement");
  const [evoPopSize, setEvoPopSize] = useState<number>(100);
  const [evoMaxGens, setEvoMaxGens] = useState<number>(35);
  const [simDt, setSimDt] = useState<number | undefined>(undefined);
  const [simFrameIdx, setSimFrameIdx] = useState(0);
  const [simPlaying, setSimPlaying] = useState(false);
  const [simSpeed, setSimSpeed] = useState(2);
  const [showSimEvents, setShowSimEvents] = useState(false);
  const [simEventFilter, setSimEventFilter] = useState<"all" | "key" | "danger" | "deploy">("all");
  const [showEvoDetails, setShowEvoDetails] = useState(true);
  const prevLoadedStageRef = useRef<string>("");

  // Enemy Handbook detail selection
  const [selectedEnemy, setSelectedEnemy] = useState<StageEnemyDetail | null>(null);

  // Record save & Copilot export
  const [recordNote, setRecordNote] = useState("");
  const [copilotJsonText, setCopilotJsonText] = useState<string | null>(null);

  // Active Learning
  const [alQueries, setAlQueries] = useState<ActiveLearningQueryItem[]>([]);

  // Tile selection & Local notes
  const [selectedTile, setSelectedTile] = useState<TileCell | null>(null);
  const [noteInput, setNoteInput] = useState("");
  const [noteTag, setNoteTag] = useState("💡기믹");
  const [tileNotes, setTileNotes] = useState<Record<string, TileNote[]>>(() => {
    try {
      return JSON.parse(localStorage.getItem("stonefish_tile_notes_v1") || "{}");
    } catch {
      return {};
    }
  });

  useEffect(() => {
    if (incomingIsContext) {
      setIsGrade(incomingIsContext.grade);
      setIsRelicIds(incomingIsContext.relicIds);
      setIsIngots(incomingIsContext.ingots);
    }
  }, [incomingIsContext]);

  useEffect(() => {
    api
      .getRoster()
      .then((ros) => {
        setRestrictOwned(Boolean(ros.restrict_to_owned));
        setOwnedCount(ros.owned_count || 0);
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (!advancedMode && rightTab === "active") {
      setRightTab("ai");
    }
  }, [advancedMode, rightTab]);

  const handleToggleRestrictOwned = async (next: boolean) => {
    setRestrictOwned(next);
    try {
      const saved = await api.saveRoster({ restrict_to_owned: next });
      setRestrictOwned(saved.restrict_to_owned);
      setOwnedCount(saved.owned_count);
      setBanner({
        kind: "info",
        text: next
          ? `보유 오퍼레이터(${saved.owned_count}명)만 AI 추천에 사용합니다.`
          : "전체 오퍼레이터를 대상으로 AI 추천합니다.",
      });
    } catch (e) {
      setBanner({ kind: "error", text: String(e) });
    }
  };

  const togglePinSquadUnit = (u: CustomSquadUnit) => {
    const exists = requiredOps.some((r) => r.char_id === u.char_id);
    if (exists) {
      setRequiredOps((prev) => prev.filter((r) => r.char_id !== u.char_id));
      return;
    }
    if (requiredOps.length >= 12) return;
    const slots = u.skill_slot > 0 ? [1, 2, 3].filter((s) => s <= Math.max(3, u.skill_slot)) : [0];
    const next = [
      ...requiredOps,
      { char_id: u.char_id, name: u.name, skill_slot: u.skill_slot, skill_slots: slots },
    ];
    setRequiredOps(next);
    if (next.length > maxSquadSize) {
      setMaxSquadSize(Math.min(12, next.length));
    }
  };

  const formatMapCoord = (row: number, col: number): string => {
    if (!detail) return `(${col}, ${row})`;
    return `(${col}, ${detail.rows - 1 - row})`;
  };

  useEffect(() => {
    if (initialStageId && initialStageId !== selectedStageId) {
      setSelectedStageId(initialStageId);
      setViewMode("detail");
    }
  }, [initialStageId]);

  useEffect(() => {
    updateUrlParams({
      sub: rightTab,
      stage: selectedStageId || null,
      view: viewMode === "gallery" ? "gallery" : null,
    });
  }, [rightTab, selectedStageId, viewMode]);

  useEffect(() => {
    if (!incomingSquad || incomingSquad.length === 0 || !detail) return;
    setBusyMsg("전달된 편성 배치 추천 중...");
    api
      .recommendCustomPlacements(detail.stage_id, incomingSquad)
      .then((res) => {
        setPlacements(res.placements);
        const uniq: CustomSquadUnit[] = [];
        for (const p of res.placements) {
          if (!p.is_token && !uniq.some((u) => u.char_id === p.char_id)) {
            uniq.push({
              char_id: p.char_id,
              name: p.name,
              skill_slot: p.skill_slot,
              rarity: 6,
              phase: 2,
              level: 60,
            });
          }
        }
        setSquad(uniq);
        setBanner({
          kind: "ok",
          text: `전달된 편성(${incomingSquad.length}명) 적용 및 자동 배치 완료`,
        });
      })
      .catch((e) => setBanner({ kind: "error", text: String(e) }))
      .finally(() => {
        setBusyMsg("");
        onConsumeIncoming?.();
      });
  }, [incomingSquad, detail]);

  useEffect(() => {
    let alive = true;
    api
      .stages(query, stageType, 200, 0)
      .then((res) => {
        if (alive) {
          setStages(res.items);
          setStageTotal(res.total);
        }
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, [query, stageType]);

  const handleLoadMoreStages = async (loadAll = false) => {
    if (loadingMoreStages || stages.length >= stageTotal) return;
    setLoadingMoreStages(true);
    try {
      const nextLimit = loadAll ? Math.max(200, stageTotal - stages.length) : 200;
      const res = await api.stages(query, stageType, nextLimit, stages.length);
      setStages((prev) => {
        const seen = new Set(prev.map((s) => s.stage_id));
        const merged = [...prev];
        for (const item of res.items) {
          if (!seen.has(item.stage_id)) {
            seen.add(item.stage_id);
            merged.push(item);
          }
        }
        return merged;
      });
      setStageTotal(res.total);
    } catch {
      // ignore transient errors
    } finally {
      setLoadingMoreStages(false);
    }
  };

  useEffect(() => {
    if (viewMode !== "gallery") return;
    let alive = true;
    api
      .stagesGallery(query, stageType, galleryPage, 18)
      .then((res) => {
        if (alive) setGalleryData(res);
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, [viewMode, query, stageType, galleryPage]);

  useEffect(() => {
    if (!selectedStageId) return;
    let alive = true;
    setLoadingStage(true);
    setBanner(null);
    setActiveMotif(null);
    setMinSpec(null);
    setSquadEval(null);
    setPatternRec(null);
    setPlacements([]);
    const stageChanged = prevLoadedStageRef.current !== selectedStageId;
    prevLoadedStageRef.current = selectedStageId;
    setSimResult(null);
    setSimPlaying(false);
    if (stageChanged) {
      setEvoResult(null);
      setActiveEvoClearIdx(0);
      setSimSkillTimings({});
      setSimRetreatPolicies({});
      setSimRedeploySpecs({});
      setSimMineTimings({});
      setSimUnitSpecs({});
      setLockedRcs([]);
      setEditingRedeployRc(null);
      setSimDt(undefined);
      setSelectedTile(null);
      setSelectedEnemy(null);
      setCopilotJsonText(null);
    }
    api
      .stageDetail(selectedStageId, {
        grade: isGrade,
        relicIds: isRelicIds,
        ingots: isIngots,
        challengeMode,
      })
      .then((d) => {
        if (!alive) return;
        setDetail(d);
        if (
          stageChanged &&
          !(incomingSquad && incomingSquad.length > 0) &&
          d.predefined_squad &&
          d.predefined_squad.length > 0
        ) {
          setSquad(d.predefined_squad);
          setPlacements(d.predefined_placements || []);
          const preCnt = (d.predefined_placements || []).length;
          setBanner({
            kind: "info",
            text: `${d.is_predefined ? "고정 편성" : "사전 배치"} 오퍼레이터 ${d.predefined_squad.length}명${
              preCnt > 0 ? ` (맵 사전배치 ${preCnt}기)` : ""
            }을 자동으로 불러왔습니다.`,
          });
        }
      })
      .catch((e) => {
        if (alive) setBanner({ kind: "error", text: String(e) });
      })
      .finally(() => {
        if (alive) setLoadingStage(false);
      });
    return () => {
      alive = false;
    };
  }, [selectedStageId, isGrade, isRelicIds, isIngots, challengeMode]);

  useEffect(() => {
    if (!opSearch.trim()) {
      setOpSearchRes([]);
      return;
    }
    const id = setTimeout(() => {
      api
        .operators(opSearch, "ALL", 12)
        .then((res) => setOpSearchRes(res.items))
        .catch(() => {});
    }, 140);
    return () => clearTimeout(id);
  }, [opSearch]);

  useEffect(() => {
    if (!reqOpSearch.trim()) {
      setReqOpSearchRes([]);
      return;
    }
    const id = setTimeout(() => {
      api
        .operators(reqOpSearch, "ALL", 12)
        .then((res) => setReqOpSearchRes(res.items))
        .catch(() => {});
    }, 140);
    return () => clearTimeout(id);
  }, [reqOpSearch]);

  const handleSimTimeTick = useCallback((idx: number) => {
    setSimFrameIdx(idx);
  }, []);

  const handleSimPlaybackEnd = useCallback(() => {
    setSimPlaying(false);
  }, []);

  // Keyboard shortcuts during simulation playback: Space (Play/Pause), Left/Right (Frame Step)
  useEffect(() => {
    if (!simResult || simResult.frames.length === 0) return;
    const onKeyDown = (ev: KeyboardEvent) => {
      const target = ev.target as HTMLElement | null;
      if (target && target.closest("input, select, textarea, [contenteditable]")) return;
      if (ev.code === "Space") {
        ev.preventDefault();
        setSimPlaying((p) => !p);
      } else if (ev.key === "ArrowLeft") {
        ev.preventDefault();
        setSimPlaying(false);
        setSimFrameIdx((idx) => Math.max(0, idx - 1));
      } else if (ev.key === "ArrowRight") {
        ev.preventDefault();
        setSimPlaying(false);
        setSimFrameIdx((idx) => Math.min(simResult.frames.length - 1, idx + 1));
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [simResult]);

  const seekSimToTime = (timeSec: number) => {
    if (!simResult || simResult.frames.length === 0) return;
    let bestIdx = 0;
    let bestDiff = Math.abs(simResult.frames[0].time_sec - timeSec);
    for (let i = 1; i < simResult.frames.length; i++) {
      const diff = Math.abs(simResult.frames[i].time_sec - timeSec);
      if (diff < bestDiff) {
        bestDiff = diff;
        bestIdx = i;
      }
    }
    setSimPlaying(false);
    setSimFrameIdx(bestIdx);
  };

  const movePlacementOrder = (idx: number, delta: -1 | 1) => {
    setPlacements((prev) => {
      const nextIdx = idx + delta;
      if (nextIdx < 0 || nextIdx >= prev.length) return prev;
      const copy = [...prev];
      const [item] = copy.splice(idx, 1);
      copy.splice(nextIdx, 0, item);
      return copy;
    });
    setSimResult(null);
  };

  const toggleLockTile = (rcKey: string) => {
    setLockedRcs((prev) =>
      prev.includes(rcKey) ? prev.filter((k) => k !== rcKey) : [...prev, rcKey]
    );
  };

  const cycleSquadUnitSkill = async (charId: string) => {
    const curUnit = squad.find((u) => u.char_id === charId);
    if (!curUnit) return;
    const maxSlot = curUnit.rarity >= 6 ? 3 : curUnit.rarity >= 4 ? 2 : 1;
    const nextSlot = curUnit.skill_slot >= maxSlot ? 1 : curUnit.skill_slot + 1;
    setSquad((prev) =>
      prev.map((u) => (u.char_id === charId ? { ...u, skill_slot: nextSlot } : u))
    );
    const placed = placements.find((p) => !p.is_token && p.char_id === charId);
    if (placed && detail) {
      try {
        const updated = await api.manualPlacementRange({
          stage_id: detail.stage_id,
          char_id: charId,
          skill_slot: nextSlot,
          row: placed.row,
          col: placed.col,
          direction: placed.direction,
        });
        setPlacements((prev) =>
          prev.map((p) =>
            !p.is_token && p.char_id === charId ? { ...updated, pre_deployed: p.pre_deployed } : p
          )
        );
      } catch {
        setPlacements((prev) =>
          prev.map((p) => (!p.is_token && p.char_id === charId ? { ...p, skill_slot: nextSlot } : p))
        );
      }
      setSimResult(null);
    }
  };

  const tileCommentCounts = useMemo(() => {
    if (!detail) return {};
    const out: Record<string, number> = {};
    const prefix = `${detail.stage_id}:`;
    for (const [k, list] of Object.entries(tileNotes)) {
      if (k.startsWith(prefix) && list.length > 0) {
        out[k.slice(prefix.length)] = list.length;
      }
    }
    return out;
  }, [detail, tileNotes]);

  const activeTileKey =
    detail && selectedTile ? `${detail.stage_id}:${selectedTile.row},${selectedTile.col}` : "";
  const activeTileNotes = activeTileKey ? tileNotes[activeTileKey] || [] : [];

  const isOpts = useMemo(
    () => ({ grade: isGrade, relicIds: isRelicIds, ingots: isIngots }),
    [isGrade, isRelicIds, isIngots]
  );

  const handleAddNote = () => {
    if (!activeTileKey || !noteInput.trim()) return;
    const next: Record<string, TileNote[]> = {
      ...tileNotes,
      [activeTileKey]: [
        {
          id: `${Date.now()}`,
          tag: noteTag,
          text: noteInput.trim().slice(0, 120),
          createdAt: new Date().toLocaleTimeString("ko-KR", { hour: "2-digit", minute: "2-digit" }),
        },
        ...(tileNotes[activeTileKey] || []),
      ],
    };
    setTileNotes(next);
    setNoteInput("");
    try {
      localStorage.setItem("stonefish_tile_notes_v1", JSON.stringify(next));
    } catch {
      // ignore
    }
  };

  const deployUnitWithExactRange = async (
    unit: CustomSquadUnit,
    row: number,
    col: number,
    direction: number
  ) => {
    if (!detail) return;
    let hint: PlacementHint = {
      char_id: unit.char_id,
      name: unit.name,
      skill_slot: unit.skill_slot,
      row,
      col,
      direction,
      role_tag: "수동 배치",
      is_token: false,
      reason: "사용자 드래그/수동 배치",
      base_range_cells: [[row, col]],
    };
    try {
      hint = await api.manualPlacementRange({
        stage_id: detail.stage_id,
        char_id: unit.char_id,
        skill_slot: unit.skill_slot,
        row,
        col,
        direction,
      });
    } catch {
      // fallback to basic single-cell range
    }
    setPlacements((prev) => {
      const existingIdx = prev.findIndex(
        (p) => !p.is_token && p.char_id === unit.char_id && p.row === row && p.col === col
      );
      if (existingIdx >= 0) {
        // In-place rotation / update at same tile preserves deploy order and policies
        const copy = [...prev];
        copy[existingIdx] = { ...hint, pre_deployed: prev[existingIdx].pre_deployed };
        return copy;
      }
      return [
        ...prev.filter((p) => p.char_id !== unit.char_id && !(p.row === row && p.col === col)),
        hint,
      ];
    });
    setSimResult(null);
    setBanner({
      kind: "ok",
      text: `${unit.name} → ${formatMapCoord(row, col)} ${DIR_LABELS[direction % 4]} 배치 완료`,
    });
  };

  const handleTileClick = (cell: TileCell) => {
    setSelectedTile(cell);
    if (!manualMode || squad.length === 0) return;
    const unit = squad[Math.min(manualUnitIdx, squad.length - 1)];
    if (!unit) return;
    const buildable =
      cell.buildable_type === "MELEE" ||
      cell.buildable_type === "RANGED" ||
      cell.buildable_type === "ALL";
    if (!buildable) {
      setBanner({
        kind: "error",
        text: `${formatMapCoord(cell.row, cell.col)} 타일은 배치 불가입니다.`,
      });
      return;
    }
    void deployUnitWithExactRange(unit, cell.row, cell.col, manualDir);
  };

  const handleDropDeploy = (charId: string, row: number, col: number, direction: number) => {
    const stageCard = detail?.token_cards?.find((tc) => tc.device_id === charId);
    if (stageCard) {
      const placedCount = placements.filter((p) => p.char_id === charId).length;
      const alreadyAtTile = placements.some((p) => p.row === row && p.col === col);
      if (!alreadyAtTile && placedCount >= stageCard.initial_cnt) {
        setBanner({
          kind: "error",
          text: `${stageCard.name} 잔여 수량(${stageCard.initial_cnt}개)을 모두 사용했습니다.`,
        });
        return;
      }
      const blastCells: [number, number][] = [];
      if (stageCard.device_id === "trap_018_bomb") {
        for (const [dr, dc] of [
          [0, 0],
          [-1, 0],
          [1, 0],
          [0, -1],
          [0, 1],
        ]) {
          const nr = row + dr;
          const nc = col + dc;
          if (detail && nr >= 0 && nr < detail.rows && nc >= 0 && nc < detail.cols) {
            blastCells.push([nr, nc]);
          }
        }
      } else {
        blastCells.push([row, col]);
      }
      const mineHint: PlacementHint = {
        char_id: stageCard.device_id,
        name: stageCard.name,
        skill_slot: 0,
        row,
        col,
        direction: 0,
        role_tag: stageCard.name,
        is_token: true,
        token_name: stageCard.name,
        uses_deploy_limit: false,
        reason: stageCard.description,
        base_range_cells: [[row, col]],
        skill_range_cells: blastCells,
      };
      setPlacements((prev) => [
        ...prev.filter((p) => !(p.row === row && p.col === col)),
        mineHint,
      ]);
      setSimResult(null);
      setBanner({
        kind: "ok",
        text: `${stageCard.name} → ${formatMapCoord(row, col)} 설치 완료 (잔여 ${Math.max(
          0,
          stageCard.initial_cnt - (alreadyAtTile ? placedCount : placedCount + 1)
        )}/${stageCard.initial_cnt})`,
      });
      return;
    }
    const unit = squad.find((u) => u.char_id === charId);
    if (!unit) return;
    void deployUnitWithExactRange(unit, row, col, direction);
  };

  const handleRotatePlacement = (p: PlacementHint) => {
    const unit = squad.find((u) => u.char_id === p.char_id) || {
      char_id: p.char_id,
      name: p.name,
      skill_slot: p.skill_slot,
      rarity: 6,
      phase: 2,
      level: 60,
    };
    void deployUnitWithExactRange(unit, p.row, p.col, (p.direction + 1) % 4);
  };

  const handleRetreatPlacement = (p: PlacementHint) => {
    const rcKey = `${p.row},${p.col}`;
    setPlacements((prev) =>
      prev.filter((x) => !(x.char_id === p.char_id && x.row === p.row && x.col === p.col))
    );
    setSimResult(null);
    setSimSkillTimings((prev) => {
      const next = { ...prev };
      delete next[rcKey];
      return next;
    });
    setSimRetreatPolicies((prev) => {
      const next = { ...prev };
      delete next[rcKey];
      return next;
    });
    setSimRedeploySpecs((prev) => {
      const next = { ...prev };
      delete next[rcKey];
      return next;
    });
    setSimMineTimings((prev) => {
      const next = { ...prev };
      delete next[rcKey];
      return next;
    });
    setLockedRcs((prev) => prev.filter((k) => k !== rcKey));
    if (editingRedeployRc === rcKey) setEditingRedeployRc(null);
    setBanner({ kind: "info", text: `${p.name} 퇴각됨` });
  };

  const handleAddRequiredOp = (op: OperatorItem) => {
    if (requiredOps.some((r) => r.char_id === op.char_id)) {
      setReqOpSearch("");
      setReqOpSearchRes([]);
      return;
    }
    if (requiredOps.length >= 12) return;
    const slots = op.skills.length ? op.skills.map((s) => s.slot) : [0];
    const topSk = slots[slots.length - 1];
    const next = [
      ...requiredOps,
      { char_id: op.char_id, name: op.name, skill_slot: topSk, skill_slots: slots },
    ];
    setRequiredOps(next);
    if (next.length > maxSquadSize) {
      setMaxSquadSize(Math.min(12, next.length));
    }
    setReqOpSearch("");
    setReqOpSearchRes([]);
  };

  const handleCycleRequiredSkill = (charId: string) => {
    setRequiredOps((prev) =>
      prev.map((r) => {
        if (r.char_id !== charId || r.skill_slots.length <= 1) return r;
        const idx = r.skill_slots.indexOf(r.skill_slot);
        const nextSlot = r.skill_slots[(idx + 1) % r.skill_slots.length];
        return { ...r, skill_slot: nextSlot };
      })
    );
  };

  const handleMinSpec = async () => {
    if (!detail) return;
    const effMax = Math.max(1, Math.min(12, maxSquadSize));
    const reqPayload = requiredOps
      .slice(0, effMax)
      .map((r) => ({ char_id: r.char_id, skill_slot: r.skill_slot }));
    setBusyMsg(
      `편성·배치 추론 중 (최대 ${effMax}명${reqPayload.length ? ` · 필수 ${reqPayload.length}명` : ""}${
        verifyWithSim ? " · 시뮬 검증" : ""
      })...`
    );
    setBanner(null);
    try {
      const res = await api.minSpecRecommend(detail.stage_id, 0.65, verifyWithSim, {
        ...isOpts,
        maxSquadSize: effMax,
        requiredOperators: reqPayload,
        fillDeployLimit: true,
        temperature: recTemperature,
      });
      setMinSpec(res);
      setSquadEval(null);
      setPatternRec(null);
      setPlacements(res.placements);
      setSquad(
        res.members.map((m) => ({
          char_id: m.char_id,
          name: m.name,
          skill_slot: m.skill_slot,
          rarity: m.rarity,
          phase: m.phase,
          level: m.level,
        }))
      );
      setSimResult(null);
      setEvoResult(null);
      setSimSkillTimings({});
      setSimRetreatPolicies({});
      setSimRedeploySpecs({});
      setSimMineTimings({});
      setSimDt(undefined);
      const simTag =
        res.sim_verified_stars >= 0
          ? ` · 시뮬 ${res.sim_verified_stars > 0 ? `${res.sim_verified_stars}★ 검증` : "미달"}`
          : "";
      setBanner({
        kind: res.sim_verified_stars === 0 ? "info" : "ok",
        text: `편성 추천 완료 (${res.members.length}/${effMax}명${
          reqPayload.length ? ` · 필수 ${reqPayload.length}명 포함` : ""
        }${simTag}) · 예상 클리어율 ${(res.clear_prob * 100).toFixed(1)}% · 핵심 병목: ${
          res.bottleneck_gate_name || "없음"
        }`,
      });
    } catch (e) {
      setBanner({ kind: "error", text: String(e) });
    } finally {
      setBusyMsg("");
    }
  };

  const handleEvaluateSquad = async () => {
    if (!detail || squad.length === 0) return;
    setBusyMsg("현재 편성 Simplex 10-게이트 정밀 평가 중...");
    setBanner(null);
    try {
      const res = await api.evaluateCustomSquad(
        detail.stage_id,
        squad.map((u) => ({
          char_id: u.char_id,
          skill_slot: u.skill_slot,
          phase: u.phase,
          level: u.level,
        })),
        isOpts
      );
      setSquadEval(res);
      setMinSpec(null);
      if (placements.length === 0 && res.placements.length > 0) {
        setPlacements(res.placements);
      }
      setBanner({
        kind: res.clear_prob >= 0.6 ? "ok" : "info",
        text: `현재 편성 예상 클리어율 ${(res.clear_prob * 100).toFixed(1)}% · 최약 병목: ${
          res.bottleneck_gate_name
        } (여유 ${res.bottleneck_margin >= 0 ? "+" : ""}${res.bottleneck_margin})`,
      });
    } catch (e) {
      setBanner({ kind: "error", text: String(e) });
    } finally {
      setBusyMsg("");
    }
  };

  const handlePatternOnly = async () => {
    if (!detail) return;
    const effMax = Math.max(1, Math.min(12, maxSquadSize));
    const reqPayload = requiredOps
      .slice(0, effMax)
      .map((r) => ({ char_id: r.char_id, skill_slot: r.skill_slot }));
    setBusyMsg(`3×3·4×3 패턴 전용 편성 추론 중 (최대 ${effMax}명)...`);
    setBanner(null);
    try {
      const res = await api.patternOnlyRecommend(detail.stage_id, effMax, reqPayload, recTemperature);
      setPatternRec(res);
      setMinSpec(null);
      setSquadEval(null);
      setPlacements(res.placements);
      setSquad(
        res.members.map((m) => ({
          char_id: m.char_id,
          name: m.name,
          skill_slot: m.skill_slot,
          rarity: m.rarity,
          phase: m.phase,
          level: m.level,
        }))
      );
      setSimResult(null);
      setEvoResult(null);
      setSimSkillTimings({});
      setSimRetreatPolicies({});
      setSimRedeploySpecs({});
      setSimMineTimings({});
      setSimDt(undefined);
      setBanner({ kind: "ok", text: res.summary_kr || "패턴 기반 편성 추론 완료" });
    } catch (e) {
      setBanner({ kind: "error", text: String(e) });
    } finally {
      setBusyMsg("");
    }
  };

  const handleRecommendCustomPlacements = async () => {
    if (!detail || squad.length === 0) return;
    setBusyMsg("사용자 편성 자동 배치 추천 중...");
    setBanner(null);
    try {
      const specs = squad.map((u) => `${u.char_id}#S${u.skill_slot}`);
      const res = await api.recommendCustomPlacements(detail.stage_id, specs);
      setPlacements(res.placements);
      setSimResult(null);
      setEvoResult(null);
      setSimSkillTimings({});
      setSimRetreatPolicies({});
      setSimRedeploySpecs({});
      setSimMineTimings({});
      setSimDt(undefined);
      setBanner({ kind: "ok", text: `${res.placements.length}개 배치 자동 추천 완료` });
    } catch (e) {
      setBanner({ kind: "error", text: String(e) });
    } finally {
      setBusyMsg("");
    }
  };

  const handleRunSim = async () => {
    if (!detail || placements.length === 0) {
      setBanner({ kind: "error", text: "먼저 편성과 배치를 생성하거나 하단 독에서 드래그 배치하세요." });
      return;
    }
    setBusyMsg("0.2초 틱 전투 시뮬레이션 실행 중...");
    setBanner(null);
    try {
      const payload = placements.map((p) => ({
        char_id: p.char_id,
        skill_slot: p.skill_slot,
        row: p.row,
        col: p.col,
        direction: p.direction,
        is_token: Boolean(p.is_token),
        token_name: p.token_name || "",
        token_index: p.token_index,
        token_total: p.token_total,
        role_tag: p.role_tag,
        uses_deploy_limit: p.uses_deploy_limit,
        owner_rc: p.owner_rc,
        pre_deployed: Boolean(p.pre_deployed),
        base_range_cells: p.base_range_cells,
        skill_range_cells: p.skill_range_cells,
      }));
      const res = await api.runBattleSim(detail.stage_id, payload, challengeMode, isOpts, respectInputOrder, {
        skill_timings: Object.keys(simSkillTimings).length > 0 ? simSkillTimings : undefined,
        retreat_policies: Object.keys(simRetreatPolicies).length > 0 ? simRetreatPolicies : undefined,
        redeploy_specs: Object.keys(simRedeploySpecs).length > 0 ? simRedeploySpecs : undefined,
        mine_timings: Object.keys(simMineTimings).length > 0 ? simMineTimings : undefined,
        unit_specs: Object.keys(simUnitSpecs).length > 0 ? simUnitSpecs : undefined,
        dt: simDt,
      });
      setSimResult(res);
      setSimFrameIdx(0);
      setSimPlaying(true);
      setBanner({
        kind: res.cleared ? "ok" : "error",
        text: `${res.cleared ? `클리어 ${res.stars}★` : "실패"} · 처치 ${res.enemies_killed}/${res.total_enemies} · ${res.bottleneck_summary_kr}`,
      });
    } catch (e) {
      setBanner({ kind: "error", text: String(e) });
    } finally {
      setBusyMsg("");
    }
  };

  const handleOptimizeSim = async () => {
    if (!detail || placements.length === 0) return;
    setBusyMsg("전투 시뮬레이터 기반 AI 배치 최적화 중...");
    setBanner(null);
    try {
      const payload = placements.map((p) => ({
        char_id: p.char_id,
        skill_slot: p.skill_slot,
        row: p.row,
        col: p.col,
        direction: p.direction,
        is_token: Boolean(p.is_token),
        token_name: p.token_name || "",
        token_index: p.token_index,
        token_total: p.token_total,
        role_tag: p.role_tag,
        uses_deploy_limit: p.uses_deploy_limit,
        owner_rc: p.owner_rc,
        pre_deployed: Boolean(p.pre_deployed),
        base_range_cells: p.base_range_cells,
        skill_range_cells: p.skill_range_cells,
      }));
      const lockedPairs: [number, number][] = lockedRcs
        .map((k) => k.split(",").map(Number))
        .filter((a) => a.length === 2 && !Number.isNaN(a[0]) && !Number.isNaN(a[1]))
        .map((a) => [a[0], a[1]]);
      const res = await api.optimizeBattlePlacements(detail.stage_id, payload, 24, isOpts, {
        skill_timings: Object.keys(simSkillTimings).length > 0 ? simSkillTimings : undefined,
        retreat_policies: Object.keys(simRetreatPolicies).length > 0 ? simRetreatPolicies : undefined,
        locked_rcs: lockedPairs.length > 0 ? lockedPairs : undefined,
      });
      setPlacements(res.placements);
      setEvoResult(null);
      setSimSkillTimings(res.skill_timings || {});
      setSimRetreatPolicies(res.retreat_policies || {});
      setSimRedeploySpecs({});
      setSimMineTimings({});
      setSimDt(undefined);
      setSimResult(res.sim);
      setSimFrameIdx(0);
      setSimPlaying(true);
      setBanner({
        kind: res.sim.cleared ? "ok" : "info",
        text: `${res.summary_kr} (${res.initial_stars}★ → ${res.final_stars}★, 평가 ${res.evals_used}회)`,
      });
    } catch (e) {
      setBanner({ kind: "error", text: String(e) });
    } finally {
      setBusyMsg("");
    }
  };

  const applyDiscoveredClear = (variant: DiscoveredClearVariant, idx: number, summaryOverride?: string) => {
    setActiveEvoClearIdx(idx);
    setPlacements(variant.placements);
    setSimSkillTimings(variant.skill_timings || {});
    setSimRetreatPolicies(variant.retreat_policies || {});
    setSimRedeploySpecs(variant.redeploy_specs || {});
    setSimMineTimings(variant.mine_timings || {});
    setSimUnitSpecs(variant.unit_specs || {});
    setSimDt(variant.sim_dt);
    // Sync squad list when squad-evolution swapped operators
    if (variant.placements.length > 0) {
      const nextSq: CustomSquadUnit[] = [];
      for (const p of variant.placements) {
        if (!p.is_token && !nextSq.some((u) => u.char_id === p.char_id)) {
          const prevU = squad.find((u) => u.char_id === p.char_id);
          const sp = variant.unit_specs?.[p.char_id];
          nextSq.push({
            char_id: p.char_id,
            name: p.name,
            skill_slot: p.skill_slot,
            rarity: prevU?.rarity ?? 6,
            phase: sp?.phase ?? prevU?.phase ?? 2,
            level: sp?.level ?? prevU?.level ?? 60,
          });
        }
      }
      if (nextSq.length > 0) setSquad(nextSq);
    }
    setSimResult(variant.sim);
    setSimFrameIdx(0);
    setSimPlaying(true);
    setBanner({
      kind: variant.sim.cleared && variant.sim.stars >= 3 ? "ok" : variant.sim.cleared ? "info" : "error",
      text:
        summaryOverride ||
        `발견된 클리어 방식 #${variant.rank} (${variant.sim.stars}★ · ${variant.sim.duration_sec}s · Gen ${variant.discovered_gen}) 시뮬레이션 재생 중`,
    });
  };

  const handleEvolveSim = async () => {
    if (!detail) return;
    const sqPayload =
      squad.length > 0
        ? squad.map((u) => ({ char_id: u.char_id, skill_slot: u.skill_slot }))
        : placements
            .filter((p) => !p.is_token)
            .map((p) => ({ char_id: p.char_id, skill_slot: p.skill_slot }));
    if (sqPayload.length === 0) {
      setBanner({ kind: "error", text: "먼저 진화 탐색할 편성(오퍼레이터)을 구성하세요." });
      return;
    }
    const isLowOp = sqPayload.length <= 3;
    const modeLabel =
      evoMode === "squad"
        ? "편성+배치 진화"
        : evoMode === "spec"
        ? "최소 육성(Lv·신뢰) 진화"
        : "배치 진화";
    const eliteCnt = Math.max(10, Math.round(evoPopSize * 0.1));
    setBusyMsg(
      `${modeLabel} 실행 중 (${evoPopSize}개체 × 최대 ${evoMaxGens}세대 · Rust Zero-JSON 병렬${
        isLowOp ? " · 소수 인원 3★" : ""
      })...`
    );
    setBanner(null);
    setEvoResult(null);
    try {
      const lockedPairs: [number, number][] = lockedRcs
        .map((k) => k.split(",").map(Number))
        .filter((a) => a.length === 2 && !Number.isNaN(a[0]) && !Number.isNaN(a[1]))
        .map((a) => [a[0], a[1]]);
      const seedPl =
        placements.length > 0
          ? placements.map((p) => ({
              char_id: p.char_id,
              skill_slot: p.skill_slot,
              row: p.row,
              col: p.col,
              direction: p.direction,
              is_token: Boolean(p.is_token),
              token_name: p.token_name || "",
              pre_deployed: Boolean(p.pre_deployed),
            }))
          : undefined;
      const res = await api.evolveBattlePlacements(detail.stage_id, sqPayload, {
        placements: seedPl,
        lockedRcs: lockedPairs.length > 0 ? lockedPairs : undefined,
        evolutionMode: evoMode,
        candidatePoolSize: 48,
        requiredCharIds: requiredOps.map((r) => r.char_id),
        specOptimizeDirection: "minimize",
        populationSize: evoPopSize,
        eliteCount: eliteCnt,
        offspringPerElite: 9,
        maxGenerations: evoMaxGens,
        maximizeClears: evoMode === "placement" ? !isLowOp : true,
        targetClearRatio: evoMode === "spec" ? 0.95 : 0.7,
        plateauPatience: evoMaxGens >= 25 ? 6 : 3,
        polishGenerations: isLowOp ? 1 : 0,
        challengeMode,
        ...isOpts,
      });
      setEvoResult(res);
      setShowEvoDetails(res.history.length <= 12);
      const discovered = res.discovered_clears || [];
      if (discovered.length > 0) {
        applyDiscoveredClear(discovered[0], 0, res.summary_kr);
      } else {
        setActiveEvoClearIdx(0);
        setPlacements(res.placements);
        setSimSkillTimings(res.skill_timings || {});
        setSimRetreatPolicies(res.retreat_policies || {});
        setSimRedeploySpecs(res.redeploy_specs || {});
        setSimMineTimings(res.mine_timings || {});
        setSimUnitSpecs(res.unit_specs || {});
        setSimDt(res.sim_dt);
        setSimResult(res.sim);
        setSimFrameIdx(0);
        setSimPlaying(true);
        setBanner({
          kind: res.sim.cleared && res.sim.stars >= 3 ? "ok" : res.sim.cleared ? "info" : "error",
          text: res.summary_kr,
        });
      }
    } catch (e) {
      setBanner({ kind: "error", text: String(e) });
    } finally {
      setBusyMsg("");
    }
  };

  const handleSaveRecord = async (cleared: boolean, stars: number) => {
    if (!detail || squad.length === 0) {
      setBanner({ kind: "error", text: "저장할 편성이 비어 있습니다." });
      return;
    }
    setBusyMsg("클리어 기록 저장 중...");
    try {
      const res = await api.addClearRecord({
        stage_id: detail.stage_id,
        squad: squad.map((u) => ({
          char_id: u.char_id,
          skill_slot: u.skill_slot,
          phase: u.phase,
          level: u.level,
        })),
        placements: placements
          .filter((p) => !p.is_token)
          .map((p) => ({
            char_id: p.char_id,
            row: p.row,
            col: p.col,
            direction: p.direction,
          })),
        cleared,
        stars,
        challenge_mode: challengeMode,
        notes: recordNote,
        source: "web_ui",
      });
      setRecordNote("");
      setBanner({ kind: "ok", text: `기록 저장 완료 (${res.record_id})` });
    } catch (e) {
      setBanner({ kind: "error", text: String(e) });
    } finally {
      setBusyMsg("");
    }
  };

  const handleExportCopilot = async () => {
    if (!detail || squad.length === 0) return;
    setBusyMsg("MAA Copilot JSON 생성 중...");
    try {
      const data = await api.exportCopilot({
        stage_id: detail.stage_id,
        squad: squad.map((u) => ({
          char_id: u.char_id,
          skill_slot: u.skill_slot,
          phase: u.phase,
          level: u.level,
        })),
        placements: placements
          .filter((p) => !p.is_token)
          .map((p) => ({
            char_id: p.char_id,
            row: p.row,
            col: p.col,
            direction: p.direction,
          })),
      });
      setCopilotJsonText(JSON.stringify(data, null, 2));
      setBanner({ kind: "ok", text: "MAA Copilot JSON 생성 완료 (복사 가능)" });
    } catch (e) {
      setBanner({ kind: "error", text: String(e) });
    } finally {
      setBusyMsg("");
    }
  };

  const handleLoadActiveLearning = async () => {
    setBusyMsg("정보 이득 기반 능동 학습 질의 생성 중...");
    try {
      const res = await api.activeLearningQueries(detail?.stage_id || "", 5);
      setAlQueries(res.items);
      setBanner({ kind: "ok", text: `능동 학습 실험 질의 ${res.items.length}건 생성` });
    } catch (e) {
      setBanner({ kind: "error", text: String(e) });
    } finally {
      setBusyMsg("");
    }
  };

  const handleTrainSimplex = async () => {
    setBusyMsg("Simplex 클리어 예측 모델 학습 중...");
    try {
      const res = await api.trainSimplex(60);
      setBanner({
        kind: "ok",
        text: `Simplex 학습 완료 (기록 ${res.real_record_count}건 · 정확도 ${(res.real_accuracy * 100).toFixed(1)}%)`,
      });
    } catch (e) {
      setBanner({ kind: "error", text: String(e) });
    } finally {
      setBusyMsg("");
    }
  };

  const handleResetSimplex = async () => {
    setBusyMsg("물리 사전 모델로 초기화 중...");
    try {
      await api.resetSimplex();
      setBanner({ kind: "ok", text: "Simplex 모델 물리 사전 가중치 초기화 완료" });
    } catch (e) {
      setBanner({ kind: "error", text: String(e) });
    } finally {
      setBusyMsg("");
    }
  };

  const handleRebuildCodebook = async () => {
    setBusyMsg("3×3 + 4×3 패턴 코드북 재구축 중...");
    try {
      const res = await api.rebuildCodebook();
      setBanner({
        kind: "ok",
        text: `코드북 재구축 완료 (${res.stages}맵 · 3×3=${res.k_3x3} + 4×3=${res.k_4x3})`,
      });
      if (detail) {
        const refreshed = await api.stageDetail(detail.stage_id, isOpts);
        setDetail(refreshed);
      }
    } catch (e) {
      setBanner({ kind: "error", text: String(e) });
    } finally {
      setBusyMsg("");
    }
  };

  const currentSimFrame =
    simResult && simResult.frames.length > 0
      ? simResult.frames[Math.min(simFrameIdx, simResult.frames.length - 1)]
      : null;

  const activeGates: SimplexGateEval[] =
    (squadEval?.gates || minSpec?.gates || []).filter((g) => g.active);

  // Full-Screen Visual Stage Gallery Mode (MapGalleryPage parity)
  if (viewMode === "gallery") {
    return (
      <div className="sf-panel scroll-col" style={{ height: "100%", gap: 10 }}>
        <div className="panel-heading" style={{ marginBottom: 0, flexWrap: "wrap" }}>
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <h3 className="panel-title">스테이지 썸네일 갤러리</h3>
            <span className="sf-pill">{galleryData?.total || 0}개 맵</span>
          </div>
          <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
            <input
              className="sf-input"
              placeholder="스테이지 검색..."
              value={query}
              onChange={(e) => {
                setQuery(e.target.value);
                setGalleryPage(1);
              }}
              style={{ width: 200 }}
            />
            {STAGE_TYPES.map((t) => (
              <button
                key={t.id}
                className={`sf-btn sm ${stageType === t.id ? "primary" : ""}`}
                onClick={() => {
                  setStageType(t.id);
                  setGalleryPage(1);
                }}
              >
                {t.label}
              </button>
            ))}
            <button className="sf-btn sm" onClick={() => setViewMode("detail")}>
              ← 3D 맵 상세로 복귀
            </button>
          </div>
        </div>

        <div className="scroll-list">
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fill, minmax(220px, 1fr))",
              gap: 10,
            }}
          >
            {galleryData?.items.map((card) => (
              <div
                key={card.stage_id}
                className={`list-card ${selectedStageId === card.stage_id ? "selected" : ""}`}
                style={{ flexDirection: "column", alignItems: "stretch", gap: 6, padding: 10 }}
                onClick={() => {
                  setSelectedStageId(card.stage_id);
                  setViewMode("detail");
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <b style={{ color: "#fde047" }}>{card.code}</b>
                  <span className="tag-chip">{card.stage_type}</span>
                </div>
                <div style={{ fontSize: 11.5, color: "#d6d3d1" }}>{card.name}</div>
                <div
                  style={{
                    height: 92,
                    background: "#070709",
                    border: "1px solid rgba(250,204,21,0.18)",
                    borderRadius: 0,
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "center",
                    padding: 4,
                  }}
                >
                  {card.mini_grid.length > 0 ? (
                    <div
                      style={{
                        display: "grid",
                        gridTemplateColumns: `repeat(${card.cols || 1}, 1fr)`,
                        gap: 1,
                        width: "100%",
                        height: "100%",
                      }}
                    >
                      {card.mini_grid.flat().map((sym, i) => (
                        <div
                          key={i}
                          style={{ background: MINI_TILE_COLOR[sym] || "#1e232a", borderRadius: 0 }}
                        />
                      ))}
                    </div>
                  ) : (
                    <span className="panel-sub">레이아웃 없음</span>
                  )}
                </div>
                <div style={{ fontSize: 10, color: "#78716c", display: "flex", justifyContent: "space-between" }}>
                  <span>
                    {card.rows}×{card.cols}
                  </span>
                  <span>{card.danger_level}</span>
                </div>
              </div>
            ))}
          </div>
        </div>

        {galleryData && (
          <div style={{ display: "flex", justifyContent: "center", alignItems: "center", gap: 8 }}>
            <button
              className="sf-btn sm"
              disabled={galleryPage <= 1}
              onClick={() => setGalleryPage(1)}
            >
              ⏮ 처음
            </button>
            <button
              className="sf-btn sm"
              disabled={galleryPage <= 1}
              onClick={() => setGalleryPage((p) => Math.max(1, p - 1))}
            >
              ◀ 이전
            </button>
            <span className="sf-pill">
              {galleryData.page} / {galleryData.total_pages}
            </span>
            <button
              className="sf-btn sm"
              disabled={galleryPage >= galleryData.total_pages}
              onClick={() => setGalleryPage((p) => Math.min(galleryData.total_pages, p + 1))}
            >
              다음 ▶
            </button>
            <button
              className="sf-btn sm"
              disabled={galleryPage >= galleryData.total_pages}
              onClick={() => setGalleryPage(galleryData.total_pages)}
            >
              끝 ⏭
            </button>
          </div>
        )}
      </div>
    );
  }

  return (
    <div
      className="split-3"
      style={{
        gridTemplateColumns: stageListOpen
          ? "minmax(195px, 225px) minmax(420px, 1fr) minmax(305px, 345px)"
          : "minmax(460px, 1fr) minmax(315px, 360px)",
      }}
    >
      {/* Left: Stage List (Collapsible) */}
      {stageListOpen && (
      <div className="sf-panel scroll-col">
        <div className="panel-heading">
          <h3 className="panel-title">스테이지 탐색</h3>
          <div style={{ display: "flex", gap: 4 }}>
            <button className="sf-btn sm" onClick={() => setViewMode("gallery")}>
              갤러리
            </button>
            <button
              className="sf-btn sm"
              onClick={() => setStageListOpen(false)}
              title="스테이지 목록 접기 (맵 화면 넓히기)"
            >
              ◀
            </button>
          </div>
        </div>
        <input
          className="sf-input"
          placeholder="코드·이름 검색 (1-7, 7-18)..."
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          style={{ marginBottom: 8 }}
        />
        <div style={{ display: "flex", flexWrap: "wrap", gap: 4, marginBottom: 8 }}>
          {STAGE_TYPES.map((t) => (
            <button
              key={t.id}
              className={`sf-btn sm ${stageType === t.id ? "primary" : ""}`}
              onClick={() => setStageType(t.id)}
            >
              {t.label}
            </button>
          ))}
        </div>
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            gap: 4,
            fontSize: 11,
            color: "#a8a29e",
            marginBottom: 6,
          }}
        >
          <span style={{ whiteSpace: "nowrap" }}>
            {stages.length.toLocaleString()} / {stageTotal.toLocaleString()}개
          </span>
          {stages.length < stageTotal && (
            <button
              className="sf-btn sm"
              disabled={loadingMoreStages}
              onClick={() => handleLoadMoreStages(true)}
            >
              {loadingMoreStages ? "로딩 중..." : "전체 로드"}
            </button>
          )}
        </div>
        <div className="scroll-list">
          {stages.map((s) => (
            <div
              key={s.stage_id}
              className={`list-card ${detail?.stage_id === s.stage_id ? "selected" : ""}`}
              onClick={() => setSelectedStageId(s.stage_id)}
              title={s.zone_name ? `${s.zone_name} · ${s.stage_id}` : s.stage_id}
            >
              <div>
                <div style={{ fontWeight: 800, color: "#fde047" }}>{s.code}</div>
                <div style={{ fontSize: 11, color: "#a8a29e" }}>{s.name}</div>
                {s.zone_name && (
                  <div style={{ fontSize: 10, color: "#78716c" }}>{s.zone_name}</div>
                )}
              </div>
              <span className="tag-chip">{s.stage_type || "STAGE"}</span>
            </div>
          ))}
          {stages.length < stageTotal && (
            <button
              className="sf-btn sm primary"
              style={{ width: "100%", marginTop: 6 }}
              disabled={loadingMoreStages}
              onClick={() => handleLoadMoreStages(false)}
            >
              {loadingMoreStages
                ? "불러오는 중..."
                : `더 보기 (+${Math.min(200, stageTotal - stages.length)}개)`}
            </button>
          )}
        </div>
      </div>
      )}

      {/* Center: Interactive 3D Tactical Map + Squad Deployment Dock + Sim Deck */}
      <div className="sf-panel scroll-col" style={{ gap: 8 }}>
        <div className="panel-heading" style={{ marginBottom: 0, flexWrap: "wrap" }}>
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            {!stageListOpen && (
              <button
                className="sf-btn sm"
                onClick={() => setStageListOpen(true)}
                title="스테이지 탐색 목록 펼치기"
              >
                ▶ 스테이지
              </button>
            )}
            <div>
              <h3 className="panel-title">
                {detail ? `[${detail.code}] ${detail.name}` : "스테이지 로딩 중..."}
              </h3>
              {detail && (
                <div className="panel-sub">
                  {detail.rows}×{detail.cols} · 배치상한 {detail.character_limit} · LP{" "}
                  {detail.max_life_point} · 적 {detail.enemy_summary.total_enemies}기 (DEF{" "}
                  {detail.enemy_summary.max_def} / RES {detail.enemy_summary.max_res})
                </div>
              )}
            </div>
          </div>
          <div style={{ display: "flex", gap: 4, flexWrap: "wrap", alignItems: "center" }}>
            <button
              className={`sf-btn sm ${isometric3D ? "primary" : ""}`}
              onClick={() => setIsometric3D((v) => !v)}
            >
              {isometric3D ? "3D" : "2D"}
            </button>
            <button
              className={`sf-btn sm ${showRoutes ? "primary" : ""}`}
              onClick={() => setShowRoutes((v) => !v)}
            >
              경로
            </button>
            {advancedMode && (
              <button
                className={`sf-btn sm ${showCoords ? "primary" : ""}`}
                onClick={() => setShowCoords((v) => !v)}
              >
                좌표
              </button>
            )}
            <button
              className={`sf-btn sm ${showDanger ? "danger" : ""}`}
              onClick={() => setShowDanger((v) => !v)}
            >
              위험도
            </button>
            {showDanger && (
              <select
                className="sf-select"
                style={{ padding: "3px 5px", fontSize: 11 }}
                value={dangerMode}
                onChange={(e) => setDangerMode(e.target.value as DangerDisplayMode)}
                title="위험도 오버레이 모드"
              >
                <option value="combined">통합</option>
                <option value="threat">적 위협</option>
                <option value="exposure">피격 노출</option>
              </select>
            )}
            <select
              className="sf-select"
              style={{ padding: "3px 6px", fontSize: 11 }}
              value={rangeMode}
              onChange={(e) => setRangeMode(e.target.value as RangeDisplayMode)}
              title="사거리 표시 모드"
            >
              <option value="smart">사거리: 스마트</option>
              <option value="all">사거리: 전체</option>
              <option value="skill">사거리: 스킬</option>
              <option value="none">사거리: 숨김</option>
            </select>
            <label
              className="sf-check"
              style={{
                padding: "3px 7px",
                border: challengeMode
                  ? "1px solid rgba(251,146,60,0.65)"
                  : "1px solid rgba(255,255,255,0.16)",
                background: challengeMode ? "rgba(154,52,18,0.3)" : "#171920",
                fontSize: 11,
              }}
              title="강습 작전(Challenge Mode) 스펙으로 시뮬레이션"
            >
              <input
                type="checkbox"
                checked={challengeMode}
                onChange={(e) => setChallengeMode(e.target.checked)}
              />
              강습
            </label>
            {activeMotif && (
              <button className="sf-btn sm" onClick={() => setActiveMotif(null)}>
                패턴 해제
              </button>
            )}
            {advancedMode && (
              <button
                className="sf-btn sm"
                disabled={!detail || Boolean(busyMsg)}
                onClick={handlePatternOnly}
              >
                패턴 추론
              </button>
            )}
            <button
              className="sf-btn sm success"
              disabled={!detail || placements.length === 0 || Boolean(busyMsg)}
              onClick={handleRunSim}
            >
              ▶ 모의전투
            </button>
            <button
              className="sf-btn sm"
              disabled={!detail || placements.length === 0 || Boolean(busyMsg)}
              onClick={handleOptimizeSim}
              title="현재 배치를 시뮬레이터로 반복 평가하여 배치·방향·순서·전술을 자동 최적화"
            >
              🎯 최적화
            </button>
            {advancedMode && (
              <>
                <select
                  className="sf-select"
                  value={evoMode}
                  onChange={(e) => setEvoMode(e.target.value as EvolutionMode)}
                  disabled={Boolean(busyMsg)}
                  title="진화 탐색 모드 (배치 고정 / 편성 변경 / 최소 레벨·신뢰도 탐색)"
                  style={{ padding: "2px 5px", fontSize: 11 }}
                >
                  <option value="placement">배치 진화</option>
                  <option value="squad">편성+배치 진화</option>
                  <option value="spec">최소 육성(Lv·신뢰)</option>
                </select>
                <select
                  className="sf-select"
                  value={evoPopSize}
                  onChange={(e) => setEvoPopSize(Number(e.target.value) || 100)}
                  disabled={Boolean(busyMsg)}
                  title="세대당 진화 개체수 (Rust Zero-JSON: 500개체 ≈ 0.2초/세대)"
                  style={{ padding: "2px 5px", fontSize: 11, width: 76 }}
                >
                  <option value={100}>100개체</option>
                  <option value={200}>200개체</option>
                  <option value={300}>300개체</option>
                  <option value={500}>500개체</option>
                  <option value={1000}>1000개체</option>
                </select>
                <select
                  className="sf-select"
                  value={evoMaxGens}
                  onChange={(e) => setEvoMaxGens(Number(e.target.value) || 35)}
                  disabled={Boolean(busyMsg)}
                  title="진화 탐색 최대 세대 수"
                  style={{ padding: "2px 6px", fontSize: 11, width: 70 }}
                >
                  <option value={10}>10세대</option>
                  <option value={25}>25세대</option>
                  <option value={35}>35세대</option>
                  <option value={50}>50세대</option>
                  <option value={70}>70세대</option>
                </select>
                <button
                  className="sf-btn sm primary"
                  disabled={!detail || (squad.length === 0 && placements.length === 0) || Boolean(busyMsg)}
                  onClick={handleEvolveSim}
                  title="Rust Zero-JSON 병렬 엔진으로 배치·편성·최소 레벨/신뢰도까지 진화 탐색"
                >
                  🧬 진화 탐색
                </button>
              </>
            )}
          </div>
        </div>

        {/* Roguelike Ascension Context Banner when viewing an IS stage */}
        {detail?.roguelike_context && (
          <div
            style={{
              padding: "5px 9px",
              borderRadius: 0,
              border: "1px solid rgba(251,146,60,0.45)",
              background: "rgba(251,146,60,0.10)",
              display: "flex",
              flexWrap: "wrap",
              alignItems: "center",
              gap: 8,
              fontSize: 11,
            }}
          >
            <b style={{ color: "#fdba74" }}>
              🎲 {detail.roguelike_context.theme_short} {detail.roguelike_context.floor}층
              {detail.roguelike_context.is_emergency ? " [긴급]" : ""}
              {detail.roguelike_context.is_boss ? " [보스]" : ""}
            </b>
            <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
              <span>승천:</span>
              <input
                type="number"
                className="sf-input"
                min={0}
                max={18}
                value={isGrade}
                style={{ width: 46, padding: "2px 4px", fontSize: 11 }}
                onChange={(e) => setIsGrade(Math.max(0, Math.min(18, Number(e.target.value) || 0)))}
              />
            </label>
            <span style={{ color: "#fde68a" }}>
              적 HP ×{detail.roguelike_context.all_hp_mult} · ATK ×
              {detail.roguelike_context.all_atk_mult} · DEF ×
              {detail.roguelike_context.all_def_mult}
            </span>
            {isRelicIds.length > 0 && (
              <span className="tag-chip">유물 {isRelicIds.length}개 적용됨</span>
            )}
          </div>
        )}

        {/* Stage Challenge Mode / Rune Modifiers, Predefined Units & Gimmick Audit Notices */}
        {detail?.runes && (() => {
          const rn = detail.runes;
          const chips: string[] = [];
          if (rn.forbid_locations.length > 0) chips.push(`금지타일 ${rn.forbid_locations.length}곳`);
          if (rn.global_lifepoint !== null) chips.push(`목표 LP ${rn.global_lifepoint}`);
          if (rn.global_placable_delta !== 0)
            chips.push(`배치상한 ${rn.global_placable_delta > 0 ? "+" : ""}${rn.global_placable_delta}`);
          if (rn.disable_natural_dp) chips.push("자연 DP 회복 불가");
          else if (Math.abs(rn.cost_recovery_mul - 1) > 0.01)
            chips.push(`DP 회복 ×${rn.cost_recovery_mul}`);
          if (rn.global_kill_dp_gain > 0) chips.push(`처치 시 DP +${rn.global_kill_dp_gain}`);
          if (rn.global_periodic_true_dps > 0)
            chips.push(`환경 트루딜 ${rn.global_periodic_true_dps}/s`);
          if (Math.abs(rn.char_hp_mul - 1) > 0.01) chips.push(`아군 HP ×${rn.char_hp_mul}`);
          if (Math.abs(rn.char_atk_mul - 1) > 0.01) chips.push(`아군 ATK ×${rn.char_atk_mul}`);
          if (Math.abs(rn.char_def_mul - 1) > 0.01) chips.push(`아군 DEF ×${rn.char_def_mul}`);
          if (rn.excluded_professions.length > 0)
            chips.push(`직군 금지: ${rn.excluded_professions.join(", ")}`);
          if (chips.length === 0 && !challengeMode && !(detail.predefined_units?.length)) return null;
          return (
            <div
              style={{
                padding: "4px 8px",
                border: challengeMode
                  ? "1px solid rgba(251,146,60,0.55)"
                  : "1px solid rgba(250,204,21,0.28)",
                background: challengeMode ? "rgba(154,52,18,0.22)" : "rgba(30,24,12,0.45)",
                display: "flex",
                flexWrap: "wrap",
                alignItems: "center",
                gap: 6,
                fontSize: 11,
              }}
            >
              <b style={{ color: challengeMode ? "#fdba74" : "#fde047" }}>
                {challengeMode ? "⚡ 강습 룬 적용" : "📜 스테이지 룬/특수 규칙"}
              </b>
              {chips.map((c) => (
                <span key={c} className="tag-chip" style={{ fontSize: 10 }}>
                  {c}
                </span>
              ))}
              {detail.predefined_units && detail.predefined_units.length > 0 && (
                <button
                  type="button"
                  className="tag-chip"
                  style={{
                    fontSize: 10,
                    borderColor: "rgba(56,189,248,0.45)",
                    color: "#7dd3fc",
                    cursor: detail.predefined_squad?.length ? "pointer" : "default",
                    background: "rgba(14,116,144,0.18)",
                  }}
                  title={`${detail.predefined_units
                    .map((u) => `${u.name} E${u.phase} Lv${u.level}`)
                    .join(", ")}${
                    detail.predefined_squad?.length ? " — 클릭하여 고정/사전 오퍼 다시 채우기" : ""
                  }`}
                  onClick={() => {
                    if (!detail.predefined_squad?.length) return;
                    setSquad(detail.predefined_squad);
                    setPlacements(detail.predefined_placements || []);
                    setBanner({
                      kind: "info",
                      text: `고정/사전 오퍼레이터 ${detail.predefined_squad.length}명을 편성·배치에 다시 적용했습니다.`,
                    });
                  }}
                >
                  고정/사전 오퍼 {detail.predefined_units.length}명 ↻
                </button>
              )}
            </div>
          );
        })()}
        {detail?.gimmick_audit && !detail.gimmick_audit.is_clean && (() => {
          const ga = detail.gimmick_audit;
          const solid = ga.solid_warnings ?? [];
          const tileItems = solid.length > 0
            ? solid.filter((w) => w.category === "tile").map((w) => w.detail)
            : ga.unsupported_tiles;
          const deviceItems = solid.length > 0
            ? solid.filter((w) => w.category === "device").map((w) => w.detail)
            : ga.unsupported_devices;
          const runeItems = solid.length > 0
            ? solid.filter((w) => w.category === "rune").map((w) => w.detail)
            : ga.unsupported_runes;
          const enemyItems = solid.length > 0
            ? solid.filter((w) => w.category === "enemy").map((w) => w.detail)
            : ga.unsupported_enemies;
          return (
            <div
              style={{
                padding: "5px 9px",
                border: "1px solid rgba(245,158,11,0.48)",
                background: "rgba(69,26,3,0.42)",
                fontSize: 10.5,
                color: "#fcd34d",
                display: "flex",
                flexWrap: "wrap",
                gap: 8,
                alignItems: "center",
              }}
              title="시뮬레이터 전투 결과에 영향을 주는 미구현 기믹/적 특성 (Solid Warn)"
            >
              <b>⚠ 미구현 기믹·특성 경고:</b>
              {tileItems.length > 0 && (
                <span>타일({tileItems.join(", ")})</span>
              )}
              {deviceItems.length > 0 && (
                <span>장치({deviceItems.join(", ")})</span>
              )}
              {runeItems.length > 0 && (
                <span>룬({runeItems.join(", ")})</span>
              )}
              {enemyItems.length > 0 && (
                <span>
                  적 특성({enemyItems.slice(0, 4).join(", ")}
                  {enemyItems.length > 4 ? ` 외 ${enemyItems.length - 4}종` : ""})
                </span>
              )}
            </div>
          );
        })()}
        {detail?.gimmick_audit && detail.gimmick_audit.is_clean && (detail.gimmick_audit.stub_warning_count ?? 0) > 0 && (() => {
          const stub = detail.gimmick_audit.stub_warnings ?? [];
          const tileItems = stub.filter((w) => w.category === "tile").map((w) => w.code);
          const deviceItems = stub.filter((w) => w.category === "device").map((w) => w.code);
          const runeItems = stub.filter((w) => w.category === "rune").map((w) => w.code);
          const enemyItems = stub.filter((w) => w.category === "enemy").map((w) => w.detail);
          const waveItems = stub.filter((w) => w.category === "wave").map((w) => w.code);
          return (
            <div
              style={{
                padding: "4px 9px",
                border: "1px solid rgba(100,116,139,0.45)",
                background: "rgba(30,41,59,0.42)",
                fontSize: 10,
                color: "#cbd5e1",
                display: "flex",
                flexWrap: "wrap",
                gap: 8,
                alignItems: "center",
              }}
              title="시뮬레이터에 등록/스텁 처리되었으나 세부 런타임 동작이 아직 미구현인 기믹 (Stub Warn)"
            >
              <b>ℹ 스텁/부분구현 기믹({stub.length}):</b>
              {tileItems.length > 0 && <span>타일({tileItems.slice(0, 4).join(", ")}{tileItems.length > 4 ? ` 외 ${tileItems.length - 4}` : ""})</span>}
              {deviceItems.length > 0 && <span>장치({deviceItems.slice(0, 4).join(", ")}{deviceItems.length > 4 ? ` 외 ${deviceItems.length - 4}` : ""})</span>}
              {runeItems.length > 0 && <span>룬({runeItems.slice(0, 3).join(", ")}{runeItems.length > 3 ? ` 외 ${runeItems.length - 3}` : ""})</span>}
              {enemyItems.length > 0 && <span>적({enemyItems.slice(0, 2).join(", ")}{enemyItems.length > 2 ? ` 외 ${enemyItems.length - 2}` : ""})</span>}
              {waveItems.length > 0 && <span>웨이브({waveItems.join(", ")})</span>}
            </div>
          );
        })()}

        {(busyMsg || banner) && (
          <div
            className={`status-banner ${
              busyMsg ? "" : banner?.kind === "info" ? "" : banner?.kind
            }`}
          >
            {busyMsg || banner?.text}
          </div>
        )}
        {detail && detail.devices === undefined && (
          <div className="status-banner error">
            구버전 API 서버가 실행 중이어서 기믹 장치(devices) 데이터가 수신되지 않았습니다.
            API 서버(`python -m src.main api`)를 재시작한 뒤 새로고침하세요.
          </div>
        )}

        <div style={{ flex: "1 1 320px", minHeight: 280, position: "relative" }}>
          {loadingStage || !detail ? (
            <div style={{ padding: 30, textAlign: "center", color: "#a8a29e" }}>
              3D 타일 격자 로딩 중...
            </div>
          ) : (
            <TacticalMapCanvas
              stage={detail}
              highlightCells={activeMotif ? activeMotif.matched_cells : []}
              placements={placements}
              selectedTile={selectedTile ? [selectedTile.row, selectedTile.col] : null}
              tileCommentCounts={tileCommentCounts}
              showDanger={showDanger}
              dangerMode={dangerMode}
              lockedRcs={lockedRcs}
              showRoutes={showRoutes}
              showCoords={showCoords}
              rangeMode={rangeMode}
              isometric3D={isometric3D}
              simFrame={currentSimFrame}
              simFrames={simResult?.frames ?? null}
              simPlaying={simPlaying}
              simSpeed={simSpeed}
              simFrameIdx={simFrameIdx}
              onSimTimeTick={handleSimTimeTick}
              onSimPlaybackEnd={handleSimPlaybackEnd}
              manualPlaceActive={manualMode}
              onSelectTile={handleTileClick}
              onClickPlacement={handleRetreatPlacement}
              onDropDeploy={handleDropDeploy}
              onRotatePlacement={handleRotatePlacement}
              onRetreatPlacement={handleRetreatPlacement}
            />
          )}
        </div>

        {/* Squad & Stage Card Deployment Dock (Drag card onto 3D tile -> Aim direction -> Release!) */}
        {(squad.length > 0 || (detail?.token_cards && detail.token_cards.length > 0)) && !simResult && (
          <div
            style={{
              padding: "6px 8px",
              border: "1px solid rgba(250,204,21,0.22)",
              borderRadius: 0,
              background: "rgba(10,10,14,0.85)",
              display: "flex",
              alignItems: "center",
              gap: 6,
              overflowX: "auto",
            }}
          >
            <span style={{ fontSize: 10.5, color: "#a8a29e", whiteSpace: "nowrap" }}>
              드래그 배치 독:
            </span>
            {detail?.token_cards?.map((tc) => {
              const used = placements.filter((p) => p.char_id === tc.device_id).length;
              const rem = Math.max(0, tc.initial_cnt - used);
              return (
                <div
                  key={tc.device_id}
                  draggable={rem > 0}
                  onDragStart={(e) => {
                    if (rem <= 0) return;
                    e.dataTransfer.setData(
                      "application/x-stonefish-op",
                      JSON.stringify({ char_id: tc.device_id, name: tc.name, isStageCard: true })
                    );
                  }}
                  title={tc.description}
                  style={{
                    display: "inline-flex",
                    alignItems: "center",
                    gap: 5,
                    padding: "4px 8px",
                    border:
                      rem > 0
                        ? "1px solid rgba(251,146,60,0.7)"
                        : "1px solid rgba(255,255,255,0.16)",
                    background: rem > 0 ? "rgba(154,52,18,0.34)" : "rgba(24,24,30,0.6)",
                    opacity: rem > 0 ? 1 : 0.5,
                    cursor: rem > 0 ? "grab" : "not-allowed",
                    whiteSpace: "nowrap",
                    fontSize: 11,
                  }}
                >
                  <b style={{ color: "#fed7aa" }}>💣 {tc.name}</b>
                  <span style={{ color: "#fde047", fontSize: 10 }}>
                    ×{rem} (DP {tc.cost})
                  </span>
                </div>
              );
            })}
            {squad.map((u) => {
              const placed = placements.find((p) => !p.is_token && p.char_id === u.char_id);
              return (
                <div
                  key={u.char_id}
                  draggable
                  onDragStart={(e) => {
                    e.dataTransfer.setData(
                      "application/x-stonefish-op",
                      JSON.stringify({ char_id: u.char_id, name: u.name })
                    );
                  }}
                  title="3D 맵의 배치 가능 타일로 드래그하면 4방향 에임 후 배치됩니다"
                  style={{
                    display: "inline-flex",
                    alignItems: "center",
                    gap: 5,
                    padding: "4px 8px",
                    borderRadius: 0,
                    border: placed
                      ? "1px solid rgba(74,222,128,0.55)"
                      : "1px solid rgba(250,204,21,0.38)",
                    background: placed ? "rgba(20,83,45,0.28)" : "rgba(28,24,14,0.8)",
                    cursor: "grab",
                    whiteSpace: "nowrap",
                    fontSize: 11,
                  }}
                >
                  <img
                    src={api.assetUrl(`/api/avatar/${u.char_id}`) || undefined}
                    alt=""
                    onError={(e) => {
                      (e.currentTarget as HTMLImageElement).style.display = "none";
                    }}
                    style={{ width: 20, height: 20, borderRadius: 0, objectFit: "cover", border: "1px solid rgba(250,204,21,0.45)" }}
                  />
                  <b style={{ color: "#fafaf9" }}>{u.name}</b>
                  <span style={{ color: "#fde047", fontSize: 10 }}>S{u.skill_slot}</span>
                  {placed && (
                    <span style={{ color: "#4ade80", fontSize: 10 }}>
                      {formatMapCoord(placed.row, placed.col)}
                    </span>
                  )}
                </div>
              );
            })}
          </div>
        )}

        {/* Live Battle Sim Playback Deck + Event Timeline */}
        {simResult && currentSimFrame && (
          <div
            style={{
              padding: "8px 10px",
              border: "1px solid rgba(250,204,21,0.36)",
              borderRadius: 0,
              background: "rgba(12,12,16,0.92)",
              display: "flex",
              flexDirection: "column",
              gap: 6,
              maxHeight: "38vh",
              overflowY: "auto",
              flexShrink: 0,
            }}
          >
            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                flexWrap: "wrap",
                gap: 6,
              }}
            >
              <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                <span
                  className="sf-pill"
                  style={{
                    color: simResult.cleared ? "#bbf7d0" : "#fecdd3",
                    borderColor: simResult.cleared
                      ? "rgba(74,222,128,0.45)"
                      : "rgba(251,113,133,0.45)",
                  }}
                >
                  {simResult.cleared ? `클리어 ${simResult.stars}★` : "방어선 붕괴"}
                </span>
                <span style={{ fontSize: 12, color: "#fde047", fontWeight: 700 }}>
                  t={currentSimFrame.time_sec.toFixed(1)}s · DP {currentSimFrame.dp.toFixed(0)} · 배치{" "}
                  {currentSimFrame.deploy_used}/{currentSimFrame.deploy_limit} · LP{" "}
                  {currentSimFrame.life_points} · 처치 {currentSimFrame.killed}/
                  {currentSimFrame.total_enemies}
                </span>
              </div>
              <div style={{ display: "flex", gap: 4, flexWrap: "wrap" }}>
                <button
                  className="sf-btn sm"
                  title="처음부터 다시 재생"
                  onClick={() => {
                    setSimFrameIdx(0);
                    setSimPlaying(true);
                  }}
                >
                  ↻
                </button>
                <button
                  className="sf-btn sm"
                  title="이전 프레임 (←)"
                  disabled={simFrameIdx <= 0}
                  onClick={() => {
                    setSimPlaying(false);
                    setSimFrameIdx((i) => Math.max(0, i - 1));
                  }}
                >
                  ◀
                </button>
                <button
                  className="sf-btn sm primary"
                  title="재생 / 일시정지 (Space)"
                  onClick={() => setSimPlaying((p) => !p)}
                >
                  {simPlaying ? "⏸ 일시정지" : "▶ 재생"}
                </button>
                <button
                  className="sf-btn sm"
                  title="다음 프레임 (→)"
                  disabled={simFrameIdx >= simResult.frames.length - 1}
                  onClick={() => {
                    setSimPlaying(false);
                    setSimFrameIdx((i) => Math.min(simResult.frames.length - 1, i + 1));
                  }}
                >
                  ▶
                </button>
                <button
                  className="sf-btn sm"
                  onClick={() =>
                    setSimSpeed((s) => (s === 0.5 ? 1 : s === 1 ? 2 : s === 2 ? 4 : 0.5))
                  }
                  title="60fps 키프레임 보간 재생 배속 (0.5x / 1x / 2x / 4x)"
                >
                  {simSpeed}x
                </button>
                <button
                  className={`sf-btn sm ${showSimEvents ? "primary" : ""}`}
                  onClick={() => setShowSimEvents((v) => !v)}
                >
                  이벤트 ({simResult.events.length})
                </button>
                <button
                  className="sf-btn sm"
                  disabled={Boolean(busyMsg)}
                  onClick={handleOptimizeSim}
                >
                  {advancedMode ? "AI 배치 최적화" : "배치 자동 조정"}
                </button>
                {advancedMode && (
                  <button
                    className="sf-btn sm primary"
                    disabled={Boolean(busyMsg)}
                    onClick={handleEvolveSim}
                    title="초기 100개 무작위 배치 → 상위 10개 × 9개 돌연변이(10+90) 진화"
                  >
                    🧬 진화 (100→10×9)
                  </button>
                )}
                <button
                  className="sf-btn sm"
                  onClick={() => {
                    setSimPlaying(false);
                    setSimResult(null);
                  }}
                >
                  닫기
                </button>
              </div>
            </div>
            <input
              className="sf-range"
              type="range"
              min={0}
              max={Math.max(0, simResult.frames.length - 1)}
              value={simFrameIdx}
              onChange={(e) => {
                setSimPlaying(false);
                setSimFrameIdx(Number(e.target.value));
              }}
              style={{ width: "100%" }}
            />
            <div style={{ fontSize: 11, color: "#a8a29e", display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: 6 }}>
              <span>
                진단: {simResult.bottleneck_summary_kr} (소요 {simResult.duration_sec}s · 전투불능{" "}
                {simResult.ally_deaths}회 · 퇴각 {simResult.retreats}회
                {simResult.leaked_count > 0 ? ` · 유실 ${simResult.leaked_count}` : ""})
              </span>
              <span style={{ fontSize: 10, color: "var(--text-dim)" }}>
                ※ 특수 기믹·수동 스킬 타이밍은 일부 근사 계산됩니다
              </span>
            </div>
            {evoResult && (evoResult.discovered_clears?.length ?? 0) > 0 && (
              <div
                style={{
                  marginTop: 4,
                  padding: "7px 10px",
                  border: "1px solid rgba(74,222,128,0.45)",
                  background: "rgba(12,28,18,0.82)",
                  fontSize: 11,
                  color: "#e7e5e4",
                  display: "flex",
                  flexDirection: "column",
                  gap: 6,
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 6 }}>
                  <b style={{ color: "#86efac" }}>
                    ▶ 발견된 클리어 방식 ({evoResult.discovered_clears!.length}종) — 클릭하여 바로 시뮬레이션 재생
                  </b>
                  <button
                    className="sf-btn sm"
                    onClick={() => {
                      const cur = evoResult.discovered_clears![activeEvoClearIdx] || evoResult.discovered_clears![0];
                      if (cur) applyDiscoveredClear(cur, activeEvoClearIdx);
                    }}
                  >
                    ↻ 처음부터 다시 보기
                  </button>
                </div>
                <div style={{ display: "flex", flexWrap: "wrap", gap: 5 }}>
                  {evoResult.discovered_clears!.map((v, idx) => {
                    const isActive = idx === activeEvoClearIdx;
                    const mineCnt = v.placements.filter(
                      (p) => p.char_id === "trap_012_mine" || p.char_id === "trap_018_bomb"
                    ).length;
                    return (
                      <button
                        key={`evo-clear-${v.rank}`}
                        type="button"
                        className={`sf-btn sm ${isActive ? "success" : ""}`}
                        onClick={() => applyDiscoveredClear(v, idx)}
                        style={{
                          fontSize: 11,
                          padding: "3px 8px",
                          borderColor: isActive ? "#4ade80" : "rgba(255,255,255,0.2)",
                        }}
                      >
                        #{v.rank} {v.sim.stars}★ · {v.sim.duration_sec.toFixed(1)}s (Gen {v.discovered_gen})
                        {mineCnt > 0 ? ` · 💣${mineCnt}` : ""}
                        {isActive ? " ● 재생중" : ""}
                      </button>
                    );
                  })}
                </div>
                {(Object.keys(simSkillTimings).length > 0 ||
                  Object.keys(simRetreatPolicies).length > 0 ||
                  Object.keys(simRedeploySpecs).length > 0 ||
                  Object.keys(simMineTimings).length > 0 ||
                  Object.keys(simUnitSpecs).length > 0) && (
                  <div style={{ display: "flex", flexWrap: "wrap", gap: 5, fontSize: 10.5, color: "#d6d3d1" }}>
                    <span style={{ color: "#a8a29e" }}>적용된 전술:</span>
                    {Object.entries(simUnitSpecs).map(([cid, sp]) => {
                      const op = placements.find((p) => !p.is_token && p.char_id === cid);
                      return (
                        <span
                          key={`spec-${cid}`}
                          style={{
                            padding: "1px 6px",
                            background: "rgba(16,185,129,0.16)",
                            border: "1px solid rgba(52,211,153,0.45)",
                            color: "#6ee7b7",
                          }}
                        >
                          📈 {op ? op.name : cid} E{sp.phase} Lv{sp.level} · 신뢰 {sp.favor_percent}%
                        </span>
                      );
                    })}
                    {Object.entries(simSkillTimings).map(([rc, policy]) => {
                      const [rStr, cStr] = rc.split(",");
                      const op = placements.find(
                        (p) => !p.is_token && p.row === Number(rStr) && p.col === Number(cStr)
                      );
                      const pLow = policy.toLowerCase();
                      const pLabel =
                        pLow === "wait_boss_p2"
                          ? "보스 2페 대기"
                          : pLow === "hold_for_boss" || pLow === "save_high_threat"
                          ? "보스 대기"
                          : pLow === "hold_for_wave" || pLow === "save_emergency"
                          ? "웨이브 대기"
                          : pLow === "immediate"
                          ? "즉시 발동"
                          : policy;
                      return (
                        <span
                          key={`sk-${rc}`}
                          style={{
                            padding: "1px 6px",
                            background: "rgba(56,189,248,0.14)",
                            border: "1px solid rgba(56,189,248,0.4)",
                            color: "#7dd3fc",
                          }}
                        >
                          {op ? op.name : `(${cStr},${rStr})`} 스킬: {pLabel}
                        </span>
                      );
                    })}
                    {Object.entries(simRetreatPolicies).map(([rc, policy]) => {
                      const [rStr, cStr] = rc.split(",");
                      const op = placements.find(
                        (p) => !p.is_token && p.row === Number(rStr) && p.col === Number(cStr)
                      );
                      const pLow = policy.toLowerCase();
                      const pLabel =
                        pLow === "retreat_after_skill" || pLow === "after_skill"
                          ? "스킬 후 퇴각"
                          : policy;
                      return (
                        <span
                          key={`ret-${rc}`}
                          style={{
                            padding: "1px 6px",
                            background: "rgba(251,146,60,0.14)",
                            border: "1px solid rgba(251,146,60,0.4)",
                            color: "#fdba74",
                          }}
                        >
                          {op ? op.name : `(${cStr},${rStr})`} {pLabel}
                        </span>
                      );
                    })}
                    {Object.entries(simRedeploySpecs).map(([rc, rd]) => {
                      const [rStr, cStr] = rc.split(",");
                      const op = placements.find(
                        (p) => !p.is_token && p.row === Number(rStr) && p.col === Number(cStr)
                      );
                      return (
                        <span
                          key={`redep-${rc}`}
                          style={{
                            padding: "1px 6px",
                            background: "rgba(192,132,252,0.16)",
                            border: "1px solid rgba(192,132,252,0.45)",
                            color: "#d8b4fe",
                          }}
                        >
                          🔄 {op ? op.name : `(${cStr},${rStr})`} @{Math.round(rd.trigger_time_sec)}s →{" "}
                          {formatMapCoord(rd.new_row, rd.new_col)}
                        </span>
                      );
                    })}
                    {Object.keys(simMineTimings).length > 0 && (() => {
                      const parsed = Object.values(simMineTimings).map((v) =>
                        Array.isArray(v) ? { delay: Number(v[0]) || 0, kills: Number(v[1]) || 0 } : { delay: Number(v) || 0, kills: 0 }
                      );
                      const delayed = parsed.filter((p) => p.delay > 0 || p.kills > 0);
                      if (delayed.length === 0) return null;
                      const delays = delayed.map((p) => p.delay).sort((a, b) => a - b);
                      const hasKills = delayed.some((p) => p.kills > 0);
                      const rangeTxt =
                        delays.length === 1
                          ? `${Math.round(delays[0])}s`
                          : `${Math.round(delays[0])}s~${Math.round(delays[delays.length - 1])}s`;
                      return (
                        <span
                          key="mine-timings-chip"
                          style={{
                            padding: "1px 6px",
                            background: "rgba(250,204,21,0.14)",
                            border: "1px solid rgba(250,204,21,0.45)",
                            color: "#fde047",
                          }}
                        >
                          💣 시간차 지뢰 {delayed.length}개 ({rangeTxt}
                          {hasKills ? " · 킬조건" : ""})
                        </span>
                      );
                    })()}
                  </div>
                )}
              </div>
            )}
            {advancedMode && evoResult && evoResult.history.length > 0 && (
              <div
                style={{
                  marginTop: 4,
                  padding: "8px 10px",
                  border: "1px solid rgba(250,204,21,0.32)",
                  background: "rgba(20,18,12,0.86)",
                  fontSize: 10.5,
                  color: "#e7e5e4",
                  display: "flex",
                  flexDirection: "column",
                  gap: 6,
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 6 }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                    <b style={{ color: "#fde047" }}>
                      🧬 진화 난이도 판정 ({evoResult.population_size}개체 → 상위 {evoResult.elite_count} ×{" "}
                      {evoResult.offspring_per_elite}변이)
                    </b>
                    {evoResult.difficulty && (
                      <span
                        style={{
                          padding: "2px 7px",
                          fontWeight: 700,
                          fontSize: 11,
                          border: "1px solid",
                          borderColor:
                            evoResult.difficulty.grade === "TRIVIAL" || evoResult.difficulty.grade === "EASY"
                              ? "rgba(74,222,128,0.65)"
                              : evoResult.difficulty.grade === "NORMAL"
                              ? "rgba(250,204,21,0.65)"
                              : evoResult.difficulty.grade === "HARD"
                              ? "rgba(251,146,60,0.7)"
                              : "rgba(251,113,133,0.75)",
                          background:
                            evoResult.difficulty.grade === "TRIVIAL" || evoResult.difficulty.grade === "EASY"
                              ? "rgba(20,83,45,0.45)"
                              : evoResult.difficulty.grade === "NORMAL"
                              ? "rgba(113,63,18,0.45)"
                              : evoResult.difficulty.grade === "HARD"
                              ? "rgba(124,45,18,0.45)"
                              : "rgba(136,19,55,0.45)",
                          color:
                            evoResult.difficulty.grade === "TRIVIAL" || evoResult.difficulty.grade === "EASY"
                              ? "#86efac"
                              : evoResult.difficulty.grade === "NORMAL"
                              ? "#fde047"
                              : evoResult.difficulty.grade === "HARD"
                              ? "#fdba74"
                              : "#fda4af",
                        }}
                      >
                        {evoResult.difficulty.label_kr} · {evoResult.difficulty.difficulty_score.toFixed(1)}/100
                      </span>
                    )}
                  </div>
                  <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                    <span style={{ color: "#a8a29e" }}>
                      총 시뮬 {evoResult.total_evals}회 (캐시 {evoResult.cache_hits}) · {evoResult.elapsed_sec}s
                    </span>
                    <button
                      type="button"
                      className="sf-btn sm"
                      onClick={() => setShowEvoDetails((v) => !v)}
                      style={{ padding: "1px 7px", fontSize: 10 }}
                    >
                      {showEvoDetails
                        ? `세대 로그 접기 (${evoResult.history.length}세대) ▴`
                        : `세대 로그 펼치기 (${evoResult.history.length}세대) ▾`}
                    </button>
                  </div>
                </div>

                {showEvoDetails && evoResult.difficulty && (
                  <div
                    style={{
                      display: "grid",
                      gridTemplateColumns: "repeat(auto-fit, minmax(125px, 1fr))",
                      gap: 5,
                    }}
                  >
                    <div style={{ padding: "4px 6px", background: "rgba(12,12,16,0.75)", border: "1px solid rgba(255,255,255,0.08)" }}>
                      <div style={{ color: "#a8a29e", fontSize: 9.5 }}>최대 동시 3★ 개체</div>
                      <b style={{ color: "#86efac", fontSize: 12 }}>
                        {evoResult.difficulty.max_concurrent_3star} / {evoResult.population_size}
                      </b>
                      <span style={{ color: "#a8a29e", fontSize: 9.5 }}>
                        {" "}(고유 {evoResult.difficulty.peak_unique_3star}종)
                      </span>
                    </div>
                    <div style={{ padding: "4px 6px", background: "rgba(12,12,16,0.75)", border: "1px solid rgba(255,255,255,0.08)" }}>
                      <div style={{ color: "#a8a29e", fontSize: 9.5 }}>
                        임계치({evoResult.difficulty.threshold_count}개) 도달
                      </div>
                      <b style={{ color: evoResult.difficulty.threshold_reached ? "#fde047" : "#fb923c", fontSize: 12 }}>
                        {evoResult.difficulty.threshold_reached
                          ? `Gen ${evoResult.difficulty.threshold_gen}`
                          : "미달 (포화)"}
                      </b>
                    </div>
                    <div style={{ padding: "4px 6px", background: "rgba(12,12,16,0.75)", border: "1px solid rgba(255,255,255,0.08)" }}>
                      <div style={{ color: "#a8a29e", fontSize: 9.5 }}>초기 무작위 3★ (Gen 0)</div>
                      <b style={{ color: "#e7e5e4", fontSize: 12 }}>
                        {evoResult.difficulty.gen0_3star_count} / {evoResult.population_size}
                      </b>
                    </div>
                    <div style={{ padding: "4px 6px", background: "rgba(12,12,16,0.75)", border: "1px solid rgba(255,255,255,0.08)" }}>
                      <div style={{ color: "#a8a29e", fontSize: 9.5 }}>최초 3★ 발견 / 종료</div>
                      <b style={{ color: "#e7e5e4", fontSize: 11.5 }}>
                        {evoResult.difficulty.first_3star_gen !== null
                          ? `Gen ${evoResult.difficulty.first_3star_gen}`
                          : "미발견"}
                        {" · "}
                        {evoResult.stop_reason === "threshold_reached"
                          ? "임계 도달"
                          : evoResult.stop_reason === "plateau_saturated"
                          ? "포화 수렴"
                          : "최대 세대"}
                      </b>
                    </div>
                  </div>
                )}

                {showEvoDetails && (
                  <div
                    style={{
                      display: "flex",
                      flexWrap: "wrap",
                      gap: 5,
                      maxHeight: 112,
                      overflowY: "auto",
                      paddingRight: 2,
                    }}
                  >
                    {evoResult.history.map((g) => {
                      const pct = Math.round((g.three_star_count / Math.max(1, g.population_size)) * 100);
                      return (
                        <span
                          key={g.generation}
                          style={{
                            padding: "2px 6px",
                            border:
                              g.three_star_count >= (evoResult.difficulty?.threshold_count ?? 70)
                                ? "1px solid rgba(250,204,21,0.7)"
                                : g.three_star_count > 0
                                ? "1px solid rgba(74,222,128,0.45)"
                                : "1px solid rgba(255,255,255,0.14)",
                            background:
                              g.three_star_count > 0 ? "rgba(20,83,45,0.32)" : "rgba(18,18,22,0.8)",
                            color: g.three_star_count > 0 ? "#86efac" : "#d6d3d1",
                          }}
                        >
                          Gen {g.generation}: 3★ <b>{g.three_star_count}</b>/{g.population_size} ({pct}%) · 클리어{" "}
                          {g.cleared_count} · 최고 {g.best_stars}★ {g.best_kills}/{g.total_enemies}
                        </span>
                      );
                    })}
                  </div>
                )}
              </div>
            )}
            {showSimEvents && (
              <div
                style={{
                  borderTop: "1px solid rgba(250,204,21,0.18)",
                  paddingTop: 5,
                  display: "flex",
                  flexDirection: "column",
                  gap: 4,
                  fontSize: 11,
                }}
              >
                <div style={{ display: "flex", gap: 4, alignItems: "center", flexWrap: "wrap" }}>
                  {(
                    [
                      ["all", "전체"],
                      ["key", "핵심"],
                      ["danger", "유실·전투불능"],
                      ["deploy", "배치·퇴각"],
                    ] as const
                  ).map(([fk, lbl]) => (
                    <button
                      key={fk}
                      className={`sf-btn sm ${simEventFilter === fk ? "primary" : ""}`}
                      style={{ padding: "1px 6px", fontSize: 10 }}
                      onClick={() => setSimEventFilter(fk)}
                    >
                      {lbl}
                    </button>
                  ))}
                  <span style={{ marginLeft: "auto", fontSize: 10, color: "#a8a29e" }}>
                    이벤트 클릭 시 해당 시점으로 이동
                  </span>
                </div>
                <div
                  style={{
                    maxHeight: 120,
                    overflowY: "auto",
                    display: "flex",
                    flexDirection: "column",
                    gap: 2,
                  }}
                >
                  {simResult.events
                    .filter((ev) => {
                      if (simEventFilter === "key") {
                        return [
                          "LEAK",
                          "ALLY_DOWN",
                          "BOSS_SPAWN",
                          "BOSS_KILL",
                          "REVIVE",
                          "PIT_KILL",
                          "REDEPLOY",
                        ].includes(ev.kind);
                      }
                      if (simEventFilter === "danger") {
                        return ev.kind === "LEAK" || ev.kind === "ALLY_DOWN";
                      }
                      if (simEventFilter === "deploy") {
                        return ["DEPLOY", "REDEPLOY", "RETREAT", "MINE"].includes(ev.kind);
                      }
                      return true;
                    })
                    .map((ev, i) => {
                      const isPast = ev.time_sec <= currentSimFrame.time_sec + 0.3;
                      const isDanger = ev.kind === "LEAK" || ev.kind === "ALLY_DOWN";
                      return (
                        <button
                          key={`${ev.time_sec}-${ev.kind}-${i}`}
                          type="button"
                          onClick={() => seekSimToTime(ev.time_sec)}
                          style={{
                            display: "flex",
                            justifyContent: "space-between",
                            alignItems: "center",
                            gap: 6,
                            padding: "2px 5px",
                            background: isDanger
                              ? "rgba(225,29,72,0.14)"
                              : isPast
                              ? "rgba(255,255,255,0.03)"
                              : "transparent",
                            border: "none",
                            borderLeft: isDanger
                              ? "2px solid #f43f5e"
                              : isPast
                              ? "2px solid rgba(250,204,21,0.5)"
                              : "2px solid transparent",
                            color: isPast ? "#e7e5e4" : "#a8a29e",
                            cursor: "pointer",
                            textAlign: "left",
                            fontSize: 11,
                          }}
                        >
                          <span>
                            <b style={{ color: "#fde047" }}>{ev.time_sec.toFixed(1)}s</b>{" "}
                            <span style={{ color: isDanger ? "#fda4af" : "#7dd3fc" }}>[{ev.kind}]</span>{" "}
                            <b>{ev.actor}</b> — {ev.detail}
                          </span>
                          <span style={{ color: "#78716c", flexShrink: 0 }}>
                            {formatMapCoord(ev.pos[1], ev.pos[0])}
                          </span>
                        </button>
                      );
                    })}
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Right: Tactical Inspector Panel (3 tabs in normal mode, 4 in advanced mode) */}
      <div className="sf-panel scroll-col" style={{ gap: 10 }}>
        <div className="subtab-bar">
          <button
            className={`subtab-btn ${rightTab === "ai" ? "active" : ""}`}
            onClick={() => setRightTab("ai")}
          >
            {advancedMode ? "편성·배치·평가" : "편성 · 배치"}
          </button>
          <button
            className={`subtab-btn ${rightTab === "patterns" ? "active" : ""}`}
            onClick={() => setRightTab("patterns")}
          >
            {advancedMode ? "3×3·4×3 패턴" : "지형 · 유사 맵"}
          </button>
          {advancedMode && (
            <button
              className={`subtab-btn ${rightTab === "active" ? "active" : ""}`}
              onClick={() => setRightTab("active")}
            >
              능동학습·모델
            </button>
          )}
          <button
            className={`subtab-btn ${rightTab === "enemies" ? "active" : ""}`}
            onClick={() => setRightTab("enemies")}
          >
            적 도감 · 타일
          </button>
        </div>

        {/* SUBTAB 1: AI Squad, Diagnostics, Placement & Record Save */}
        {rightTab === "ai" && (
          <div className="scroll-list" style={{ gap: 10 }}>
            {(minSpec || squadEval) && (
              <div className="stat-box" style={{ display: "flex", flexDirection: "column", gap: 5 }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <span className="stat-label">
                    {advancedMode
                      ? squadEval
                        ? "사용자 편성 10-게이트 평가"
                        : "Simplex 최소 스펙 추론"
                      : "편성 클리어 진단"}
                  </span>
                  <b style={{ color: "#fde047" }}>
                    예상 클리어율 {(((squadEval?.clear_prob ?? minSpec?.clear_prob) || 0) * 100).toFixed(1)}%
                  </b>
                </div>
                <div style={{ fontSize: 11, color: "#fb923c" }}>
                  {advancedMode ? "최약 병목" : "가장 취약한 항목"}:{" "}
                  {squadEval?.bottleneck_gate_name || minSpec?.bottleneck_gate_name || "없음"}
                </div>
                {activeGates.length > 0 && (
                  <div style={{ display: "flex", flexDirection: "column", gap: 4, marginTop: 2 }}>
                    {activeGates.map((g) => {
                      const pct = Math.max(0, Math.min(100, g.ratio * 65));
                      const ok = g.margin >= 0;
                      return (
                        <div key={g.gate_idx}>
                          <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10 }}>
                            <span style={{ color: "#d6d3d1" }}>{g.gate_name}</span>
                            <span style={{ color: ok ? "#4ade80" : "#fb7185", fontWeight: 700 }}>
                              {advancedMode
                                ? `${g.ratio.toFixed(2)}x (${g.margin >= 0 ? "+" : ""}${g.margin.toFixed(2)})`
                                : ok
                                ? `충분 (${Math.round(g.ratio * 100)}%)`
                                : `부족 (${Math.round(g.ratio * 100)}%)`}
                            </span>
                          </div>
                          <div className="bar-track" style={{ height: 5, marginTop: 1 }}>
                            <div
                              className="bar-fill"
                              style={{
                                width: `${pct}%`,
                                background: ok
                                  ? "linear-gradient(90deg,#15803d,#4ade80)"
                                  : "linear-gradient(90deg,#9f1239,#fb7185)",
                              }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            )}

            {patternRec && (
              <div className="stat-box">
                <div className="stat-label">지형 패턴 기반 추천</div>
                <div style={{ fontSize: 11.5, marginTop: 3 }}>{patternRec.summary_kr}</div>
              </div>
            )}

            {/* Recommendation Settings: Max Squad Size + Owned Roster Toggle */}
            <div className="stat-box" style={{ display: "flex", flexDirection: "column", gap: 7 }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                <b style={{ color: "#fde047", fontSize: 12 }}>AI 편성 추천 설정</b>
                <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                  <label
                    className="sf-check"
                    style={{ fontSize: 10.5, color: restrictOwned ? "#fde047" : "var(--text-muted)" }}
                    title="내 로스터에 등록한 보유 오퍼레이터만으로 편성을 추천합니다"
                  >
                    <input
                      type="checkbox"
                      checked={restrictOwned}
                      onChange={(e) => handleToggleRestrictOwned(e.target.checked)}
                    />
                    보유 오퍼만{ownedCount > 0 ? ` (${ownedCount})` : ""}
                  </label>
                  {advancedMode && (
                    <label
                      className="sf-check"
                      style={{ fontSize: 10.5, color: verifyWithSim ? "#4ade80" : "var(--text-muted)" }}
                      title="추천 결과를 전투 시뮬레이터로 직접 검증하고 미달 시 대체 조합·배치를 탐색합니다"
                    >
                      <input
                        type="checkbox"
                        checked={verifyWithSim}
                        onChange={(e) => setVerifyWithSim(e.target.checked)}
                      />
                      시뮬 검증
                    </label>
                  )}
                </div>
              </div>

              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 4 }}>
                <span style={{ fontSize: 11, color: "var(--text-muted)" }}>최대 인원</span>
                <div style={{ display: "flex", alignItems: "center", gap: 4 }}>
                  {[2, 4, 6, 8, 12].map((preset) => (
                    <button
                      key={preset}
                      type="button"
                      className={`sf-btn sm ${maxSquadSize === preset ? "primary" : ""}`}
                      style={{ padding: "2px 6px", fontSize: 10.5 }}
                      onClick={() => setMaxSquadSize(preset)}
                    >
                      {preset}
                    </button>
                  ))}
                  <input
                    aria-label="최대 편성 인원"
                    type="number"
                    className="sf-input"
                    min={1}
                    max={12}
                    value={maxSquadSize}
                    style={{ width: 44, padding: "2px 5px", fontSize: 11, textAlign: "center" }}
                    onChange={(e) => {
                      const v = Math.max(1, Math.min(12, Number(e.target.value) || 1));
                      setMaxSquadSize(v);
                    }}
                  />
                </div>
              </div>

              {requiredOps.length > 0 && (
                <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                    <span style={{ fontSize: 10.5, color: "var(--gold-light)" }}>
                      📌 필수 포함 오퍼 ({requiredOps.length}/{maxSquadSize})
                    </span>
                    <button
                      type="button"
                      className="sf-btn sm"
                      style={{ fontSize: 10, padding: "2px 6px" }}
                      onClick={() => setRequiredOps([])}
                    >
                      고정 해제
                    </button>
                  </div>
                  <div style={{ display: "flex", flexWrap: "wrap", gap: 4 }}>
                    {requiredOps.map((r, rIdx) => {
                      const overCap = rIdx >= maxSquadSize;
                      return (
                        <span
                          key={r.char_id}
                          className="tag-chip"
                          style={{
                            borderColor: overCap ? "rgba(251,113,133,0.65)" : "rgba(250,204,21,0.7)",
                            background: overCap
                              ? "rgba(159,18,57,0.22)"
                              : "rgba(250,204,21,0.16)",
                            color: overCap ? "#fda4af" : "#fef08a",
                            display: "inline-flex",
                            alignItems: "center",
                            gap: 4,
                          }}
                          title={
                            overCap
                              ? `최대 인원(${maxSquadSize}명) 초과로 추천에서 제외됩니다`
                              : "스킬 클릭 시 S1/S2/S3 전환"
                          }
                        >
                          <span>📌 {r.name}</span>
                          <button
                            type="button"
                            style={{
                              background: "transparent",
                              border: "none",
                              color: "inherit",
                              cursor: "pointer",
                              padding: 0,
                              fontWeight: 700,
                              fontSize: 10.5,
                            }}
                            onClick={() => handleCycleRequiredSkill(r.char_id)}
                          >
                            S{r.skill_slot}
                          </button>
                          <button
                            type="button"
                            aria-label={`${r.name} 필수 포함 제거`}
                            style={{
                              background: "transparent",
                              border: "none",
                              color: "inherit",
                              cursor: "pointer",
                              padding: "0 2px",
                              fontSize: 11,
                            }}
                            onClick={() =>
                              setRequiredOps((prev) => prev.filter((x) => x.char_id !== r.char_id))
                            }
                          >
                            ×
                          </button>
                        </span>
                      );
                    })}
                  </div>
                </div>
              )}

              {advancedMode && (
                <>
                  <input
                    aria-label="필수 포함 오퍼레이터 검색"
                    className="sf-input"
                    placeholder="필수 포함 오퍼 바로 검색 (한글·초성)..."
                    value={reqOpSearch}
                    onChange={(e) => setReqOpSearch(e.target.value)}
                  />
                  {reqOpSearchRes.length > 0 && (
                    <div style={{ display: "flex", flexWrap: "wrap", gap: 4 }}>
                      {reqOpSearchRes.slice(0, 6).map((op) => {
                        const topSk = op.skills.length ? op.skills[op.skills.length - 1].slot : 0;
                        return (
                          <button
                            key={op.char_id}
                            type="button"
                            className="sf-btn sm"
                            onClick={() => handleAddRequiredOp(op)}
                          >
                            📌 {op.name} S{topSk}
                          </button>
                        );
                      })}
                    </div>
                  )}
                </>
              )}

              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6, flexWrap: "wrap" }}>
                <span style={{ fontSize: 11, color: "#a8a29e" }}>추천 다양성 (Temperature)</span>
                <div style={{ display: "flex", gap: 4 }}>
                  {[
                    { label: "고정", val: 0 },
                    { label: "균형", val: 0.35 },
                    { label: "다양", val: 0.75 },
                  ].map((opt) => (
                    <button
                      key={opt.label}
                      type="button"
                      className={`sf-btn sm ${Math.abs(recTemperature - opt.val) < 0.01 ? "primary" : ""}`}
                      style={{ padding: "2px 7px", fontSize: 10.5 }}
                      onClick={() => setRecTemperature(opt.val)}
                      title={`Temperature ${opt.val} — 값이 높을수록 매번 새로운 편성 조합을 탐색합니다`}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
              </div>

              <div style={{ display: "flex", gap: 6 }}>
                <button
                  type="button"
                  className="sf-btn sm primary"
                  style={{ flex: 1 }}
                  disabled={!detail || Boolean(busyMsg)}
                  onClick={handleMinSpec}
                >
                  AI 편성 추천 (최대 {maxSquadSize}명)
                </button>
                {advancedMode && (
                  <button
                    type="button"
                    className="sf-btn sm"
                    disabled={!detail || Boolean(busyMsg)}
                    onClick={handlePatternOnly}
                  >
                    패턴 추론 ({maxSquadSize}명)
                  </button>
                )}
              </div>
            </div>

            {/* Unified Custom Squad Editor (with inline pin toggle!) */}
            <div className="stat-box" style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 4, flexWrap: "wrap" }}>
                <b style={{ color: "#fde047", fontSize: 12 }}>현재 편성 ({squad.length}/{maxSquadSize})</b>
                <div style={{ display: "flex", gap: 4 }}>
                  <button
                    className="sf-btn sm primary"
                    disabled={squad.length === 0 || Boolean(busyMsg)}
                    onClick={handleEvaluateSquad}
                    title="현재 편성의 예상 클리어율과 약점을 진단합니다"
                  >
                    {advancedMode ? "10게이트 평가" : "편성 진단"}
                  </button>
                  <button
                    className="sf-btn sm"
                    disabled={squad.length === 0 || Boolean(busyMsg)}
                    onClick={handleRecommendCustomPlacements}
                    title="현재 편성된 오퍼들의 최적 배치 위치·방향을 자동 계산합니다"
                  >
                    자동 배치
                  </button>
                  <button
                    className="sf-btn sm"
                    onClick={() => {
                      setSquad([]);
                      setPlacements([]);
                      setSquadEval(null);
                    }}
                  >
                    비우기
                  </button>
                </div>
              </div>

              <input
                className="sf-input"
                placeholder="오퍼레이터 검색 후 추가 (한글·초성, 예: ㅅㅂㅇㅅ)..."
                value={opSearch}
                onChange={(e) => setOpSearch(e.target.value)}
              />
              {opSearchRes.length > 0 && (
                <div style={{ display: "flex", flexWrap: "wrap", gap: 4 }}>
                  {opSearchRes.slice(0, 6).map((op) => {
                    const topSk = op.skills.length ? op.skills[op.skills.length - 1].slot : 0;
                    return (
                      <button
                        key={op.char_id}
                        className="sf-btn sm"
                        onClick={() => {
                          if (!squad.some((u) => u.char_id === op.char_id) && squad.length < 12) {
                            setSquad([
                              ...squad,
                              {
                                char_id: op.char_id,
                                name: op.name,
                                skill_slot: topSk,
                                rarity: op.rarity,
                                phase: Math.min(2, op.max_phase),
                                level: Math.min(60, op.max_level),
                              },
                            ]);
                          }
                          setOpSearch("");
                          setOpSearchRes([]);
                        }}
                      >
                        + {op.name} S{topSk}
                      </button>
                    );
                  })}
                </div>
              )}

              {squad.length === 0 ? (
                <div className="panel-sub" style={{ fontSize: 11 }}>
                  위에서 <b>AI 편성 추천</b>을 누르거나 오퍼레이터를 직접 추가하세요. 하단 독 카드를
                  맵으로 드래그해 배치할 수 있습니다.
                </div>
              ) : (
                <>
                  <div style={{ display: "flex", flexWrap: "wrap", gap: 4 }}>
                    {squad.map((u, idx) => {
                      const isPinned = requiredOps.some((r) => r.char_id === u.char_id);
                      return (
                        <span
                          key={u.char_id}
                          className="tag-chip"
                          style={{
                            gap: 4,
                            borderColor:
                              advancedMode && manualMode && manualUnitIdx === idx
                                ? "#fde047"
                                : isPinned
                                ? "rgba(250,204,21,0.75)"
                                : undefined,
                            background:
                              advancedMode && manualMode && manualUnitIdx === idx
                                ? "rgba(250,204,21,0.28)"
                                : isPinned
                                ? "rgba(250,204,21,0.16)"
                                : undefined,
                          }}
                        >
                          <button
                            type="button"
                            title={isPinned ? "필수 포함 고정 해제" : "AI 추천 시 필수 포함으로 고정"}
                            style={{
                              background: "none",
                              border: "none",
                              padding: 0,
                              cursor: "pointer",
                              opacity: isPinned ? 1 : 0.4,
                              fontSize: 10,
                            }}
                            onClick={() => togglePinSquadUnit(u)}
                          >
                            📌
                          </button>
                          <span
                            style={{ cursor: advancedMode && manualMode ? "pointer" : "default" }}
                            onClick={() => {
                              if (advancedMode && manualMode) setManualUnitIdx(idx);
                            }}
                          >
                            {u.name}
                          </span>
                          <button
                            type="button"
                            title="클릭하여 스킬 슬롯(S1/S2/S3) 변경"
                            style={{
                              background: "rgba(250,204,21,0.18)",
                              border: "1px solid rgba(250,204,21,0.45)",
                              color: "#fef08a",
                              padding: "0 4px",
                              cursor: "pointer",
                              fontSize: 10,
                              fontWeight: 700,
                            }}
                            onClick={() => void cycleSquadUnitSkill(u.char_id)}
                          >
                            S{u.skill_slot}
                          </button>
                          {!(advancedMode && manualMode) && (
                            <button
                              type="button"
                              title="편성에서 제거"
                              style={{
                                background: "none",
                                border: "none",
                                color: "#fda4af",
                                padding: 0,
                                cursor: "pointer",
                                fontSize: 11,
                              }}
                              onClick={() => {
                                setSquad(squad.filter((x) => x.char_id !== u.char_id));
                                setPlacements(placements.filter((p) => p.char_id !== u.char_id));
                              }}
                            >
                              ×
                            </button>
                          )}
                        </span>
                      );
                    })}
                  </div>
                  <div className="panel-sub" style={{ fontSize: 10 }}>
                    팁: 칩의 📌을 누르면 다음 AI 추천 시 필수 포함됩니다 · 하단 독에서 맵으로 드래그 배치
                  </div>
                </>
              )}
            </div>

            {/* Tactical Placement Order, Skill Timing, Retreat, Redeploy & Mine Editor */}
            {placements.length > 0 && (
              <div className="stat-box" style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                <div
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "center",
                    gap: 6,
                    flexWrap: "wrap",
                  }}
                >
                  <b style={{ color: "#fde047", fontSize: 12 }}>
                    배치 순서 · 전술 설정 ({placements.length})
                  </b>
                  <label
                    className="sf-check"
                    style={{ fontSize: 10.5 }}
                    title="체크 시 아래 목록 순서대로 배치합니다. 해제하면 시뮬레이터가 웨이브에 맞춰 자동 순서를 계산합니다."
                  >
                    <input
                      type="checkbox"
                      checked={respectInputOrder}
                      onChange={(e) => setRespectInputOrder(e.target.checked)}
                    />
                    배치순서 고정
                  </label>
                </div>

                <div
                  style={{
                    maxHeight: 300,
                    overflowY: "auto",
                    display: "flex",
                    flexDirection: "column",
                    gap: 5,
                  }}
                >
                  {placements.map((p, idx) => {
                    const rcKey = `${p.row},${p.col}`;
                    const isMine = p.char_id === "trap_012_mine" || p.char_id === "trap_018_bomb";
                    const isLocked = lockedRcs.includes(rcKey);
                    const skVal = simSkillTimings[rcKey] || "auto";
                    const retVal = simRetreatPolicies[rcKey] || "auto";
                    const redep = simRedeploySpecs[rcKey];
                    const rawMine = simMineTimings[rcKey];
                    const mineDelay = Array.isArray(rawMine)
                      ? Number(rawMine[0]) || 0
                      : Number(rawMine) || 0;
                    const mineKills = Array.isArray(rawMine) ? Number(rawMine[1]) || 0 : 0;

                    return (
                      <div
                        key={`${p.char_id}-${rcKey}-${idx}`}
                        style={{
                          padding: "5px 7px",
                          border: isLocked
                            ? "1px solid rgba(56,189,248,0.55)"
                            : "1px solid rgba(255,255,255,0.10)",
                          background: "rgba(15,17,23,0.72)",
                          display: "flex",
                          flexDirection: "column",
                          gap: 4,
                          fontSize: 11,
                        }}
                      >
                        <div style={{ display: "flex", alignItems: "center", gap: 4 }}>
                          <span
                            style={{
                              fontFamily: "var(--font-mono)",
                              fontSize: 10,
                              color: "#fde047",
                              minWidth: 20,
                            }}
                          >
                            #{idx + 1}
                          </span>
                          <button
                            type="button"
                            className="sf-btn sm"
                            style={{ padding: "0 4px", fontSize: 9.5 }}
                            disabled={idx === 0}
                            title="배치 순서 위로"
                            onClick={() => movePlacementOrder(idx, -1)}
                          >
                            ▲
                          </button>
                          <button
                            type="button"
                            className="sf-btn sm"
                            style={{ padding: "0 4px", fontSize: 9.5 }}
                            disabled={idx === placements.length - 1}
                            title="배치 순서 아래로"
                            onClick={() => movePlacementOrder(idx, 1)}
                          >
                            ▼
                          </button>
                          <b style={{ color: p.is_token ? "#7dd3fc" : "#f5f5f4" }}>
                            {isMine
                              ? p.char_id === "trap_018_bomb"
                                ? "폭탄"
                                : "방해지뢰"
                              : p.is_token && p.token_name
                              ? p.token_name
                              : p.name}
                          </b>
                          {!p.is_token && (
                            <span style={{ color: "#fde047", fontSize: 10 }}>S{p.skill_slot}</span>
                          )}
                          <span style={{ color: "#a8a29e", fontSize: 10 }}>
                            {formatMapCoord(p.row, p.col)} {DIR_LABELS[p.direction % 4]}
                          </span>
                          <div style={{ marginLeft: "auto", display: "flex", gap: 3 }}>
                            <button
                              type="button"
                              className={`sf-btn sm ${isLocked ? "primary" : ""}`}
                              style={{ padding: "0 5px", fontSize: 10 }}
                              title={
                                isLocked
                                  ? "타일 고정 해제"
                                  : "최적화/진화 탐색 시 이 배치를 고정 유지"
                              }
                              onClick={() => toggleLockTile(rcKey)}
                            >
                              {isLocked ? "🔒" : "🔓"}
                            </button>
                            {!isMine && (
                              <button
                                type="button"
                                className="sf-btn sm"
                                style={{ padding: "0 5px", fontSize: 10 }}
                                title="방향 회전"
                                onClick={() => handleRotatePlacement(p)}
                              >
                                ↻
                              </button>
                            )}
                            <button
                              type="button"
                              className="sf-btn sm danger"
                              style={{ padding: "0 5px", fontSize: 10 }}
                              title="배치 제거"
                              onClick={() => handleRetreatPlacement(p)}
                            >
                              ×
                            </button>
                          </div>
                        </div>

                        {!p.is_token && (
                          <div style={{ display: "flex", flexWrap: "wrap", gap: 4, alignItems: "center" }}>
                            <select
                              className="sf-select"
                              title="스킬 발동 타이밍"
                              style={{ padding: "2px 4px", fontSize: 10, flex: "1 1 88px" }}
                              value={skVal}
                              onChange={(e) => {
                                const v = e.target.value;
                                setSimSkillTimings((prev) => {
                                  const next = { ...prev };
                                  if (v === "auto") delete next[rcKey];
                                  else next[rcKey] = v;
                                  return next;
                                });
                              }}
                            >
                              <option value="auto">스킬: 자동(위협감지)</option>
                              <option value="immediate">스킬: 즉시발동</option>
                              <option value="save_high_threat">스킬: 강적대기</option>
                              <option value="save_emergency">스킬: 위기대응</option>
                              <option value="wait_boss_p2">스킬: 보스2페대기</option>
                            </select>

                            <select
                              className="sf-select"
                              title="퇴각 정책"
                              style={{ padding: "2px 4px", fontSize: 10, flex: "1 1 82px" }}
                              value={retVal}
                              onChange={(e) => {
                                const v = e.target.value;
                                setSimRetreatPolicies((prev) => {
                                  const next = { ...prev };
                                  if (v === "auto") delete next[rcKey];
                                  else next[rcKey] = v;
                                  return next;
                                });
                              }}
                            >
                              <option value="auto">퇴각: 자동</option>
                              <option value="keep">퇴각: 유지</option>
                              <option value="swap_out">퇴각: 교대퇴각</option>
                              <option value="after_skill">퇴각: 스킬후퇴각</option>
                              <option value="lane_clear">퇴각: 라인종료퇴각</option>
                            </select>

                            <button
                              type="button"
                              className={`sf-btn sm ${redep ? "primary" : ""}`}
                              style={{ padding: "2px 5px", fontSize: 10 }}
                              title="중간 재배치(시간 트리거 + 목표 타일) 설정"
                              onClick={() =>
                                setEditingRedeployRc((cur) => (cur === rcKey ? null : rcKey))
                              }
                            >
                              {redep ? `🔄 @${Math.round(redep.trigger_time_sec)}s` : "🔄 재배치"}
                            </button>
                          </div>
                        )}

                        {!p.is_token && editingRedeployRc === rcKey && detail && (
                          <div
                            style={{
                              padding: "4px 6px",
                              background: "rgba(88,28,135,0.18)",
                              border: "1px solid rgba(192,132,252,0.38)",
                              display: "flex",
                              flexWrap: "wrap",
                              gap: 4,
                              alignItems: "center",
                              fontSize: 10,
                            }}
                          >
                            <label style={{ display: "inline-flex", alignItems: "center", gap: 2 }}>
                              <span>시각(s)</span>
                              <input
                                type="number"
                                className="sf-input"
                                min={1}
                                max={600}
                                value={redep ? Math.round(redep.trigger_time_sec) : 60}
                                style={{ width: 46, padding: "1px 3px", fontSize: 10 }}
                                onChange={(e) => {
                                  const sec = Math.max(1, Number(e.target.value) || 60);
                                  setSimRedeploySpecs((prev) => ({
                                    ...prev,
                                    [rcKey]: {
                                      trigger_time_sec: sec,
                                      trigger_kills: redep?.trigger_kills ?? 0,
                                      new_row: redep?.new_row ?? p.row,
                                      new_col: redep?.new_col ?? p.col,
                                      new_direction: redep?.new_direction ?? p.direction,
                                    },
                                  }));
                                }}
                              />
                            </label>
                            <label style={{ display: "inline-flex", alignItems: "center", gap: 2 }}>
                              <span>X</span>
                              <input
                                type="number"
                                className="sf-input"
                                min={0}
                                max={Math.max(0, detail.cols - 1)}
                                value={redep ? redep.new_col : p.col}
                                style={{ width: 38, padding: "1px 3px", fontSize: 10 }}
                                onChange={(e) => {
                                  const nc = Math.max(
                                    0,
                                    Math.min(detail.cols - 1, Number(e.target.value) || 0)
                                  );
                                  setSimRedeploySpecs((prev) => ({
                                    ...prev,
                                    [rcKey]: {
                                      trigger_time_sec: redep?.trigger_time_sec ?? 60,
                                      trigger_kills: redep?.trigger_kills ?? 0,
                                      new_row: redep?.new_row ?? p.row,
                                      new_col: nc,
                                      new_direction: redep?.new_direction ?? p.direction,
                                    },
                                  }));
                                }}
                              />
                            </label>
                            <label style={{ display: "inline-flex", alignItems: "center", gap: 2 }}>
                              <span>Y</span>
                              <input
                                type="number"
                                className="sf-input"
                                min={0}
                                max={Math.max(0, detail.rows - 1)}
                                value={detail.rows - 1 - (redep ? redep.new_row : p.row)}
                                style={{ width: 38, padding: "1px 3px", fontSize: 10 }}
                                onChange={(e) => {
                                  const unityY = Math.max(
                                    0,
                                    Math.min(detail.rows - 1, Number(e.target.value) || 0)
                                  );
                                  const nr = detail.rows - 1 - unityY;
                                  setSimRedeploySpecs((prev) => ({
                                    ...prev,
                                    [rcKey]: {
                                      trigger_time_sec: redep?.trigger_time_sec ?? 60,
                                      trigger_kills: redep?.trigger_kills ?? 0,
                                      new_row: nr,
                                      new_col: redep?.new_col ?? p.col,
                                      new_direction: redep?.new_direction ?? p.direction,
                                    },
                                  }));
                                }}
                              />
                            </label>
                            <select
                              className="sf-select"
                              style={{ padding: "1px 3px", fontSize: 10 }}
                              value={redep ? redep.new_direction : p.direction}
                              onChange={(e) => {
                                const nd = Number(e.target.value) % 4;
                                setSimRedeploySpecs((prev) => ({
                                  ...prev,
                                  [rcKey]: {
                                    trigger_time_sec: redep?.trigger_time_sec ?? 60,
                                    trigger_kills: redep?.trigger_kills ?? 0,
                                    new_row: redep?.new_row ?? p.row,
                                    new_col: redep?.new_col ?? p.col,
                                    new_direction: nd,
                                  },
                                }));
                              }}
                            >
                              {DIR_LABELS.map((dl, di) => (
                                <option key={dl} value={di}>
                                  {dl}
                                </option>
                              ))}
                            </select>
                            {redep && (
                              <button
                                type="button"
                                className="sf-btn sm danger"
                                style={{ padding: "1px 5px", fontSize: 10 }}
                                onClick={() => {
                                  setSimRedeploySpecs((prev) => {
                                    const next = { ...prev };
                                    delete next[rcKey];
                                    return next;
                                  });
                                  setEditingRedeployRc(null);
                                }}
                              >
                                해제
                              </button>
                            )}
                          </div>
                        )}

                        {isMine && (
                          <div style={{ display: "flex", gap: 6, alignItems: "center", fontSize: 10 }}>
                            <label style={{ display: "inline-flex", alignItems: "center", gap: 3 }}>
                              <span>배치 지연(s)</span>
                              <input
                                type="number"
                                className="sf-input"
                                min={0}
                                max={600}
                                value={mineDelay}
                                style={{ width: 48, padding: "1px 4px", fontSize: 10 }}
                                onChange={(e) => {
                                  const dSec = Math.max(0, Number(e.target.value) || 0);
                                  setSimMineTimings((prev) => {
                                    const next = { ...prev };
                                    if (dSec === 0 && mineKills === 0) delete next[rcKey];
                                    else next[rcKey] = [dSec, mineKills];
                                    return next;
                                  });
                                }}
                              />
                            </label>
                            <label style={{ display: "inline-flex", alignItems: "center", gap: 3 }}>
                              <span>최소 처치</span>
                              <input
                                type="number"
                                className="sf-input"
                                min={0}
                                max={500}
                                value={mineKills}
                                style={{ width: 46, padding: "1px 4px", fontSize: 10 }}
                                onChange={(e) => {
                                  const kCnt = Math.max(0, Number(e.target.value) || 0);
                                  setSimMineTimings((prev) => {
                                    const next = { ...prev };
                                    if (mineDelay === 0 && kCnt === 0) delete next[rcKey];
                                    else next[rcKey] = [mineDelay, kCnt];
                                    return next;
                                  });
                                }}
                              />
                            </label>
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              </div>
            )}

            {/* Manual Click-Placement Controls (Advanced Mode only; drag-aim dock handles normal use) */}
            {advancedMode && (
              <div className="stat-box" style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <label className="sf-check">
                    <input
                      type="checkbox"
                      checked={manualMode}
                      onChange={(e) => setManualMode(e.target.checked)}
                    />
                    <b>클릭 배치 모드</b>
                  </label>
                  <span className="panel-sub" style={{ fontSize: 10 }}>
                    오퍼 클릭 → 방향 선택 → 타일 클릭
                  </span>
                </div>
                {manualMode && (
                  <div style={{ display: "flex", gap: 4 }}>
                    {DIR_LABELS.map((dl, dIdx) => (
                      <button
                        key={dl}
                        className={`sf-btn sm ${manualDir === dIdx ? "primary" : ""}`}
                        style={{ flex: 1 }}
                        onClick={() => setManualDir(dIdx)}
                      >
                        {dl}
                      </button>
                    ))}
                  </div>
                )}
              </div>
            )}

            {/* Clear Record Save & MAA Copilot Export */}
            <div className="stat-box" style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              <b style={{ color: "#fde047", fontSize: 12 }}>공략 기록 저장 · MAA 내보내기</b>
              <input
                className="sf-input"
                placeholder="전술 메모 (예: 2웨이브 보스 시점 스킬)..."
                value={recordNote}
                onChange={(e) => setRecordNote(e.target.value)}
              />
              <div style={{ display: "flex", gap: 5, flexWrap: "wrap" }}>
                <button
                  className="sf-btn sm success"
                  style={{ flex: 1 }}
                  disabled={squad.length === 0 || Boolean(busyMsg)}
                  onClick={() => handleSaveRecord(true, 3)}
                >
                  3★ 클리어 저장
                </button>
                {advancedMode && (
                  <button
                    className="sf-btn sm danger"
                    style={{ flex: 1 }}
                    disabled={squad.length === 0 || Boolean(busyMsg)}
                    onClick={() => handleSaveRecord(false, 0)}
                    title="AI 학습용 실패 경계 데이터로 저장"
                  >
                    실패(경계) 저장
                  </button>
                )}
                <button
                  className="sf-btn sm"
                  disabled={squad.length === 0 || Boolean(busyMsg)}
                  onClick={handleExportCopilot}
                >
                  Copilot JSON
                </button>
              </div>
              {copilotJsonText && (
                <textarea className="sf-textarea" rows={6} readOnly value={copilotJsonText} />
              )}
            </div>
          </div>
        )}

        {/* SUBTAB 2: Terrain Patterns & Similar Stages */}
        {rightTab === "patterns" && (
          <div className="scroll-list" style={{ gap: 8 }}>
            {advancedMode ? (
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <div className="panel-sub">
                  {detail
                    ? `재현율 ${(detail.patterns.fidelity * 100).toFixed(1)}% · 3×3(${detail.patterns.total_patches_3x3}) + 4×3(${detail.patterns.total_patches_4x3})`
                    : "-"}
                </div>
                <button
                  className="sf-btn sm"
                  disabled={Boolean(busyMsg)}
                  onClick={handleRebuildCodebook}
                >
                  코드북 재학습
                </button>
              </div>
            ) : (
              <div className="panel-sub">
                지형 카드를 클릭하면 맵 위에서 해당 위치가 하이라이트됩니다.
              </div>
            )}

            {detail?.patterns.dominant_motifs.map((m) => {
              const isSel = activeMotif?.motif_id === m.motif_id;
              return (
                <div
                  key={m.motif_id}
                  className={`list-card ${isSel ? "selected" : ""}`}
                  onClick={() => setActiveMotif(isSel ? null : m)}
                >
                  <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                    <div
                      style={{
                        display: "grid",
                        gridTemplateColumns: `repeat(${m.preview_grid[0]?.length || 3}, 7px)`,
                        gap: 1,
                        padding: 2,
                        background: "#070709",
                        border: "1px solid rgba(250,204,21,0.28)",
                      }}
                    >
                      {m.preview_grid.flat().map((sym, i) => (
                        <div
                          key={i}
                          style={{ width: 7, height: 7, background: SYM_COLOR[sym] || "#333" }}
                        />
                      ))}
                    </div>
                    <div>
                      <div style={{ fontWeight: 700, fontSize: 12, color: "#fafaf9" }}>
                        {m.name_kr}
                      </div>
                      <div style={{ fontSize: 10.5, color: "#a8a29e" }}>{m.tactical_role_hint}</div>
                    </div>
                  </div>
                  <div style={{ textAlign: "right", flexShrink: 0 }}>
                    <span className={`tag-chip ${m.scale_label === "4×3" ? "scale-4x3" : ""}`}>
                      {m.scale_label}
                    </span>
                    <div style={{ fontSize: 10.5, color: "#fde047", marginTop: 2 }}>
                      {(m.share_ratio * 100).toFixed(0)}% ({m.patch_count})
                    </div>
                  </div>
                </div>
              );
            })}

            {detail && detail.patterns.similar_stages.length > 0 && (
              <div style={{ borderTop: "1px solid rgba(250,204,21,0.18)", paddingTop: 8 }}>
                <div style={{ fontWeight: 800, color: "#fde047", fontSize: 12, marginBottom: 6 }}>
                  구조가 유사한 스테이지 (클릭 이동)
                </div>
                <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
                  {detail.patterns.similar_stages.map((ss) => (
                    <div
                      key={ss.stage_id}
                      className="list-card"
                      onClick={() => setSelectedStageId(ss.stage_id)}
                    >
                      <div>
                        <b style={{ color: "#fde047" }}>{ss.stage_code}</b> {ss.stage_name}
                      </div>
                      <span className="tag-chip">{(ss.pattern_similarity * 100).toFixed(0)}%</span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}

        {/* SUBTAB 3: Active Learning & Simplex Model */}
        {rightTab === "active" && (
          <div className="scroll-list" style={{ gap: 10 }}>
            <div className="stat-box" style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              <b style={{ color: "#fde047", fontSize: 12 }}>Simplex 클리어 예측 모델</b>
              <div className="panel-sub">
                저장된 클리어/실패 경계 기록으로 병목 게이트 모델을 학습하거나 물리 사전으로 되돌립니다.
              </div>
              <div style={{ display: "flex", gap: 6 }}>
                <button
                  className="sf-btn sm primary"
                  style={{ flex: 1 }}
                  disabled={Boolean(busyMsg)}
                  onClick={handleTrainSimplex}
                >
                  모델 재학습
                </button>
                <button
                  className="sf-btn sm danger"
                  disabled={Boolean(busyMsg)}
                  onClick={handleResetSimplex}
                >
                  물리 초기화
                </button>
              </div>
            </div>

            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <b style={{ color: "#fde047", fontSize: 12 }}>능동 학습 실험 질의</b>
              <button
                className="sf-btn sm primary"
                disabled={Boolean(busyMsg)}
                onClick={handleLoadActiveLearning}
              >
                질의 생성
              </button>
            </div>

            {alQueries.length === 0 ? (
              <div className="panel-sub">
                질의 생성 버튼을 누르면 정보 이득(Info Gain)이 가장 큰 경계 실험 편성을 제안합니다.
              </div>
            ) : (
              alQueries.map((q) => (
                <div
                  key={q.query_id}
                  className="list-card"
                  style={{ flexDirection: "column", alignItems: "stretch", gap: 6, cursor: "default" }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between" }}>
                    <b style={{ color: "#fde047" }}>
                      [{q.stage_code}] {q.probe_kind}
                    </b>
                    <span className="tag-chip">
                      Gain {q.info_gain.toFixed(2)} · P={(q.clear_prob * 100).toFixed(0)}%
                    </span>
                  </div>
                  <div style={{ fontSize: 11, color: "#d6d3d1" }}>{q.reason_kr}</div>
                  <div style={{ display: "flex", flexWrap: "wrap", gap: 4 }}>
                    {q.members.map((m) => (
                      <span key={m.loadout_id} className="tag-chip">
                        {m.name} S{m.skill_slot}
                      </span>
                    ))}
                  </div>
                  <button
                    className="sf-btn sm"
                    onClick={() => {
                      if (q.stage_id !== selectedStageId) {
                        setSelectedStageId(q.stage_id);
                      }
                      setPlacements(q.placements);
                      setSquad(
                        q.members.map((m) => ({
                          char_id: m.char_id,
                          name: m.name,
                          skill_slot: m.skill_slot,
                          rarity: m.rarity,
                          phase: 2,
                          level: 60,
                        }))
                      );
                      setRightTab("ai");
                    }}
                  >
                    이 실험 편성·배치 맵에 적용
                  </button>
                </div>
              ))
            )}
          </div>
        )}

        {/* SUBTAB 4: Rich Enemy Handbook (compact 2-line cards) & Unified Coord Tile Info */}
        {rightTab === "enemies" && (
          <div className="scroll-list" style={{ gap: 10 }}>
            <div>
              <div style={{ fontWeight: 800, color: "#fde047", fontSize: 12, marginBottom: 6 }}>
                등장 적 도감 ({detail?.enemies.length || 0}종 · 클릭 시 상세 기믹)
              </div>
              <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                {detail?.enemies.map((e) => {
                  const isSel = selectedEnemy?.enemy_id === e.enemy_id;
                  return (
                    <div
                      key={e.enemy_id}
                      className={`list-card ${isSel ? "selected" : ""}`}
                      style={{ flexDirection: "column", alignItems: "stretch", gap: 3, padding: "6px 9px" }}
                      onClick={() => setSelectedEnemy(isSel ? null : e)}
                    >
                      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
                        <div className="op-info-col" style={{ display: "flex", alignItems: "center", gap: 4 }}>
                          {e.level_type === "BOSS" && <span className="tag-chip scale-4x3">BOSS</span>}
                          {e.level_type === "ELITE" && <span className="tag-chip">정예</span>}
                          <b style={{ fontSize: 12, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                            {e.name}
                          </b>
                        </div>
                        <span className="tag-chip">×{e.count}</span>
                      </div>
                      <div
                        style={{
                          display: "flex",
                          gap: 8,
                          flexWrap: "wrap",
                          fontSize: 10.5,
                          color: "var(--text-muted)",
                          fontFamily: "var(--font-mono)",
                        }}
                      >
                        <span>HP {Math.round(e.max_hp).toLocaleString()}</span>
                        <span>ATK {Math.round(e.atk).toLocaleString()}</span>
                        <span>DEF {Math.round(e.defense)}</span>
                        <span>RES {Math.round(e.magic_resistance)}</span>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>

            {/* Rich Enemy Handbook Detail Card (format_enemy_detail_html parity) */}
            {selectedEnemy && (
              <div
                className="stat-box"
                style={{
                  borderColor: "rgba(250,204,21,0.45)",
                  display: "flex",
                  flexDirection: "column",
                  gap: 5,
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <b style={{ color: selectedEnemy.level_type === "BOSS" ? "#fb7185" : "#fde047" }}>
                    [{selectedEnemy.level_type}] {selectedEnemy.name} (×{selectedEnemy.count})
                  </b>
                  <span style={{ fontSize: 10, color: "#78716c" }}>{selectedEnemy.enemy_id}</span>
                </div>
                <div style={{ fontSize: 11, color: "#d6d3d1" }}>
                  HP <b>{selectedEnemy.max_hp.toLocaleString()}</b> · ATK{" "}
                  <b>{selectedEnemy.atk.toLocaleString()}</b> · DEF{" "}
                  <b>{selectedEnemy.defense}</b> · RES <b>{selectedEnemy.magic_resistance}</b>
                </div>
                <div style={{ fontSize: 10.5, color: "#a8a29e" }}>
                  {selectedEnemy.motion === "FLY" ? "비행" : "지상"}/{selectedEnemy.apply_way} · 공속{" "}
                  {selectedEnemy.base_attack_time}s · 이속 {selectedEnemy.move_speed} · 무게{" "}
                  {selectedEnemy.mass_level} · 사거리 {selectedEnemy.range_radius} · LP -
                  {selectedEnemy.life_point_reduce}
                </div>
                {(selectedEnemy.gimmick_tags?.length > 0 || selectedEnemy.immunities?.length > 0) && (
                  <div style={{ display: "flex", flexWrap: "wrap", gap: 4 }}>
                    {selectedEnemy.gimmick_tags?.map((t) => (
                      <span key={t} className="tag-chip">
                        {t}
                      </span>
                    ))}
                    {selectedEnemy.immunities?.map((im) => (
                      <span key={im} className="tag-chip scale-4x3">
                        {im}
                      </span>
                    ))}
                  </div>
                )}
                {selectedEnemy.sim_notes?.length > 0 && (
                  <div style={{ fontSize: 10.5, color: "#4ade80" }}>
                    ⚙ 시뮬 반영: {selectedEnemy.sim_notes.join(" · ")}
                  </div>
                )}
                {selectedEnemy.abilities?.length > 0 && (
                  <div style={{ fontSize: 11, lineHeight: 1.45, marginTop: 2 }}>
                    <div style={{ color: "#38bdf8", fontWeight: 700 }}>특수 기믹 / 능력</div>
                    {selectedEnemy.abilities.map((ab, idx) => (
                      <div
                        key={idx}
                        style={{
                          marginTop: 2,
                          color:
                            ab.text_format === "SILENCE"
                              ? "#86efac"
                              : ab.text_format === "TITLE"
                              ? "#fef08a"
                              : "#e7e5e4",
                          fontWeight: ab.text_format === "TITLE" ? 700 : 400,
                        }}
                      >
                        {ab.text_format === "SILENCE" ? "• [침묵 가능] " : "• "}
                        {ab.text}
                      </div>
                    ))}
                  </div>
                )}
                {selectedEnemy.description && (
                  <div
                    style={{
                      fontSize: 10.5,
                      color: "#a8a29e",
                      borderTop: "1px solid rgba(250,204,21,0.16)",
                      paddingTop: 4,
                    }}
                  >
                    {selectedEnemy.description}
                  </div>
                )}
              </div>
            )}

            <div style={{ borderTop: "1px solid rgba(250,204,21,0.2)", paddingTop: 8 }}>
              <div className="panel-heading" style={{ marginBottom: 6 }}>
                <h3 className="panel-title" style={{ fontSize: 13 }}>
                  타일 정보 · 코멘트{" "}
                  {selectedTile ? formatMapCoord(selectedTile.row, selectedTile.col) : ""}
                </h3>
                <span className="panel-sub">
                  {advancedMode && selectedTile
                    ? `행 ${selectedTile.row}, 열 ${selectedTile.col}`
                    : "로컬 저장"}
                </span>
              </div>
              {!selectedTile ? (
                <div className="panel-sub">맵 타일을 클릭하면 상세 위험도와 코멘트를 확인합니다.</div>
              ) : (
                <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                  <div style={{ fontSize: 11, color: "#d6d3d1" }}>
                    타일{" "}
                    <b>
                      {detail?.tile_info?.[selectedTile.tile_key]?.name || selectedTile.tile_key}
                    </b>{" "}
                    · 배치 <b>{selectedTile.buildable_type}</b> · 위험도{" "}
                    <b>{(selectedTile.danger * 100).toFixed(0)}%</b> (위협{" "}
                    {(selectedTile.threat * 100).toFixed(0)} / 노출{" "}
                    {(selectedTile.exposure * 100).toFixed(0)})
                  </div>
                  <div style={{ display: "flex", gap: 4 }}>
                    <select
                      className="sf-select"
                      value={noteTag}
                      onChange={(e) => setNoteTag(e.target.value)}
                      style={{ width: 88, padding: "5px 6px" }}
                    >
                      <option value="💡기믹">💡기믹</option>
                      <option value="⚠️위험">⚠️위험</option>
                      <option value="🛡️저지">🛡️저지</option>
                      <option value="😂드립">😂드립</option>
                    </select>
                    <input
                      className="sf-input"
                      style={{ flex: 1 }}
                      placeholder="이 타일의 팁/메모..."
                      value={noteInput}
                      onChange={(e) => setNoteInput(e.target.value)}
                      onKeyDown={(e) => e.key === "Enter" && handleAddNote()}
                    />
                    <button className="sf-btn sm primary" onClick={handleAddNote}>
                      등록
                    </button>
                  </div>
                  {activeTileNotes.map((n) => (
                    <div key={n.id} className="list-card" style={{ cursor: "default" }}>
                      <div>
                        <span className="tag-chip" style={{ marginRight: 6 }}>
                          {n.tag}
                        </span>
                        {n.text}
                      </div>
                      <span style={{ fontSize: 10, color: "#78716c" }}>{n.createdAt}</span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
