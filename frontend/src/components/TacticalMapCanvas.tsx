import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  api,
  type PlacementHint,
  type SimFrame,
  type SimFrameAlly,
  type SimFrameBlast,
  type SimFrameEnemy,
  type SimFrameProjectile,
  type StageDetailResponse,
  type StageDevice,
  type TileCell,
} from "../api/client";

export type RangeDisplayMode = "smart" | "all" | "skill" | "none";
export type DangerDisplayMode = "combined" | "threat" | "exposure";

interface Props {
  stage: StageDetailResponse;
  highlightCells: [number, number][];
  placements: PlacementHint[];
  selectedTile: [number, number] | null;
  tileCommentCounts: Record<string, number>;
  showDanger: boolean;
  dangerMode?: DangerDisplayMode;
  lockedRcs?: string[];
  showRoutes?: boolean;
  showCoords?: boolean;
  rangeMode?: RangeDisplayMode;
  isometric3D: boolean;
  simFrame: SimFrame | null;
  simFrames?: SimFrame[] | null;
  simPlaying?: boolean;
  simSpeed?: number;
  simFrameIdx?: number;
  onSimTimeTick?: (frameIdx: number) => void;
  onSimPlaybackEnd?: () => void;
  manualPlaceActive: boolean;
  onSelectTile: (cell: TileCell) => void;
  onClickPlacement?: (p: PlacementHint) => void;
  onDropDeploy?: (charId: string, row: number, col: number, direction: number) => void;
  onRotatePlacement?: (p: PlacementHint) => void;
  onRetreatPlacement?: (p: PlacementHint) => void;
}

// Shared avatar & enemy icon caches for crisp clipped portraits on the 3D map
const AVATAR_IMG_CACHE = new Map<string, HTMLImageElement | "loading" | "missing">();
const ENEMY_ICON_CACHE = new Map<string, HTMLImageElement | "loading" | "missing">();

// ---------------------------------------------------------------------------
// Exact Tile & Gimmick Catalog (1:1 port of src/gui_map_renderer.py)
// ---------------------------------------------------------------------------

const DEFAULT_PITCH_DEG = 60.0;
const TOPDOWN_PITCH_DEG = 89.5;

const DIR_ARROW: Record<number, string> = { 0: "→", 1: "↓", 2: "←", 3: "↑" };
const DIR_VECTORS: [number, number][] = [
  [1, 0], // 0: Right
  [0, 1], // 1: Down
  [-1, 0], // 2: Left
  [0, -1], // 3: Up
];

const WATER_TILE_KEYS = new Set([
  "tile_deepwater",
  "tile_deepsea",
  "tile_shallowwater",
  "tile_water",
  "tile_puddle",
]);
const START_CUBE_KEYS = new Set([
  "tile_start",
  "tile_ftstart",
  "tile_start_cooperate",
  "tile_act6fun_start",
  "tile_mpprts_enemy_born",
]);
const END_CUBE_KEYS = new Set(["tile_end", "tile_end_cooperate", "tile_act6fun_end"]);
const GREEN_CUBE_KEYS = new Set(["tile_green"]);
const ICE_TILE_KEYS = new Set([
  "tile_icef",
  "tile_icestr",
  "tile_icetur_lb",
  "tile_icetur_lt",
  "tile_icetur_rb",
  "tile_icetur_rt",
]);
const FENCE_TILE_KEYS = new Set(["tile_fence", "tile_fence_bound", "tile_wooden_wall"]);
const TOXIC_TILE_KEYS = new Set([
  "tile_toxic",
  "tile_toxichill",
  "tile_toxicroad",
  "tile_toxicwall",
  "tile_pollution_road",
  "tile_pollution_roadf",
]);
const LAVA_TILE_KEYS = new Set([
  "tile_volcano",
  "tile_volcano_emp",
  "tile_volcano_strife",
  "tile_volspread",
  "tile_steam",
]);
const CORROSION_TILE_KEYS = new Set(["tile_corrosion", "tile_corrosion_2", "tile_defbreak"]);
const REED_TILE_KEYS = new Set(["tile_reed", "tile_reedf", "tile_reedw"]);
const YINYANG_TILE_KEYS = new Set(["tile_yinyang_road", "tile_yinyang_wall", "tile_yinyang_switch"]);
const CREEP_TILE_KEYS = new Set(["tile_creep", "tile_creepf"]);
const ROPE_TILE_KEYS = new Set(["tile_merope", "tile_rarope", "tile_sandrope", "tile_sandrope_2"]);

const FALLBACK_TILE_NAMES: Record<string, string> = {
  tile_road: "일반 지상 통로",
  tile_wall: "고지대 타일",
  tile_floor: "배치 불가 통로",
  tile_forbidden: "진입·배치 불가 구역",
  tile_start: "적 출현 포인트",
  tile_flystart: "비행 적 출현 포인트",
  tile_end: "방어 포인트",
  tile_hole: "구멍 (즉사 지형)",
  tile_volcano: "화산 / 열기 분출구",
  tile_infection: "활성 오리지늄",
  tile_corrosion: "부식된 지표면",
  tile_healing: "의료 룬",
  tile_defup: "방어 룬",
  tile_gazebo: "대공 룬",
  tile_grass: "수풀 (은신)",
  tile_sp_recovery: "SP 회복 타일",
  tile_bigforce: "스페셜리스트 작전 포인트",
};

const NON_TILE_NPC_TOKENS = ["npcsld", "bgarm", "npc_", "civ", "hostage"];
const FLAT_GIMMICK_KINDS = new Set(["BRIDGE", "MINE"]);

type Pt = [number, number];

function waterDepth(tk: string): number {
  if (tk === "tile_deepwater" || tk === "tile_deepsea") return -0.22;
  if (tk === "tile_shallowwater" || tk === "tile_water" || tk === "tile_puddle") return -0.12;
  return 0.0;
}

function isBorderCell(row: number, col: number, rows: number, cols: number): boolean {
  return row === 0 || row === rows - 1 || col === 0 || col === cols - 1;
}

function tileElevation(cell: TileCell, row: number, col: number, rows: number, cols: number): number {
  const tk = cell.tile_key;
  if (WATER_TILE_KEYS.has(tk)) return waterDepth(tk);
  if (tk === "tile_quicksand") return -0.10;
  if (tk === "tile_hole" || tk === "tile_empty") return 0.0;
  if (tk === "tile_balloon" || tk === "tile_balloon_fbd") return 0.44;
  if (cell.height_type === "HIGHLAND") {
    if (tk === "tile_forbidden" && isBorderCell(row, col, rows, cols)) return 0.24;
    if (tk === "tile_forbidden") return 0.34;
    return 0.38;
  }
  return 0.0;
}

function tile3DPalette(
  cell: TileCell,
  isBorder: boolean
): [string, string, string, string] {
  const tk = cell.tile_key;
  if (START_CUBE_KEYS.has(tk)) return ["#633336", "#4d2528", "#36191b", "#452023"];
  if (tk === "tile_flystart") return ["#662d4b", "#4e2038", "#361527", "#451b32"];
  if (END_CUBE_KEYS.has(tk)) return ["#29456b", "#1f3554", "#15253b", "#1b2f4a"];
  if (GREEN_CUBE_KEYS.has(tk)) return ["#1f5a44", "#164332", "#0d2c20", "#12382a"];
  if (tk === "tile_hole") return ["#0d1118", "#070a0f", "#1a212c", "#242d3b"];

  if (tk === "tile_grass") return ["#aebf4c", "#869c35", "#4f5e1e", "#697d29"];
  if (REED_TILE_KEYS.has(tk)) return ["#baa97a", "#918056", "#574c32", "#736544"];
  if (tk === "tile_ftplant_road" || tk === "tile_ftplant_roadf" || tk === "tile_ftplant_wall") {
    return ["#64824c", "#496336", "#2e4021", "#3c522c"];
  }
  if (ICE_TILE_KEYS.has(tk)) return ["#8be0f7", "#4cb8dc", "#246a87", "#348cad"];
  if (tk === "tile_mire") return ["#54493b", "#3b3329", "#26201a", "#302921"];
  if (tk === "tile_quicksand") return ["#c4a162", "#99783f", "#614b26", "#7d6132"];
  if (tk === "tile_woodrd") return ["#8c613b", "#6b4728", "#3d2715", "#54361d"];
  if (FENCE_TILE_KEYS.has(tk)) return ["#626970", "#50565d", "#31363c", "#41474e"];
  if (tk === "tile_telin" || tk === "tile_telout") return ["#303845", "#202630", "#14181f", "#1c222b"];
  if (LAVA_TILE_KEYS.has(tk)) return ["#4c3a34", "#362824", "#241916", "#2e211d"];
  if (YINYANG_TILE_KEYS.has(tk)) return ["#cfd5dd", "#b3bac4", "#5e6670", "#7c8591"];
  if (tk === "tile_passable_wall" || tk === "tile_passable_wall_forbidden" || tk === "tile_stairs") {
    return ["#91877b", "#736a60", "#453f39", "#5c544c"];
  }
  if (CREEP_TILE_KEYS.has(tk)) return ["#315066", "#20384a", "#142430", "#1b2f3f"];
  if (tk === "tile_sleep_road" || tk === "tile_sleep_wall") return ["#675a91", "#4c416e", "#2f2847", "#3e355c"];
  if (tk === "tile_balloon" || tk === "tile_balloon_fbd") return ["#a6c9eb", "#7ca6d1", "#3f6387", "#5881ab"];
  if (tk === "tile_ristar_road" || tk === "tile_ristar_road_forbidden") {
    return ["#767d85", "#616870", "#3a3f45", "#4d535b"];
  }

  if (cell.buildable_type === "ALL") return ["#7c8c90", "#69787d", "#3c464a", "#4f5b60"];
  if (cell.buildable_type === "RANGED") return ["#c2c7ce", "#a5acb5", "#454c54", "#69717a"];
  if (cell.buildable_type === "MELEE") return ["#7a8185", "#6a7175", "#3e4449", "#50575d"];
  if (tk === "tile_floor") return ["#5e656a", "#52585d", "#34393e", "#444a50"];
  if (tk === "tile_forbidden" || tk === "tile_empty") {
    if (isBorder) return ["#2d3238", "#23282e", "#14171c", "#1c2026"];
    return ["#484e56", "#363b42", "#1e2228", "#2c3139"];
  }
  if (cell.height_type === "HIGHLAND") return ["#585f68", "#474d55", "#262b32", "#383e46"];
  return ["#535a60", "#474d53", "#2d3237", "#3b4147"];
}

function classifyTileGimmickDevice(deviceId: string): string | null {
  const k = (deviceId || "").toLowerCase();
  if (!k) return null;
  if (NON_TILE_NPC_TOKENS.some((t) => k.includes(t))) return null;
  if (["duelwal", "dyffgd", "dyffdd", "duelcdt", "mufrwl", "mpweak", "bridge", "plat"].some((t) => k.includes(t))) {
    return "BRIDGE";
  }
  if (["mine", "bomb", "outset", "rift"].some((t) => k.includes(t))) return "MINE";
  if (["frost", "blizzard", "smtree", "ice"].some((t) => k.includes(t))) return "FROST";
  if (["tower", "giatow", "giacan"].some((t) => k.includes(t))) return "GRAMOPHONE";
  if (["ballis", "gunctrl", "lrlgun", "emp", "electric", "cannon"].some((t) => k.includes(t))) {
    return "TURRET";
  }
  if (
    ["bonore", "dqore", "altar", "lrcage", "skztzs", "skzthx", "lhdoor"].some((t) => k.includes(t)) ||
    k.endsWith("_ore") ||
    k.includes("_ore_")
  ) {
    return "ALTAR";
  }
  if (
    ["crate", "roadblock", "mufrst", "hstone", "mound", "stone", "nomstn", "dupilr", "wall", "barricade"].some((t) =>
      k.includes(t)
    )
  ) {
    return "OBSTACLE";
  }
  if (["tree", "larva", "dhdcr", "mush", "plant"].some((t) => k.includes(t))) return "FLORA";
  if (["fowstn", "spawnp", "pollut"].some((t) => k.includes(t))) return "HAZARD";
  if (
    ["farm", "neonlamp", "ctrl", "dhtl", "buftrp", "sensor", "condtr", "toolore", "lamp", "beacon"].some((t) =>
      k.includes(t)
    )
  ) {
    return "TERMINAL";
  }
  return "GENERIC";
}

function darkenHex(hex: string, factor = 0.91): string {
  const m = /^#?([0-9a-f]{6})$/i.exec(hex);
  if (!m) return hex;
  const n = parseInt(m[1], 16);
  const r = Math.max(0, Math.round(((n >> 16) & 255) * factor));
  const g = Math.max(0, Math.round(((n >> 8) & 255) * factor));
  const b = Math.max(0, Math.round((n & 255) * factor));
  return `rgb(${r},${g},${b})`;
}

// ---------------------------------------------------------------------------
// Calibrated Pinhole 3D Perspective Camera (1:1 port of MapCamera3D)
// ---------------------------------------------------------------------------

class MapCamera3D {
  cols: number;
  rows: number;
  pitchDeg: number;
  cosP: number;
  sinP: number;
  dist: number;
  camY: number;
  camZ: number;
  scale: number;
  rawCx: number;
  rawCy: number;
  screenCx: number;
  screenCy: number;
  approxCellPx: number;

  constructor(
    cols: number,
    rows: number,
    width: number,
    height: number,
    pitchDeg: number,
    zoom: number,
    panX: number,
    panY: number
  ) {
    this.cols = Math.max(1, cols);
    this.rows = Math.max(1, rows);
    this.pitchDeg = Math.max(35.0, Math.min(89.8, pitchDeg));
    const rad = (this.pitchDeg * Math.PI) / 180.0;
    this.cosP = Math.cos(rad);
    this.sinP = Math.sin(rad);

    const span = Math.max(this.cols * 0.92, this.rows * 1.48);
    this.dist = Math.max(12.0, span * 1.72);
    this.camY = this.dist * this.cosP;
    this.camZ = this.dist * this.sinP;

    const hw = this.cols / 2.0;
    const hh = this.rows / 2.0;
    const samplePts: [number, number, number][] = [
      [-hw, -hh, 0.0],
      [hw, -hh, 0.0],
      [-hw, hh, 0.0],
      [hw, hh, 0.0],
      [-hw, -hh, 0.92],
      [hw, -hh, 0.92],
      [-hw, hh, 0.42],
      [hw, hh, 0.42],
    ];
    const raw = samplePts.map(([x, y, z]) => this.projectUnit(x, y, z));
    let minX = Infinity,
      maxX = -Infinity,
      minY = Infinity,
      maxY = -Infinity;
    for (const [rx, ry] of raw) {
      if (rx < minX) minX = rx;
      if (rx > maxX) maxX = rx;
      if (ry < minY) minY = ry;
      if (ry > maxY) maxY = ry;
    }
    const rawW = Math.max(1e-5, maxX - minX);
    const rawH = Math.max(1e-5, maxY - minY);
    const pad = 22.0;
    const availW = Math.max(20.0, width - 2 * pad);
    const availH = Math.max(20.0, height - 2 * pad);
    const baseScale = Math.min(availW / rawW, availH / rawH);

    this.scale = baseScale * zoom;
    this.rawCx = (minX + maxX) * 0.5;
    this.rawCy = (minY + maxY) * 0.5;
    this.screenCx = width * 0.5 + panX;
    this.screenCy = height * 0.5 + panY;

    const pa = this.project(0, 0, 0);
    const pb = this.project(1, 0, 0);
    this.approxCellPx = Math.max(6.0, Math.hypot(pb[0] - pa[0], pb[1] - pa[1]));
  }

  projectUnit(wx: number, wy: number, wz: number): Pt {
    const ry = wy - this.camY;
    const rz = wz - this.camZ;
    const depth = Math.max(0.5, -(ry * this.cosP + rz * this.sinP));
    const up = -ry * this.sinP + rz * this.cosP;
    return [wx / depth, -up / depth];
  }

  project(wx: number, wy: number, wz = 0.0): Pt {
    const [ux, uy] = this.projectUnit(wx, wy, wz);
    return [
      this.screenCx + (ux - this.rawCx) * this.scale,
      this.screenCy + (uy - this.rawCy) * this.scale,
    ];
  }

  tilePt(colF: number, rowF: number, z = 0.0): Pt {
    return this.project(colF - this.cols / 2.0, rowF - this.rows / 2.0, z);
  }

  tileQuad(col: number, row: number, z = 0.0, inset = 0.0): Pt[] {
    const x0 = col + inset;
    const x1 = col + 1.0 - inset;
    const y0 = row + inset;
    const y1 = row + 1.0 - inset;
    return [
      this.tilePt(x0, y0, z),
      this.tilePt(x1, y0, z),
      this.tilePt(x1, y1, z),
      this.tilePt(x0, y1, z),
    ];
  }
}

// ---------------------------------------------------------------------------
// Canvas Geometry Helpers
// ---------------------------------------------------------------------------

function tracePoly(ctx: CanvasRenderingContext2D, pts: Pt[]) {
  ctx.beginPath();
  ctx.moveTo(pts[0][0], pts[0][1]);
  for (let i = 1; i < pts.length; i++) {
    ctx.lineTo(pts[i][0], pts[i][1]);
  }
  ctx.closePath();
}

function traceGroundCircle(
  ctx: CanvasRenderingContext2D,
  cam: MapCamera3D,
  colF: number,
  rowF: number,
  z: number,
  radiusTiles: number,
  segs = 40
): number {
  const pts: Pt[] = [];
  let topY = Infinity;
  for (let k = 0; k < segs; k++) {
    const theta = (Math.PI * 2 * k) / segs;
    const pt = cam.tilePt(
      colF + Math.cos(theta) * radiusTiles,
      rowF + Math.sin(theta) * radiusTiles,
      z
    );
    pts.push(pt);
    if (pt[1] < topY) topY = pt[1];
  }
  tracePoly(ctx, pts);
  return topY;
}

function drawLine(ctx: CanvasRenderingContext2D, a: Pt, b: Pt) {
  ctx.beginPath();
  ctx.moveTo(a[0], a[1]);
  ctx.lineTo(b[0], b[1]);
  ctx.stroke();
}

function pointInPoly(px: number, py: number, poly: Pt[]): boolean {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i][0],
      yi = poly[i][1];
    const xj = poly[j][0],
      yj = poly[j][1];
    const intersect =
      yi > py !== yj > py && px < ((xj - xi) * (py - yi)) / (yj - yi + 1e-12) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

function routePassesCell(points: [number, number][], col: number, row: number): boolean {
  for (let i = 0; i < points.length; i++) {
    if (points[i][0] === col && points[i][1] === row) return true;
    if (i + 1 < points.length) {
      const [c1, r1] = points[i];
      const [c2, r2] = points[i + 1];
      if (c1 === c2 && col === c1 && row >= Math.min(r1, r2) && row <= Math.max(r1, r2)) return true;
      if (r1 === r2 && row === r1 && col >= Math.min(c1, c2) && col <= Math.max(c1, c2)) return true;
    }
  }
  return false;
}

// ---------------------------------------------------------------------------
// 3D Primitives (Box Sides, Hole, Neighbor-Aware Water, Wireframe Cube, Devices)
// ---------------------------------------------------------------------------

function draw3DBoxSides(
  ctx: CanvasRenderingContext2D,
  cam: MapCamera3D,
  col: number,
  row: number,
  zBot: number,
  zTop: number,
  frontColor: string,
  sideColor: string
) {
  if (zTop <= zBot + 1e-4 || cam.pitchDeg >= 89.0) return;
  const centerX = col + 0.5 - cam.cols / 2.0;
  ctx.strokeStyle = "rgba(15, 19, 25, 0.59)";
  ctx.lineWidth = 1.0;

  if (centerX > 0.05) {
    tracePoly(ctx, [
      cam.tilePt(col, row, zTop),
      cam.tilePt(col, row + 1, zTop),
      cam.tilePt(col, row + 1, zBot),
      cam.tilePt(col, row, zBot),
    ]);
    ctx.fillStyle = sideColor;
    ctx.fill();
    ctx.stroke();
  }
  if (centerX < -0.05) {
    tracePoly(ctx, [
      cam.tilePt(col + 1, row, zTop),
      cam.tilePt(col + 1, row + 1, zTop),
      cam.tilePt(col + 1, row + 1, zBot),
      cam.tilePt(col + 1, row, zBot),
    ]);
    ctx.fillStyle = darkenHex(sideColor, 0.92);
    ctx.fill();
    ctx.stroke();
  }
  tracePoly(ctx, [
    cam.tilePt(col, row + 1, zTop),
    cam.tilePt(col + 1, row + 1, zTop),
    cam.tilePt(col + 1, row + 1, zBot),
    cam.tilePt(col, row + 1, zBot),
  ]);
  ctx.fillStyle = frontColor;
  ctx.fill();
  ctx.stroke();
}

function draw3DMiniBox(
  ctx: CanvasRenderingContext2D,
  cam: MapCamera3D,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  z0: number,
  z1: number,
  topC: string,
  frontC: string,
  sideC: string,
  borderC: string
) {
  const topPoly: Pt[] = [
    cam.tilePt(x0, y0, z1),
    cam.tilePt(x1, y0, z1),
    cam.tilePt(x1, y1, z1),
    cam.tilePt(x0, y1, z1),
  ];
  if (cam.pitchDeg < 88.0 && z1 - z0 > 0.01) {
    const b0 = cam.tilePt(x0, y0, z0);
    const b1 = cam.tilePt(x1, y0, z0);
    const b2 = cam.tilePt(x1, y1, z0);
    const b3 = cam.tilePt(x0, y1, z0);
    const [t0, t1, t2, t3] = topPoly;
    ctx.strokeStyle = borderC;
    ctx.lineWidth = 0.9;
    const midX = (x0 + x1) * 0.5;
    ctx.fillStyle = sideC;
    if (midX > cam.cols * 0.5) {
      tracePoly(ctx, [b0, b3, t3, t0]);
    } else {
      tracePoly(ctx, [b1, b2, t2, t1]);
    }
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = frontC;
    tracePoly(ctx, [b3, b2, t2, t3]);
    ctx.fill();
    ctx.stroke();
  }
  ctx.fillStyle = topC;
  ctx.strokeStyle = borderC;
  ctx.lineWidth = 1.1;
  tracePoly(ctx, topPoly);
  ctx.fill();
  ctx.stroke();
}

function draw3DHole(ctx: CanvasRenderingContext2D, cam: MapCamera3D, col: number, row: number): Pt[] {
  const rim = cam.tileQuad(col, row, 0.0);
  const zPit = -0.46;
  const pitFloor = cam.tileQuad(col, row, zPit, 0.06);

  ctx.save();
  tracePoly(ctx, rim);
  ctx.clip();

  ctx.fillStyle = "#05070b";
  tracePoly(ctx, rim);
  ctx.fill();

  ctx.fillStyle = "#1e2530";
  tracePoly(ctx, [
    cam.tilePt(col, row, 0.0),
    cam.tilePt(col + 1.0, row, 0.0),
    cam.tilePt(col + 0.94, row + 0.06, zPit),
    cam.tilePt(col + 0.06, row + 0.06, zPit),
  ]);
  ctx.fill();

  const centerX = col + 0.5 - cam.cols / 2.0;
  ctx.fillStyle = "#151a22";
  if (centerX < 0.05) {
    tracePoly(ctx, [
      cam.tilePt(col, row, 0.0),
      cam.tilePt(col, row + 1.0, 0.0),
      cam.tilePt(col + 0.06, row + 0.94, zPit),
      cam.tilePt(col + 0.06, row + 0.06, zPit),
    ]);
    ctx.fill();
  }
  if (centerX > -0.05) {
    tracePoly(ctx, [
      cam.tilePt(col + 1.0, row, 0.0),
      cam.tilePt(col + 1.0, row + 1.0, 0.0),
      cam.tilePt(col + 0.94, row + 0.94, zPit),
      cam.tilePt(col + 0.94, row + 0.06, zPit),
    ]);
    ctx.fill();
  }

  ctx.fillStyle = "#04060a";
  ctx.strokeStyle = "#2c3645";
  ctx.lineWidth = 0.8;
  tracePoly(ctx, pitFloor);
  ctx.fill();
  ctx.stroke();
  ctx.restore();

  ctx.save();
  ctx.strokeStyle = "#d99b26";
  ctx.lineWidth = 1.5;
  ctx.setLineDash([4, 3]);
  tracePoly(ctx, cam.tileQuad(col, row, 0.0, 0.05));
  ctx.stroke();
  ctx.restore();

  ctx.strokeStyle = "#0f141b";
  ctx.lineWidth = 1.0;
  tracePoly(ctx, rim);
  ctx.stroke();
  return rim;
}

function draw3DWater(
  ctx: CanvasRenderingContext2D,
  cam: MapCamera3D,
  grid: TileCell[][],
  col: number,
  row: number,
  cell: TileCell
): Pt[] {
  const rows = grid.length;
  const cols = rows ? grid[0].length : 0;
  const tk = cell.tile_key;
  const zW = waterDepth(tk);
  const rim = cam.tileQuad(col, row, 0.0);

  const isW = (rr: number, cc: number) =>
    rr >= 0 && rr < rows && cc >= 0 && cc < cols && WATER_TILE_KEYS.has(grid[rr][cc].tile_key);
  const hasNorth = !isW(row - 1, col);
  const hasSouth = !isW(row + 1, col);
  const hasWest = !isW(row, col - 1);
  const hasEast = !isW(row, col + 1);

  let cTop = "#2da4ba",
    cBot = "#186c82",
    cRipple = "rgba(224,242,254,0.52)",
    cFoam = "rgba(240,249,255,0.75)";
  if (tk === "tile_deepsea") {
    cTop = "#1f748d";
    cBot = "#10445a";
    cRipple = "rgba(165,243,252,0.42)";
    cFoam = "rgba(224,247,255,0.65)";
  } else if (tk === "tile_deepwater") {
    cTop = "#2589a1";
    cBot = "#12556e";
    cRipple = "rgba(207,250,254,0.48)";
    cFoam = "rgba(240,252,255,0.72)";
  }

  ctx.save();
  tracePoly(ctx, rim);
  ctx.clip();

  const wg = ctx.createLinearGradient(rim[0][0], rim[0][1], rim[2][0], rim[2][1]);
  wg.addColorStop(0, cTop);
  wg.addColorStop(1, cBot);
  ctx.fillStyle = wg;
  tracePoly(ctx, rim);
  ctx.fill();

  if (hasNorth) {
    ctx.fillStyle = "rgba(4,18,32,0.28)";
    tracePoly(ctx, [
      cam.tilePt(col, row, zW),
      cam.tilePt(col + 1, row, zW),
      cam.tilePt(col + 1, row + 0.24, zW),
      cam.tilePt(col, row + 0.24, zW),
    ]);
    ctx.fill();
  }

  if (cam.pitchDeg < 89.0) {
    const centerX = col + 0.5 - cam.cols / 2.0;
    if (hasNorth) {
      ctx.fillStyle = "#3c4652";
      ctx.strokeStyle = "#1c232b";
      ctx.lineWidth = 0.8;
      tracePoly(ctx, [
        cam.tilePt(col, row, 0),
        cam.tilePt(col + 1, row, 0),
        cam.tilePt(col + 1, row, zW),
        cam.tilePt(col, row, zW),
      ]);
      ctx.fill();
      ctx.stroke();
      ctx.strokeStyle = cFoam;
      ctx.lineWidth = 1.6;
      drawLine(ctx, cam.tilePt(col + 0.02, row + 0.02, zW), cam.tilePt(col + 0.98, row + 0.02, zW));
    }
    if (hasWest && centerX < 0.05) {
      ctx.fillStyle = "#2c343f";
      ctx.strokeStyle = "#181e26";
      ctx.lineWidth = 0.7;
      tracePoly(ctx, [
        cam.tilePt(col, row, 0),
        cam.tilePt(col, row + 1, 0),
        cam.tilePt(col, row + 1, zW),
        cam.tilePt(col, row, zW),
      ]);
      ctx.fill();
      ctx.stroke();
      ctx.strokeStyle = cFoam;
      ctx.lineWidth = 1.3;
      drawLine(ctx, cam.tilePt(col + 0.02, row + 0.02, zW), cam.tilePt(col + 0.02, row + 0.98, zW));
    }
    if (hasEast && centerX > -0.05) {
      ctx.fillStyle = "#2c343f";
      ctx.strokeStyle = "#181e26";
      ctx.lineWidth = 0.7;
      tracePoly(ctx, [
        cam.tilePt(col + 1, row, 0),
        cam.tilePt(col + 1, row + 1, 0),
        cam.tilePt(col + 1, row + 1, zW),
        cam.tilePt(col + 1, row, zW),
      ]);
      ctx.fill();
      ctx.stroke();
      ctx.strokeStyle = cFoam;
      ctx.lineWidth = 1.3;
      drawLine(ctx, cam.tilePt(col + 0.98, row + 0.02, zW), cam.tilePt(col + 0.98, row + 0.98, zW));
    }
  }

  // Water ripples
  const phase = (row * 3 + col * 5) % 3;
  const ry1 = 0.34 + phase * 0.05;
  const ry2 = 0.66 + ((phase + 1) % 3) * 0.04;
  ctx.strokeStyle = cRipple;
  ctx.lineWidth = 1.35;
  ctx.lineCap = "round";
  drawLine(ctx, cam.tilePt(col + 0.16, row + ry1, zW + 0.004), cam.tilePt(col + 0.54, row + ry1, zW + 0.004));
  drawLine(ctx, cam.tilePt(col + 0.44, row + ry2, zW + 0.004), cam.tilePt(col + 0.84, row + ry2, zW + 0.004));
  ctx.strokeStyle = "rgba(224,242,254,0.28)";
  ctx.lineWidth = 1.0;
  drawLine(
    ctx,
    cam.tilePt(col + 0.62, row + ry1 + 0.12, zW + 0.004),
    cam.tilePt(col + 0.82, row + ry1 + 0.12, zW + 0.004)
  );

  // Subtle internal seams
  ctx.strokeStyle = "rgba(125,211,252,0.16)";
  ctx.lineWidth = 0.7;
  if (!hasNorth) drawLine(ctx, rim[0], rim[1]);
  if (!hasWest) drawLine(ctx, rim[3], rim[0]);

  if (cell.buildable_type !== "NONE" && cam.approxCellPx >= 28) {
    ctx.strokeStyle = "rgba(224,242,254,0.44)";
    ctx.lineWidth = 1.0;
    const m = 0.16,
      s = 0.15;
    const corners: [number, number, number, number, number, number][] = [
      [m, m, m + s, m, m, m + s],
      [1 - m, m, 1 - m - s, m, 1 - m, m + s],
      [m, 1 - m, m + s, 1 - m, m, 1 - m - s],
      [1 - m, 1 - m, 1 - m - s, 1 - m, 1 - m, 1 - m - s],
    ];
    for (const [ax, ay, bx, by, cx, cy] of corners) {
      const p0 = cam.tilePt(col + ax, row + ay, zW + 0.005);
      drawLine(ctx, p0, cam.tilePt(col + bx, row + by, zW + 0.005));
      drawLine(ctx, p0, cam.tilePt(col + cx, row + cy, zW + 0.005));
    }
  }
  ctx.restore();

  ctx.strokeStyle = "#1e293b";
  ctx.lineWidth = 1.5;
  if (hasNorth) drawLine(ctx, rim[0], rim[1]);
  if (hasEast) drawLine(ctx, rim[1], rim[2]);
  if (hasSouth) drawLine(ctx, rim[2], rim[3]);
  if (hasWest) drawLine(ctx, rim[3], rim[0]);
  return rim;
}

function draw3DWireframeCube(
  ctx: CanvasRenderingContext2D,
  cam: MapCamera3D,
  col: number,
  row: number,
  rgb: [number, number, number],
  hexBright: string,
  kind: "start" | "flystart" | "end"
) {
  const inset = 0.06;
  const h = cam.pitchDeg < 85.0 ? 0.88 : 0.12;
  const x0 = col + inset,
    x1 = col + 1 - inset;
  const y0 = row + inset,
    y1 = row + 1 - inset;
  const b0 = cam.tilePt(x0, y0, 0.02);
  const b1 = cam.tilePt(x1, y0, 0.02);
  const b2 = cam.tilePt(x1, y1, 0.02);
  const b3 = cam.tilePt(x0, y1, 0.02);
  const t0 = cam.tilePt(x0, y0, h);
  const t1 = cam.tilePt(x1, y0, h);
  const t2 = cam.tilePt(x1, y1, h);
  const t3 = cam.tilePt(x0, y1, h);

  const [r, g, b] = rgb;
  ctx.fillStyle = `rgba(${r},${g},${b},0.14)`;
  tracePoly(ctx, [b0, b1, t1, t0]);
  ctx.fill();
  tracePoly(ctx, [b3, b2, t2, t3]);
  ctx.fill();
  ctx.fillStyle = `rgba(${r},${g},${b},0.20)`;
  tracePoly(ctx, [t0, t1, t2, t3]);
  ctx.fill();

  ctx.strokeStyle = `rgba(${r},${g},${b},0.52)`;
  ctx.lineWidth = 1.4;
  drawLine(ctx, b0, b1);
  drawLine(ctx, b0, b3);
  drawLine(ctx, b1, b2);
  drawLine(ctx, b0, t0);
  drawLine(ctx, b1, t1);

  ctx.strokeStyle = `rgb(${r},${g},${b})`;
  ctx.lineWidth = 2.1;
  drawLine(ctx, b3, b2);
  drawLine(ctx, b3, t3);
  drawLine(ctx, b2, t2);
  tracePoly(ctx, [t0, t1, t2, t3]);
  ctx.stroke();

  ctx.strokeStyle = hexBright;
  ctx.lineWidth = 1.9;
  if (kind === "end") {
    ctx.fillStyle = `rgba(${r},${g},${b},0.34)`;
    tracePoly(ctx, [
      cam.tilePt(col + 0.5, row + 0.25, h),
      cam.tilePt(col + 0.74, row + 0.7, h),
      cam.tilePt(col + 0.26, row + 0.7, h),
    ]);
    ctx.fill();
    ctx.stroke();
  } else if (kind === "flystart") {
    ctx.fillStyle = `rgba(${r},${g},${b},0.34)`;
    tracePoly(ctx, [
      cam.tilePt(col + 0.5, row + 0.22, h),
      cam.tilePt(col + 0.78, row + 0.5, h),
      cam.tilePt(col + 0.5, row + 0.78, h),
      cam.tilePt(col + 0.22, row + 0.5, h),
    ]);
    ctx.fill();
    ctx.stroke();
  } else {
    drawLine(ctx, cam.tilePt(col + 0.28, row + 0.28, h), cam.tilePt(col + 0.72, row + 0.72, h));
    drawLine(ctx, cam.tilePt(col + 0.72, row + 0.28, h), cam.tilePt(col + 0.28, row + 0.72, h));
  }
}

function drawTileGimmickDevice(
  ctx: CanvasRenderingContext2D,
  cam: MapCamera3D,
  col: number,
  row: number,
  z: number,
  kind: string,
  dev: StageDevice
) {
  const lw = 1.5;
  const hScale = cam.pitchDeg < 85.0 ? 1.0 : 0.18;
  const cx = col + 0.5,
    cy = row + 0.5;
  const didLow = dev.device_id.toLowerCase();

  if (kind === "BRIDGE") {
    const isSteel = didLow.includes("mufrwl") || didLow.includes("mpweak") || didLow.includes("plat");
    ctx.fillStyle = isSteel ? "#475569" : "#92623a";
    ctx.strokeStyle = isSteel ? "#38bdf8" : "#eab308";
    ctx.lineWidth = lw;
    tracePoly(ctx, cam.tileQuad(col, row, z + 0.02, 0.05));
    ctx.fill();
    ctx.stroke();
    ctx.strokeStyle = isSteel ? "#1e293b" : "#5c3a1e";
    ctx.lineWidth = 1.2;
    for (const t of [0.24, 0.42, 0.6, 0.78]) {
      drawLine(ctx, cam.tilePt(col + 0.09, row + t, z + 0.025), cam.tilePt(col + 0.91, row + t, z + 0.025));
    }
    return;
  }

  if (kind === "MINE") {
    const isRift = didLow.includes("rift");
    ctx.fillStyle = "#1e293b";
    ctx.strokeStyle = isRift ? "#a855f7" : "#ef4444";
    ctx.lineWidth = lw;
    tracePoly(ctx, cam.tileQuad(col, row, z + 0.015, 0.18));
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = isRift ? "#c084fc" : "#f97316";
    ctx.strokeStyle = "#fef08a";
    ctx.lineWidth = 1.2;
    tracePoly(ctx, [
      cam.tilePt(cx, row + 0.28, z + 0.025),
      cam.tilePt(col + 0.72, cy, z + 0.025),
      cam.tilePt(cx, row + 0.72, z + 0.025),
      cam.tilePt(col + 0.28, cy, z + 0.025),
    ]);
    ctx.fill();
    ctx.stroke();
    return;
  }

  if (kind === "ALTAR") {
    const isFriend = didLow.includes("friend");
    const glowC = isFriend ? "#38bdf8" : "#f97316";
    const coreC = isFriend ? "#7dd3fc" : "#fb923c";
    const edgeC = isFriend ? "#0284c7" : "#dc2626";
    ctx.fillStyle = isFriend ? "rgba(56,189,248,0.18)" : "rgba(249,115,22,0.18)";
    ctx.strokeStyle = glowC;
    ctx.lineWidth = lw;
    tracePoly(ctx, cam.tileQuad(col, row, z + 0.012, 0.07));
    ctx.fill();
    ctx.stroke();
    const pz = z + 0.2 * hScale;
    draw3DMiniBox(ctx, cam, col + 0.18, row + 0.18, col + 0.82, row + 0.82, z + 0.01, pz, "#3f3a44", "#27232c", "#1c1921", edgeC);
    const apex = cam.tilePt(cx, cy, pz + 0.56 * hScale);
    const pN = cam.tilePt(cx, row + 0.3, pz + 0.04 * hScale);
    const pE = cam.tilePt(col + 0.7, cy, pz + 0.04 * hScale);
    const pS = cam.tilePt(cx, row + 0.7, pz + 0.04 * hScale);
    const pW = cam.tilePt(col + 0.3, cy, pz + 0.04 * hScale);
    ctx.strokeStyle = "#fef3c7";
    ctx.lineWidth = 1.1;
    ctx.fillStyle = edgeC;
    tracePoly(ctx, [apex, pE, pS]);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = glowC;
    tracePoly(ctx, [apex, pS, pW]);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = coreC;
    tracePoly(ctx, [apex, pW, pN]);
    ctx.fill();
    ctx.stroke();
    tracePoly(ctx, [apex, pN, pE]);
    ctx.fill();
    ctx.stroke();
    return;
  }

  if (kind === "FROST") {
    ctx.fillStyle = "rgba(56,189,248,0.18)";
    ctx.strokeStyle = "#67e8f9";
    ctx.lineWidth = lw;
    tracePoly(ctx, cam.tileQuad(col, row, z + 0.012, 0.08));
    ctx.fill();
    ctx.stroke();
    const pz = z + 0.14 * hScale;
    draw3DMiniBox(ctx, cam, col + 0.22, row + 0.22, col + 0.78, row + 0.78, z + 0.01, pz, "#bae6fd", "#38bdf8", "#0284c7", "#e0f2fe");
    const apex = cam.tilePt(cx, cy, pz + 0.5 * hScale);
    const pE = cam.tilePt(col + 0.68, cy, pz + 0.03 * hScale);
    const pS = cam.tilePt(cx, row + 0.68, pz + 0.03 * hScale);
    const pW = cam.tilePt(col + 0.32, cy, pz + 0.03 * hScale);
    ctx.strokeStyle = "#f0f9ff";
    ctx.lineWidth = 1.1;
    ctx.fillStyle = "#0ea5e9";
    tracePoly(ctx, [apex, pE, pS]);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#7dd3fc";
    tracePoly(ctx, [apex, pS, pW]);
    ctx.fill();
    ctx.stroke();
    return;
  }

  if (kind === "GRAMOPHONE") {
    ctx.fillStyle = "rgba(234,179,8,0.16)";
    ctx.strokeStyle = "#facc15";
    ctx.lineWidth = lw;
    tracePoly(ctx, cam.tileQuad(col, row, z + 0.012, 0.08));
    ctx.fill();
    ctx.stroke();
    const pz = z + 0.28 * hScale;
    draw3DMiniBox(ctx, cam, col + 0.2, row + 0.2, col + 0.8, row + 0.8, z + 0.01, pz, "#78552b", "#52391b", "#3b2812", "#fbbf24");
    const dishC = cam.tilePt(cx, cy, pz + 0.22 * hScale);
    const rad = Math.max(3.2, cam.approxCellPx * 0.2);
    ctx.beginPath();
    ctx.ellipse(dishC[0], dishC[1], rad, rad * 0.82, 0, 0, Math.PI * 2);
    ctx.fillStyle = "#f59e0b";
    ctx.strokeStyle = "#fef08a";
    ctx.lineWidth = lw;
    ctx.fill();
    ctx.stroke();
    ctx.beginPath();
    ctx.ellipse(dishC[0], dishC[1], rad * 0.38, rad * 0.32, 0, 0, Math.PI * 2);
    ctx.fillStyle = "#fef9c3";
    ctx.fill();
    return;
  }

  if (kind === "TURRET") {
    const pz = z + 0.34 * hScale;
    draw3DMiniBox(ctx, cam, col + 0.16, row + 0.16, col + 0.84, row + 0.84, z + 0.01, pz, "#475569", "#334155", "#1e293b", "#f59e0b");
    const [vx, vy] = DIR_VECTORS[dev.direction % 4];
    const tip = cam.tilePt(cx + vx * 0.42, cy + vy * 0.42, pz + 0.06 * hScale);
    const left = cam.tilePt(cx - vx * 0.14 - vy * 0.22, cy - vy * 0.14 + vx * 0.22, pz + 0.06 * hScale);
    const right = cam.tilePt(cx - vx * 0.14 + vy * 0.22, cy - vy * 0.14 - vx * 0.22, pz + 0.06 * hScale);
    ctx.fillStyle = "#fbbf24";
    ctx.strokeStyle = "#dc2626";
    ctx.lineWidth = 1.2;
    tracePoly(ctx, [tip, left, right]);
    ctx.fill();
    ctx.stroke();
    return;
  }

  if (kind === "OBSTACLE") {
    const isStone = ["stone", "nomstn", "mound", "dupilr"].some((t) => didLow.includes(t));
    const [topC, frontC, sideC, borderC] = isStone
      ? ["#78716c", "#57534e", "#44403c", "#a8a29e"]
      : ["#ca8a04", "#854d0e", "#5c3409", "#facc15"];
    const pz = z + 0.42 * hScale;
    draw3DMiniBox(ctx, cam, col + 0.12, row + 0.12, col + 0.88, row + 0.88, z + 0.01, pz, topC, frontC, sideC, borderC);
    ctx.strokeStyle = "#1c1917";
    ctx.lineWidth = lw;
    drawLine(ctx, cam.tilePt(col + 0.22, row + 0.22, pz + 0.01), cam.tilePt(col + 0.78, row + 0.78, pz + 0.01));
    drawLine(ctx, cam.tilePt(col + 0.78, row + 0.22, pz + 0.01), cam.tilePt(col + 0.22, row + 0.78, pz + 0.01));
    return;
  }

  if (kind === "FLORA") {
    const isWithered = didLow.includes("larva");
    const stemZ = z + 0.24 * hScale;
    draw3DMiniBox(ctx, cam, col + 0.36, row + 0.36, col + 0.64, row + 0.64, z + 0.01, stemZ, "#78552b", "#52391b", "#3b2812", "#291d0e");
    const capPt = cam.tilePt(cx, cy, stemZ + 0.2 * hScale);
    const rad = Math.max(3.6, cam.approxCellPx * 0.28);
    ctx.beginPath();
    ctx.ellipse(capPt[0], capPt[1], rad, rad * 0.74, 0, 0, Math.PI * 2);
    ctx.fillStyle = isWithered ? "#7c3aed" : "#10b981";
    ctx.strokeStyle = isWithered ? "#c4b5fd" : "#6ee7b7";
    ctx.lineWidth = lw;
    ctx.fill();
    ctx.stroke();
    return;
  }

  if (kind === "HAZARD") {
    ctx.fillStyle = "rgba(168,85,247,0.18)";
    ctx.strokeStyle = "#c084fc";
    ctx.lineWidth = lw;
    tracePoly(ctx, cam.tileQuad(col, row, z + 0.012, 0.07));
    ctx.fill();
    ctx.stroke();
    const pz = z + 0.38 * hScale;
    draw3DMiniBox(ctx, cam, col + 0.2, row + 0.2, col + 0.8, row + 0.8, z + 0.01, pz, "#581c87", "#3b0764", "#2e1065", "#e879f9");
    const pt = cam.tilePt(cx, cy, pz + 0.08 * hScale);
    const rad = Math.max(2.8, cam.approxCellPx * 0.14);
    ctx.beginPath();
    ctx.ellipse(pt[0], pt[1], rad, rad * 0.85, 0, 0, Math.PI * 2);
    ctx.fillStyle = "#f472b6";
    ctx.fill();
    return;
  }

  if (kind === "TERMINAL") {
    const pz = z + 0.34 * hScale;
    draw3DMiniBox(ctx, cam, col + 0.2, row + 0.2, col + 0.8, row + 0.8, z + 0.01, pz, "#1e3a5f", "#172554", "#0f172a", "#38bdf8");
    ctx.fillStyle = "#2dd4bf";
    ctx.strokeStyle = "#ccfbf1";
    ctx.lineWidth = 1.1;
    tracePoly(ctx, cam.tileQuad(col, row, pz + 0.02, 0.32));
    ctx.fill();
    ctx.stroke();
    return;
  }

  const pz = z + 0.26 * hScale;
  draw3DMiniBox(ctx, cam, col + 0.22, row + 0.22, col + 0.78, row + 0.78, z + 0.01, pz, "#475569", "#334155", "#1e293b", "#94a3b8");
  const pt = cam.tilePt(cx, cy, pz + 0.05 * hScale);
  const rad = Math.max(2.5, cam.approxCellPx * 0.13);
  ctx.beginPath();
  ctx.ellipse(pt[0], pt[1], rad, rad * 0.85, 0, 0, Math.PI * 2);
  ctx.fillStyle = "#fbbf24";
  ctx.fill();
}

// ---------------------------------------------------------------------------
// Per-Tile Top Surface Markings (all 22 gimmick designs from gui_map_renderer.py)
// ---------------------------------------------------------------------------

function drawTileTopDetails(
  ctx: CanvasRenderingContext2D,
  cam: MapCamera3D,
  col: number,
  row: number,
  z: number,
  cell: TileCell,
  isBorder: boolean
) {
  const tk = cell.tile_key;
  const lw = 1.6;

  // Concrete slab bevel on RANGED highland tiles
  if (
    cell.buildable_type === "RANGED" &&
    tk !== "tile_grass" &&
    !REED_TILE_KEYS.has(tk) &&
    !ICE_TILE_KEYS.has(tk) &&
    !YINYANG_TILE_KEYS.has(tk)
  ) {
    ctx.strokeStyle = "rgba(235,242,250,0.38)";
    ctx.lineWidth = 0.85;
    tracePoly(ctx, cam.tileQuad(col, row, z + 0.004, 0.09));
    ctx.stroke();
    ctx.strokeStyle = "rgba(255,255,255,0.40)";
    ctx.lineWidth = 1.0;
    drawLine(ctx, cam.tilePt(col + 0.03, row + 0.03, z), cam.tilePt(col + 0.97, row + 0.03, z));
  }

  // 1) Undeployable ground dashed amber frame
  if (tk === "tile_floor") {
    ctx.save();
    ctx.strokeStyle = "rgba(217,155,38,0.78)";
    ctx.lineWidth = 1.5;
    ctx.setLineDash([4, 3]);
    tracePoly(ctx, cam.tileQuad(col, row, z + 0.005, 0.1));
    ctx.stroke();
    ctx.restore();
    return;
  }

  // 2) Chamfered bunker cap on interior non-deployable highland blocks
  if (tk === "tile_forbidden" && !isBorder && cell.height_type === "HIGHLAND") {
    ctx.fillStyle = "#525963";
    ctx.strokeStyle = "#23282f";
    ctx.lineWidth = 0.8;
    tracePoly(ctx, cam.tileQuad(col, row, z + 0.08, 0.18));
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#383e46";
    ctx.strokeStyle = "#252a30";
    tracePoly(ctx, cam.tileQuad(col, row, z + 0.085, 0.28));
    ctx.fill();
    ctx.stroke();
    return;
  }

  // 3) Healing Rune
  if (tk === "tile_healing") {
    ctx.lineCap = "round";
    ctx.strokeStyle = "rgba(45,212,191,0.36)";
    ctx.lineWidth = 3.8;
    drawLine(ctx, cam.tilePt(col + 0.27, row + 0.5, z + 0.015), cam.tilePt(col + 0.73, row + 0.5, z + 0.015));
    drawLine(ctx, cam.tilePt(col + 0.5, row + 0.27, z + 0.015), cam.tilePt(col + 0.5, row + 0.73, z + 0.015));
    ctx.strokeStyle = "#5eead4";
    ctx.lineWidth = 1.9;
    drawLine(ctx, cam.tilePt(col + 0.28, row + 0.5, z + 0.018), cam.tilePt(col + 0.72, row + 0.5, z + 0.018));
    drawLine(ctx, cam.tilePt(col + 0.5, row + 0.28, z + 0.018), cam.tilePt(col + 0.5, row + 0.72, z + 0.018));
    return;
  }

  // 4) Defense Rune
  if (tk === "tile_defup") {
    ctx.fillStyle = "rgba(234,179,8,0.34)";
    ctx.strokeStyle = "#facc15";
    ctx.lineWidth = lw;
    tracePoly(ctx, [
      cam.tilePt(col + 0.26, row + 0.22, z + 0.015),
      cam.tilePt(col + 0.74, row + 0.22, z + 0.015),
      cam.tilePt(col + 0.7, row + 0.62, z + 0.015),
      cam.tilePt(col + 0.5, row + 0.8, z + 0.015),
      cam.tilePt(col + 0.3, row + 0.62, z + 0.015),
    ]);
    ctx.fill();
    ctx.stroke();
    drawLine(ctx, cam.tilePt(col + 0.5, row + 0.3, z + 0.018), cam.tilePt(col + 0.5, row + 0.68, z + 0.018));
    return;
  }

  // 5) Anti-Air Rune / Gazebo
  if (tk === "tile_gazebo") {
    ctx.fillStyle = "rgba(245,158,11,0.38)";
    ctx.strokeStyle = "#fbbf24";
    ctx.lineWidth = lw;
    tracePoly(ctx, [
      cam.tilePt(col + 0.5, row + 0.2, z + 0.015),
      cam.tilePt(col + 0.8, row + 0.56, z + 0.015),
      cam.tilePt(col + 0.5, row + 0.44, z + 0.015),
      cam.tilePt(col + 0.2, row + 0.56, z + 0.015),
    ]);
    ctx.fill();
    ctx.stroke();
    drawLine(ctx, cam.tilePt(col + 0.5, row + 0.44, z + 0.018), cam.tilePt(col + 0.5, row + 0.78, z + 0.018));
    return;
  }

  // 6) Specialist Shift Boost
  if (tk === "tile_bigforce") {
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = lw;
    for (const sgn of [-1, 1]) {
      const a = cam.tilePt(col + 0.5 + sgn * 0.14, row + 0.28, z + 0.015);
      const b = cam.tilePt(col + 0.5 + sgn * 0.3, row + 0.5, z + 0.015);
      const c = cam.tilePt(col + 0.5 + sgn * 0.14, row + 0.72, z + 0.015);
      ctx.beginPath();
      ctx.moveTo(a[0], a[1]);
      ctx.lineTo(b[0], b[1]);
      ctx.lineTo(c[0], c[1]);
      ctx.stroke();
    }
    return;
  }

  // 7) Grass, Reeds, Overgrown Plant (3D extruded blades!)
  if (
    tk === "tile_grass" ||
    REED_TILE_KEYS.has(tk) ||
    tk === "tile_ftplant_road" ||
    tk === "tile_ftplant_roadf" ||
    tk === "tile_ftplant_wall"
  ) {
    const isReed = REED_TILE_KEYS.has(tk);
    const bladeC = isReed ? "#e5d8a8" : tk === "tile_grass" ? "#d9f99d" : "#86efac";
    const bladeDark = isReed ? "#73653f" : "#5d7024";
    ctx.lineCap = "round";
    ctx.strokeStyle = bladeDark;
    ctx.lineWidth = 1.4;
    for (const ry of [0.3, 0.58, 0.8]) {
      for (const rx of [0.2, 0.42, 0.64, 0.82]) {
        const lean = isReed ? 0.07 : 0.03;
        const hBlade = isReed ? 0.16 : 0.11;
        drawLine(
          ctx,
          cam.tilePt(col + rx, row + ry, z + 0.005),
          cam.tilePt(col + rx + lean, row + ry - 0.06, z + hBlade)
        );
      }
    }
    ctx.strokeStyle = bladeC;
    ctx.lineWidth = 1.3;
    for (const ry of [0.26, 0.52, 0.76]) {
      for (const rx of [0.26, 0.5, 0.74]) {
        const lean = isReed ? 0.09 : -0.02;
        const hBlade = isReed ? 0.19 : 0.13;
        drawLine(
          ctx,
          cam.tilePt(col + rx, row + ry, z + 0.008),
          cam.tilePt(col + rx + lean, row + ry - 0.08, z + hBlade)
        );
      }
    }
    return;
  }

  // 8) Exhaust Vent / Stealth Smog
  if (tk === "tile_smog") {
    ctx.fillStyle = "#2c3440";
    ctx.strokeStyle = "#64748b";
    ctx.lineWidth = 1.0;
    tracePoly(ctx, cam.tileQuad(col, row, z + 0.008, 0.14));
    ctx.fill();
    ctx.stroke();
    ctx.strokeStyle = "#1e293b";
    for (const sy of [0.28, 0.44, 0.6, 0.74]) {
      drawLine(ctx, cam.tilePt(col + 0.18, row + sy, z + 0.01), cam.tilePt(col + 0.82, row + sy, z + 0.01));
    }
    ctx.fillStyle = "rgba(203,213,225,0.32)";
    const c1 = cam.tilePt(col + 0.4, row + 0.45, z + 0.12);
    const c2 = cam.tilePt(col + 0.62, row + 0.52, z + 0.18);
    const rP = Math.max(3.0, cam.approxCellPx * 0.18);
    ctx.beginPath();
    ctx.ellipse(c1[0], c1[1], rP, rP * 0.75, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.beginPath();
    ctx.ellipse(c2[0], c2[1], rP * 0.85, rP * 0.65, 0, 0, Math.PI * 2);
    ctx.fill();
    return;
  }

  // 9) Active Originium (glowing jagged crimson veins!)
  if (tk === "tile_infection") {
    ctx.fillStyle = "rgba(30,14,18,0.36)";
    tracePoly(ctx, cam.tileQuad(col, row, z + 0.006, 0.06));
    ctx.fill();
    const veins: [number, number][][] = [
      [
        [0.14, 0.24],
        [0.36, 0.36],
        [0.52, 0.48],
        [0.78, 0.26],
      ],
      [
        [0.2, 0.78],
        [0.44, 0.62],
        [0.58, 0.56],
        [0.84, 0.74],
      ],
      [
        [0.36, 0.36],
        [0.44, 0.62],
      ],
      [
        [0.52, 0.48],
        [0.68, 0.68],
      ],
    ];
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.strokeStyle = "rgba(220,38,38,0.48)";
    ctx.lineWidth = 3.4;
    for (const seg of veins) {
      ctx.beginPath();
      seg.forEach(([sx, sy], i) => {
        const p = cam.tilePt(col + sx, row + sy, z + 0.01);
        if (i === 0) ctx.moveTo(p[0], p[1]);
        else ctx.lineTo(p[0], p[1]);
      });
      ctx.stroke();
    }
    ctx.strokeStyle = "#f87171";
    ctx.lineWidth = 1.25;
    for (const seg of veins.slice(0, 2)) {
      ctx.beginPath();
      seg.forEach(([sx, sy], i) => {
        const p = cam.tilePt(col + sx, row + sy, z + 0.013);
        if (i === 0) ctx.moveTo(p[0], p[1]);
        else ctx.lineTo(p[0], p[1]);
      });
      ctx.stroke();
    }
    return;
  }

  // 10) Toxic / Pollution
  if (TOXIC_TILE_KEYS.has(tk)) {
    if (
      tk === "tile_toxicroad" ||
      tk === "tile_toxicwall" ||
      tk === "tile_pollution_road" ||
      tk === "tile_pollution_roadf"
    ) {
      ctx.strokeStyle = "rgba(220,38,38,0.45)";
      ctx.lineWidth = 1.1;
      tracePoly(ctx, cam.tileQuad(col, row, z + 0.008, 0.07));
      ctx.stroke();
      ctx.strokeStyle = "rgba(239,68,68,0.52)";
      ctx.lineWidth = 1.0;
      const a = cam.tilePt(col + 0.16, row + 0.22, z + 0.01);
      const b = cam.tilePt(col + 0.34, row + 0.38, z + 0.01);
      const c = cam.tilePt(col + 0.28, row + 0.52, z + 0.01);
      ctx.beginPath();
      ctx.moveTo(a[0], a[1]);
      ctx.lineTo(b[0], b[1]);
      ctx.lineTo(c[0], c[1]);
      ctx.stroke();
      drawLine(ctx, cam.tilePt(col + 0.82, row + 0.76, z + 0.01), cam.tilePt(col + 0.64, row + 0.62, z + 0.01));
    } else {
      ctx.fillStyle = "rgba(185,28,28,0.5)";
      ctx.strokeStyle = "#ef4444";
      ctx.lineWidth = lw;
      tracePoly(ctx, cam.tileQuad(col, row, z + 0.01, 0.2));
      ctx.fill();
      ctx.stroke();
      const core = cam.tilePt(col + 0.5, row + 0.5, z + 0.02);
      const rc = Math.max(2.5, cam.approxCellPx * 0.16);
      ctx.beginPath();
      ctx.ellipse(core[0], core[1], rc, rc * 0.75, 0, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(248,113,113,0.75)";
      ctx.fill();
    }
    return;
  }

  // 11) Thermal Vent / Lava / Steam
  if (LAVA_TILE_KEYS.has(tk)) {
    ctx.fillStyle = "#291d1a";
    ctx.strokeStyle = "#78716c";
    ctx.lineWidth = 1.0;
    tracePoly(ctx, cam.tileQuad(col, row, z + 0.01, 0.14));
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "rgba(249,115,22,0.65)";
    ctx.strokeStyle = "#fdba74";
    ctx.lineWidth = lw;
    tracePoly(ctx, cam.tileQuad(col, row, z + 0.015, 0.26));
    ctx.fill();
    ctx.stroke();
    return;
  }

  // 12) Corrosion / Poison Gas
  if (CORROSION_TILE_KEYS.has(tk) || tk === "tile_poison") {
    const isPoison = tk === "tile_poison";
    ctx.fillStyle = isPoison ? "rgba(132,204,22,0.3)" : "rgba(234,179,8,0.3)";
    ctx.strokeStyle = isPoison ? "#84cc16" : "#eab308";
    ctx.lineWidth = lw;
    tracePoly(ctx, cam.tileQuad(col, row, z + 0.01, 0.18));
    ctx.fill();
    ctx.stroke();
    drawLine(ctx, cam.tilePt(col + 0.25, row + 0.25, z + 0.012), cam.tilePt(col + 0.75, row + 0.75, z + 0.012));
    return;
  }

  // 13) Ice & Turn-Ice
  if (ICE_TILE_KEYS.has(tk)) {
    ctx.strokeStyle = "rgba(240,249,255,0.65)";
    ctx.lineWidth = 1.6;
    ctx.lineCap = "round";
    drawLine(ctx, cam.tilePt(col + 0.16, row + 0.34, z + 0.01), cam.tilePt(col + 0.38, row + 0.14, z + 0.01));
    drawLine(ctx, cam.tilePt(col + 0.54, row + 0.82, z + 0.01), cam.tilePt(col + 0.84, row + 0.56, z + 0.01));
    ctx.strokeStyle = "rgba(224,242,254,0.6)";
    ctx.lineWidth = 0.9;
    tracePoly(ctx, cam.tileQuad(col, row, z + 0.008, 0.07));
    ctx.stroke();
    if (tk.startsWith("tile_icetur_")) {
      const suffix = tk.split("_").pop() || "";
      const xEnd = suffix.includes("l") ? 0.2 : 0.8;
      const yEnd = suffix.includes("t") ? 0.2 : 0.8;
      const p0 = cam.tilePt(col + xEnd, row + 0.5, z + 0.015);
      const pm = cam.tilePt(col + 0.5, row + 0.5, z + 0.015);
      const p1 = cam.tilePt(col + 0.5, row + yEnd, z + 0.015);
      ctx.strokeStyle = "#0369a1";
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      ctx.moveTo(p0[0], p0[1]);
      ctx.quadraticCurveTo(pm[0], pm[1], p1[0], p1[1]);
      ctx.stroke();
    }
    return;
  }

  // 14) Fence / Guardrail (3D raised posts & bars!)
  if (FENCE_TILE_KEYS.has(tk)) {
    const railH = cam.pitchDeg < 85.0 ? 0.18 : 0.04;
    ctx.save();
    ctx.strokeStyle = "rgba(234,179,8,0.7)";
    ctx.lineWidth = 1.5;
    ctx.setLineDash([4, 3]);
    tracePoly(ctx, cam.tileQuad(col, row, z + 0.006, 0.09));
    ctx.stroke();
    ctx.restore();
    ctx.strokeStyle = tk === "tile_wooden_wall" ? "#d97706" : "#94a3b8";
    ctx.lineWidth = 1.7;
    for (const [px, py] of [
      [0.12, 0.12],
      [0.88, 0.12],
      [0.88, 0.88],
      [0.12, 0.88],
    ]) {
      drawLine(ctx, cam.tilePt(col + px, row + py, z), cam.tilePt(col + px, row + py, z + railH));
    }
    tracePoly(ctx, cam.tileQuad(col, row, z + railH, 0.12));
    ctx.stroke();
    return;
  }

  // 15) Passage Entrance / Exit
  if (tk === "tile_telin" || tk === "tile_telout") {
    ctx.fillStyle = "#11161f";
    ctx.strokeStyle = "#475569";
    ctx.lineWidth = 1.0;
    tracePoly(ctx, cam.tileQuad(col, row, z + 0.006, 0.14));
    ctx.fill();
    ctx.stroke();
    const isIn = tk === "tile_telin";
    ctx.fillStyle = isIn ? "rgba(249,115,22,0.68)" : "rgba(56,189,248,0.68)";
    ctx.strokeStyle = isIn ? "#fdba74" : "#7dd3fc";
    ctx.lineWidth = lw;
    tracePoly(ctx, [
      cam.tilePt(col + 0.5, row + (isIn ? 0.76 : 0.24), z + 0.02),
      cam.tilePt(col + 0.74, row + (isIn ? 0.34 : 0.66), z + 0.02),
      cam.tilePt(col + 0.26, row + (isIn ? 0.34 : 0.66), z + 0.02),
    ]);
    ctx.fill();
    ctx.stroke();
    return;
  }

  // 16) Yin-Yang Seals
  if (YINYANG_TILE_KEYS.has(tk)) {
    ctx.strokeStyle = "#d97706";
    ctx.lineWidth = 1.4;
    tracePoly(ctx, cam.tileQuad(col, row, z + 0.008, 0.12));
    ctx.stroke();
    const cPt = cam.tilePt(col + 0.5, row + 0.5, z + 0.015);
    const rad = Math.max(3.0, cam.approxCellPx * 0.24);
    ctx.beginPath();
    ctx.ellipse(cPt[0], cPt[1], rad, rad * 0.85, 0, 0, Math.PI * 2);
    ctx.fillStyle = "#f8fafc";
    ctx.strokeStyle = "#0f172a";
    ctx.lineWidth = 1.2;
    ctx.fill();
    ctx.stroke();
    ctx.beginPath();
    ctx.ellipse(cPt[0], cPt[1], rad, rad * 0.85, 0, Math.PI * 0.5, Math.PI * 1.5);
    ctx.closePath();
    ctx.fillStyle = "#0f172a";
    ctx.fill();
    return;
  }

  // 17) Wooden Bridge
  if (tk === "tile_woodrd") {
    ctx.strokeStyle = "#3d2715";
    ctx.lineWidth = 1.4;
    for (const py of [0.25, 0.5, 0.75]) {
      drawLine(ctx, cam.tilePt(col + 0.06, row + py, z + 0.008), cam.tilePt(col + 0.94, row + py, z + 0.008));
    }
    ctx.strokeStyle = "#b8895a";
    ctx.lineWidth = 0.8;
    drawLine(ctx, cam.tilePt(col + 0.14, row + 0.06, z + 0.01), cam.tilePt(col + 0.14, row + 0.94, z + 0.01));
    drawLine(ctx, cam.tilePt(col + 0.86, row + 0.06, z + 0.01), cam.tilePt(col + 0.86, row + 0.94, z + 0.01));
    return;
  }

  // 18) Stairs & Passable Elevated Wall
  if (tk === "tile_stairs") {
    ctx.strokeStyle = "#3b352f";
    ctx.lineWidth = 1.1;
    const zStep = z + (z < 0.1 ? 0.04 : -0.02);
    for (const sy of [0.2, 0.4, 0.6, 0.8]) {
      drawLine(ctx, cam.tilePt(col + 0.08, row + sy, zStep), cam.tilePt(col + 0.92, row + sy, zStep));
    }
    return;
  }
  if (tk === "tile_passable_wall" || tk === "tile_passable_wall_forbidden") {
    ctx.strokeStyle = "#d97706";
    ctx.lineWidth = 1.1;
    tracePoly(ctx, cam.tileQuad(col, row, z + 0.01, 0.1));
    ctx.stroke();
    return;
  }

  // 19) Nethersea Brand
  if (CREEP_TILE_KEYS.has(tk)) {
    ctx.strokeStyle = "rgba(56,189,248,0.48)";
    ctx.lineWidth = 1.1;
    drawLine(ctx, cam.tilePt(col + 0.18, row + 0.28, z + 0.01), cam.tilePt(col + 0.62, row + 0.56, z + 0.01));
    drawLine(ctx, cam.tilePt(col + 0.34, row + 0.76, z + 0.01), cam.tilePt(col + 0.82, row + 0.38, z + 0.01));
    return;
  }

  // 20) Gravity Switch & Sci-Fi Gold Deck
  if (tk === "tile_grvtybtn") {
    ctx.fillStyle = "#065f46";
    ctx.strokeStyle = "#34d399";
    ctx.lineWidth = lw;
    tracePoly(ctx, cam.tileQuad(col, row, z + 0.012, 0.16));
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#6ee7b7";
    tracePoly(ctx, cam.tileQuad(col, row, z + 0.02, 0.34));
    ctx.fill();
    return;
  }
  if (tk === "tile_ristar_road" || tk === "tile_ristar_road_forbidden") {
    ctx.strokeStyle = "rgba(234,179,8,0.7)";
    ctx.lineWidth = 1.4;
    tracePoly(ctx, cam.tileQuad(col, row, z + 0.008, 0.09));
    ctx.stroke();
    return;
  }

  // 21) Bog / Quicksand
  if (tk === "tile_mire" || tk === "tile_quicksand") {
    const isQ = tk === "tile_quicksand";
    const cPt = cam.tilePt(col + 0.5, row + 0.5, z + 0.01);
    const rm = Math.max(3.0, cam.approxCellPx * 0.26);
    ctx.beginPath();
    ctx.ellipse(cPt[0], cPt[1], rm, rm * 0.72, 0, 0, Math.PI * 2);
    ctx.fillStyle = isQ ? "rgba(253,230,138,0.3)" : "rgba(41,37,36,0.3)";
    ctx.strokeStyle = isQ ? "#fde68a" : "#292524";
    ctx.lineWidth = 1.0;
    ctx.fill();
    ctx.stroke();
    return;
  }

  // 22) Magic Circle, Fuse, Rope, RCM, SP Recovery
  if (tk === "tile_magic_circle" || tk === "tile_magic_circle_h") {
    const cPt = cam.tilePt(col + 0.5, row + 0.5, z + 0.015);
    const rad = Math.max(3.0, cam.approxCellPx * 0.28);
    ctx.fillStyle = "rgba(245,158,11,0.22)";
    ctx.strokeStyle = "#fbbf24";
    ctx.lineWidth = lw;
    ctx.beginPath();
    ctx.ellipse(cPt[0], cPt[1], rad, rad * 0.8, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.beginPath();
    ctx.ellipse(cPt[0], cPt[1], rad * 0.52, rad * 0.42, 0, 0, Math.PI * 2);
    ctx.stroke();
    return;
  }
  if (tk === "tile_cnvfuse" || tk === "tile_cnvfuse_fbd") {
    ctx.save();
    ctx.strokeStyle = "#f97316";
    ctx.lineWidth = 1.6;
    ctx.setLineDash([4, 3]);
    drawLine(ctx, cam.tilePt(col + 0.1, row + 0.5, z + 0.012), cam.tilePt(col + 0.9, row + 0.5, z + 0.012));
    ctx.restore();
    return;
  }
  if (ROPE_TILE_KEYS.has(tk)) {
    const cPt = cam.tilePt(col + 0.5, row + 0.5, z + 0.015);
    const rA = Math.max(2.5, cam.approxCellPx * 0.16);
    ctx.beginPath();
    ctx.ellipse(cPt[0], cPt[1], rA, rA * 0.8, 0, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(251,191,36,0.28)";
    ctx.strokeStyle = "#fbbf24";
    ctx.lineWidth = lw;
    ctx.fill();
    ctx.stroke();
    return;
  }
  if (tk === "tile_rcm_crate" || tk === "tile_rcm_operator") {
    const isOp = tk === "tile_rcm_operator";
    ctx.save();
    ctx.fillStyle = isOp ? "rgba(56,189,248,0.16)" : "rgba(251,191,36,0.16)";
    ctx.strokeStyle = isOp ? "#38bdf8" : "#fbbf24";
    ctx.lineWidth = 1.4;
    ctx.setLineDash([4, 3]);
    tracePoly(ctx, cam.tileQuad(col, row, z + 0.01, 0.16));
    ctx.fill();
    ctx.stroke();
    ctx.restore();
    return;
  }
  if (tk === "tile_sp_recovery") {
    ctx.fillStyle = "rgba(56,189,248,0.34)";
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = lw;
    tracePoly(ctx, [
      cam.tilePt(col + 0.5, row + 0.22, z + 0.015),
      cam.tilePt(col + 0.72, row + 0.5, z + 0.015),
      cam.tilePt(col + 0.5, row + 0.78, z + 0.015),
      cam.tilePt(col + 0.28, row + 0.5, z + 0.015),
    ]);
    ctx.fill();
    ctx.stroke();
    return;
  }

  // Default tactical corner ticks on MELEE / ALL ground tiles
  if ((cell.buildable_type === "MELEE" || cell.buildable_type === "ALL") && cam.approxCellPx >= 28) {
    ctx.strokeStyle =
      cell.buildable_type === "ALL" ? "rgba(103,232,249,0.52)" : "rgba(226,232,240,0.28)";
    ctx.lineWidth = cell.buildable_type === "ALL" ? 1.15 : 1.0;
    const m = 0.14,
      s = 0.16;
    const corners: [number, number, number, number, number, number][] = [
      [m, m, m + s, m, m, m + s],
      [1 - m, m, 1 - m - s, m, 1 - m, m + s],
      [m, 1 - m, m + s, 1 - m, m, 1 - m - s],
      [1 - m, 1 - m, 1 - m - s, 1 - m, 1 - m, 1 - m - s],
    ];
    for (const [ax, ay, bx, by, cx, cy] of corners) {
      const p0 = cam.tilePt(col + ax, row + ay, z + 0.005);
      drawLine(ctx, p0, cam.tilePt(col + bx, row + by, z + 0.005));
      drawLine(ctx, p0, cam.tilePt(col + cx, row + cy, z + 0.005));
    }
  }
}

// ---------------------------------------------------------------------------
// 60fps Keyframe Interpolator & Dynamic Battle Layer Renderer
// ---------------------------------------------------------------------------

function lerpNum(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function interpolateSimFrames(f0: SimFrame, f1: SimFrame | null, rawAlpha: number): SimFrame {
  const alpha = Math.max(0, Math.min(1, rawAlpha));
  if (!f1 || alpha <= 1e-4) return f0;
  if (alpha >= 1 - 1e-4) return f1;

  const dtSpan = Math.max(0.05, f1.time_sec - f0.time_sec);

  // 1) Interpolate allies (match by label + token flag + tile coordinate)
  const a1Map = new Map<string, SimFrameAlly>();
  for (const a1 of f1.allies) {
    a1Map.set(`${a1.label}|${a1.is_token ? 1 : 0}|${a1.row},${a1.col}`, a1);
  }
  const allies: SimFrameAlly[] = [];
  for (const a0 of f0.allies) {
    const key = `${a0.label}|${a0.is_token ? 1 : 0}|${a0.row},${a0.col}`;
    const a1 = a1Map.get(key);
    if (a1) {
      const sameSkillState = a0.skill_active === a1.skill_active;
      allies.push({
        ...a0,
        hp_ratio: lerpNum(a0.hp_ratio, a1.hp_ratio, alpha),
        barrier_ratio: lerpNum(a0.barrier_ratio ?? 0, a1.barrier_ratio ?? 0, alpha),
        shield_stacks: alpha >= 0.5 ? a1.shield_stacks : a0.shield_stacks,
        sp_ratio: sameSkillState
          ? lerpNum(a0.sp_ratio, a1.sp_ratio, alpha)
          : alpha >= 0.5
          ? a1.sp_ratio
          : a0.sp_ratio,
        skill_ratio: sameSkillState
          ? lerpNum(a0.skill_ratio ?? 0, a1.skill_ratio ?? 0, alpha)
          : alpha >= 0.5
          ? (a1.skill_ratio ?? 0)
          : (a0.skill_ratio ?? 0),
        ammo_left: alpha >= 0.5 ? a1.ammo_left : a0.ammo_left,
        is_infinite_active: alpha >= 0.5 ? a1.is_infinite_active : a0.is_infinite_active,
        skill_active: alpha >= 0.5 ? a1.skill_active : a0.skill_active,
        sp_ready: alpha >= 0.5 ? a1.sp_ready : a0.sp_ready,
      });
    } else if (alpha < 0.7) {
      allies.push(a0);
    }
  }
  if (alpha >= 0.55) {
    const a0Keys = new Set(f0.allies.map((a) => `${a.label}|${a.is_token ? 1 : 0}|${a.row},${a.col}`));
    for (const a1 of f1.allies) {
      const key = `${a1.label}|${a1.is_token ? 1 : 0}|${a1.row},${a1.col}`;
      if (!a0Keys.has(key)) allies.push(a1);
    }
  }

  // 2) Interpolate enemies by stable `uid` (fallback: nearest same-name within 1.6 tiles)
  const e1ByUid = new Map<number, SimFrameEnemy>();
  const usedE1 = new Set<number>();
  for (let i = 0; i < f1.enemies.length; i++) {
    const e1 = f1.enemies[i];
    if (typeof e1.uid === "number" && e1.uid >= 0) {
      e1ByUid.set(e1.uid, e1);
    }
  }
  const enemies: SimFrameEnemy[] = [];
  for (const e0 of f0.enemies) {
    let e1: SimFrameEnemy | undefined;
    if (typeof e0.uid === "number" && e0.uid >= 0) {
      e1 = e1ByUid.get(e0.uid);
    } else {
      let bestDist = 1.6;
      let bestIdx = -1;
      for (let i = 0; i < f1.enemies.length; i++) {
        if (usedE1.has(i)) continue;
        const cand = f1.enemies[i];
        if (cand.name !== e0.name) continue;
        const d = Math.hypot(cand.col - e0.col, cand.row - e0.row);
        if (d < bestDist) {
          bestDist = d;
          bestIdx = i;
        }
      }
      if (bestIdx >= 0) {
        usedE1.add(bestIdx);
        e1 = f1.enemies[bestIdx];
      }
    }

    if (e1) {
      const jumpDist = Math.hypot(e1.col - e0.col, e1.row - e0.row);
      if (jumpDist > 2.5) {
        enemies.push(alpha < 0.5 ? e0 : e1);
      } else {
        enemies.push({
          ...e0,
          col: lerpNum(e0.col, e1.col, alpha),
          row: lerpNum(e0.row, e1.row, alpha),
          hp_ratio: lerpNum(e0.hp_ratio, e1.hp_ratio, alpha),
          is_reviving: alpha >= 0.5 ? e1.is_reviving : e0.is_reviving,
        });
      }
    } else if (alpha < 0.5) {
      enemies.push({
        ...e0,
        hp_ratio: Math.max(0, e0.hp_ratio * (1 - alpha * 2)),
      });
    }
  }

  // 3) Interpolate & extrapolate 3D projectiles for smooth 60fps flight
  const p0List = f0.projectiles || [];
  const p1List = f1.projectiles || [];
  const p1ById = new Map<number, SimFrameProjectile>();
  const p0Ids = new Set<number>();
  for (const p1 of p1List) {
    if (typeof p1.id === "number" && p1.id > 0) p1ById.set(p1.id, p1);
  }
  const projectiles: SimFrameProjectile[] = [];
  for (const p0 of p0List) {
    const pid = typeof p0.id === "number" && p0.id > 0 ? p0.id : 0;
    if (pid > 0) p0Ids.add(pid);
    const p1 = pid > 0 ? p1ById.get(pid) : undefined;
    if (p1) {
      projectiles.push({
        ...p0,
        progress: lerpNum(p0.progress, p1.progress, alpha),
      });
    } else {
      const dur = Math.max(0.22, p0.dur || 0.40);
      const nextProg = p0.progress + (alpha * dtSpan) / dur;
      if (nextProg <= 1.06) {
        projectiles.push({
          ...p0,
          progress: Math.min(1.0, nextProg),
        });
      }
    }
  }
  for (const p1 of p1List) {
    const pid = typeof p1.id === "number" && p1.id > 0 ? p1.id : 0;
    if (pid > 0 && p0Ids.has(pid)) continue;
    const dur = Math.max(0.22, p1.dur || 0.40);
    const estProg = p1.progress - ((1 - alpha) * dtSpan) / dur;
    if (estProg >= 0.02) {
      projectiles.push({
        ...p1,
        progress: Math.max(0.04, Math.min(1.0, estProg)),
      });
    }
  }

  // 4) Gently expand circular shockwaves; keep tile-locked (diamond/square) blast extents fixed
  const blasts: SimFrameBlast[] = (f0.blasts || []).map((b) =>
    b.shape === "diamond" || b.shape === "square"
      ? { ...b }
      : {
          ...b,
          radius: b.radius * (0.90 + 0.16 * alpha),
        }
  );

  return {
    time_sec: lerpNum(f0.time_sec, f1.time_sec, alpha),
    dp: lerpNum(f0.dp, f1.dp, alpha),
    life_points: alpha >= 0.5 ? f1.life_points : f0.life_points,
    killed: alpha >= 0.5 ? f1.killed : f0.killed,
    total_enemies: f0.total_enemies,
    deploy_used: alpha >= 0.5 ? f1.deploy_used : f0.deploy_used,
    deploy_limit: f0.deploy_limit,
    next_deploy_label: alpha >= 0.5 ? f1.next_deploy_label : f0.next_deploy_label,
    next_deploy_cost: alpha >= 0.5 ? f1.next_deploy_cost : f0.next_deploy_cost,
    retreat_count: alpha >= 0.5 ? f1.retreat_count : f0.retreat_count,
    cooldowns: alpha >= 0.5 ? f1.cooldowns : f0.cooldowns,
    danger_cells: alpha >= 0.5 ? f1.danger_cells : f0.danger_cells,
    enemies,
    allies,
    blasts,
    projectiles,
  };
}

interface LiveBattleDrawOptions {
  showDanger: boolean;
  dangerMode: DangerDisplayMode;
  rangeMode: RangeDisplayMode;
  placements: PlacementHint[];
  hoverRc: [number, number] | null;
  selectedTile: [number, number] | null;
}

function drawLiveBattleLayer(
  ctx: CanvasRenderingContext2D,
  cam: MapCamera3D,
  elevCache: Map<string, number>,
  simFrame: SimFrame,
  opts: LiveBattleDrawOptions
): void {
  // 0A) Dynamic Per-Frame Danger Zone Heatmap (`simFrame.danger_cells`)
  if (opts.showDanger && simFrame.danger_cells && simFrame.danger_cells.length > 0) {
    ctx.save();
    for (const [dr, dc, th, ex] of simFrame.danger_cells) {
      const val =
        opts.dangerMode === "threat"
          ? th
          : opts.dangerMode === "exposure"
          ? ex
          : Math.max(th, ex * 0.9);
      if (val < 0.14) continue;
      const clamped = Math.max(0, Math.min(1, val));
      const z = (elevCache.get(`${dr},${dc}`) || 0) + 0.015;
      if (opts.dangerMode === "threat") {
        ctx.fillStyle = `rgba(249,115,22,${(clamped * 0.56).toFixed(2)})`;
      } else if (opts.dangerMode === "exposure") {
        ctx.fillStyle = `rgba(192,132,252,${(clamped * 0.54).toFixed(2)})`;
      } else {
        ctx.fillStyle =
          clamped >= 0.75
            ? `rgba(239,68,68,${(clamped * 0.58).toFixed(2)})`
            : `rgba(251,146,60,${(clamped * 0.48).toFixed(2)})`;
      }
      tracePoly(ctx, cam.tileQuad(dc, dr, z, 0.04));
      ctx.fill();
      if (clamped >= 0.72) {
        ctx.strokeStyle =
          opts.dangerMode === "exposure" ? "rgba(233,213,255,0.85)" : "rgba(254,202,202,0.85)";
        ctx.lineWidth = 1.4;
        ctx.setLineDash([4, 3]);
        ctx.stroke();
        ctx.setLineDash([]);
      }
    }
    ctx.restore();
  }

  // 0B) Live Attack & Skill Range Overlay for Deployed Allies
  if (opts.rangeMode !== "none" && opts.placements.length > 0) {
    const plByRc = new Map<string, PlacementHint>();
    for (const p of opts.placements) {
      plByRc.set(`${p.row},${p.col}`, p);
    }
    const liveBase = new Set<string>();
    const liveSkill = new Set<string>();
    const focusRc = opts.hoverRc || opts.selectedTile;
    for (const a of simFrame.allies) {
      const p = plByRc.get(`${a.row},${a.col}`);
      if (!p) continue;
      const isFocused = Boolean(focusRc && focusRc[0] === a.row && focusRc[1] === a.col);
      if (opts.rangeMode === "smart" && !isFocused && !a.skill_active) continue;
      if (opts.rangeMode === "skill" && !isFocused && !a.skill_active) continue;
      const cells = a.skill_active && p.skill_range_cells?.length ? p.skill_range_cells : p.base_range_cells || [];
      if (a.skill_active) {
        for (const [rr, cc] of cells) liveSkill.add(`${rr},${cc}`);
      } else {
        for (const [rr, cc] of cells) liveBase.add(`${rr},${cc}`);
        if (isFocused && p.skill_range_cells?.length) {
          for (const [rr, cc] of p.skill_range_cells) {
            if (!liveBase.has(`${rr},${cc}`)) liveSkill.add(`${rr},${cc}`);
          }
        }
      }
    }
    if (liveBase.size > 0 || liveSkill.size > 0) {
      ctx.save();
      for (const k of liveBase) {
        const [rr, cc] = k.split(",").map(Number);
        const z = (elevCache.get(k) || 0) + 0.02;
        ctx.fillStyle = "rgba(253,224,71,0.22)";
        ctx.strokeStyle = "rgba(253,224,71,0.72)";
        ctx.lineWidth = 1.2;
        ctx.setLineDash([4, 3]);
        tracePoly(ctx, cam.tileQuad(cc, rr, z, 0.04));
        ctx.fill();
        ctx.stroke();
      }
      for (const k of liveSkill) {
        const [rr, cc] = k.split(",").map(Number);
        const z = (elevCache.get(k) || 0) + 0.022;
        ctx.fillStyle = "rgba(251,146,60,0.24)";
        ctx.strokeStyle = "rgba(253,186,116,0.85)";
        ctx.lineWidth = 1.4;
        ctx.setLineDash([3, 3]);
        tracePoly(ctx, cam.tileQuad(cc, rr, z, 0.04));
        ctx.fill();
        ctx.stroke();
      }
      ctx.restore();
    }
  }

  // 0C) Owner-to-Token / Return-Marker Dashed Tether Lines (`owner_rc`)
  for (const a of simFrame.allies) {
    if (!a.owner_rc || a.owner_rc.length < 2) continue;
    const [orow, ocol] = a.owner_rc;
    if (orow === a.row && ocol === a.col) continue;
    const oz = (elevCache.get(`${orow},${ocol}`) || 0) + 0.21;
    const tz = (elevCache.get(`${a.row},${a.col}`) || 0) + 0.21;
    const oPt = cam.tilePt(ocol + 0.5, orow + 0.5, oz);
    const tPt = cam.tilePt(a.col + 0.5, a.row + 0.5, tz);
    ctx.save();
    ctx.strokeStyle = a.role_tag === "복귀 위치" ? "rgba(192,132,252,0.78)" : "rgba(56,189,248,0.68)";
    ctx.lineWidth = 1.6;
    ctx.setLineDash([5, 4]);
    drawLine(ctx, oPt, tPt);
    ctx.restore();
  }

  // 1) Deployed Operators, Tokens & Stage Mines (with clipped avatar portraits!)
  for (const a of simFrame.allies) {
    const mz = (elevCache.get(`${a.row},${a.col}`) || 0) + 0.05;
    const cPt = cam.tilePt(a.col + 0.5, a.row + 0.5, mz + 0.16);
    const isMine = a.icon_id === "trap_012_mine" || a.icon_id === "trap_018_bomb";
    const isReturnMarker = a.role_tag === "복귀 위치";
    const rad = Math.max(isMine || isReturnMarker ? 10 : 14, cam.approxCellPx * (isMine || isReturnMarker ? 0.24 : 0.34));

    if (isReturnMarker) {
      ctx.save();
      tracePoly(ctx, [
        [cPt[0], cPt[1] - rad],
        [cPt[0] + rad, cPt[1]],
        [cPt[0], cPt[1] + rad],
        [cPt[0] - rad, cPt[1]],
      ]);
      ctx.fillStyle = "rgba(147,51,234,0.78)";
      ctx.strokeStyle = "#e9d5ff";
      ctx.lineWidth = 2.0;
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = "#faf5ff";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.font = `900 ${Math.max(8, Math.round(rad * 0.68))}px "Malgun Gothic", sans-serif`;
      ctx.fillText("복귀", cPt[0], cPt[1] + 0.5);
      ctx.restore();
      continue;
    }

    if (isMine) {
      const isBomb = a.icon_id === "trap_018_bomb";
      ctx.save();
      if (a.sp_ready) {
        ctx.beginPath();
        ctx.arc(cPt[0], cPt[1], rad + 4, 0, Math.PI * 2);
        ctx.fillStyle = isBomb ? "rgba(239,68,68,0.28)" : "rgba(249,115,22,0.28)";
        ctx.strokeStyle = isBomb ? "#f87171" : "#fb923c";
        ctx.lineWidth = 1.6;
        ctx.fill();
        ctx.stroke();
      }
      ctx.beginPath();
      ctx.arc(cPt[0], cPt[1], rad, 0, Math.PI * 2);
      ctx.fillStyle = a.sp_ready
        ? isBomb
          ? "#dc2626"
          : "#ea580c"
        : isBomb
        ? "#7f1d1d"
        : "#7c2d12";
      ctx.strokeStyle = a.sp_ready ? "#fef08a" : "#fdba74";
      ctx.lineWidth = 1.8;
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = "#09090c";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.font = `900 ${Math.max(8, Math.round(rad * 0.72))}px "Malgun Gothic", sans-serif`;
      ctx.fillText(isBomb ? "폭탄" : "지뢰", cPt[0], cPt[1] + 0.5);
      // Draw arming progress bar when trap_012_mine is still arming
      if (!a.sp_ready && (a.sp_ratio ?? 0) >= 0) {
        const mbw = Math.max(22, Math.round(rad * 2.1));
        const mbx = cPt[0] - mbw / 2;
        const mby = cPt[1] + rad + 2;
        ctx.fillStyle = "rgba(9,9,12,0.92)";
        ctx.fillRect(mbx - 0.5, mby - 0.5, mbw + 1, 4);
        ctx.fillStyle = "#fbbf24";
        ctx.fillRect(mbx, mby, mbw * Math.max(0, Math.min(1, a.sp_ratio || 0)), 3);
      }
      ctx.restore();
      continue;
    }

    // Subtle ground drop shadow
    ctx.beginPath();
    ctx.arc(cPt[0], cPt[1] + 3.5, rad * 0.92, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(0,0,0,0.45)";
    ctx.fill();

    // Glowing skill-active aura halo
    if (a.skill_active) {
      ctx.beginPath();
      ctx.arc(cPt[0], cPt[1], rad + 5.5, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(250,204,21,0.30)";
      ctx.strokeStyle = "#fef08a";
      ctx.lineWidth = 2.2;
      ctx.fill();
      ctx.stroke();
    }

    const iconKey = a.icon_id || "";
    const cachedAvatar = iconKey ? AVATAR_IMG_CACHE.get(iconKey) : undefined;
    const hasImg = cachedAvatar instanceof HTMLImageElement;

    if (hasImg) {
      ctx.save();
      ctx.beginPath();
      ctx.arc(cPt[0], cPt[1], rad, 0, Math.PI * 2);
      ctx.clip();
      ctx.drawImage(cachedAvatar, cPt[0] - rad, cPt[1] - rad, rad * 2, rad * 2);
      ctx.restore();

      ctx.beginPath();
      ctx.arc(cPt[0], cPt[1], rad, 0, Math.PI * 2);
      ctx.strokeStyle = a.skill_active ? "#fef08a" : a.is_token ? "#38bdf8" : "#facc15";
      ctx.lineWidth = a.skill_active ? 2.8 : 2.2;
      ctx.stroke();

      // Rim directional pointer triangle
      const dirAngle = [0, Math.PI / 2, Math.PI, -Math.PI / 2][a.direction % 4];
      const px = cPt[0] + Math.cos(dirAngle) * (rad + 6);
      const py = cPt[1] + Math.sin(dirAngle) * (rad + 6);
      const lx = cPt[0] + Math.cos(dirAngle - 0.36) * (rad - 1);
      const ly = cPt[1] + Math.sin(dirAngle - 0.36) * (rad - 1);
      const rx = cPt[0] + Math.cos(dirAngle + 0.36) * (rad - 1);
      const ry = cPt[1] + Math.sin(dirAngle + 0.36) * (rad - 1);
      ctx.fillStyle = a.skill_active ? "#fef08a" : a.is_token ? "#7dd3fc" : "#facc15";
      ctx.strokeStyle = "#09090c";
      ctx.lineWidth = 1.2;
      tracePoly(ctx, [
        [px, py],
        [lx, ly],
        [rx, ry],
      ]);
      ctx.fill();
      ctx.stroke();
    } else {
      tracePoly(ctx, [
        [cPt[0], cPt[1] - rad],
        [cPt[0] + rad, cPt[1]],
        [cPt[0], cPt[1] + rad],
        [cPt[0] - rad, cPt[1]],
      ]);
      ctx.fillStyle = a.skill_active ? "#fde047" : a.is_token ? "#38bdf8" : "#eab308";
      ctx.strokeStyle = "#09090c";
      ctx.lineWidth = 1.8;
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = "#09090c";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.font = `800 ${Math.max(8, Math.round(rad * 0.50))}px "Malgun Gothic", sans-serif`;
      ctx.fillText(a.label.slice(0, 3), cPt[0], cPt[1] - 2);
      ctx.font = `900 ${Math.max(8, Math.round(rad * 0.52))}px sans-serif`;
      ctx.fillText(DIR_ARROW[a.direction] || "→", cPt[0], cPt[1] + rad * 0.42);
    }

    // Hit-blocking Shields (`shield_stacks`: cyan outer ring + up to 4 orbiting orbs)
    const shields = a.shield_stacks || 0;
    if (shields > 0) {
      ctx.save();
      ctx.beginPath();
      ctx.arc(cPt[0], cPt[1], rad + 3.5, 0, Math.PI * 2);
      ctx.strokeStyle = "rgba(56,189,248,0.92)";
      ctx.lineWidth = 2.0;
      ctx.stroke();
      const pipCnt = Math.min(4, shields);
      for (let si = 0; si < pipCnt; si++) {
        const ang = -Math.PI / 2 + (si * Math.PI * 2) / pipCnt;
        const sx = cPt[0] + Math.cos(ang) * (rad + 4.5);
        const sy = cPt[1] + Math.sin(ang) * (rad + 4.5);
        ctx.beginPath();
        ctx.arc(sx, sy, 3.0, 0, Math.PI * 2);
        ctx.fillStyle = "#bae6fd";
        ctx.strokeStyle = "#0284c7";
        ctx.lineWidth = 1.0;
        ctx.fill();
        ctx.stroke();
      }
      ctx.restore();
    }

    // Deploy Order Corner Chip (`#1`, `#2`, ...)
    if ((a.deploy_order || 0) > 0 && !a.is_token) {
      const chipX = cPt[0] - rad * 0.85;
      const chipY = cPt[1] - rad * 0.85;
      ctx.save();
      ctx.fillStyle = "rgba(9,9,12,0.88)";
      ctx.strokeStyle = "rgba(250,204,21,0.75)";
      ctx.lineWidth = 1.0;
      ctx.fillRect(chipX - 8, chipY - 6, 16, 12);
      ctx.strokeRect(chipX - 8, chipY - 6, 16, 12);
      ctx.fillStyle = "#fef08a";
      ctx.font = "800 8.5px Consolas, monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(`#${a.deploy_order}`, chipX, chipY + 0.5);
      ctx.restore();
    }

    // HP, Absorb Barrier & SP / Skill Duration / Ammo Gauge (Arknights-accurate!)
    const bw = Math.max(34, Math.round(rad * 2.15));
    const bx = cPt[0] - bw / 2;
    const hpY = cPt[1] + rad + 2;
    const barrierRatio = Math.max(0, Math.min(1, a.barrier_ratio || 0));
    if (barrierRatio > 0.005) {
      const barY = hpY - 4;
      ctx.fillStyle = "rgba(9,9,12,0.92)";
      ctx.fillRect(bx - 0.5, barY - 0.5, bw + 1, 4);
      ctx.fillStyle = "#38bdf8";
      ctx.fillRect(bx, barY, bw * barrierRatio, 3);
    }
    ctx.fillStyle = "rgba(9,9,12,0.94)";
    ctx.fillRect(bx - 0.5, hpY - 0.5, bw + 1, 5);
    ctx.fillStyle = a.hp_ratio > 0.5 ? "#4ade80" : a.hp_ratio > 0.25 ? "#fbbf24" : "#f87171";
    ctx.fillRect(bx, hpY, bw * Math.max(0, Math.min(1, a.hp_ratio)), 4);

    const showSpBar = a.has_skill !== false && (!a.is_token || (a.sp_ratio ?? 0) > 0 || a.skill_active);
    if (showSpBar) {
      const spY = hpY + 5;
      ctx.fillStyle = "rgba(9,9,12,0.94)";
      ctx.fillRect(bx - 0.5, spY - 0.5, bw + 1, 5);

      if (a.skill_active) {
        const skVal = a.is_infinite_active
          ? 1.0
          : Math.max(0, Math.min(1, a.skill_ratio ?? (a.ammo_max ? (a.ammo_left ?? 0) / a.ammo_max : 1.0)));
        ctx.fillStyle = a.is_infinite_active ? "#fde047" : "#fb923c";
        ctx.fillRect(bx, spY, bw * skVal, 4);
        // Segmented ammo ticks (e.g. Wiš'adel S3 6 rounds!)
        const ammoMax = a.ammo_max || 0;
        if (ammoMax > 1 && ammoMax <= 12) {
          ctx.fillStyle = "rgba(9,9,12,0.85)";
          for (let k = 1; k < ammoMax; k++) {
            const tx = bx + (bw * k) / ammoMax;
            ctx.fillRect(tx - 0.5, spY, 1, 4);
          }
        }
      } else {
        const spVal = a.sp_ready ? 1.0 : Math.max(0, Math.min(1, a.sp_ratio || 0));
        ctx.fillStyle = a.sp_ready ? "#fef08a" : "#a3e635";
        ctx.fillRect(bx, spY, bw * spVal, 4);
      }
    }
  }

  // 2) Live Enemies (with clipped enemy icons + boss halo + flying shadow!)
  for (const e of simFrame.enemies) {
    const zE = e.is_fly ? 0.58 : 0.1;
    if (e.is_fly) {
      const sh = cam.tilePt(e.col + 0.5, e.row + 0.5, 0.02);
      ctx.beginPath();
      ctx.ellipse(sh[0], sh[1], 9, 5.5, 0, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(0,0,0,0.46)";
      ctx.fill();
    }
    const ep = cam.tilePt(e.col + 0.5, e.row + 0.5, zE);
    const eKey = e.enemy_id || "";
    const cachedEnemyImg = eKey ? ENEMY_ICON_CACHE.get(eKey) : undefined;
    const hasEnemyImg = cachedEnemyImg instanceof HTMLImageElement;
    const rad = e.is_boss
      ? Math.max(16, cam.approxCellPx * 0.36)
      : hasEnemyImg
      ? Math.max(11.5, cam.approxCellPx * 0.26)
      : 9.0;

    ctx.save();
    if (e.is_stealth) ctx.globalAlpha = 0.55;

    if (e.is_boss) {
      ctx.beginPath();
      ctx.arc(ep[0], ep[1], rad + 4.5, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(225,29,72,0.28)";
      ctx.strokeStyle = "rgba(254,240,138,0.82)";
      ctx.lineWidth = 1.8;
      ctx.fill();
      ctx.stroke();
    }

    if (hasEnemyImg) {
      ctx.save();
      ctx.beginPath();
      ctx.arc(ep[0], ep[1], rad, 0, Math.PI * 2);
      ctx.fillStyle = "#18181b";
      ctx.fill();
      ctx.clip();
      ctx.drawImage(cachedEnemyImg, ep[0] - rad, ep[1] - rad, rad * 2, rad * 2);
      ctx.restore();

      ctx.beginPath();
      ctx.arc(ep[0], ep[1], rad, 0, Math.PI * 2);
      ctx.strokeStyle = e.is_boss ? "#fef08a" : e.is_fly ? "#38bdf8" : "#f43f5e";
      ctx.lineWidth = e.is_boss ? 2.6 : 1.8;
      ctx.stroke();

      if (e.is_boss) {
        // Boss badge at bottom-right rim
        ctx.beginPath();
        ctx.arc(ep[0] + rad * 0.72, ep[1] + rad * 0.72, 6.5, 0, Math.PI * 2);
        ctx.fillStyle = "#be123c";
        ctx.strokeStyle = "#fef08a";
        ctx.lineWidth = 1.4;
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = "#fef9c3";
        ctx.font = "900 8px sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText("B", ep[0] + rad * 0.72, ep[1] + rad * 0.72 + 0.5);
      }
    } else {
      ctx.beginPath();
      ctx.arc(ep[0], ep[1], rad, 0, Math.PI * 2);
      ctx.fillStyle = e.is_boss ? "#be123c" : e.is_fly ? "#0284c7" : "#ef4444";
      ctx.strokeStyle = e.is_boss ? "#fef08a" : "#09090c";
      ctx.lineWidth = e.is_boss ? 2.2 : 1.5;
      ctx.fill();
      ctx.stroke();
      if (e.is_boss) {
        ctx.fillStyle = "#fef9c3";
        ctx.font = "900 9px sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText("B", ep[0], ep[1] + 0.5);
      }
    }

    const bw = e.is_boss ? 36 : 26;
    ctx.fillStyle = "rgba(9,9,12,0.92)";
    ctx.fillRect(ep[0] - bw / 2, ep[1] - rad - 6.5, bw, 4);
    ctx.fillStyle = e.is_boss ? "#f43f5e" : "#fb7185";
    ctx.fillRect(ep[0] - bw / 2, ep[1] - rad - 6.5, bw * Math.max(0, Math.min(1, e.hp_ratio)), 4);

    // Boss Phase-2 Revive Invulnerability Overlay (`is_reviving`)
    if (e.is_reviving) {
      ctx.save();
      ctx.beginPath();
      ctx.arc(ep[0], ep[1], rad + 7.5, 0, Math.PI * 2);
      ctx.strokeStyle = "#fef9c3";
      ctx.lineWidth = 2.0;
      ctx.setLineDash([5, 4]);
      ctx.stroke();
      ctx.setLineDash([]);
      const lblY = ep[1] - rad - 15;
      ctx.fillStyle = "rgba(15,17,23,0.92)";
      ctx.strokeStyle = "#fde047";
      ctx.lineWidth = 1.0;
      ctx.fillRect(ep[0] - 22, lblY - 6, 44, 12);
      ctx.strokeRect(ep[0] - 22, lblY - 6, 44, 12);
      ctx.fillStyle = "#fef08a";
      ctx.font = '800 9px "Malgun Gothic", sans-serif';
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("2P 무적", ep[0], lblY + 0.5);
      ctx.restore();
    }
    ctx.restore();
  }

  // 3) Live 3D battle projectiles (arrows, arts orbs, artillery shells, heals, melee slashes, Patriot spear!)
  for (const proj of simFrame.projectiles || []) {
    const u = Math.max(0.02, Math.min(1.0, proj.progress));
    const dx = proj.to_col - proj.from_col;
    const dy = proj.to_row - proj.from_row;
    const dist = Math.hypot(dx, dy);
    const kind = proj.kind || "ally_phys";
    const boosted = Boolean(proj.skill_boost);

    ctx.save();
    if (kind === "ally_melee" || kind === "enemy_melee") {
      const isAlly = kind === "ally_melee";
      const midX = proj.from_col + 0.5 + dx * 0.68;
      const midY = proj.from_row + 0.5 + dy * 0.68;
      const midZ = (proj.from_z + proj.to_z) * 0.5 + 0.12;
      const sPt = cam.tilePt(proj.from_col + 0.5, proj.from_row + 0.5, proj.from_z + 0.1);
      const tPt = cam.tilePt(proj.to_col + 0.5, proj.to_row + 0.5, proj.to_z + 0.1);
      const mPt = cam.tilePt(midX, midY, midZ);
      const ang = Math.atan2(tPt[1] - sPt[1], tPt[0] - sPt[0]);
      const slashR = Math.max(12, cam.approxCellPx * (boosted ? 0.42 : 0.30));
      const alpha = Math.max(0.15, 1.0 - u * 0.72);
      const sweep = -0.35 + u * 0.7;

      ctx.globalAlpha = alpha;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.arc(mPt[0], mPt[1], slashR, ang - 0.90 + sweep, ang + 0.90 + sweep);
      ctx.strokeStyle = isAlly
        ? boosted
          ? "rgba(253,224,71,0.58)"
          : "rgba(250,204,21,0.44)"
        : "rgba(244,63,94,0.52)";
      ctx.lineWidth = boosted ? 7.5 : 5.0;
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(mPt[0], mPt[1], slashR, ang - 0.76 + sweep, ang + 0.76 + sweep);
      ctx.strokeStyle = isAlly ? "#fef9c3" : "#fda4af";
      ctx.lineWidth = boosted ? 3.0 : 2.0;
      ctx.stroke();
      ctx.restore();
      continue;
    }

    const arcH =
      kind === "enemy_spear"
        ? Math.min(1.8, 0.65 + dist * 0.18)
        : kind === "ally_splash"
        ? Math.min(1.3, 0.42 + dist * 0.15)
        : kind === "ally_true"
        ? 0.06
        : kind === "ally_arts" || kind === "enemy_arts" || kind === "ally_heal"
        ? Math.min(0.60, 0.18 + dist * 0.06)
        : Math.min(0.45, 0.14 + dist * 0.05);

    const ptAt = (t: number): [number, number] => {
      const x = proj.from_col + 0.5 + dx * t;
      const y = proj.from_row + 0.5 + dy * t;
      const z = proj.from_z + (proj.to_z - proj.from_z) * t + arcH * 4 * t * (1 - t);
      return cam.tilePt(x, y, z);
    };

    const tailSpan =
      kind === "enemy_spear"
        ? 0.42
        : kind === "ally_true"
        ? 0.65
        : kind === "ally_splash"
        ? 0.36
        : kind === "ally_heal"
        ? 0.38
        : 0.30;
    const uTail = Math.max(0.0, u - tailSpan);
    const headPt = ptAt(u);
    const tailPt = ptAt(uTail);
    const prevPt = ptAt(Math.max(0.0, u - 0.06));
    const ang = Math.atan2(headPt[1] - prevPt[1], headPt[0] - prevPt[0]);

    if (kind === "enemy_spear" || kind === "ally_splash") {
      const gx = proj.from_col + 0.5 + dx * u;
      const gy = proj.from_row + 0.5 + dy * u;
      const shPt = cam.tilePt(gx, gy, 0.03);
      ctx.beginPath();
      ctx.ellipse(shPt[0], shPt[1], kind === "enemy_spear" ? 9 : 6, 4, 0, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(0,0,0,0.42)";
      ctx.fill();
    }

    if (kind === "enemy_spear") {
      const pulseTiles = (14 + (1 - u) * 14) / Math.max(1, cam.approxCellPx);
      traceGroundCircle(ctx, cam, proj.to_col + 0.5, proj.to_row + 0.5, proj.to_z + 0.02, pulseTiles, 32);
      ctx.strokeStyle = "rgba(244,63,94,0.85)";
      ctx.lineWidth = 2.0;
      ctx.stroke();
    }

    const segs = 6;
    const grad = ctx.createLinearGradient(tailPt[0], tailPt[1], headPt[0], headPt[1]);
    let headColor = "#fef08a";
    let glowColor = "rgba(250,204,21,0.55)";
    let trailWidth = boosted ? 3.2 : 2.2;
    if (kind === "enemy_spear") {
      grad.addColorStop(0, "rgba(225,29,72,0.0)");
      grad.addColorStop(0.55, "rgba(244,63,94,0.75)");
      grad.addColorStop(1, "rgba(254,240,138,0.98)");
      headColor = "#fef08a";
      glowColor = "rgba(244,63,94,0.85)";
      trailWidth = 5.0;
    } else if (kind === "ally_splash") {
      grad.addColorStop(0, "rgba(249,115,22,0.0)");
      grad.addColorStop(0.6, "rgba(251,146,60,0.78)");
      grad.addColorStop(1, "rgba(254,249,195,0.98)");
      headColor = "#fffbeb";
      glowColor = boosted ? "rgba(251,146,60,0.85)" : "rgba(249,115,22,0.65)";
      trailWidth = boosted ? 4.4 : 3.2;
    } else if (kind === "ally_true") {
      grad.addColorStop(0, "rgba(254,249,195,0.0)");
      grad.addColorStop(0.5, "rgba(255,255,255,0.88)");
      grad.addColorStop(1, "#ffffff");
      headColor = "#ffffff";
      glowColor = "rgba(253,224,71,0.90)";
      trailWidth = 4.0;
    } else if (kind === "ally_arts") {
      grad.addColorStop(0, "rgba(56,189,248,0.0)");
      grad.addColorStop(0.6, boosted ? "rgba(192,132,252,0.80)" : "rgba(56,189,248,0.75)");
      grad.addColorStop(1, boosted ? "#f3e8ff" : "#e0f2fe");
      headColor = boosted ? "#e9d5ff" : "#bae6fd";
      glowColor = boosted ? "rgba(192,132,252,0.80)" : "rgba(56,189,248,0.75)";
      trailWidth = boosted ? 3.8 : 2.8;
    } else if (kind === "ally_heal") {
      grad.addColorStop(0, "rgba(52,211,153,0.0)");
      grad.addColorStop(0.6, "rgba(52,211,153,0.72)");
      grad.addColorStop(1, "#d1fae5");
      headColor = "#a7f3d0";
      glowColor = "rgba(52,211,153,0.75)";
      trailWidth = 3.0;
    } else if (kind === "enemy_arts") {
      grad.addColorStop(0, "rgba(147,51,234,0.0)");
      grad.addColorStop(0.6, "rgba(192,38,211,0.78)");
      grad.addColorStop(1, "#f5d0fe");
      headColor = "#f0abfc";
      glowColor = "rgba(192,38,211,0.78)";
      trailWidth = 3.0;
    } else if (kind === "enemy_phys") {
      grad.addColorStop(0, "rgba(239,68,68,0.0)");
      grad.addColorStop(0.6, "rgba(248,113,113,0.78)");
      grad.addColorStop(1, "#fecdd3");
      headColor = "#fda4af";
      glowColor = "rgba(239,68,68,0.72)";
      trailWidth = 2.4;
    } else {
      grad.addColorStop(0, "rgba(250,204,21,0.0)");
      grad.addColorStop(0.6, boosted ? "rgba(253,224,71,0.85)" : "rgba(251,191,36,0.72)");
      grad.addColorStop(1, "#fefce8");
      headColor = "#fef9c3";
      glowColor = boosted ? "rgba(253,224,71,0.82)" : "rgba(251,191,36,0.60)";
    }

    ctx.beginPath();
    for (let i = 0; i <= segs; i++) {
      const st = uTail + ((u - uTail) * i) / segs;
      const sp = ptAt(st);
      if (i === 0) ctx.moveTo(sp[0], sp[1]);
      else ctx.lineTo(sp[0], sp[1]);
    }
    ctx.strokeStyle = grad;
    ctx.lineWidth = trailWidth;
    ctx.lineCap = "round";
    ctx.stroke();

    if (kind === "enemy_spear") {
      ctx.translate(headPt[0], headPt[1]);
      ctx.rotate(ang);
      ctx.beginPath();
      ctx.moveTo(-18, 0);
      ctx.lineTo(10, 0);
      ctx.strokeStyle = "#fb7185";
      ctx.lineWidth = 3.5;
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(14, 0);
      ctx.lineTo(4, -5);
      ctx.lineTo(6, 0);
      ctx.lineTo(4, 5);
      ctx.closePath();
      ctx.fillStyle = "#fef08a";
      ctx.fill();
    } else if (kind === "ally_heal") {
      ctx.beginPath();
      ctx.arc(headPt[0], headPt[1], 7.5, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(52,211,153,0.32)";
      ctx.fill();
      ctx.beginPath();
      ctx.arc(headPt[0], headPt[1], 4.0, 0, Math.PI * 2);
      ctx.fillStyle = headColor;
      ctx.fill();
      ctx.strokeStyle = "#065f46";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(headPt[0] - 2.6, headPt[1]);
      ctx.lineTo(headPt[0] + 2.6, headPt[1]);
      ctx.moveTo(headPt[0], headPt[1] - 2.6);
      ctx.lineTo(headPt[0], headPt[1] + 2.6);
      ctx.stroke();
    } else if (kind === "ally_arts" || kind === "enemy_arts" || kind === "ally_splash") {
      const orbR = kind === "ally_splash" ? (boosted ? 6.2 : 4.8) : boosted ? 4.8 : 3.8;
      ctx.beginPath();
      ctx.arc(headPt[0], headPt[1], orbR * 2.1, 0, Math.PI * 2);
      ctx.fillStyle = glowColor;
      ctx.globalAlpha = 0.38;
      ctx.fill();
      ctx.globalAlpha = 1.0;
      ctx.beginPath();
      ctx.arc(headPt[0], headPt[1], orbR, 0, Math.PI * 2);
      ctx.fillStyle = headColor;
      ctx.fill();
      if (kind === "ally_splash" && u >= 0.85) {
        ctx.beginPath();
        ctx.arc(headPt[0], headPt[1], orbR * 3.0, 0, Math.PI * 2);
        ctx.strokeStyle = "#fef08a";
        ctx.lineWidth = 2.0;
        ctx.stroke();
      }
    } else {
      ctx.translate(headPt[0], headPt[1]);
      ctx.rotate(ang);
      const len = kind === "ally_true" ? 11 : boosted ? 9 : 7;
      const wid = kind === "ally_true" ? 4.2 : 3.2;
      ctx.beginPath();
      ctx.moveTo(len * 0.55, 0);
      ctx.lineTo(-len * 0.45, -wid);
      ctx.lineTo(-len * 0.20, 0);
      ctx.lineTo(-len * 0.45, wid);
      ctx.closePath();
      ctx.fillStyle = headColor;
      ctx.fill();
    }
    ctx.restore();
  }

  // 4) Live blast / shockwave / spear strike rings (tile-grid for diamond/square, projected circle otherwise)
  const minBlastRadTiles = 18 / Math.max(1, cam.approxCellPx);
  for (const b of simFrame.blasts || []) {
    const shape = b.shape || "circle";
    const fillStyle = b.is_arts ? "rgba(168,85,247,0.22)" : "rgba(251,146,60,0.25)";
    const strokeStyle = b.is_arts ? "#c084fc" : "#fb923c";
    ctx.save();
    ctx.fillStyle = fillStyle;
    ctx.strokeStyle = strokeStyle;

    if (shape === "diamond" || shape === "square") {
      const cr = Math.round(b.row);
      const cc = Math.round(b.col);
      const span = Math.max(1, Math.round(b.radius));
      let topY = Infinity;
      ctx.lineWidth = 1.6;
      for (let dr = -span; dr <= span; dr++) {
        for (let dc = -span; dc <= span; dc++) {
          if (shape === "diamond" && Math.abs(dr) + Math.abs(dc) > span) continue;
          const r = cr + dr;
          const c = cc + dc;
          if (r < 0 || r >= cam.rows || c < 0 || c >= cam.cols) continue;
          const tz = (elevCache.get(`${r},${c}`) || 0) + 0.04;
          const quad = cam.tileQuad(c, r, tz, 0.035);
          for (const pt of quad) {
            if (pt[1] < topY) topY = pt[1];
          }
          tracePoly(ctx, quad);
          ctx.fill();
          ctx.stroke();
        }
      }
      if (b.actor && topY < Infinity) {
        const ir = Math.max(0, Math.min(cam.rows - 1, cr));
        const ic = Math.max(0, Math.min(cam.cols - 1, cc));
        const bp = cam.tilePt(cc + 0.5, cr + 0.5, (elevCache.get(`${ir},${ic}`) || 0) + 0.08);
        ctx.fillStyle = b.is_arts ? "#e9d5ff" : "#fed7aa";
        ctx.font = "800 10px 'Malgun Gothic', sans-serif";
        ctx.textAlign = "center";
        ctx.fillText(b.actor, bp[0], topY - 4);
      }
    } else {
      const ir = Math.max(0, Math.min(cam.rows - 1, Math.round(b.row)));
      const ic = Math.max(0, Math.min(cam.cols - 1, Math.round(b.col)));
      const bz = (elevCache.get(`${ir},${ic}`) || 0) + 0.08;
      const radTiles = Math.max(minBlastRadTiles, b.radius);
      const bp = cam.tilePt(b.col + 0.5, b.row + 0.5, bz);
      const topY = traceGroundCircle(ctx, cam, b.col + 0.5, b.row + 0.5, bz, radTiles, 40);
      ctx.lineWidth = 2.2;
      ctx.fill();
      ctx.stroke();
      if (b.actor) {
        ctx.fillStyle = b.is_arts ? "#e9d5ff" : "#fed7aa";
        ctx.font = "800 10px 'Malgun Gothic', sans-serif";
        ctx.textAlign = "center";
        ctx.fillText(b.actor, bp[0], topY - 4);
      }
    }
    ctx.restore();
  }
}

// ---------------------------------------------------------------------------
// Interactive Component
// ---------------------------------------------------------------------------

export const TacticalMapCanvas: React.FC<Props> = ({
  stage,
  highlightCells,
  placements,
  selectedTile,
  tileCommentCounts,
  showDanger,
  dangerMode = "combined",
  lockedRcs = [],
  showRoutes = true,
  showCoords = false,
  rangeMode = "smart",
  isometric3D,
  simFrame,
  simFrames = null,
  simPlaying = false,
  simSpeed = 1,
  simFrameIdx = 0,
  onSimTimeTick,
  onSimPlaybackEnd,
  manualPlaceActive,
  onSelectTile,
  onClickPlacement,
  onDropDeploy,
  onRotatePlacement,
  onRetreatPlacement,
}) => {
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const staticMapCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const sceneMetaRef = useRef<{
    cam: MapCamera3D;
    elevCache: Map<string, number>;
    dpr: number;
    W: number;
    H: number;
  } | null>(null);
  const hitPolysRef = useRef<{ row: number; col: number; poly: Pt[] }[]>([]);
  const placementHitsRef = useRef<{ p: PlacementHint; cx: number; cy: number; rad: number }[]>([]);
  const simSpeedRef = useRef<number>(simSpeed);
  simSpeedRef.current = simSpeed;
  const onSimTimeTickRef = useRef(onSimTimeTick);
  onSimTimeTickRef.current = onSimTimeTick;
  const onSimPlaybackEndRef = useRef(onSimPlaybackEnd);
  onSimPlaybackEndRef.current = onSimPlaybackEnd;
  const simFrameIdxRef = useRef<number>(simFrameIdx);
  simFrameIdxRef.current = simFrameIdx;
  const lastInterpFrameRef = useRef<SimFrame | null>(null);
  const [staticMapRev, setStaticMapRev] = useState(0);

  const [size, setSize] = useState({ w: 800, h: 520 });
  const [zoom, setZoom] = useState(1.0);
  const [pan, setPan] = useState<[number, number]>([0, 0]);
  const [hoverRc, setHoverRc] = useState<[number, number] | null>(null);
  const [hoveredOpIdx, setHoveredOpIdx] = useState<number | null>(null);
  const [avatarRev, setAvatarRev] = useState(0);
  const [aimState, setAimState] = useState<{
    charId: string;
    name: string;
    row: number;
    col: number;
    dir: number;
    anchorX: number;
    anchorY: number;
  } | null>(null);
  const [activePopup, setActivePopup] = useState<{
    p: PlacementHint;
    x: number;
    y: number;
  } | null>(null);
  const dragRef = useRef<{ x: number; y: number; px: number; py: number } | null>(null);

  // Preload operator avatar portraits & enemy icons for placed units + live simulation frames
  useEffect(() => {
    const avatarIds = new Set<string>();
    const enemyIds = new Set<string>();

    for (const p of placements) {
      if (!p.is_token && p.char_id) avatarIds.add(p.char_id);
    }
    for (const en of stage.enemies || []) {
      if (en.enemy_id) enemyIds.add(en.enemy_id);
    }
    if (simFrame) {
      for (const a of simFrame.allies) {
        if (a.icon_id && !a.icon_id.startsWith("trap_")) avatarIds.add(a.icon_id);
      }
      for (const e of simFrame.enemies) {
        if (e.enemy_id) enemyIds.add(e.enemy_id);
      }
    }
    if (simFrames && simFrames.length > 0) {
      const step = Math.max(1, Math.floor(simFrames.length / 40));
      for (let i = 0; i < simFrames.length; i += step) {
        const fr = simFrames[i];
        for (const a of fr.allies) {
          if (a.icon_id && !a.icon_id.startsWith("trap_")) avatarIds.add(a.icon_id);
        }
        for (const e of fr.enemies) {
          if (e.enemy_id) enemyIds.add(e.enemy_id);
        }
      }
    }

    for (const cid of avatarIds) {
      if (AVATAR_IMG_CACHE.has(cid)) continue;
      AVATAR_IMG_CACHE.set(cid, "loading");
      const img = new Image();
      img.crossOrigin = "anonymous";
      img.onload = () => {
        AVATAR_IMG_CACHE.set(cid, img);
        setAvatarRev((v) => v + 1);
      };
      img.onerror = () => {
        AVATAR_IMG_CACHE.set(cid, "missing");
      };
      img.src = api.assetUrl(`/api/avatar/${encodeURIComponent(cid)}`) || "";
    }

    for (const eid of enemyIds) {
      if (ENEMY_ICON_CACHE.has(eid)) continue;
      ENEMY_ICON_CACHE.set(eid, "loading");
      const img = new Image();
      img.crossOrigin = "anonymous";
      img.onload = () => {
        ENEMY_ICON_CACHE.set(eid, img);
        setAvatarRev((v) => v + 1);
      };
      img.onerror = () => {
        ENEMY_ICON_CACHE.set(eid, "missing");
      };
      img.src = api.assetUrl(`/api/enemy-icon/${encodeURIComponent(eid)}`) || "";
    }
  }, [placements, stage.enemies, simFrame, simFrames]);

  // Reset pan/zoom/popups when stage changes
  useEffect(() => {
    setZoom(1.0);
    setPan([0, 0]);
    setHoverRc(null);
    setHoveredOpIdx(null);
    setAimState(null);
    setActivePopup(null);
  }, [stage.stage_id]);

  // Cancel aiming on Escape
  useEffect(() => {
    if (!aimState) return;
    const onKey = (ev: KeyboardEvent) => {
      if (ev.key === "Escape") setAimState(null);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [aimState]);

  // Observe container size
  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      for (const ent of entries) {
        const { width, height } = ent.contentRect;
        if (width > 20 && height > 20) {
          setSize({ w: Math.floor(width), h: Math.floor(height) });
        }
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const hlSet = useMemo(
    () => new Set(highlightCells.map(([r, c]) => `${r},${c}`)),
    [highlightCells]
  );

  const lockedSet = useMemo(() => new Set(lockedRcs), [lockedRcs]);

  const forbidSet = useMemo(
    () => new Set((stage.runes?.forbid_locations || []).map(([r, c]) => `${r},${c}`)),
    [stage.runes?.forbid_locations]
  );

  const hasLiveDanger = Boolean(simFrame && simFrame.danger_cells && simFrame.danger_cells.length > 0);

  const { baseRangeSet, skillRangeSet } = useMemo(() => {
    const base = new Set<string>();
    const skill = new Set<string>();
    if (rangeMode === "none") return { baseRangeSet: base, skillRangeSet: skill };
    if (rangeMode === "all") {
      for (const p of placements) {
        for (const [r, c] of p.base_range_cells || []) base.add(`${r},${c}`);
      }
      return { baseRangeSet: base, skillRangeSet: skill };
    }
    const targetIdx =
      hoveredOpIdx !== null
        ? hoveredOpIdx
        : selectedTile
        ? placements.findIndex((p) => p.row === selectedTile[0] && p.col === selectedTile[1])
        : -1;
    if (targetIdx >= 0 && placements[targetIdx]) {
      const p = placements[targetIdx];
      if (rangeMode === "smart") {
        for (const [r, c] of p.base_range_cells || []) base.add(`${r},${c}`);
      }
      for (const [r, c] of p.skill_range_cells || []) {
        if (!base.has(`${r},${c}`)) skill.add(`${r},${c}`);
      }
    }
    return { baseRangeSet: base, skillRangeSet: skill };
  }, [hoveredOpIdx, selectedTile, placements, rangeMode]);

  const { flatDevs, tallDevs, devByKey } = useMemo(() => {
    const flat = new Map<string, { kind: string; dev: StageDevice }[]>();
    const tall = new Map<string, { kind: string; dev: StageDevice }[]>();
    const all = new Map<string, StageDevice[]>();
    for (const d of stage.devices || []) {
      if (d.hidden || d.is_card) continue;
      if (d.row < 0 || d.row >= stage.rows || d.col < 0 || d.col >= stage.cols) continue;
      const kind = classifyTileGimmickDevice(d.device_id);
      if (!kind) continue;
      const key = `${d.row},${d.col}`;
      const map = FLAT_GIMMICK_KINDS.has(kind) ? flat : tall;
      const arr = map.get(key) || [];
      arr.push({ kind, dev: d });
      map.set(key, arr);
      const a2 = all.get(key) || [];
      a2.push(d);
      all.set(key, a2);
    }
    return { flatDevs: flat, tallDevs: tall, devByKey: all };
  }, [stage.devices, stage.rows, stage.cols]);

  // LAYER 1: Static 3D Map Geometry Cache (PASS 1..6 rendered ONCE offscreen!)
  useEffect(() => {
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const W = Math.max(100, size.w);
    const H = Math.max(100, size.h);
    const pixW = Math.round(W * dpr);
    const pixH = Math.round(H * dpr);

    let off = staticMapCanvasRef.current;
    if (!off) {
      off = document.createElement("canvas");
      staticMapCanvasRef.current = off;
    }
    if (off.width !== pixW || off.height !== pixH) {
      off.width = pixW;
      off.height = pixH;
    }
    const ctx = off.getContext("2d");
    if (!ctx) return;

    ctx.save();
    ctx.scale(dpr, dpr);

    // Atmospheric Tactical Battlefield Backdrop
    const bg = ctx.createLinearGradient(0, 0, 0, H);
    bg.addColorStop(0.0, "#14161c");
    bg.addColorStop(0.48, "#0c0e13");
    bg.addColorStop(1.0, "#070709");
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, W, H);

    const grid = stage.tile_grid;
    const rows = stage.rows;
    const cols = stage.cols;
    if (!rows || !cols) {
      ctx.restore();
      return;
    }

    const pitch = isometric3D ? DEFAULT_PITCH_DEG : TOPDOWN_PITCH_DEG;
    const cam = new MapCamera3D(cols, rows, W, H, pitch, zoom, pan[0], pan[1]);

    // Ground Base Slab & Drop Shadow
    const slabTop: Pt[] = [
      cam.tilePt(0, 0, 0),
      cam.tilePt(cols, 0, 0),
      cam.tilePt(cols, rows, 0),
      cam.tilePt(0, rows, 0),
    ];
    ctx.fillStyle = "rgba(0,0,0,0.48)";
    tracePoly(
      ctx,
      slabTop.map(([x, y]) => [x, y + 6])
    );
    ctx.fill();
    if (cam.pitchDeg < 88.0) {
      ctx.fillStyle = "#14181f";
      tracePoly(ctx, [
        cam.tilePt(0, rows, 0),
        cam.tilePt(cols, rows, 0),
        cam.tilePt(cols, rows, -0.3),
        cam.tilePt(0, rows, -0.3),
      ]);
      ctx.fill();
    }

    // Painter's Algorithm column order: outside-in
    const colOrder = Array.from({ length: cols }, (_, c) => c).sort(
      (a, b) => Math.abs(b + 0.5 - cols / 2) - Math.abs(a + 0.5 - cols / 2)
    );
    const hitPolys: { row: number; col: number; poly: Pt[] }[] = [];
    const elevCache = new Map<string, number>();

    const drawTileOverlay = (cell: TileCell, r: number, c: number, z: number) => {
      const key = `${r},${c}`;
      // Challenge Mode Forbidden Tile Overlay (`runes.forbid_locations`)
      if (forbidSet.has(key)) {
        const quad = cam.tileQuad(c, r, z + 0.013, 0.05);
        ctx.save();
        ctx.fillStyle = "rgba(185,28,28,0.46)";
        ctx.strokeStyle = "#f87171";
        ctx.lineWidth = 1.8;
        tracePoly(ctx, quad);
        ctx.fill();
        ctx.stroke();
        drawLine(ctx, quad[0], quad[2]);
        drawLine(ctx, quad[1], quad[3]);
        ctx.restore();
      }
      // Danger Zone 3D Heat Overlay (Static; skipped when live simFrame has dynamic danger_cells)
      if (showDanger && !hasLiveDanger) {
        const rawD =
          dangerMode === "threat"
            ? cell.threat
            : dangerMode === "exposure"
            ? cell.exposure
            : cell.danger;
        if (rawD > 0.08) {
          const d = Math.max(0, Math.min(1, rawD));
          ctx.fillStyle =
            dangerMode === "threat"
              ? `rgba(249,115,22,${(d * 0.56).toFixed(2)})`
              : dangerMode === "exposure"
              ? `rgba(192,132,252,${(d * 0.54).toFixed(2)})`
              : `rgba(239,68,68,${(d * 0.55).toFixed(2)})`;
          tracePoly(ctx, cam.tileQuad(c, r, z + 0.011, 0.03));
          ctx.fill();
          if (d >= 0.45 && cam.approxCellPx >= 26) {
            const p = cam.tilePt(c + 0.5, r + 0.5, z + 0.015);
            ctx.fillStyle =
              dangerMode === "threat" ? "#fed7aa" : dangerMode === "exposure" ? "#e9d5ff" : "#fecdd3";
            ctx.font = `800 ${Math.max(9, Math.round(cam.approxCellPx * 0.2))}px "Segoe UI", sans-serif`;
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(`${Math.round(d * 100)}`, p[0], p[1]);
          }
        }
      }
      // Locked Tile Indicator (pinned against optimizer/evolution)
      if (lockedSet.has(key)) {
        ctx.save();
        ctx.strokeStyle = "#38bdf8";
        ctx.lineWidth = 2.0;
        tracePoly(ctx, cam.tileQuad(c, r, z + 0.017, 0.03));
        ctx.stroke();
        ctx.restore();
      }
      // 3x3 / 4x3 Motif Pattern Highlight
      if (hlSet.has(key)) {
        ctx.fillStyle = "rgba(250,204,21,0.32)";
        ctx.strokeStyle = "#facc15";
        ctx.lineWidth = 2.0;
        tracePoly(ctx, cam.tileQuad(c, r, z + 0.016, 0.03));
        ctx.fill();
        ctx.stroke();
      }
      // Attack Range Highlight (base + skill-extended)
      if (baseRangeSet.has(key)) {
        ctx.save();
        ctx.fillStyle = "rgba(253,224,71,0.30)";
        ctx.strokeStyle = "#fde047";
        ctx.lineWidth = 1.4;
        ctx.setLineDash([4, 3]);
        tracePoly(ctx, cam.tileQuad(c, r, z + 0.018, 0.04));
        ctx.fill();
        ctx.stroke();
        ctx.restore();
      } else if (skillRangeSet.has(key)) {
        ctx.save();
        ctx.fillStyle = "rgba(56,189,248,0.24)";
        ctx.strokeStyle = "#38bdf8";
        ctx.lineWidth = 1.4;
        ctx.setLineDash([3, 3]);
        tracePoly(ctx, cam.tileQuad(c, r, z + 0.018, 0.04));
        ctx.fill();
        ctx.stroke();
        ctx.restore();
      }
      // Manual mode buildable cue
      if (
        manualPlaceActive &&
        (cell.buildable_type === "MELEE" ||
          cell.buildable_type === "RANGED" ||
          cell.buildable_type === "ALL")
      ) {
        ctx.strokeStyle = "rgba(250,204,21,0.45)";
        ctx.lineWidth = 1.1;
        tracePoly(ctx, cam.tileQuad(c, r, z + 0.012, 0.04));
        ctx.stroke();
      }
      // Tile Comment Count Badge
      const cnt = tileCommentCounts[key] || 0;
      if (cnt > 0) {
        const bp = cam.tilePt(c + 0.82, r + 0.2, z + 0.03);
        ctx.beginPath();
        ctx.arc(bp[0], bp[1], 7, 0, Math.PI * 2);
        ctx.fillStyle = "#facc15";
        ctx.fill();
        ctx.fillStyle = "#09090c";
        ctx.font = "800 9px sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(String(cnt), bp[0], bp[1] + 0.5);
      }
    };

    const drawHighlight = (r: number, c: number, z: number, isSel: boolean) => {
      const poly = cam.tileQuad(c, r, z + (isSel ? 0.022 : 0.016), isSel ? 0.015 : 0.02);
      ctx.fillStyle = isSel ? "rgba(250,204,21,0.24)" : "rgba(253,224,71,0.16)";
      ctx.strokeStyle = isSel ? "#fef08a" : "#facc15";
      ctx.lineWidth = isSel ? 2.6 : 1.9;
      tracePoly(ctx, poly);
      ctx.fill();
      ctx.stroke();
    };

    // PASS 1: Ground tiles, recessed holes & water
    for (let r = 0; r < rows; r++) {
      for (const c of colOrder) {
        const cell = grid[r][c];
        const z = tileElevation(cell, r, c, rows, cols);
        const key = `${r},${c}`;
        elevCache.set(key, z);
        if (z > 0.01) continue;

        if (cell.tile_key === "tile_hole") {
          const poly = draw3DHole(ctx, cam, c, r);
          for (const item of flatDevs.get(key) || []) {
            ctx.save();
            drawTileGimmickDevice(ctx, cam, c, r, 0.0, item.kind, item.dev);
            ctx.restore();
          }
          drawTileOverlay(cell, r, c, 0.0);
          hitPolys.push({ row: r, col: c, poly });
          continue;
        }
        if (WATER_TILE_KEYS.has(cell.tile_key)) {
          const poly = draw3DWater(ctx, cam, grid, c, r, cell);
          for (const item of flatDevs.get(key) || []) {
            ctx.save();
            drawTileGimmickDevice(ctx, cam, c, r, z, item.kind, item.dev);
            ctx.restore();
          }
          drawTileOverlay(cell, r, c, z);
          hitPolys.push({ row: r, col: c, poly });
          continue;
        }

        const isB = isBorderCell(r, c, rows, cols);
        const [topL, topD] = tile3DPalette(cell, isB);
        const poly = cam.tileQuad(c, r, 0.0);
        const grad = ctx.createLinearGradient(poly[0][0], poly[0][1], poly[2][0], poly[2][1]);
        grad.addColorStop(0, topL);
        grad.addColorStop(1, topD);
        ctx.fillStyle = grad;
        ctx.strokeStyle = "rgba(22,26,32,0.65)";
        ctx.lineWidth = 1.0;
        tracePoly(ctx, poly);
        ctx.fill();
        ctx.stroke();

        ctx.save();
        drawTileTopDetails(ctx, cam, c, r, 0.0, cell, isB);
        ctx.restore();
        for (const item of flatDevs.get(key) || []) {
          ctx.save();
          drawTileGimmickDevice(ctx, cam, c, r, 0.0, item.kind, item.dev);
          ctx.restore();
        }
        drawTileOverlay(cell, r, c, 0.0);
        hitPolys.push({ row: r, col: c, poly });
      }
    }

    // PASS 2: Ambient drop shadows from elevated highland blocks onto ground plane
    if (cam.pitchDeg < 88.0) {
      ctx.fillStyle = "rgba(0,0,0,0.28)";
      for (let r = 0; r < rows; r++) {
        for (const c of colOrder) {
          if ((elevCache.get(`${r},${c}`) || 0) > 0.01) {
            tracePoly(ctx, [
              cam.tilePt(c + 0.06, r + 0.06, 0.002),
              cam.tilePt(c + 1.12, r + 0.06, 0.002),
              cam.tilePt(c + 1.12, r + 1.14, 0.002),
              cam.tilePt(c + 0.06, r + 1.14, 0.002),
            ]);
            ctx.fill();
          }
        }
      }
    }

    // Helper for ground (z=0.05) and flying (z=0.62) routes
    const selRow = selectedTile ? selectedTile[0] : -1;
    const selCol = selectedTile ? selectedTile[1] : -1;
    const anySelHit =
      selectedTile !== null &&
      stage.routes_preview.some((rt) => routePassesCell(rt.points, selCol, selRow));

    const drawRoutes = (flyOnly: boolean) => {
      if (!showRoutes || !stage.routes_preview.length) return;
      const zRt = flyOnly ? 0.62 : 0.05;
      for (const rt of stage.routes_preview.slice(0, 24)) {
        const isFly = rt.motion_mode === "FLY";
        if (isFly !== flyOnly || rt.points.length < 2) continue;
        const hitsSel = selectedTile !== null && routePassesCell(rt.points, selCol, selRow);
        const alpha = anySelHit && !hitsSel ? 0.16 : hitsSel ? 0.94 : 0.68;
        const width =
          anySelHit && !hitsSel
            ? Math.max(1.1, cam.approxCellPx * 0.04)
            : hitsSel
            ? Math.max(2.6, cam.approxCellPx * 0.085)
            : Math.max(1.4, cam.approxCellPx * 0.06);
        const rgb = isFly ? "56,189,248" : "251,191,36";

        ctx.save();
        ctx.strokeStyle = `rgba(${rgb},${alpha})`;
        ctx.lineWidth = width;
        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        if (isFly) ctx.setLineDash([6, 4]);

        for (let i = 0; i < rt.points.length - 1; i++) {
          const [c1, r1] = rt.points[i];
          const [c2, r2] = rt.points[i + 1];
          const p1 = cam.tilePt(c1 + 0.5, r1 + 0.5, zRt);
          const p2 = cam.tilePt(c2 + 0.5, r2 + 0.5, zRt);
          drawLine(ctx, p1, p2);

          if (hitsSel || !anySelHit) {
            const dx = p2[0] - p1[0];
            const dy = p2[1] - p1[1];
            const segLen = Math.hypot(dx, dy);
            if (segLen >= cam.approxCellPx * 0.72) {
              const ux = dx / segLen,
                uy = dy / segLen;
              const mx = (p1[0] + p2[0]) * 0.5,
                my = (p1[1] + p2[1]) * 0.5;
              const ah = Math.max(4.5, cam.approxCellPx * 0.13);
              const aw = ah * 0.65;
              ctx.fillStyle = `rgba(${rgb},${Math.min(1, alpha + 0.12)})`;
              tracePoly(ctx, [
                [mx + ux * ah * 0.6, my + uy * ah * 0.6],
                [mx - ux * ah * 0.5 - uy * aw, my - uy * ah * 0.5 + ux * aw],
                [mx - ux * ah * 0.5 + uy * aw, my - uy * ah * 0.5 - ux * aw],
              ]);
              ctx.fill();
            }
          }
        }
        ctx.restore();
      }
    };

    // PASS 3: Ground routes + ground hover/selection highlight
    drawRoutes(false);
    if (hoverRc && (!selectedTile || hoverRc[0] !== selRow || hoverRc[1] !== selCol)) {
      const hz = elevCache.get(`${hoverRc[0]},${hoverRc[1]}`) || 0;
      if (hz <= 0.01) drawHighlight(hoverRc[0], hoverRc[1], hz, false);
    }
    if (selectedTile) {
      const sz = elevCache.get(`${selRow},${selCol}`) || 0;
      if (sz <= 0.01) drawHighlight(selRow, selCol, sz, true);
    }

    // PASS 4: Elevated 3D Highland Prisms + 3D Wireframe Spawn/Defense Cubes + Tall Gimmick Devices
    for (let r = 0; r < rows; r++) {
      for (const c of colOrder) {
        const cell = grid[r][c];
        const key = `${r},${c}`;
        const z = elevCache.get(key) || 0;

        if (z > 0.01) {
          const isB = isBorderCell(r, c, rows, cols);
          const [topL, topD, frontC, sideC] = tile3DPalette(cell, isB);
          draw3DBoxSides(ctx, cam, c, r, 0.0, z, frontC, sideC);

          const topPoly = cam.tileQuad(c, r, z);
          const grad = ctx.createLinearGradient(
            topPoly[0][0],
            topPoly[0][1],
            topPoly[2][0],
            topPoly[2][1]
          );
          grad.addColorStop(0, topL);
          grad.addColorStop(1, topD);
          ctx.fillStyle = grad;
          ctx.strokeStyle = "rgba(25,30,38,0.70)";
          ctx.lineWidth = 1.0;
          tracePoly(ctx, topPoly);
          ctx.fill();
          ctx.stroke();

          ctx.save();
          drawTileTopDetails(ctx, cam, c, r, z, cell, isB);
          ctx.restore();
          for (const item of flatDevs.get(key) || []) {
            ctx.save();
            drawTileGimmickDevice(ctx, cam, c, r, z, item.kind, item.dev);
            ctx.restore();
          }
          drawTileOverlay(cell, r, c, z);

          if (hoverRc && hoverRc[0] === r && hoverRc[1] === c && (!selectedTile || selRow !== r || selCol !== c)) {
            drawHighlight(r, c, z, false);
          } else if (selectedTile && selRow === r && selCol === c) {
            drawHighlight(r, c, z, true);
          }
          hitPolys.push({ row: r, col: c, poly: topPoly });
        }

        // 3D Wireframe Spawn / Defense / Flystart / Green Cubes
        if (START_CUBE_KEYS.has(cell.tile_key)) {
          ctx.save();
          draw3DWireframeCube(ctx, cam, c, r, [239, 68, 68], "#fca5a5", "start");
          ctx.restore();
        } else if (cell.tile_key === "tile_flystart") {
          ctx.save();
          draw3DWireframeCube(ctx, cam, c, r, [236, 72, 153], "#f9a8d4", "flystart");
          ctx.restore();
        } else if (END_CUBE_KEYS.has(cell.tile_key)) {
          ctx.save();
          draw3DWireframeCube(ctx, cam, c, r, [56, 189, 248], "#bae6fd", "end");
          ctx.restore();
        } else if (GREEN_CUBE_KEYS.has(cell.tile_key)) {
          ctx.save();
          draw3DWireframeCube(ctx, cam, c, r, [52, 211, 153], "#a7f3d0", "flystart");
          ctx.restore();
        }

        for (const item of tallDevs.get(key) || []) {
          ctx.save();
          drawTileGimmickDevice(ctx, cam, c, r, z, item.kind, item.dev);
          ctx.restore();
        }
      }
    }

    // PASS 5: Flying enemy routes floating at z = 0.62
    drawRoutes(true);

    // PASS 6: Optional coordinate labels
    if (showCoords && cam.approxCellPx >= 28) {
      ctx.font = `700 ${Math.max(8, Math.round(cam.approxCellPx * 0.21))}px Consolas, monospace`;
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const z = elevCache.get(`${r},${c}`) || 0;
          const pt = cam.tilePt(c + 0.1, r + 0.12, z + 0.012);
          const unityRow = rows - 1 - r;
          const isLight = grid[r][c].buildable_type === "RANGED";
          ctx.fillStyle = isLight ? "rgba(15,23,42,0.75)" : "rgba(226,232,240,0.58)";
          ctx.fillText(`${c},${unityRow}`, pt[0], pt[1]);
        }
      }
    }

    hitPolysRef.current = hitPolys;
    sceneMetaRef.current = { cam, elevCache, dpr, W, H };
    ctx.restore();
    setStaticMapRev((v) => v + 1);
  }, [
    stage,
    size,
    zoom,
    pan,
    isometric3D,
    showDanger,
    dangerMode,
    lockedSet,
    forbidSet,
    hasLiveDanger,
    showRoutes,
    showCoords,
    hlSet,
    baseRangeSet,
    skillRangeSet,
    selectedTile,
    hoverRc,
    tileCommentCounts,
    flatDevs,
    tallDevs,
  ]);

  // Helper: GPU-blit cached PASS 1..6 static map + draw PASS 7 (placements or live 60fps battle layer)
  const compositeScene = useCallback(
    (frameToDraw: SimFrame | null) => {
      const canvas = canvasRef.current;
      const staticOff = staticMapCanvasRef.current;
      const meta = sceneMetaRef.current;
      if (!canvas || !staticOff || !meta) return;
      const { cam, elevCache, dpr, W, H } = meta;
      const pixW = Math.round(W * dpr);
      const pixH = Math.round(H * dpr);
      if (canvas.width !== pixW || canvas.height !== pixH) {
        canvas.width = pixW;
        canvas.height = pixH;
      }
      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.drawImage(staticOff, 0, 0);

      ctx.save();
      ctx.scale(dpr, dpr);
      const rows = stage.rows;
      const cols = stage.cols;
      const placementHits: { p: PlacementHint; cx: number; cy: number; rad: number }[] = [];

      if (!frameToDraw) {
        placements.forEach((p, idx) => {
          if (p.row < 0 || p.row >= rows || p.col < 0 || p.col >= cols) return;
          const mz = (elevCache.get(`${p.row},${p.col}`) || 0) + 0.03;
          const [vx, vy] = DIR_VECTORS[p.direction % 4];
          const centerP = cam.tilePt(p.col + 0.5, p.row + 0.5, mz);
          const coneL = cam.tilePt(
            p.col + 0.5 + vx * 1.25 - vy * 0.48,
            p.row + 0.5 + vy * 1.25 + vx * 0.48,
            mz
          );
          const coneR = cam.tilePt(
            p.col + 0.5 + vx * 1.25 + vy * 0.48,
            p.row + 0.5 + vy * 1.25 - vx * 0.48,
            mz
          );
          ctx.fillStyle = p.is_token ? "rgba(56,189,248,0.28)" : "rgba(250,204,21,0.28)";
          tracePoly(ctx, [centerP, coneL, coneR]);
          ctx.fill();

          const discC = cam.tilePt(p.col + 0.5, p.row + 0.5, mz + 0.16);
          const rad = Math.max(14, cam.approxCellPx * 0.34);
          const isHov = hoveredOpIdx === idx;
          const isMineCard = p.char_id === "trap_012_mine" || p.char_id === "trap_018_bomb";
          const cachedAvatar = !p.is_token ? AVATAR_IMG_CACHE.get(p.char_id) : undefined;
          const hasImg = !isMineCard && cachedAvatar instanceof HTMLImageElement;

          if (isMineCard) {
            const isBombCard = p.char_id === "trap_018_bomb";
            const mRad = Math.max(11, cam.approxCellPx * 0.27);
            ctx.save();
            ctx.beginPath();
            ctx.arc(discC[0], discC[1], mRad, 0, Math.PI * 2);
            ctx.fillStyle = isHov
              ? isBombCard
                ? "#f87171"
                : "#fb923c"
              : isBombCard
              ? "#dc2626"
              : "#ea580c";
            ctx.strokeStyle = isHov ? "#ffffff" : "#fef08a";
            ctx.lineWidth = isHov ? 2.4 : 1.8;
            ctx.fill();
            ctx.stroke();
            ctx.fillStyle = "#09090c";
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.font = `900 ${Math.max(8, Math.round(mRad * 0.72))}px "Malgun Gothic", sans-serif`;
            ctx.fillText(isBombCard ? "폭탄" : "지뢰", discC[0], discC[1] + 0.5);
            ctx.restore();
          } else if (hasImg) {
            ctx.save();
            ctx.beginPath();
            ctx.arc(discC[0], discC[1], rad, 0, Math.PI * 2);
            ctx.clip();
            ctx.drawImage(cachedAvatar, discC[0] - rad, discC[1] - rad, rad * 2, rad * 2);
            ctx.restore();

            ctx.beginPath();
            ctx.arc(discC[0], discC[1], rad, 0, Math.PI * 2);
            ctx.strokeStyle = isHov ? "#ffffff" : "#facc15";
            ctx.lineWidth = isHov ? 2.8 : 2.2;
            ctx.stroke();

            const dirAngle = [0, Math.PI / 2, Math.PI, -Math.PI / 2][p.direction % 4];
            const px = discC[0] + Math.cos(dirAngle) * (rad + 6);
            const py = discC[1] + Math.sin(dirAngle) * (rad + 6);
            const lx = discC[0] + Math.cos(dirAngle - 0.38) * (rad - 1);
            const ly = discC[1] + Math.sin(dirAngle - 0.38) * (rad - 1);
            const rx = discC[0] + Math.cos(dirAngle + 0.38) * (rad - 1);
            const ry = discC[1] + Math.sin(dirAngle + 0.38) * (rad - 1);
            ctx.fillStyle = "#fef08a";
            ctx.strokeStyle = "#09090c";
            ctx.lineWidth = 1.2;
            tracePoly(ctx, [
              [px, py],
              [lx, ly],
              [rx, ry],
            ]);
            ctx.fill();
            ctx.stroke();
          } else {
            const grad = ctx.createLinearGradient(
              discC[0] - rad,
              discC[1] - rad,
              discC[0] + rad,
              discC[1] + rad
            );
            if (p.is_token) {
              grad.addColorStop(0, "#7dd3fc");
              grad.addColorStop(1, "#0284c7");
            } else {
              grad.addColorStop(0, "#fef08a");
              grad.addColorStop(1, "#ca8a04");
            }
            tracePoly(ctx, [
              [discC[0], discC[1] - rad],
              [discC[0] + rad, discC[1]],
              [discC[0], discC[1] + rad],
              [discC[0] - rad, discC[1]],
            ]);
            ctx.fillStyle = grad;
            ctx.strokeStyle = isHov ? "#ffffff" : "#09090c";
            ctx.lineWidth = isHov ? 2.4 : 1.8;
            ctx.fill();
            ctx.stroke();

            ctx.fillStyle = "#09090c";
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.font = `800 ${Math.max(9, Math.round(rad * 0.55))}px "Malgun Gothic", sans-serif`;
            ctx.fillText((p.is_token && p.token_name ? p.token_name : p.name).slice(0, 3), discC[0], discC[1] - 3);
            ctx.font = `900 ${Math.max(9, Math.round(rad * 0.6))}px sans-serif`;
            ctx.fillText(DIR_ARROW[p.direction] || "→", discC[0], discC[1] + rad * 0.42);
          }
          placementHits.push({ p, cx: discC[0], cy: discC[1], rad });
        });
      } else {
        drawLiveBattleLayer(ctx, cam, elevCache, frameToDraw, {
          showDanger,
          dangerMode,
          rangeMode,
          placements,
          hoverRc,
          selectedTile,
        });
      }

      // Aiming overlay when dragging/deploying a unit onto a tile
      if (aimState) {
        const az = (elevCache.get(`${aimState.row},${aimState.col}`) || 0) + 0.05;
        const center = cam.tilePt(aimState.col + 0.5, aimState.row + 0.5, az);
        const [vx, vy] = DIR_VECTORS[aimState.dir % 4];
        const tip = cam.tilePt(aimState.col + 0.5 + vx * 1.4, aimState.row + 0.5 + vy * 1.4, az);
        ctx.save();
        ctx.strokeStyle = "#fde047";
        ctx.lineWidth = 3.2;
        ctx.beginPath();
        ctx.arc(center[0], center[1], Math.max(24, cam.approxCellPx * 0.55), 0, Math.PI * 2);
        ctx.stroke();
        drawLine(ctx, center, tip);
        ctx.fillStyle = "#fef08a";
        ctx.font = "800 12px 'Malgun Gothic', sans-serif";
        ctx.textAlign = "center";
        ctx.fillText(
          `${aimState.name} ${DIR_ARROW[aimState.dir]} (클릭 확정 · ESC 취소)`,
          center[0],
          center[1] - 34
        );
        ctx.restore();
      }

      placementHitsRef.current = placementHits;
      ctx.restore();
    },
    [
      stage.rows,
      stage.cols,
      placements,
      hoveredOpIdx,
      aimState,
      showDanger,
      dangerMode,
      rangeMode,
      hoverRc,
      selectedTile,
    ]
  );

  // LAYER 2A: Composite on static/paused/hover/zoom/icon updates
  useEffect(() => {
    if (simPlaying && simFrames && simFrames.length > 1) {
      if (lastInterpFrameRef.current) {
        compositeScene(lastInterpFrameRef.current);
      }
      return;
    }
    lastInterpFrameRef.current = simFrame;
    compositeScene(simFrame);
  }, [staticMapRev, compositeScene, simFrame, simPlaying, simFrames, avatarRev]);

  // LAYER 2B: True 60fps requestAnimationFrame Keyframe Interpolation Loop!
  useEffect(() => {
    if (!simPlaying || !simFrames || simFrames.length === 0) return;
    if (simFrames.length === 1) {
      lastInterpFrameRef.current = simFrames[0];
      compositeScene(simFrames[0]);
      onSimPlaybackEndRef.current?.();
      return;
    }

    const startIdx = Math.max(0, Math.min(simFrameIdxRef.current, simFrames.length - 1));
    let curIdx = startIdx >= simFrames.length - 1 ? 0 : startIdx;
    let playTime = simFrames[curIdx].time_sec;
    const endTime = simFrames[simFrames.length - 1].time_sec;
    let lastNow = performance.now();
    let lastHudSync = lastNow;
    let lastReportedIdx = curIdx;
    let rafId = 0;
    let alive = true;

    const tick = (now: number) => {
      if (!alive) return;
      const dtReal = Math.min(0.05, Math.max(0, (now - lastNow) / 1000));
      lastNow = now;
      playTime += dtReal * (simSpeedRef.current || 1);

      if (playTime >= endTime) {
        const finalFr = simFrames[simFrames.length - 1];
        lastInterpFrameRef.current = finalFr;
        compositeScene(finalFr);
        onSimTimeTickRef.current?.(simFrames.length - 1);
        onSimPlaybackEndRef.current?.();
        return;
      }

      while (curIdx + 1 < simFrames.length - 1 && simFrames[curIdx + 1].time_sec <= playTime) {
        curIdx += 1;
      }
      const f0 = simFrames[curIdx];
      const f1 = simFrames[curIdx + 1] ?? null;
      const span = f1 ? Math.max(1e-4, f1.time_sec - f0.time_sec) : 1.0;
      const alpha = f1 ? Math.max(0, Math.min(1, (playTime - f0.time_sec) / span)) : 0;

      const interp = interpolateSimFrames(f0, f1, alpha);
      lastInterpFrameRef.current = interp;
      compositeScene(interp);

      if (now - lastHudSync >= 120 && curIdx !== lastReportedIdx) {
        lastHudSync = now;
        lastReportedIdx = curIdx;
        onSimTimeTickRef.current?.(curIdx);
      }
      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => {
      alive = false;
      cancelAnimationFrame(rafId);
    };
  }, [simPlaying, simFrames, compositeScene]);

  const getLocalXY = (e: React.MouseEvent<HTMLCanvasElement>): [number, number] => {
    const rect = e.currentTarget.getBoundingClientRect();
    return [e.clientX - rect.left, e.clientY - rect.top];
  };

  const hitTestTile = (x: number, y: number): [number, number] | null => {
    const polys = hitPolysRef.current;
    // Reverse order so foreground elevated highland prisms win over occluded ground tiles
    for (let i = polys.length - 1; i >= 0; i--) {
      if (pointInPoly(x, y, polys[i].poly)) {
        return [polys[i].row, polys[i].col];
      }
    }
    return null;
  };

  const hitTestPlacement = (x: number, y: number): number | null => {
    const hits = placementHitsRef.current;
    for (let i = hits.length - 1; i >= 0; i--) {
      if (Math.hypot(x - hits[i].cx, y - hits[i].cy) <= hits[i].rad + 2) {
        return i;
      }
    }
    return null;
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (dragRef.current) {
      const dx = e.clientX - dragRef.current.x;
      const dy = e.clientY - dragRef.current.y;
      setPan([dragRef.current.px + dx, dragRef.current.py + dy]);
      return;
    }
    const [x, y] = getLocalXY(e);
    if (aimState) {
      const dx = x - aimState.anchorX;
      const dy = y - aimState.anchorY;
      if (Math.hypot(dx, dy) > 10) {
        const dir = Math.abs(dx) >= Math.abs(dy) ? (dx >= 0 ? 0 : 2) : dy >= 0 ? 1 : 3;
        if (dir !== aimState.dir) setAimState({ ...aimState, dir });
      }
      return;
    }
    const pIdx = hitTestPlacement(x, y);
    setHoveredOpIdx(pIdx);
    const rc = hitTestTile(x, y);
    setHoverRc((prev) =>
      prev && rc && prev[0] === rc[0] && prev[1] === rc[1] ? prev : rc
    );
  };

  const handleMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (e.button === 2 && aimState) {
      e.preventDefault();
      setAimState(null);
      return;
    }
    if (e.button === 1 || e.button === 2 || e.shiftKey) {
      e.preventDefault();
      dragRef.current = { x: e.clientX, y: e.clientY, px: pan[0], py: pan[1] };
    }
  };

  const handleMouseUp = () => {
    dragRef.current = null;
  };

  const handleClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (e.button !== 0 || e.shiftKey) return;
    const [x, y] = getLocalXY(e);
    if (aimState) {
      onDropDeploy?.(aimState.charId, aimState.row, aimState.col, aimState.dir);
      setAimState(null);
      return;
    }
    if (!simFrame) {
      const pIdx = hitTestPlacement(x, y);
      if (pIdx !== null) {
        const hit = placementHitsRef.current[pIdx];
        if (manualPlaceActive && onClickPlacement) {
          onClickPlacement(hit.p);
          return;
        }
        if (onRotatePlacement || onRetreatPlacement) {
          setActivePopup({ p: hit.p, x: hit.cx, y: hit.cy });
          return;
        }
      }
    }
    setActivePopup(null);
    const rc = hitTestTile(x, y);
    if (rc) {
      const cell = stage.tile_grid[rc[0]]?.[rc[1]];
      if (cell) onSelectTile(cell);
    }
  };

  const handleDragOver = (e: React.DragEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    const rect = e.currentTarget.getBoundingClientRect();
    const rc = hitTestTile(e.clientX - rect.left, e.clientY - rect.top);
    if (rc) setHoverRc(rc);
  };

  const handleDrop = (e: React.DragEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    const raw = e.dataTransfer.getData("application/x-stonefish-op");
    if (!raw) return;
    let parsed: { char_id: string; name: string; isStageCard?: boolean } | null = null;
    try {
      parsed = JSON.parse(raw);
    } catch {
      return;
    }
    if (!parsed) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    const rc = hitTestTile(x, y);
    if (!rc) return;
    const cell = stage.tile_grid[rc[0]]?.[rc[1]];
    if (!cell) return;
    if (parsed.isStageCard) {
      if (cell.buildable_type !== "MELEE" && cell.buildable_type !== "ALL") {
        return;
      }
      setActivePopup(null);
      onDropDeploy?.(parsed.char_id, rc[0], rc[1], 0);
      return;
    }
    if (
      cell.buildable_type !== "MELEE" &&
      cell.buildable_type !== "RANGED" &&
      cell.buildable_type !== "ALL"
    ) {
      return;
    }
    setActivePopup(null);
    setAimState({
      charId: parsed.char_id,
      name: parsed.name,
      row: rc[0],
      col: rc[1],
      dir: 0,
      anchorX: x,
      anchorY: y,
    });
  };

  const handleWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.12 : 0.89;
    setZoom((z) => Math.max(0.6, Math.min(2.6, Number((z * factor).toFixed(3)))));
  };

  // Hover HUD info
  const hoverCell = hoverRc ? stage.tile_grid[hoverRc[0]]?.[hoverRc[1]] : null;
  const hoverMeta = hoverCell
    ? stage.tile_info?.[hoverCell.tile_key]?.name ||
      FALLBACK_TILE_NAMES[hoverCell.tile_key] ||
      hoverCell.tile_key
    : "";
  const hoverDevs = hoverRc ? devByKey.get(`${hoverRc[0]},${hoverRc[1]}`) || [] : [];

  return (
    <div
      ref={wrapRef}
      style={{
        position: "relative",
        width: "100%",
        height: "100%",
        borderRadius: 0,
        border: manualPlaceActive
          ? "1px solid rgba(250, 204, 21, 0.8)"
          : "1px solid rgba(250, 204, 21, 0.20)",
        overflow: "hidden",
        background: "#070709",
      }}
      onContextMenu={(e) => e.preventDefault()}
    >
      <canvas
        ref={canvasRef}
        style={{
          width: "100%",
          height: "100%",
          display: "block",
          cursor: dragRef.current ? "grabbing" : manualPlaceActive ? "crosshair" : "pointer",
        }}
        onMouseMove={handleMouseMove}
        onMouseDown={handleMouseDown}
        onMouseUp={handleMouseUp}
        onMouseLeave={() => {
          dragRef.current = null;
          setHoverRc(null);
          setHoveredOpIdx(null);
        }}
        onClick={handleClick}
        onDoubleClick={() => {
          setZoom(1.0);
          setPan([0, 0]);
        }}
        onWheel={handleWheel}
        onDragOver={handleDragOver}
        onDrop={handleDrop}
      />

      {/* Floating Rotate / Retreat Action Popup on Placed Operator */}
      {activePopup && !simFrame && (
        <div
          style={{
            position: "absolute",
            left: Math.max(8, Math.min(size.w - 175, activePopup.x - 80)),
            top: Math.max(8, activePopup.y - 58),
            display: "flex",
            alignItems: "center",
            gap: 4,
            padding: "4px 6px",
            borderRadius: 0,
            background: "rgba(9, 10, 14, 0.94)",
            border: "1px solid rgba(250, 204, 21, 0.65)",
            boxShadow: "0 8px 20px rgba(0,0,0,0.65)",
            zIndex: 10,
          }}
        >
          <span style={{ fontSize: 11, fontWeight: 800, color: "#fde047", marginRight: 2 }}>
            {activePopup.p.name}
          </span>
          {onRotatePlacement && (
            <button
              className="sf-btn sm"
              onClick={() => {
                onRotatePlacement(activePopup.p);
                setActivePopup(null);
              }}
            >
              ↻ 회전
            </button>
          )}
          {onRetreatPlacement && (
            <button
              className="sf-btn sm danger"
              onClick={() => {
                onRetreatPlacement(activePopup.p);
                setActivePopup(null);
              }}
            >
              퇴각
            </button>
          )}
        </div>
      )}

      {/* Top-Left Live Simulation Queue & Redeploy Cooldowns HUD */}
      {simFrame && (simFrame.next_deploy_label || (simFrame.cooldowns && simFrame.cooldowns.length > 0)) && (
        <div
          style={{
            position: "absolute",
            left: 10,
            top: 10,
            pointerEvents: "none",
            display: "flex",
            flexDirection: "column",
            gap: 4,
            zIndex: 6,
          }}
        >
          {simFrame.next_deploy_label && (
            <div
              style={{
                padding: "4px 8px",
                background: "rgba(9, 10, 14, 0.86)",
                border: "1px solid rgba(250, 204, 21, 0.42)",
                fontSize: 11,
                color: "#fef08a",
                fontWeight: 700,
              }}
            >
              다음 배치: {simFrame.next_deploy_label}{" "}
              <span style={{ color: "#a8a29e", fontWeight: 500 }}>
                (DP {simFrame.next_deploy_cost ?? 0})
              </span>
            </div>
          )}
          {simFrame.cooldowns && simFrame.cooldowns.length > 0 && (
            <div
              style={{
                padding: "3px 8px",
                background: "rgba(9, 10, 14, 0.84)",
                border: "1px solid rgba(56, 189, 248, 0.42)",
                fontSize: 10.5,
                color: "#bae6fd",
              }}
            >
              재배치 쿨:{" "}
              {simFrame.cooldowns
                .slice(0, 4)
                .map(([lbl, sec]) => `${lbl} ${sec.toFixed(1)}s`)
                .join(" · ")}
            </div>
          )}
        </div>
      )}

      {/* Floating Tile / Gimmick Inspector HUD */}
      {hoverCell && (
        <div
          style={{
            position: "absolute",
            left: 10,
            bottom: 10,
            pointerEvents: "none",
            padding: "6px 10px",
            borderRadius: 0,
            background: "rgba(9, 10, 14, 0.88)",
            border: "1px solid rgba(250, 204, 21, 0.38)",
            fontSize: 11,
            color: "#e7e5e4",
            maxWidth: 360,
          }}
        >
          <div style={{ fontWeight: 800, color: "#fde047" }}>
            {hoverMeta}{" "}
            <span style={{ color: "#a8a29e", fontWeight: 500 }}>
              ({hoverCell.col}, {stage.rows - 1 - hoverCell.row}) · {hoverCell.buildable_type} ·{" "}
              {hoverCell.height_type}
            </span>
          </div>
          {forbidSet.has(`${hoverCell.row},${hoverCell.col}`) && (
            <div style={{ color: "#fca5a5", fontWeight: 700, marginTop: 2 }}>
              ✕ 강습/룬 배치 금지 타일
            </div>
          )}
          {stage.tile_info?.[hoverCell.tile_key]?.description && (
            <div style={{ color: "#d6d3d1", marginTop: 2 }}>
              {stage.tile_info[hoverCell.tile_key].description}
            </div>
          )}
          {hoverDevs.length > 0 && (
            <div style={{ color: "#7dd3fc", marginTop: 2 }}>
              기믹 장치: {hoverDevs.map((d) => d.alias || d.device_id).join(", ")}
            </div>
          )}
        </div>
      )}

      {/* Subtle Camera Help Badge */}
      <div
        style={{
          position: "absolute",
          right: 10,
          bottom: 10,
          pointerEvents: "none",
          padding: "3px 8px",
          borderRadius: 0,
          background: "rgba(9, 10, 14, 0.72)",
          border: "1px solid rgba(250, 204, 21, 0.18)",
          fontSize: 10,
          color: "#a8a29e",
        }}
      >
        휠: 확대/축소 ({Math.round(zoom * 100)}%) · 우클릭 드래그: 이동 · 더블클릭: 초기화
      </div>
    </div>
  );
};
