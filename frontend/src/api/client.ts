declare global {
  interface Window {
    stonefishDesktop?: {
      isElectron: boolean;
      platform?: string;
      apiBaseUrl: string;
    };
  }
}

const API_BASE =
  typeof window !== "undefined" && window.stonefishDesktop?.apiBaseUrl
    ? window.stonefishDesktop.apiBaseUrl
    : "";

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  const text = await res.text();
  let data: Record<string, unknown> | null = null;
  if (text.trim()) {
    try {
      data = JSON.parse(text) as Record<string, unknown>;
    } catch {
      data = null;
    }
  }
  if (!res.ok) {
    if (data && typeof data.error === "string" && data.error) {
      throw new Error(data.error);
    }
    if (res.status >= 500 && !text.trim()) {
      throw new Error("백엔드 API 서버에 연결할 수 없습니다 (`python -m src.main api` 실행 필요).");
    }
    throw new Error(`HTTP ${res.status}`);
  }
  if (data === null) {
    throw new Error("서버에서 빈 응답을 반환했습니다.");
  }
  return data as T;
}

// ---------------------------------------------------------------------------
// System & Health
// ---------------------------------------------------------------------------

export interface HealthResponse {
  ok: boolean;
  mode: string;
  schema_version: string;
  server?: string;
  configured_servers?: string[];
  cached_servers?: string[];
  supported_servers?: string[];
  commit_sha?: string;
  operator_count: number;
  loadout_count: number;
  codebook_stages: number;
  codebook_k_3x3: number;
  codebook_k_4x3: number;
  clear_record_count: number;
  simplex_trained_samples: number;
  simplex_last_loss?: number;
  simplex_last_accuracy?: number;
  synergy_trained_samples: number;
  placement_trained_samples?: number;
  portrait_index_count?: number;
}

export interface SwitchServerResponse {
  ok: boolean;
  server: string;
  operator_count: number;
  loadout_count: number;
  downloaded_files: number;
  cached_servers: string[];
}

export interface ScoreboardEntry {
  name: string;
  task: "outcome" | "ranking";
  n: number;
  metrics: Record<string, number>;
  error?: string;
}

export interface ScoreboardReport {
  n_records: number;
  n_stages: number;
  n_folds: number;
  k: number;
  insufficient_data: boolean;
  reason?: string;
  results: ScoreboardEntry[];
}

export interface ScoreboardResponse {
  ok?: boolean;
  exists: boolean;
  report: ScoreboardReport | null;
}

export interface SystemBuildResponse {
  ok: boolean;
  sync: { updated: boolean; sha: string } | null;
  operator_count: number;
  schema_version: string;
}

export interface PatternRebuildResponse {
  ok: boolean;
  stages: number;
  k: number;
  k_3x3: number;
  k_4x3: number;
}

// ---------------------------------------------------------------------------
// Operators, Loadouts, Combat, Surface
// ---------------------------------------------------------------------------

export interface OperatorSkillItem {
  slot: number;
  name: string;
  sp_cost: number;
  init_sp: number;
  duration: number;
  skill_type: string;
  sp_type: string;
  description: string;
  sim_summary?: string;
  sim_audit_issues?: { severity: string; code: string; message: string }[];
}

export interface OperatorItem {
  char_id: string;
  name: string;
  appellation: string;
  rarity: number;
  profession: string;
  sub_profession_id: string;
  sub_profession_name: string;
  position: string;
  nation_id: string;
  group_id: string;
  team_id: string;
  max_phase: number;
  max_level: number;
  cost: number;
  block_cnt: number;
  max_hp: number;
  atk: number;
  defense: number;
  magic_resistance: number;
  base_attack_time: number;
  respawn_time: number;
  basic_damage_type: string;
  skills: OperatorSkillItem[];
  talents: { name: string; description: string }[];
  modules?: {
    count: number;
    module_count?: number;
    equip_ids: string[];
    names: string[];
    module_names?: string[];
    type_names: string[];
  };
  avatar_url: string | null;
}

export interface OperatorDetail extends OperatorItem {
  trait_description: string;
  tags: string[];
  phases: {
    phase: number;
    max_level: number;
    min_hp: number;
    max_hp: number;
    min_atk: number;
    max_atk: number;
    min_def: number;
    max_def: number;
    cost: number;
    block_cnt: number;
  }[];
  modules: {
    count: number;
    module_count: number;
    equip_ids: string[];
    names: string[];
    module_names: string[];
    type_names: string[];
    bonus_hp: number;
    bonus_atk: number;
    bonus_def: number;
    bonus_res: number;
    bonus_aspd: number;
  };
  tokens: {
    token_id: string;
    name: string;
    kind: string;
    max_hp: number;
    atk: number;
    defense: number;
    cost: number;
    block_cnt: number;
  }[];
}

export interface LoadoutSummary {
  loadout_id: string;
  char_id: string;
  name: string;
  rarity: number;
  profession: string;
  sub_profession_name: string;
  nation_id: string;
  group_id: string;
  skill_slot: number;
  skill_name: string;
  cost: number;
  cycle_single_dps: number;
  active_multi_dps: number;
  capabilities: string[];
  avatar_url: string | null;
}

export interface SimilarLoadoutsResponse {
  source: LoadoutSummary;
  matches: (LoadoutSummary & {
    similarity: number;
    group_similarities: Record<string, number>;
  })[];
}

export interface LoadoutCompareResponse {
  source: LoadoutSummary;
  target: LoadoutSummary;
  similarity_full: number;
  similarity_stats: number;
  group_similarities: Record<string, number>;
  feature_diffs: Record<
    string,
    { feature: string; a: number; b: number; diff: number }[]
  >;
}

export interface CombatEvalSide {
  loadout: LoadoutSummary;
  damage_type: string;
  active_atk: number;
  attack_interval: number;
  hit_damage: number;
  active_single_dps: number;
  active_multi_dps: number;
  inactive_single_dps: number;
  cycle_single_dps: number;
  cycle_multi_dps: number;
  combined_cycle_dps: number;
  uptime: number;
  first_cast_sec: number;
  cycle_sec: number;
  archetype: string;
}

export interface CombatCompareResponse {
  enemy: {
    enemy_def: number;
    enemy_res: number;
    fragile_pct: number;
    elemental_fragile_pct: number;
  };
  a: CombatEvalSide;
  b: CombatEvalSide;
}

export interface SurfaceMatchItem {
  source_label: string;
  target_char_id: string;
  target_name: string;
  target_rarity: number;
  target_profession: string;
  target_sub_profession: string;
  target_phase: number;
  target_level: number;
  target_trust: number;
  target_label: string;
  distance: number;
  closeness: number;
  stat_diffs: Record<string, { src: number; dst: number; diff: number }>;
}

export interface SurfaceCompareResponse {
  source: OperatorItem;
  matches: SurfaceMatchItem[];
}

export interface SurfacePointMatchResponse {
  source_point: {
    char_id: string;
    name: string;
    rarity: number;
    phase: number;
    level: number;
    trust: number;
    label: string;
    stats: Record<string, number>;
  };
  matches: SurfaceMatchItem[];
}

// ---------------------------------------------------------------------------
// Stages, Placements, Battle Sim, Active Learning
// ---------------------------------------------------------------------------

export interface StageListItem {
  stage_id: string;
  code: string;
  name: string;
  zone_id: string;
  zone_name?: string;
  stage_type: string;
  danger_level: string;
}

export interface TileCell {
  row: number;
  col: number;
  tile_key: string;
  buildable_type: string;
  height_type: string;
  passable_mask: string;
  yin_yang?: number | null;
  danger: number;
  threat: number;
  exposure: number;
}

export interface MotifShare {
  motif_id: number;
  scale_label: string;
  name_kr: string;
  description_kr: string;
  tactical_role_hint: string;
  patch_count: number;
  share_ratio: number;
  preview_grid: string[][];
  matched_cells: [number, number][];
}

export interface StageDevice {
  device_id: string;
  alias: string;
  row: number;
  col: number;
  direction: number;
  hidden: boolean;
  is_card: boolean;
}

export interface StageEnemyDetail {
  enemy_id: string;
  name: string;
  description: string;
  level_type: string;
  count: number;
  max_hp: number;
  atk: number;
  defense: number;
  magic_resistance: number;
  motion: string;
  apply_way: string;
  races: string[];
  damage_types: string[];
  move_speed: number;
  base_attack_time: number;
  mass_level: number;
  range_radius: number;
  life_point_reduce: number;
  deals_arts: boolean;
  deals_true_damage: boolean;
  deals_elemental: boolean;
  gimmick_tags: string[];
  immunities: string[];
  sim_notes: string[];
  abilities: { text: string; text_format: string }[];
}

export interface RoguelikeStageContext {
  topic_id: string;
  theme_short: string;
  grade: number;
  floor: number;
  is_emergency: boolean;
  is_boss: boolean;
  all_hp_mult: number;
  all_atk_mult: number;
  all_def_mult: number;
  rule_summaries: string[];
  relic_summary: string[];
}

export interface StageGalleryCard {
  stage_id: string;
  code: string;
  name: string;
  zone_id: string;
  stage_type: string;
  danger_level: string;
  rows: number;
  cols: number;
  mini_grid: string[][];
}

export interface StageGalleryResponse {
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
  items: StageGalleryCard[];
}

export interface StageTokenCard {
  device_id: string;
  alias: string;
  name: string;
  cost: number;
  initial_cnt: number;
  arm_sec: number;
  description: string;
}

export interface StageDangerHotspot {
  row: number;
  col: number;
  threat: number;
  exposure: number;
  combined: number;
  dominant_enemies: string[];
  reason_kr: string;
}

export interface StageRuneModifiersDto {
  forbid_locations: [number, number][];
  excluded_char_ids: string[];
  excluded_professions: string[];
  global_lifepoint: number | null;
  cost_recovery_mul: number;
  global_initial_cost_add: number;
  global_max_cost: number | null;
  global_placable_delta: number;
  char_hp_mul: number;
  char_atk_mul: number;
  char_def_mul: number;
  char_respawn_mul: number;
  global_periodic_true_dps: number;
  global_kill_dp_gain: number;
  disable_natural_dp: boolean;
  enemy_mul?: Record<string, Record<string, number>>;
}

export interface StagePredefinedUnitDto {
  char_id: string;
  name: string;
  phase: number;
  level: number;
  skill_slot: number;
  main_skill_lvl: number;
  potential_rank: number;
  favor_percent: number;
  equip_id: string;
  equip_level: number;
  pre_deployed: boolean;
  row: number;
  col: number;
  direction: number;
  hidden: boolean;
}

export interface GimmickWarningDto {
  severity: "solid" | "stub" | "soft";
  category: "tile" | "device" | "rune" | "enemy" | "wave";
  code: string;
  detail: string;
}

export interface StageGimmickAuditDto {
  is_clean: boolean;
  is_strictly_clean?: boolean;
  unsupported_tiles: string[];
  unsupported_runes: string[];
  unsupported_enemies: string[];
  unsupported_devices: string[];
  solid_warnings?: GimmickWarningDto[];
  stub_warnings?: GimmickWarningDto[];
  stub_warning_count?: number;
  soft_warning_count?: number;
}

export interface StageDetailResponse {
  stage_id: string;
  code: string;
  name: string;
  danger_level: string;
  challenge_mode?: boolean;
  is_predefined?: boolean;
  character_limit: number;
  max_life_point: number;
  initial_cost: number;
  rows: number;
  cols: number;
  roguelike_context?: RoguelikeStageContext | null;
  predefined_units?: StagePredefinedUnitDto[];
  predefined_squad?: {
    char_id: string;
    name: string;
    skill_slot: number;
    rarity: number;
    phase: number;
    level: number;
  }[];
  predefined_placements?: PlacementHint[];
  danger_hotspots?: StageDangerHotspot[];
  runes?: StageRuneModifiersDto;
  gimmick_audit?: StageGimmickAuditDto;
  tile_grid: TileCell[][];
  routes_preview: { motion_mode: string; points: [number, number][] }[];
  devices: StageDevice[];
  token_cards?: StageTokenCard[];
  tile_info: Record<string, { name: string; description: string }>;
  enemies: StageEnemyDetail[];
  enemy_summary: {
    total_enemies: number;
    boss_count: number;
    elite_count: number;
    aerial_count: number;
    max_def: number;
    max_res: number;
  };
  patterns: {
    total_patches: number;
    total_patches_3x3: number;
    total_patches_4x3: number;
    fidelity: number;
    fidelity_3x3: number;
    fidelity_4x3: number;
    dominant_motifs: MotifShare[];
    similar_stages: {
      stage_id: string;
      stage_code: string;
      stage_name: string;
      pattern_similarity: number;
      shared_motifs: string[];
    }[];
  };
}

export interface PlacementHint {
  char_id: string;
  name: string;
  skill_slot: number;
  row: number;
  col: number;
  direction: number;
  role_tag: string;
  is_token: boolean;
  token_name?: string;
  token_index?: number;
  token_total?: number;
  uses_deploy_limit?: boolean;
  owner_rc?: [number, number] | null;
  pre_deployed?: boolean;
  reason: string;
  base_range_cells: [number, number][];
  skill_range_cells?: [number, number][];
}

export interface RecommendedMember {
  loadout_id: string;
  char_id: string;
  name: string;
  rarity: number;
  profession: string;
  skill_slot: number;
  phase: number;
  level: number;
  role_tag: string;
  primary_gate_name: string;
}

export interface SimplexGateEval {
  gate_idx: number;
  gate_name: string;
  demand: number;
  active: boolean;
  ratio: number;
  margin: number;
  threshold_tau: number;
}

export interface MinSpecResponse {
  stage_id: string;
  stage_code: string;
  stage_name: string;
  clear_prob: number;
  bottleneck_gate_name?: string;
  bottleneck_margin?: number;
  gates?: SimplexGateEval[];
  total_spec_cost: number;
  sim_verified_stars: number;
  max_squad_size?: number;
  required_char_ids?: string[];
  members: (RecommendedMember & { is_required?: boolean })[];
  placements: PlacementHint[];
}

export interface CustomSquadEvalResponse {
  stage_id: string;
  stage_code: string;
  clear_prob: number;
  uncertainty: number;
  bottleneck_gate_name: string;
  bottleneck_margin: number;
  gates: SimplexGateEval[];
  placements: PlacementHint[];
  member_count: number;
}

export interface PatternOnlyResponse {
  stage_id: string;
  stage_code: string;
  stage_name: string;
  summary_kr: string;
  transferred_count: number;
  top_inferred_axes: [string, number][];
  max_squad_size?: number;
  required_char_ids?: string[];
  members: (RecommendedMember & { is_required?: boolean })[];
  placements: PlacementHint[];
}

export type MineTimingValue = number | [number, number];

export interface SimFrameEnemy {
  uid?: number;
  enemy_id?: string;
  col: number;
  row: number;
  hp_ratio: number;
  is_fly: boolean;
  is_boss: boolean;
  is_stealth: boolean;
  is_reviving?: boolean;
  name: string;
}

export interface SimFrameAlly {
  col: number;
  row: number;
  hp_ratio: number;
  skill_active: boolean;
  has_skill?: boolean;
  sp_ratio: number;
  sp_ready: boolean;
  skill_ratio?: number;
  ammo_left?: number;
  ammo_max?: number;
  is_infinite_active?: boolean;
  is_token: boolean;
  label: string;
  direction: number;
  role_tag?: string;
  deploy_order?: number;
  owner_rc?: [number, number] | null;
  shield_stacks?: number;
  barrier_ratio?: number;
  icon_id?: string;
}

export interface SimFrameBlast {
  id?: number;
  col: number;
  row: number;
  radius: number;
  is_arts: boolean;
  actor: string;
  shape?: "circle" | "diamond" | "square";
  progress?: number;
  dur?: number;
}

export interface SimFrameProjectile {
  id?: number;
  from_col: number;
  from_row: number;
  from_z: number;
  to_col: number;
  to_row: number;
  to_z: number;
  progress: number;
  dur?: number;
  kind: string;
  skill_boost?: boolean;
}

export interface SimFrame {
  time_sec: number;
  dp: number;
  life_points: number;
  killed: number;
  total_enemies: number;
  deploy_used: number;
  deploy_limit: number;
  next_deploy_label?: string;
  next_deploy_cost?: number;
  retreat_count?: number;
  cooldowns?: [string, number][];
  danger_cells?: [number, number, number, number][];
  enemies: SimFrameEnemy[];
  allies: SimFrameAlly[];
  blasts?: SimFrameBlast[];
  projectiles?: SimFrameProjectile[];
}

export interface BattleSimResult {
  stage_id: string;
  stage_code: string;
  cleared: boolean;
  stars: number;
  life_points_left: number;
  max_life_points: number;
  enemies_killed: number;
  total_enemies: number;
  leaked_count: number;
  ally_deaths: number;
  duration_sec: number;
  peak_dp_wait_sec?: number;
  retreats: number;
  deploy_order_labels?: string[];
  unkilled_damage_progress?: number;
  boss_damage_progress?: number;
  bottleneck_summary_kr: string;
  events: {
    time_sec: number;
    kind: string;
    actor: string;
    pos: [number, number];
    detail: string;
  }[];
  frames: SimFrame[];
}

export interface BattleOptimizeResponse {
  improved: boolean;
  initial_stars: number;
  final_stars: number;
  initial_leaks?: number;
  final_leaks?: number;
  initial_duration_sec?: number;
  final_duration_sec?: number;
  speed_bonus?: number;
  total_score?: number;
  clear_variants_found?: number;
  evals_used: number;
  summary_kr: string;
  retreat_policies?: Record<string, string>;
  skill_timings?: Record<string, string>;
  redeploy_targets?: Record<string, PlacementHint>;
  placements: PlacementHint[];
  sim: BattleSimResult;
}

export interface EvolutionGenerationStat {
  generation: number;
  population_size: number;
  evals_run: number;
  cache_hits: number;
  elapsed_sec: number;
  best_cleared: boolean;
  best_stars: number;
  best_kills: number;
  total_enemies: number;
  best_leaks: number;
  best_deaths: number;
  best_duration_sec: number;
  best_score: number;
  top_elites_avg_kills: number;
  cleared_count: number;
  three_star_count: number;
  unique_cleared_count: number;
  unique_3star_count: number;
}

export interface TacticDifficultyAssessment {
  difficulty_score: number;
  grade: "TRIVIAL" | "EASY" | "NORMAL" | "HARD" | "EXTREME" | "IMPOSSIBLE";
  label_kr: string;
  threshold_count: number;
  threshold_ratio: number;
  threshold_reached: boolean;
  threshold_gen: number | null;
  first_clear_gen: number | null;
  first_3star_gen: number | null;
  gen0_cleared_count: number;
  gen0_3star_count: number;
  max_concurrent_cleared: number;
  max_concurrent_3star: number;
  peak_unique_cleared: number;
  peak_unique_3star: number;
  peak_3star_ratio: number;
  peak_cleared_ratio: number;
  stop_reason: string;
  explanation_kr: string;
}

export interface RedeploySpec {
  trigger_time_sec: number;
  trigger_kills?: number;
  new_row: number;
  new_col: number;
  new_direction: number;
}

export type EvolutionMode = "placement" | "squad" | "spec";

export interface UnitSpecOverride {
  phase: number;
  level: number;
  favor_percent: number;
}

export interface DiscoveredClearVariant {
  rank: number;
  discovered_gen: number;
  sim_dt: number;
  skill_timings: Record<string, string>;
  retreat_policies: Record<string, string>;
  redeploy_specs?: Record<string, RedeploySpec>;
  mine_timings?: Record<string, MineTimingValue>;
  unit_specs?: Record<string, UnitSpecOverride>;
  spec_footprint?: number;
  placements: PlacementHint[];
  sim: BattleSimResult;
}

export interface BattleEvolutionResponse {
  evolution_mode?: EvolutionMode;
  generations_run: number;
  total_evals: number;
  cache_hits: number;
  elapsed_sec: number;
  population_size: number;
  elite_count: number;
  offspring_per_elite: number;
  stop_reason: string;
  summary_kr: string;
  difficulty: TacticDifficultyAssessment | null;
  skill_timings: Record<string, string>;
  retreat_policies: Record<string, string>;
  redeploy_specs?: Record<string, RedeploySpec>;
  mine_timings?: Record<string, MineTimingValue>;
  unit_specs?: Record<string, UnitSpecOverride>;
  spec_footprint?: number;
  sim_dt?: number;
  discovered_clears?: DiscoveredClearVariant[];
  history: EvolutionGenerationStat[];
  placements: PlacementHint[];
  sim: BattleSimResult;
}

export interface ActiveLearningQueryItem {
  query_id: string;
  stage_id: string;
  stage_code: string;
  stage_name: string;
  probe_kind: string;
  reason_kr: string;
  info_gain: number;
  clear_prob: number;
  members: {
    loadout_id: string;
    char_id: string;
    name: string;
    skill_slot: number;
    rarity: number;
    role_tag: string;
  }[];
  placements: PlacementHint[];
}

// ---------------------------------------------------------------------------
// Synergy, Records, Models, Roster
// ---------------------------------------------------------------------------

export interface NextOpSuggestion {
  loadout_id: string;
  char_id: string;
  name: string;
  rarity: number;
  profession: string;
  sub_profession_name: string;
  nation_id: string;
  group_id: string;
  skill_slot: number;
  skill_name: string;
  phase: number;
  level: number;
  total_score: number;
  probability: number;
  stage_gap_score: number;
  talent_synergy_score: number;
  spatial_synergy_score: number;
  pattern_placement_score?: number;
  recommended_motif_name?: string;
  neural_residual: number;
  synergy_reasons: string[];
  best_partner_name: string;
  avatar_url: string | null;
}

export interface NextOpResponse {
  stage_id: string;
  stage_code: string;
  stage_name: string;
  seeds: {
    loadout_id: string;
    char_id: string;
    name: string;
    skill_slot: number;
    rarity: number;
    profession: string;
  }[];
  suggestions: NextOpSuggestion[];
}

export interface RecordsResponse {
  total: number;
  filtered_total?: number;
  offset?: number;
  limit?: number;
  import_batches?: {
    batch_id: string;
    contributor_ids: string[];
    source_file: string;
    imported_count: number;
    skipped_duplicates: number;
    imported_at: string;
    rolled_back: boolean;
  }[];
  contributors: {
    contributor_id: string;
    display_name: string;
    status: string;
    trust_weight?: number;
    record_count: number;
    clear_count: number;
    fail_count: number;
    suspect_label: string;
  }[];
  items: {
    record_id: string;
    stage_id: string;
    stage_code: string;
    cleared: boolean;
    stars: number;
    challenge_mode: boolean;
    fail_reason: string;
    source: string;
    contributor_id: string;
    created_at: string;
    notes: string;
    squad: { char_id: string; skill_slot: number; phase: number; level: number }[];
    placement_count: number;
    audit?: {
      severity: "ok" | "warn" | "error";
      badge: string;
      reasons: string[];
    };
  }[];
}

export interface ScannedRosterItemDto {
  char_id: string;
  name: string;
  rarity: number;
  profession: string;
  phase: number;
  level: number;
  confidence: number;
  raw_name: string;
  raw_level: string;
  phase_uncertain: boolean;
  warnings: string[];
  already_owned: boolean;
}

export interface RosterScanResponse {
  ok: boolean;
  engine_used: string;
  image_count: number;
  cards_detected: number;
  warnings: string[];
  unmatched_texts: string[];
  items: ScannedRosterItemDto[];
}

export interface RosterEntry {
  char_id: string;
  owned: boolean;
  phase: number;
  level: number;
  favor_percent?: number;
  skill_level?: number | null;
  potential_rank?: number;
  equip_id?: string;
  equip_level?: number;
  skill_slot_override?: number | null;
}

export interface RosterResponse {
  restrict_to_owned: boolean;
  default_max_level: boolean;
  owned_count: number;
  entries: Record<string, RosterEntry>;
}

// ---------------------------------------------------------------------------
// Roguelike (IS2~6)
// ---------------------------------------------------------------------------

export interface RoguelikeTopicSummary {
  topic_id: string;
  short_code: string;
  name: string;
  max_grade: number;
  stage_count: number;
  relic_count: number;
}

export interface RoguelikeTopicDetail {
  topic: {
    topic_id: string;
    short_code: string;
    name: string;
    max_grade: number;
  };
  stages: {
    stage_id: string;
    code: string;
    name: string;
    floor: number;
    is_boss: boolean;
    is_emergency: boolean;
  }[];
  relics: {
    relic_id: string;
    name: string;
    usage: string;
    is_band: boolean;
    buff_count: number;
  }[];
}

export interface RoguelikeRelicAggResponse {
  relic_names: string[];
  summary_lines: string[];
  deploy_limit_bonus: number;
  initial_dp_bonus: number;
  global_aspd_add: number;
}

export interface RoguelikeDraftResponse {
  topic_name: string;
  grade: number;
  available_hope: number;
  target_stage_codes: string[];
  baseline_clear_prob: number;
  baseline_bottleneck_gate: string;
  relic_summary: string[];
  picks: {
    char_id: string;
    name: string;
    rarity: number;
    profession: string;
    action: string;
    target_phase: number;
    skill_label: string;
    hope_cost: number;
    new_clear_prob: number;
    delta_clear_prob: number;
    reason: string;
  }[];
}

// ---------------------------------------------------------------------------
// Live Monitor (Read-Only)
// ---------------------------------------------------------------------------

export interface MonitorWindowInfo {
  hwnd: number;
  title: string;
  process_name: string;
  pid: number;
  width: number;
  height: number;
  is_game_candidate: boolean;
  label: string;
}

export interface MonitorDraftDto {
  draft_id: string;
  stage_code: string;
  stage_id: string;
  cleared: boolean;
  stars: number;
  challenge_mode: boolean;
  squad_count: number;
  operator_names: string[];
  placement_count: number;
  captured_at: string;
  notes: string;
}

export interface MonitorCaptureResponse {
  ok: boolean;
  status: string;
  method?: string;
  screen_kind?: string;
  screen_kind_kr?: string;
  message: string;
  roster_added?: number;
  roster_updated?: number;
  can_undo_roster?: boolean;
  preview_data_url?: string;
  draft?: MonitorDraftDto | null;
  drafts?: MonitorDraftDto[];
}

// ---------------------------------------------------------------------------
// API Methods
// ---------------------------------------------------------------------------

export const api = {
  // System
  health: () => requestJson<HealthResponse>("/api/health"),
  systemBuild: (sync = false, updateLock = false, addServer?: string) =>
    requestJson<SystemBuildResponse>("/api/system/build", {
      method: "POST",
      body: JSON.stringify({ sync, update_lock: updateLock, add_server: addServer || "" }),
    }),
  switchServer: (server: string, syncIfMissing = true) =>
    requestJson<SwitchServerResponse>("/api/system/switch-server", {
      method: "POST",
      body: JSON.stringify({ server, sync_if_missing: syncIfMissing }),
    }),
  buildOperatorNames: () =>
    requestJson<{ ok: boolean; operator_name_count: number }>("/api/system/build-names", {
      method: "POST",
      body: JSON.stringify({}),
    }),
  rebuildCodebook: () =>
    requestJson<PatternRebuildResponse>("/api/patterns/rebuild", {
      method: "POST",
      body: JSON.stringify({}),
    }),

  // Operators & Loadouts & Combat & Surface
  operators: (q = "", profession = "ALL", limit = 80, rarity?: number) => {
    const rar = rarity !== undefined ? `&rarity=${rarity}` : "";
    return requestJson<{ total: number; items: OperatorItem[] }>(
      `/api/operators?q=${encodeURIComponent(q)}&profession=${encodeURIComponent(profession)}&limit=${limit}${rar}`
    );
  },
  operatorDetail: (query: string) =>
    requestJson<OperatorDetail>(`/api/operators/${encodeURIComponent(query)}`),
  similarLoadoutsPost: (payload: {
    query: string;
    skill_slot?: number;
    top_k?: number;
    mode?: string;
    custom_weights?: Record<string, number>;
    profession?: string;
    rarity?: number | null;
    exclude_same_operator?: boolean;
  }) =>
    requestJson<SimilarLoadoutsResponse>("/api/loadout/similar", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  compareLoadouts: (payload: {
    query_a: string;
    skill_a?: number;
    query_b: string;
    skill_b?: number;
  }) =>
    requestJson<LoadoutCompareResponse>("/api/loadout/compare", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  compareCombat: (payload: {
    query_a: string;
    skill_a?: number;
    query_b: string;
    skill_b?: number;
    enemy_def: number;
    enemy_res: number;
    fragile_pct: number;
    elemental_fragile_pct: number;
  }) =>
    requestJson<CombatCompareResponse>("/api/combat/compare", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  compareSurfaces: (payload: {
    query: string;
    top_k?: number;
    source_phase?: number | null;
    target_phase?: number | null;
    profession?: string;
  }) =>
    requestJson<SurfaceCompareResponse>("/api/surface/compare", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  matchSurfacePoint: (payload: {
    query: string;
    phase: number;
    level: number;
    trust: number;
    top_k?: number;
    target_phase?: number | null;
    profession?: string;
  }) =>
    requestJson<SurfacePointMatchResponse>("/api/surface/match", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  // Stages, Recommend, Placements, Battle Sim, Active Learning
  stages: (q = "", type = "ALL", limit = 200, offset = 0) =>
    requestJson<{ total: number; offset?: number; limit?: number; items: StageListItem[] }>(
      `/api/stages?q=${encodeURIComponent(q)}&type=${encodeURIComponent(type)}&limit=${limit}&offset=${offset}`
    ),
  stagesGallery: (q = "", type = "ALL", page = 1, pageSize = 18) =>
    requestJson<StageGalleryResponse>(
      `/api/stages-gallery?q=${encodeURIComponent(q)}&type=${encodeURIComponent(type)}&page=${page}&page_size=${pageSize}`
    ),
  stageDetail: (
    stageId: string,
    isOpts?: { grade?: number; relicIds?: string[]; ingots?: number; challengeMode?: boolean }
  ) => {
    const params = new URLSearchParams();
    if (isOpts?.grade) params.set("grade", String(isOpts.grade));
    if (isOpts?.relicIds?.length) params.set("relics", isOpts.relicIds.join(","));
    if (isOpts?.ingots) params.set("ingots", String(isOpts.ingots));
    if (isOpts?.challengeMode) params.set("challenge_mode", "1");
    const qs = params.toString();
    return requestJson<StageDetailResponse>(
      `/api/stages/${encodeURIComponent(stageId)}${qs ? `?${qs}` : ""}`
    );
  },
  minSpecRecommend: (
    stageId: string,
    targetProb = 0.65,
    verifyWithSim = false,
    opts?: {
      grade?: number;
      relicIds?: string[];
      ingots?: number;
      maxSquadSize?: number;
      requiredOperators?: (string | { char_id: string; skill_slot: number })[];
      fillDeployLimit?: boolean;
      temperature?: number;
    }
  ) =>
    requestJson<MinSpecResponse>("/api/recommend/min-spec", {
      method: "POST",
      body: JSON.stringify({
        stage_id: stageId,
        target_prob: targetProb,
        verify_with_sim: verifyWithSim,
        roguelike_grade: opts?.grade || 0,
        roguelike_relic_ids: opts?.relicIds || [],
        roguelike_ingots: opts?.ingots || 0,
        max_squad_size: opts?.maxSquadSize,
        required_operators: opts?.requiredOperators || [],
        fill_deploy_limit: opts?.fillDeployLimit ?? true,
        temperature: opts?.temperature ?? 0.35,
      }),
    }),
  evaluateCustomSquad: (
    stageId: string,
    squad: (string | { char_id: string; skill_slot: number; phase: number; level: number })[],
    isOpts?: { grade?: number; relicIds?: string[]; ingots?: number }
  ) =>
    requestJson<CustomSquadEvalResponse>("/api/recommend/evaluate", {
      method: "POST",
      body: JSON.stringify({
        stage_id: stageId,
        squad,
        roguelike_grade: isOpts?.grade || 0,
        roguelike_relic_ids: isOpts?.relicIds || [],
        roguelike_ingots: isOpts?.ingots || 0,
      }),
    }),
  manualPlacementRange: (payload: {
    stage_id: string;
    char_id: string;
    skill_slot: number;
    row: number;
    col: number;
    direction: number;
  }) =>
    requestJson<PlacementHint>("/api/placements/manual-range", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  patternOnlyRecommend: (
    stageId: string,
    squadSize = 5,
    requiredOperators?: (string | { char_id: string; skill_slot: number })[],
    temperature = 0.35
  ) =>
    requestJson<PatternOnlyResponse>("/api/recommend/pattern-only", {
      method: "POST",
      body: JSON.stringify({
        stage_id: stageId,
        squad_size: squadSize,
        required_operators: requiredOperators || [],
        temperature,
      }),
    }),
  recommendCustomPlacements: (stageId: string, squad: string[]) =>
    requestJson<{ stage_id: string; placements: PlacementHint[] }>(
      "/api/placements/recommend",
      {
        method: "POST",
        body: JSON.stringify({ stage_id: stageId, squad }),
      }
    ),
  runBattleSim: (
    stageId: string,
    placements: {
      char_id: string;
      skill_slot?: number;
      row: number;
      col: number;
      direction: number;
      is_token?: boolean;
      token_name?: string;
      token_index?: number;
      token_total?: number;
      role_tag?: string;
      uses_deploy_limit?: boolean;
      owner_rc?: [number, number] | null;
      pre_deployed?: boolean;
      base_range_cells?: [number, number][];
      skill_range_cells?: [number, number][];
    }[],
    challengeMode = false,
    isOpts?: { grade?: number; relicIds?: string[]; ingots?: number },
    respectInputOrder = false,
    tacticOpts?: {
      skill_timings?: Record<string, string>;
      retreat_policies?: Record<string, string>;
      redeploy_specs?: Record<string, RedeploySpec>;
      mine_timings?: Record<string, MineTimingValue>;
      unit_specs?: Record<string, UnitSpecOverride>;
      dt?: number;
      snapshot_interval?: number;
      use_native?: boolean | null;
    }
  ) =>
    requestJson<BattleSimResult>("/api/sim/run", {
      method: "POST",
      body: JSON.stringify({
        stage_id: stageId,
        placements,
        challenge_mode: challengeMode,
        respect_input_order: respectInputOrder,
        skill_timings: tacticOpts?.skill_timings || undefined,
        retreat_policies: tacticOpts?.retreat_policies || undefined,
        redeploy_specs: tacticOpts?.redeploy_specs || undefined,
        mine_timings: tacticOpts?.mine_timings || undefined,
        unit_specs: tacticOpts?.unit_specs || undefined,
        dt: tacticOpts?.dt,
        snapshot_interval: tacticOpts?.snapshot_interval,
        use_native: tacticOpts?.use_native,
        roguelike_grade: isOpts?.grade || 0,
        roguelike_relic_ids: isOpts?.relicIds || [],
        roguelike_ingots: isOpts?.ingots || 0,
      }),
    }),
  optimizeBattlePlacements: (
    stageId: string,
    placements: {
      char_id: string;
      skill_slot?: number;
      row: number;
      col: number;
      direction: number;
      is_token?: boolean;
      token_name?: string;
      token_index?: number;
      token_total?: number;
      role_tag?: string;
      uses_deploy_limit?: boolean;
      owner_rc?: [number, number] | null;
      pre_deployed?: boolean;
      base_range_cells?: [number, number][];
      skill_range_cells?: [number, number][];
    }[],
    maxEvals = 24,
    isOpts?: { grade?: number; relicIds?: string[]; ingots?: number },
    optOpts?: {
      skill_timings?: Record<string, string>;
      retreat_policies?: Record<string, string>;
      locked_rcs?: [number, number][];
      use_placement_transformer?: boolean;
    }
  ) =>
    requestJson<BattleOptimizeResponse>("/api/sim/optimize", {
      method: "POST",
      body: JSON.stringify({
        stage_id: stageId,
        placements,
        max_evals: maxEvals,
        skill_timings: optOpts?.skill_timings || undefined,
        retreat_policies: optOpts?.retreat_policies || undefined,
        locked_rcs: optOpts?.locked_rcs || undefined,
        use_placement_transformer: optOpts?.use_placement_transformer,
        roguelike_grade: isOpts?.grade || 0,
        roguelike_relic_ids: isOpts?.relicIds || [],
        roguelike_ingots: isOpts?.ingots || 0,
      }),
    }),
  evolveBattlePlacements: (
    stageId: string,
    squad: { char_id: string; skill_slot?: number }[],
    opts?: {
      placements?: {
        char_id: string;
        skill_slot?: number;
        row: number;
        col: number;
        direction: number;
        is_token?: boolean;
        token_name?: string;
        pre_deployed?: boolean;
      }[];
      lockedRcs?: [number, number][];
      evolutionMode?: EvolutionMode;
      candidatePoolSize?: number;
      requiredCharIds?: string[];
      specOptimizeDirection?: "minimize" | "free";
      populationSize?: number;
      eliteCount?: number;
      offspringPerElite?: number;
      maxGenerations?: number;
      maximizeClears?: boolean;
      targetClearRatio?: number;
      plateauPatience?: number;
      polishGenerations?: number;
      challengeMode?: boolean;
      seed?: number;
      grade?: number;
      relicIds?: string[];
      ingots?: number;
    }
  ) =>
    requestJson<BattleEvolutionResponse>("/api/sim/evolve", {
      method: "POST",
      body: JSON.stringify({
        stage_id: stageId,
        squad,
        placements: opts?.placements || undefined,
        locked_rcs: opts?.lockedRcs || undefined,
        evolution_mode: opts?.evolutionMode ?? "placement",
        candidate_pool_size: opts?.candidatePoolSize ?? 48,
        required_char_ids: opts?.requiredCharIds || undefined,
        spec_optimize_direction: opts?.specOptimizeDirection ?? "minimize",
        population_size: opts?.populationSize ?? 100,
        elite_count: opts?.eliteCount ?? 10,
        offspring_per_elite: opts?.offspringPerElite ?? 9,
        max_generations: opts?.maxGenerations ?? 25,
        maximize_clears: opts?.maximizeClears ?? true,
        target_clear_ratio: opts?.targetClearRatio ?? 0.7,
        plateau_patience: opts?.plateauPatience ?? 4,
        polish_generations_after_3star: opts?.polishGenerations ?? 0,
        challenge_mode: opts?.challengeMode ?? false,
        seed: opts?.seed ?? 42,
        roguelike_grade: opts?.grade || 0,
        roguelike_relic_ids: opts?.relicIds || [],
        roguelike_ingots: opts?.ingots || 0,
      }),
    }),
  activeLearningQueries: (stageId = "", topK = 5) =>
    requestJson<{ items: ActiveLearningQueryItem[] }>(
      `/api/active-learning/queries?stage_id=${encodeURIComponent(stageId)}&top_k=${topK}`
    ),

  // Synergy & Models
  nextOperators: (stageId: string, seeds: string[], topK = 10) =>
    requestJson<NextOpResponse>("/api/synergy/next-op", {
      method: "POST",
      body: JSON.stringify({ stage_id: stageId, seeds, top_k: topK }),
    }),
  trainSynergy: (epochs = 20) =>
    requestJson<{
      ok: boolean;
      epochs: number;
      records_used: number;
      masked_samples: number;
      final_loss: number;
      top5_recall: number;
      mrr: number;
    }>("/api/synergy/train", {
      method: "POST",
      body: JSON.stringify({ epochs }),
    }),
  trainSimplex: (epochs = 30, opts?: { batch_size?: number; cached_only?: boolean }) =>
    requestJson<{
      ok: boolean;
      epochs: number;
      real_record_count: number;
      clear_count: number;
      fail_count: number;
      final_loss: number;
      real_accuracy: number;
    }>("/api/models/simplex/train", {
      method: "POST",
      body: JSON.stringify({
        epochs,
        batch_size: opts?.batch_size ?? 256,
        cached_only: opts?.cached_only ?? true,
      }),
    }),
  resetSimplex: () =>
    requestJson<{ ok: boolean }>("/api/models/simplex/reset", {
      method: "POST",
      body: JSON.stringify({}),
    }),
  getScoreboard: () => requestJson<ScoreboardResponse>("/api/models/scoreboard"),
  runScoreboard: (opts?: { k?: number; epochs?: number; max_stages?: number; cached_only?: boolean }) =>
    requestJson<ScoreboardResponse>("/api/models/scoreboard/run", {
      method: "POST",
      body: JSON.stringify({
        k: opts?.k ?? 10,
        epochs: opts?.epochs ?? 10,
        max_stages: opts?.max_stages ?? 40,
        cached_only: opts?.cached_only ?? true,
      }),
    }),

  // Records & Copilot
  records: (
    limit = 80,
    opts?: { offset?: number; stage?: string; contributor?: string }
  ) => {
    const qs = new URLSearchParams({ limit: String(limit) });
    if (opts?.offset) qs.set("offset", String(opts.offset));
    if (opts?.stage) qs.set("stage", opts.stage);
    if (opts?.contributor) qs.set("contributor", opts.contributor);
    return requestJson<RecordsResponse>(`/api/records?${qs.toString()}`);
  },
  addClearRecord: (payload: {
    stage_id: string;
    squad: (string | { char_id: string; skill_slot: number; phase: number; level: number })[];
    placements?: { char_id: string; row: number; col: number; direction: number }[];
    cleared: boolean;
    stars?: number;
    challenge_mode?: boolean;
    fail_reason?: string;
    notes?: string;
    source?: string;
  }) =>
    requestJson<{ ok: boolean; record_id: string }>("/api/records/add", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  deleteClearRecord: (recordId: string) =>
    requestJson<{ ok: boolean; record_id: string }>(
      `/api/records/${encodeURIComponent(recordId)}`,
      { method: "DELETE" }
    ),
  updateClearRecord: (payload: {
    record_id: string;
    cleared: boolean;
    stars: number;
    challenge_mode: boolean;
    fail_reason: string;
    notes: string;
  }) =>
    requestJson<{ ok: boolean; record_id: string }>("/api/records/update", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  rollbackImportBatch: (batchId: string) =>
    requestJson<{ ok: boolean; batch_id: string; removed_count: number }>(
      "/api/records/rollback-batch",
      {
        method: "POST",
        body: JSON.stringify({ batch_id: batchId }),
      }
    ),
  updateContributorTrust: (
    contributorId: string,
    action: "quarantine" | "restore" | "block",
    reason = ""
  ) =>
    requestJson<{ ok: boolean; contributor_id: string; status: string; removed_count?: number }>(
      "/api/records/trust",
      {
        method: "POST",
        body: JSON.stringify({ contributor_id: contributorId, action, reason }),
      }
    ),
  exportCopilot: (payload: {
    stage_id: string;
    squad: { char_id: string; skill_slot: number; phase: number; level: number }[];
    placements: { char_id: string; row: number; col: number; direction: number }[];
  }) =>
    requestJson<Record<string, unknown>>("/api/copilot/export", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  importCopilot: (copilot: Record<string, unknown>) =>
    requestJson<{
      ok: boolean;
      record_id: string;
      stage_code: string;
      squad_count: number;
      placement_count: number;
    }>("/api/copilot/import", {
      method: "POST",
      body: JSON.stringify({ copilot }),
    }),

  exportRecordsBundle: (includeAllTrusted = true, contributorId?: string) =>
    requestJson<{ ok: boolean; record_count: number; bundle: Record<string, unknown> }>(
      "/api/records/bundle/export",
      {
        method: "POST",
        body: JSON.stringify({
          include_all_trusted: includeAllTrusted,
          contributor_id: contributorId || "",
        }),
      }
    ),
  importRecordsBundle: (bundle: Record<string, unknown>) =>
    requestJson<{
      ok: boolean;
      imported_count: number;
      skipped_duplicates: number;
      rejected_blocked: number;
      integrity_verified: boolean;
      summary_kr: string;
    }>("/api/records/bundle/import", {
      method: "POST",
      body: JSON.stringify({ bundle }),
    }),

  // Roster & Scanner & Avatars
  getRoster: () => requestJson<RosterResponse>("/api/roster"),
  saveRoster: (payload: {
    restrict_to_owned?: boolean;
    default_max_level?: boolean;
    entries?: Record<string, RosterEntry>;
  }) =>
    requestJson<RosterResponse>("/api/roster", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  scanRosterImages: (images: { name: string; data_url: string }[]) =>
    requestJson<RosterScanResponse>("/api/roster/scan-images", {
      method: "POST",
      body: JSON.stringify({ images }),
    }),
  scanRosterMediaFile: (file: File) =>
    requestJson<RosterScanResponse>(
      `/api/roster/scan-media?filename=${encodeURIComponent(file.name)}`,
      {
        method: "POST",
        headers: {
          "Content-Type": "application/octet-stream",
          "X-Filename": encodeURIComponent(file.name),
        },
        body: file,
      }
    ),
  applyScannedRoster: (
    items: { char_id: string; phase: number; level: number; confidence?: number }[],
    replaceOwned = false,
    enableRestrict = false
  ) =>
    requestJson<{ ok: boolean; applied_count: number; roster: RosterResponse }>(
      "/api/roster/apply-scan",
      {
        method: "POST",
        body: JSON.stringify({
          items,
          replace_owned: replaceOwned,
          enable_restrict: enableRestrict,
        }),
      }
    ),
  syncAvatars: () =>
    requestJson<{ ok: boolean; total: number; downloaded: number; skipped: number; failed: number }>(
      "/api/avatars/sync",
      { method: "POST", body: JSON.stringify({}) }
    ),
  syncPortraits: () =>
    requestJson<{
      ok: boolean;
      total_available: number;
      indexed_count: number;
      newly_downloaded: number;
      reused_count: number;
      failed_count: number;
    }>("/api/portraits/sync", { method: "POST", body: JSON.stringify({}) }),

  // Roguelike (IS2~6)
  roguelikeTopics: () =>
    requestJson<{ topics: RoguelikeTopicSummary[] }>("/api/roguelike/topics"),
  roguelikeTopicDetail: (topicId: string) =>
    requestJson<RoguelikeTopicDetail>(
      `/api/roguelike/topic/${encodeURIComponent(topicId)}`
    ),
  aggregateRelics: (topicId: string, relicIds: string[], ingots = 0) =>
    requestJson<RoguelikeRelicAggResponse>("/api/roguelike/relics/aggregate", {
      method: "POST",
      body: JSON.stringify({ topic_id: topicId, relic_ids: relicIds, ingots }),
    }),
  recommendRoguelikeDraft: (payload: {
    topic_id: string;
    stage_ids: string[];
    tickets: string[];
    squad: (string | { char_id: string; phase: number; skill_slot: number })[];
    hope: number;
    grade: number;
    relic_ids: string[];
    ingots: number;
    top_k?: number;
  }) =>
    requestJson<RoguelikeDraftResponse>("/api/roguelike/draft", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  // Live Monitor
  monitorWindows: () =>
    requestJson<{ windows: MonitorWindowInfo[] }>("/api/monitor/windows"),
  monitorCapture: (
    hwnd: number,
    opts?: {
      prefer_gpu_compat?: boolean;
      force_analyze?: boolean;
      enable_roster_watch?: boolean;
      enable_battle_watch?: boolean;
      auto_save_roster?: boolean;
    }
  ) =>
    requestJson<MonitorCaptureResponse>("/api/monitor/capture", {
      method: "POST",
      body: JSON.stringify({ hwnd, ...opts }),
    }),
  monitorUndoRoster: () =>
    requestJson<{ ok: boolean; message?: string }>("/api/monitor/undo-roster", {
      method: "POST",
      body: JSON.stringify({}),
    }),
  monitorSaveDraft: (payload?: {
    draft_id?: string;
    stage_code?: string;
    cleared?: boolean;
    stars?: number;
    challenge_mode?: boolean;
    notes?: string;
  }) =>
    requestJson<{ ok: boolean; record_id: string; stage_code: string }>(
      "/api/monitor/save-draft",
      {
        method: "POST",
        body: JSON.stringify(payload || {}),
      }
    ),
  monitorDiscardDraft: (draftId = "") =>
    requestJson<{ ok: boolean; removed: number }>("/api/monitor/discard-draft", {
      method: "POST",
      body: JSON.stringify({ draft_id: draftId }),
    }),
  monitorUnscanned: (excludeOwned = true) =>
    requestJson<{ total: number; items: OperatorItem[] }>(
      `/api/monitor/unscanned?exclude_owned=${excludeOwned ? "1" : "0"}`
    ),

  // Isolated Custom Benchmark Stages & Enemy Catalog
  customStageCatalog: () =>
    requestJson<CustomStageCatalogResponse>("/api/custom-stages/catalog"),
  enemyCatalog: (opts?: {
    q?: string;
    motion?: string;
    level_type?: string;
    gimmick?: string;
    limit?: number;
    offset?: number;
  }) => {
    const sp = new URLSearchParams();
    if (opts?.q) sp.set("q", opts.q);
    if (opts?.motion && opts.motion !== "ALL") sp.set("motion", opts.motion);
    if (opts?.level_type && opts.level_type !== "ALL") sp.set("level_type", opts.level_type);
    if (opts?.gimmick && opts.gimmick !== "ALL") sp.set("gimmick", opts.gimmick);
    sp.set("limit", String(opts?.limit ?? 60));
    sp.set("offset", String(opts?.offset ?? 0));
    return requestJson<EnemyCatalogResponse>(`/api/enemies/catalog?${sp.toString()}`);
  },
  listCustomStages: () => requestJson<CustomStageListResponse>("/api/custom-stages"),
  getCustomStage: (stageId: string) =>
    requestJson<CustomStageDocumentResponse>(
      `/api/custom-stages/${encodeURIComponent(stageId)}`
    ),
  saveCustomStage: (payload: {
    stage_id?: string;
    code: string;
    name: string;
    description?: string;
    level_json: Record<string, unknown>;
  }) =>
    requestJson<CustomStageDocumentResponse>("/api/custom-stages", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  deleteCustomStage: (stageId: string) =>
    requestJson<{ ok: boolean; stage_id: string }>(
      `/api/custom-stages/${encodeURIComponent(stageId)}`,
      { method: "DELETE" }
    ),
  previewCustomStage: (payload: {
    meta?: Partial<CustomStageMeta>;
    level_json: Record<string, unknown>;
  }) =>
    requestJson<CustomStageDocumentResponse>("/api/custom-stages/preview", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  customStageManualRange: (payload: {
    level_json: Record<string, unknown>;
    char_id: string;
    skill_slot?: number;
    row: number;
    col: number;
    direction: number;
  }) =>
    requestJson<PlacementHint>("/api/custom-stages/manual-range", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  runCustomStageSim: (payload: {
    level_json: Record<string, unknown>;
    meta?: Partial<CustomStageMeta>;
    placements: {
      char_id: string;
      skill_slot: number;
      row: number;
      col: number;
      direction: number;
      pre_deployed?: boolean;
    }[];
    use_native?: boolean;
    compare_engines?: boolean;
    dt?: number;
    snapshot_interval?: number;
    skill_timings?: Record<string, string>;
    retreat_policies?: Record<string, string>;
    unit_specs?: Record<string, UnitSpecOverride>;
    respect_input_order?: boolean;
  }) =>
    requestJson<CustomStageSimResult>("/api/custom-stages/sim", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  assetUrl: (rel: string | null) => (rel ? `${API_BASE}${rel}` : null),
};

// ---------------------------------------------------------------------------
// Custom Benchmark Stage Builder Types (Isolated)
// ---------------------------------------------------------------------------

export interface CustomTilePaletteItem {
  palette_id: string;
  category: "basic" | "special" | "yinyang" | "gimmick" | string;
  category_label: string;
  label: string;
  short: string;
  color: string;
  accent: string;
  description: string;
  tile: {
    tileKey: string;
    heightType: string;
    buildableType: string;
    passableMask: string;
    blackboard: { key: string; value: number }[] | null;
    effects: unknown[] | null;
  };
}

export interface CustomStagePreset {
  preset_id: string;
  name: string;
  code: string;
  description: string;
  level_json: Record<string, unknown>;
}

export interface CustomStageCatalogResponse {
  tiles: CustomTilePaletteItem[];
  presets: CustomStagePreset[];
  storage_dir: string;
}

export interface CustomStageMeta {
  stage_id: string;
  code: string;
  name: string;
  description: string;
  created_at?: string;
  updated_at?: string;
}

export interface CustomStageSummaryItem extends CustomStageMeta {
  rows: number;
  cols: number;
  route_count: number;
  enemy_types: number;
  total_enemies: number;
  mini_grid: string[];
}

export interface CustomStageListResponse {
  total: number;
  items: CustomStageSummaryItem[];
  storage_dir: string;
}

export interface CustomStageDocumentResponse {
  meta: CustomStageMeta;
  level_json: Record<string, unknown>;
  detail: StageDetailResponse;
}

export interface EnemyCatalogItem {
  enemy_id: string;
  name: string;
  description: string;
  level_type: "NORMAL" | "ELITE" | "BOSS" | string;
  motion: "WALK" | "FLY" | string;
  apply_way: string;
  races: string[];
  damage_types: string[];
  max_hp: number;
  atk: number;
  defense: number;
  magic_resistance: number;
  move_speed: number;
  base_attack_time: number;
  mass_level: number;
  range_radius: number;
  life_point_reduce: number;
  levels_count: number;
  has_boom_aura: boolean;
  boom_aura_yin_yang: number | null;
  takes_one_damage_per_hit: boolean;
  is_stealth: boolean;
  deals_arts: boolean;
  deals_elemental: boolean;
  has_phase_revive: boolean;
  gimmick_tags: string[];
  abilities: { text: string; text_format: string }[];
}

export interface EnemyCatalogResponse {
  total: number;
  offset: number;
  limit: number;
  items: EnemyCatalogItem[];
}

export interface EngineComparisonSummary {
  parity_ok: boolean;
  diffs: string[];
  rust: {
    cleared: boolean;
    stars: number;
    life_points_remaining: number;
    enemies_killed: number;
    enemies_leaked: number;
    duration_sec: number;
  };
  python: {
    cleared: boolean;
    stars: number;
    life_points_remaining: number;
    enemies_killed: number;
    enemies_leaked: number;
    duration_sec: number;
  };
}

export interface CustomStageSimResult extends BattleSimResult {
  engine_comparison?: EngineComparisonSummary;
}
