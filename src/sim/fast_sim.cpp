// Native C++17 Arknights battle simulator for Stonefish (`simulate_stage_battle` + batch + RL VecEnv).
// ABI=2 supports:
//   1) Zero-overhead headless search (`snapshot_interval >= 100.0`)
//   2) Binary POD 3D frame recording (`snapshot_interval < 100.0`, no JSON marshaling overhead)
//   3) Multi-threaded `std::thread` batch evaluation (`simulate_upstream_batch`)
//   4) Step-based manual RL `CppBattleEnv` / `CppVecEnv` (`cpp_env_*` + `cpp_vec_env_step_batch`)

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

#if defined(_WIN32) || defined(_MSC_VER)
#define STONEFISH_API __declspec(dllexport)
#else
#define STONEFISH_API __attribute__((visibility("default")))
#endif

extern "C" {

static constexpr int32_t FAST_SIM_ABI_VERSION = 2;

// dmg_type encoding: 0 = PHYSICAL, 1 = ARTS, 2 = TRUE, 3 = HEAL
// sp_mode encoding: 0 = INCREASE_WITH_TIME, 1 = INCREASE_WHEN_ATTACK, 2 = INCREASE_WHEN_TAKEN_DAMAGE, 3 = PASSIVE
// skill_type encoding: 0 = MANUAL, 1 = AUTO, 2 = PASSIVE
// retreat_policy encoding: 0 = auto, 1 = keep, 2 = swap_out, 3 = after_skill, 4 = lane_clear
// skill_timing encoding: 0 = auto, 1 = immediate, 2 = save_high_threat, 3 = save_emergency
// SimEvent kinds: 0=DEPLOY, 1=REDEPLOY, 2=RETREAT, 3=LEAK, 4=ALLY_DOWN, 5=BOSS_SPAWN, 6=BOSS_KILL, 7=REVIVE

struct CRouteStep {
    float col;
    float row;
    float wait_sec;
    float wait_until_play_time;
    int32_t teleport_jump;
};

struct CRouteMeta {
    int32_t offset;
    int32_t length;
    int32_t is_fly;
};

struct CSpawnSpec {
    float spawn_time;
    float rel_spawn_time;
    float wave_pre_delay;
    float wave_post_delay;
    float wave_max_wait;
    int32_t route_idx;
    int32_t wave_idx;
    int32_t not_count_in_total;
    int32_t is_boss;
    int32_t is_elite;
    float max_hp;
    float atk;
    float defense;
    float res;
    float move_speed;
    float attack_speed;
    float attack_interval;
    float range_radius;
    int32_t block_cost;
    int32_t lp_reduce;
    int32_t dmg_type;
    int32_t is_aerial;
    int32_t is_stealth;
    int32_t is_ranged;
    int32_t taunt_level;
    int32_t has_revive;
    int32_t multi_target_count;
    int32_t hit_count;
    int32_t phase1_hit_count;
    int32_t death_spawn_count;
    float revive_hp_ratio;
    float revive_invuln;
    float phase_revive_atk_bonus;
    float phase1_atk_bonus;
    float phase1_def_bonus;
    float phase1_res_bonus;
    float phase2_def_bonus;
    float phase2_def_flat_bonus;
    float phase2_res_bonus;
    float phase2_aspd_bonus;
    float phase2_move_speed_bonus;
    float phase2_bat_delta;
    float phase2_range_radius;
    float halfhp_def_bonus;
    float halfhp_res_bonus;
    float enrage_hp_ratio;
    float enrage_atk_bonus;
    float splash_radius;
    float splash_def_down_pct;
    float def_down_flat;
    float hp_regen;
    float death_boom_atk_scale;
    float death_boom_radius;
    float damage_reduction;
    float refraction_res;
    float phys_hitrate;
    float arts_hitrate;
    float def_ignore_pct;
    float res_ignore_flat;
    float charge_speed_bonus;
    float charge_atk_scale;
    float aura_dps;
    float aura_radius;
    int32_t aura_active_during_revive;
};

struct CRangeOffset {
    int32_t row_off;
    int32_t col_off;
};

struct CAllySpec {
    int32_t row;
    int32_t col;
    int32_t dir;
    float cost;
    float max_hp;
    float defense;
    float skill_defense;
    float res;
    int32_t block_cnt;
    int32_t skill_block_cnt;
    float base_atk;
    float skill_atk;
    float base_interval;
    float skill_interval;
    int32_t base_targets;
    int32_t skill_targets;
    int32_t skill_hits;
    int32_t base_dmg_type;
    int32_t skill_dmg_type;
    float ally_splash_radius;
    float sp_cost;
    float init_sp;
    int32_t sp_mode;
    int32_t skill_type;
    int32_t max_charges;
    float skill_duration;
    int32_t is_infinite;
    int32_t is_power_strike;
    int32_t is_ammo_skill;
    int32_t ammo_max;
    float skill_dp_gain;
    float self_hps;
    float skill_regen_hps;
    float unblocked_regen_hps;
    float global_regen_hps;
    float sp_aura_bonus;
    float respawn_time;
    float squad_respawn_mult;
    float retreat_refund_ratio;
    float dp_on_kill;
    float dp_on_hit;
    float unlock_at_sec;
    int32_t can_hit_air;
    int32_t air_priority;
    int32_t is_pure_heal;
    int32_t is_hybrid_heal;
    int32_t is_ranged;
    int32_t reveals_stealth;
    int32_t is_fast_redeploy;
    int32_t is_vanguard;
    int32_t can_high_melee;
    int32_t cannot_be_healed;
    int32_t no_redeploy_cost_inc;
    int32_t free_first_deploy;
    int32_t uses_deploy_limit;
    int32_t pre_deployed;
    int32_t excluded;
    int32_t retreat_policy;
    int32_t skill_timing;
    int32_t taunt_level;
    float dmg_reduction;
    float skill_dmg_reduction;
    float dodge_prob;
    float frontswing_sec;
    int32_t innate_stealth;
    int32_t skill_stealth;
    int32_t lord_ranged_penalty;
    int32_t skill_stops_attacking;
    float lifesteal_flat_per_hit;
    int32_t lifesteal_max_targets;
    int32_t shield_init_stacks;
    int32_t shield_max_stacks;
    float shield_interval;
    float shield_break_heal_ratio;
    float shield_break_sp;
    float barrier_on_deploy_ratio;
    float barrier_on_kill_ratio;
    float barrier_max_ratio;
    float skill_cast_barrier_ratio;
    float skill_cast_heal_ratio;
    float talent_def_ignore_flat;
    float talent_def_ignore_pct;
    float talent_res_ignore_flat;
    float talent_res_ignore_pct;
    float talent_crit_mult;
    float skill_def_shred_flat;
    float skill_def_shred_pct;
    float skill_res_shred_flat;
    float skill_res_shred_pct;
    float basic_sluggish_sec;
    float skill_sluggish_sec;
    float tile_def_mult;
    float tile_regen_hps;
    float tile_regen_pct_per_sec;
    float tile_hazard_dps;
    float tile_air_atk_mult;
    float tile_aspd_bonus;
    float tile_atk_mult;
    float tile_volcano_dmg;
    float tile_volcano_cd;
    int32_t tile_camo;
    int32_t base_range_offset;
    int32_t base_range_len;
    int32_t skill_range_offset;
    int32_t skill_range_len;
    int32_t base_off_offset;
    int32_t base_off_len;
    int32_t skill_off_offset;
    int32_t skill_off_len;
    int32_t has_redeploy_target;
    int32_t redeploy_row;
    int32_t redeploy_col;
    int32_t redeploy_dir;
    int32_t redeploy_base_off;
    int32_t redeploy_base_len;
    int32_t redeploy_skill_off;
    int32_t redeploy_skill_len;
    float redeploy_tile_def_mult;
    float redeploy_tile_regen_hps;
    float redeploy_tile_regen_pct;
    float redeploy_tile_hazard_dps;
    float redeploy_tile_air_mult;
    float redeploy_tile_aspd_bonus;
    float redeploy_tile_atk_mult;
    float redeploy_tile_volcano_dmg;
    float redeploy_tile_volcano_cd;
    int32_t redeploy_tile_camo;
};

struct CStageConfig {
    int32_t rows;
    int32_t cols;
    int32_t max_lp;
    int32_t char_limit;
    float initial_dp;
    float max_dp;
    float dp_rate;
    float dt;
    float max_time;
    float global_kill_dp;
    float global_periodic_true_dps;
    float high_hp_thresh;
    int32_t has_distinct_high_hp;
    int32_t respect_input_order;
    int32_t total_counted_enemies;
    float snapshot_interval;
    int32_t record_frames;
};

struct CSimEvent {
    float time_sec;
    int32_t kind;
    int32_t actor_idx;
    int32_t col;
    int32_t row;
    int32_t prev_col;
    int32_t prev_row;
    int32_t extra;
};

struct CFrameHeader {
    float time_sec;
    float dp;
    int32_t life_points;
    int32_t killed;
    int32_t total_enemies;
    int32_t deploy_used;
    int32_t deploy_limit;
    int32_t next_deploy_uid;
    int32_t next_deploy_cost;
    int32_t retreat_count;
    int32_t enemy_offset;
    int32_t enemy_len;
    int32_t ally_offset;
    int32_t ally_len;
    int32_t cd_offset;
    int32_t cd_len;
    int32_t blast_offset;
    int32_t blast_len;
};

struct CFrameEnemy {
    float col;
    float row;
    float hp_ratio;
    int32_t spec_idx;
    uint8_t is_fly;
    uint8_t is_boss;
    uint8_t is_stealth;
    uint8_t is_reviving;
    uint8_t is_blocked;
    uint8_t is_waiting;
    uint8_t _pad[2];
};

struct CFrameAlly {
    int32_t uid;
    int32_t col;
    int32_t row;
    int32_t dir;
    int32_t deploy_order;
    float hp_ratio;
    float barrier_ratio;
    float sp_ratio;
    float skill_ratio;
    int32_t shield_stacks;
    int32_t ammo_left;
    int32_t ammo_max;
    uint8_t skill_active;
    uint8_t has_skill;
    uint8_t sp_ready;
    uint8_t is_infinite_active;
};

struct CFrameCooldown {
    int32_t uid;
    float cooldown_left;
};

struct CFrameBlast {
    float col;
    float row;
    float radius;
    int32_t actor_idx;  // >= 0 => ally uid, < 0 => -(spec_idx + 1) enemy
    uint8_t is_arts;
    uint8_t _pad[3];
};

struct CSimResult {
    int32_t cleared;
    int32_t stars;
    int32_t life_points_left;
    int32_t max_life_points;
    int32_t enemies_killed;
    int32_t total_enemies;
    int32_t leaked_count;
    int32_t ally_deaths;
    int32_t retreats;
    float duration_sec;
    float peak_dp_wait_sec;
    float unkilled_damage_progress;
    float boss_damage_progress;
    int32_t event_count;
    int32_t frame_count;
    int32_t frame_enemy_count;
    int32_t frame_ally_count;
    int32_t frame_cd_count;
    int32_t frame_blast_count;
};

struct CEpisodeSlice {
    CStageConfig cfg;
    int32_t ally_offset;
    int32_t num_allies;
    int32_t ev_offset;
    int32_t max_events;
};

}  // extern "C"

namespace {

static constexpr float BLOCK_ENGAGE_RADIUS = 0.55f;
static constexpr float BLOCK_STOP_OFFSET = 0.55f;

static inline float calc_damage(float atk, int32_t dmg_type, float target_def, float target_res) {
    if (atk <= 0.0f) return 0.0f;
    if (dmg_type == 2) return atk;  // TRUE
    if (dmg_type == 1) {            // ARTS
        float r = std::clamp(target_res, 0.0f, 95.0f);
        return std::max(atk * 0.05f, atk * (1.0f - r * 0.01f));
    }
    return std::max(atk * 0.05f, atk - std::max(0.0f, target_def));
}

static inline float round1(float x) {
    return std::round(x * 10.0f) * 0.1f;
}

static inline float round2(float x) {
    return std::round(x * 100.0f) * 0.01f;
}

static inline void enemy_tile_rc(float row, float col, int32_t& out_r, int32_t& out_c) {
    out_r = static_cast<int32_t>(std::floor(row + 0.5f));
    out_c = static_cast<int32_t>(std::floor(col + 0.5f));
}

static inline bool segment_circle_entry(
    float x0, float y0,
    float x1, float y1,
    float cx, float cy,
    float& out_u, float& out_hx, float& out_hy
) {
    const float sx = x0 - cx;
    const float sy = y0 - cy;
    const float vx = x1 - x0;
    const float vy = y1 - y0;
    const float d0_sq = sx * sx + sy * sy;
    const float r_sq = BLOCK_ENGAGE_RADIUS * BLOCK_ENGAGE_RADIUS;

    if (d0_sq <= r_sq + 1e-9f) {
        const float d0 = std::sqrt(d0_sq);
        out_u = 0.0f;
        if (d0 > 1e-4f) {
            out_hx = cx + (sx / d0) * BLOCK_STOP_OFFSET;
            out_hy = cy + (sy / d0) * BLOCK_STOP_OFFSET;
            return true;
        }
        const float vlen = std::hypot(vx, vy);
        if (vlen > 1e-6f) {
            out_hx = cx - (vx / vlen) * BLOCK_STOP_OFFSET;
            out_hy = cy - (vy / vlen) * BLOCK_STOP_OFFSET;
            return true;
        }
        out_hx = cx;
        out_hy = cy;
        return true;
    }

    const float a_q = vx * vx + vy * vy;
    if (a_q <= 1e-12f) return false;
    const float b_q = 2.0f * (sx * vx + sy * vy);
    const float c_q = d0_sq - r_sq;
    const float disc = b_q * b_q - 4.0f * a_q * c_q;
    if (disc < 0.0f) return false;
    const float u = (-b_q - std::sqrt(disc)) / (2.0f * a_q);
    if (u >= 0.0f && u <= 1.0f) {
        float hx = x0 + u * vx;
        float hy = y0 + u * vy;
        const float rx = hx - cx;
        const float ry = hy - cy;
        const float rlen = std::hypot(rx, ry);
        if (rlen > 1e-6f) {
            hx = cx + (rx / rlen) * BLOCK_STOP_OFFSET;
            hy = cy + (ry / rlen) * BLOCK_STOP_OFFSET;
        }
        out_u = u;
        out_hx = hx;
        out_hy = hy;
        return true;
    }
    return false;
}

static inline void rotate_offset_to_topdown(int32_t row_off, int32_t col_off, int32_t direction, int32_t& out_dr, int32_t& out_dc) {
    int32_t d = ((direction % 4) + 4) % 4;
    if (d == 0) {
        out_dr = -row_off;
        out_dc = col_off;
    } else if (d == 1) {
        out_dr = col_off;
        out_dc = row_off;
    } else if (d == 2) {
        out_dr = row_off;
        out_dc = -col_off;
    } else {
        out_dr = -col_off;
        out_dc = -row_off;
    }
}

struct AllyState {
    int32_t uid = 0;
    int32_t row = 0;
    int32_t col = 0;
    int32_t dir = 0;
    int32_t orig_row = 0;
    int32_t orig_col = 0;
    int32_t deploy_order = 0;
    int32_t deploy_count = 0;
    float last_paid_cost = 0.0f;
    float deployed_at_sec = 0.0f;
    bool deployed = false;
    bool has_cast_skill = false;
    bool permanently_retired = false;
    bool relocated_once = false;
    bool was_engaging = false;
    bool infinite_on = false;
    float cooldown_left = 0.0f;
    float atk_cd = 0.0f;
    float sp = 0.0f;
    float skill_left = 0.0f;
    int32_t ammo_left = 0;
    float max_hp = 100.0f;
    float hp = 100.0f;
    int32_t shield_stacks = 0;
    float shield_timer = 0.0f;
    float barrier_hp = 0.0f;
    float def_debuff_pct = 0.0f;
    float def_debuff_left = 0.0f;
    float def_debuff_flat = 0.0f;
    float def_debuff_flat_left = 0.0f;
    float tile_def_mult = 1.0f;
    float tile_regen_hps = 0.0f;
    float tile_regen_pct = 0.0f;
    float tile_hazard_dps = 0.0f;
    float tile_air_mult = 1.0f;
    float tile_aspd_bonus = 0.0f;
    float tile_atk_mult = 1.0f;
    float tile_volcano_dmg = 0.0f;
    float tile_volcano_cd = 0.0f;
    float tile_volcano_timer = 0.0f;
    bool tile_camo = false;
    std::vector<int32_t> blocked_eids;
    std::vector<uint8_t> base_mask;
    std::vector<uint8_t> skill_mask;
};

struct EnemyState {
    int32_t eid = 0;
    int32_t spec_idx = 0;
    int32_t route_idx = -1;
    int32_t wave_idx = 0;
    int32_t step_idx = 0;
    float col = 0.0f;
    float row = 0.0f;
    float hp = 1.0f;
    float max_hp = 1.0f;
    float wait_left = 0.0f;
    float wait_until_play_time = 0.0f;
    bool invisible = false;
    bool alive = true;
    bool leaked = false;
    bool revived_once = false;
    bool is_spawned_child = false;
    int32_t blocked_by = -1;
    float atk_cd = 0.0f;
    float revive_invuln = 0.0f;
    float revive_invuln_total = 0.0f;
    float slow_left = 0.0f;
    float sluggish_left = 0.0f;
    float firing_halt_left = 0.0f;
    float charge_time = 0.0f;
    float def_shred_flat = 0.0f;
    float def_shred_pct = 0.0f;
    float res_shred_flat = 0.0f;
    float res_shred_pct = 0.0f;
    float shred_left = 0.0f;
};

struct ActiveBlast {
    float exp_t = 0.0f;
    float col = 0.0f;
    float row = 0.0f;
    float radius = 0.0f;
    int32_t actor_idx = 0;
    uint8_t is_arts = 0;
};

struct WaveMeta {
    float pre_delay = 0.0f;
    float post_delay = 0.0f;
    float max_wait = -1.0f;
    bool valid = false;
};

// Shared immutable view of stage routes, wave timings, and tile grids (safe across concurrent threads).
struct StageView {
    int32_t rows = 1;
    int32_t cols = 1;
    int32_t grid_size = 1;
    const CRouteStep* route_steps = nullptr;
    const float* route_cum_dist = nullptr;
    int32_t num_route_steps = 0;
    const CRouteMeta* routes = nullptr;
    int32_t num_routes = 0;
    const CSpawnSpec* spawns = nullptr;
    int32_t num_spawns = 0;
    const uint8_t* tile_icestr = nullptr;
    const uint8_t* tile_forbid = nullptr;
    const uint8_t* tile_buildable = nullptr;
    const float* tile_threat = nullptr;
    const float* tile_def_mult_grid = nullptr;
    const float* tile_regen_hps_grid = nullptr;
    const float* tile_regen_pct_grid = nullptr;
    const float* tile_hazard_dps_grid = nullptr;
    const float* tile_air_mult_grid = nullptr;
    const float* tile_aspd_bonus_grid = nullptr;
    const float* tile_atk_mult_grid = nullptr;
    const float* tile_volcano_dmg_grid = nullptr;
    const float* tile_volcano_cd_grid = nullptr;
    const uint8_t* tile_camo_grid = nullptr;
    const uint8_t* tile_hazard_pen_grid = nullptr;
    const uint8_t* tile_defup_grid = nullptr;
    const uint8_t* tile_heal_grid = nullptr;
    const uint8_t* tile_gazebo_grid = nullptr;

    std::vector<std::vector<uint8_t>> route_cell_masks;
    std::vector<std::vector<int32_t>> route_unique_cells;
    std::vector<WaveMeta> wave_metas;
    int32_t max_w = 0;
    bool use_dynamic_waves = false;

    void init(
        int32_t in_rows,
        int32_t in_cols,
        const CRouteStep* in_route_steps,
        const float* in_route_cum_dist,
        int32_t in_num_route_steps,
        const CRouteMeta* in_routes,
        int32_t in_num_routes,
        const CSpawnSpec* in_spawns,
        int32_t in_num_spawns,
        const uint8_t* in_tile_icestr,
        const uint8_t* in_tile_forbid,
        const uint8_t* in_tile_buildable,
        const float* in_tile_threat,
        const float* in_tile_def_mult,
        const float* in_tile_regen_hps,
        const float* in_tile_regen_pct,
        const float* in_tile_hazard_dps,
        const float* in_tile_air_mult,
        const float* in_tile_aspd_bonus,
        const float* in_tile_atk_mult,
        const float* in_tile_volcano_dmg,
        const float* in_tile_volcano_cd,
        const uint8_t* in_tile_camo,
        const uint8_t* in_tile_hazard_pen,
        const uint8_t* in_tile_defup,
        const uint8_t* in_tile_heal,
        const uint8_t* in_tile_gazebo
    ) {
        rows = std::max(1, in_rows);
        cols = std::max(1, in_cols);
        grid_size = rows * cols;
        route_steps = in_route_steps;
        route_cum_dist = in_route_cum_dist;
        num_route_steps = in_num_route_steps;
        routes = in_routes;
        num_routes = in_num_routes;
        spawns = in_spawns;
        num_spawns = in_num_spawns;
        tile_icestr = in_tile_icestr;
        tile_forbid = in_tile_forbid;
        tile_buildable = in_tile_buildable;
        tile_threat = in_tile_threat;
        tile_def_mult_grid = in_tile_def_mult;
        tile_regen_hps_grid = in_tile_regen_hps;
        tile_regen_pct_grid = in_tile_regen_pct;
        tile_hazard_dps_grid = in_tile_hazard_dps;
        tile_air_mult_grid = in_tile_air_mult;
        tile_aspd_bonus_grid = in_tile_aspd_bonus;
        tile_atk_mult_grid = in_tile_atk_mult;
        tile_volcano_dmg_grid = in_tile_volcano_dmg;
        tile_volcano_cd_grid = in_tile_volcano_cd;
        tile_camo_grid = in_tile_camo;
        tile_hazard_pen_grid = in_tile_hazard_pen;
        tile_defup_grid = in_tile_defup;
        tile_heal_grid = in_tile_heal;
        tile_gazebo_grid = in_tile_gazebo;

        const size_t nr = static_cast<size_t>(std::max(0, num_routes));
        route_cell_masks.assign(nr, std::vector<uint8_t>(static_cast<size_t>(grid_size), 0));
        route_unique_cells.assign(nr, std::vector<int32_t>{});
        for (int32_t ri = 0; ri < num_routes; ++ri) {
            const CRouteMeta& rm = routes[ri];
            if (rm.offset < 0 || rm.length <= 0 || rm.offset + rm.length > num_route_steps) continue;
            auto& mask = route_cell_masks[static_cast<size_t>(ri)];
            auto& ucells = route_unique_cells[static_cast<size_t>(ri)];
            for (int32_t si = 0; si < rm.length; ++si) {
                const CRouteStep& st = route_steps[rm.offset + si];
                int32_t rr = static_cast<int32_t>(std::lround(st.row));
                int32_t cc = static_cast<int32_t>(std::lround(st.col));
                if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                    int32_t cidx = rr * cols + cc;
                    if (!mask[static_cast<size_t>(cidx)]) {
                        mask[static_cast<size_t>(cidx)] = 1;
                        ucells.push_back(cidx);
                    }
                }
            }
        }

        max_w = 0;
        for (int32_t i = 0; i < num_spawns; ++i) {
            if (spawns[i].wave_idx > max_w) max_w = spawns[i].wave_idx;
        }
        wave_metas.assign(static_cast<size_t>(max_w + 1), WaveMeta{});
        int32_t distinct_waves = 0;
        for (int32_t i = 0; i < num_spawns; ++i) {
            int32_t w = spawns[i].wave_idx;
            if (w >= 0 && w <= max_w && !wave_metas[static_cast<size_t>(w)].valid) {
                WaveMeta& wm = wave_metas[static_cast<size_t>(w)];
                wm.pre_delay = spawns[i].wave_pre_delay;
                wm.post_delay = spawns[i].wave_post_delay;
                wm.max_wait = spawns[i].wave_max_wait;
                wm.valid = true;
                distinct_waves++;
            }
        }
        use_dynamic_waves = (distinct_waves >= 2);
    }
};

struct FrameBuffers {
    CFrameHeader* frames = nullptr;
    int32_t max_frames = 0;
    CFrameEnemy* enemies = nullptr;
    int32_t max_enemies = 0;
    CFrameAlly* allies = nullptr;
    int32_t max_allies = 0;
    CFrameCooldown* cds = nullptr;
    int32_t max_cds = 0;
    CFrameBlast* blasts = nullptr;
    int32_t max_blasts = 0;
};

struct SimWorld {
    const StageView* sv = nullptr;
    CStageConfig cfg{};
    const CAllySpec* ally_specs = nullptr;
    int32_t num_allies = 0;
    const int32_t* range_cells = nullptr;
    int32_t num_range_cells = 0;
    const CRangeOffset* range_offsets = nullptr;
    int32_t num_range_offsets = 0;

    float dt = 0.2f;
    int32_t max_lp = 1;
    int32_t char_limit = 8;
    int32_t life_points = 1;
    float dp = 0.0f;
    float max_dp = 99.0f;
    float dp_rate = 1.0f;
    float t = 0.0f;
    float max_t = 120.0f;
    float next_snap_t = 0.6f;
    float snapshot_interval = 0.6f;
    bool record_frames = false;
    bool manual_control = false;

    float squad_respawn_mult = 1.0f;
    int32_t deploy_counter = 0;
    int32_t active_wave_idx = 0;
    float wave_start_t = 0.0f;
    bool wave_spawns_done = false;
    float wave_done_at_t = 0.0f;

    int32_t next_spawn_idx = 0;
    int32_t next_eid = 0;
    int32_t killed = 0;
    int32_t leaked = 0;
    int32_t ally_deaths = 0;
    int32_t retreats = 0;
    int32_t total_enemies = 0;
    float peak_dp_wait = 0.0f;

    std::vector<AllyState> allies;
    std::vector<EnemyState> enemies;
    std::vector<int32_t> live_indices;
    std::vector<int32_t> eid_to_idx;
    std::vector<uint8_t> stealth_grid;
    std::vector<uint8_t> cov_scratch;
    std::vector<uint8_t> occ_grid;
    std::vector<int32_t> occ_uid;
    std::vector<float> g_heat;
    std::vector<float> a_heat;
    std::vector<float> f_heat;
    std::vector<int32_t> target_buf;
    std::vector<int32_t> cur_order;
    std::vector<ActiveBlast> active_blasts;

    CSimEvent* out_events = nullptr;
    int32_t max_events = 0;
    int32_t event_count = 0;

    FrameBuffers fbuf{};
    int32_t frame_count = 0;
    int32_t frame_enemy_count = 0;
    int32_t frame_ally_count = 0;
    int32_t frame_cd_count = 0;
    int32_t frame_blast_count = 0;

    void push_event(float t_ev, int32_t kind, int32_t actor_idx, int32_t col, int32_t row, int32_t pcol = -1, int32_t prow = -1, int32_t extra = 0) {
        if (!out_events || event_count >= max_events) return;
        CSimEvent& ev = out_events[event_count++];
        ev.time_sec = round1(t_ev);
        ev.kind = kind;
        ev.actor_idx = actor_idx;
        ev.col = col;
        ev.row = row;
        ev.prev_col = pcol;
        ev.prev_row = prow;
        ev.extra = extra;
    }

    float current_deploy_cost(int32_t u) const {
        const CAllySpec& sp = ally_specs[u];
        const AllyState& a = allies[static_cast<size_t>(u)];
        if (sp.free_first_deploy != 0 && a.deploy_count == 0) return 0.0f;
        if (a.deploy_count <= 0 || sp.no_redeploy_cost_inc != 0) return sp.cost;
        if (a.deploy_count == 1) return std::floor(sp.cost * 1.5f);
        return std::floor(sp.cost * 2.0f);
    }

    float retreat_refund_dp(int32_t u) const {
        const AllyState& a = allies[static_cast<size_t>(u)];
        if (a.last_paid_cost <= 0.0f) return 0.0f;
        return std::floor(a.last_paid_cost * ally_specs[u].retreat_refund_ratio);
    }

    int32_t active_deploy_used() const {
        int32_t cnt = 0;
        for (int32_t i = 0; i < num_allies; ++i) {
            if (allies[static_cast<size_t>(i)].deployed && ally_specs[i].uses_deploy_limit != 0) cnt++;
        }
        return cnt;
    }

    int32_t spawn_enemy(int32_t sp_idx, float col, float row, int32_t step_idx, int32_t wave_idx, float wait_left, float wait_until, bool is_child) {
        const CSpawnSpec& sp = sv->spawns[sp_idx];
        EnemyState e{};
        e.eid = next_eid++;
        e.spec_idx = sp_idx;
        e.route_idx = sp.route_idx;
        e.wave_idx = wave_idx;
        e.step_idx = step_idx;
        e.col = col;
        e.row = row;
        e.max_hp = std::max(1.0f, sp.max_hp);
        e.hp = e.max_hp;
        e.wait_left = wait_left;
        e.wait_until_play_time = wait_until;
        e.alive = true;
        e.is_spawned_child = is_child;
        int32_t idx = static_cast<int32_t>(enemies.size());
        enemies.push_back(e);
        if (e.eid >= static_cast<int32_t>(eid_to_idx.size())) {
            eid_to_idx.resize(static_cast<size_t>(e.eid + 1), -1);
        }
        eid_to_idx[static_cast<size_t>(e.eid)] = idx;
        return idx;
    }

    float enemy_remaining_steps(const EnemyState& e) const {
        if (e.route_idx < 0 || e.route_idx >= sv->num_routes) return 0.0f;
        const CRouteMeta& rm = sv->routes[e.route_idx];
        if (e.step_idx >= rm.length - 1) return 0.0f;
        const CRouteStep& nxt = sv->route_steps[rm.offset + e.step_idx + 1];
        float cur_seg = (nxt.teleport_jump != 0) ? 0.0f : std::hypot(nxt.col - e.col, nxt.row - e.row);
        float tail = sv->route_cum_dist ? sv->route_cum_dist[rm.offset + e.step_idx + 1] : static_cast<float>(std::max(0, rm.length - 2 - e.step_idx));
        return std::max(0.0f, cur_seg + tail);
    }

    void enemy_eff_stats(const EnemyState& e, float& out_atk, float& out_def, float& out_res, float& out_bat, float& out_spd) const {
        const CSpawnSpec& sp = sv->spawns[e.spec_idx];
        const float hp_ratio = e.hp / std::max(1.0f, e.max_hp);
        float atk_m = 1.0f;
        float def_m = 1.0f;
        float def_flat_add = 0.0f;
        float res_m = 1.0f;
        float aspd_v = sp.attack_speed;
        float spd_v = e.is_spawned_child ? std::min(2.2f, sp.move_speed * 1.1f) : sp.move_speed;
        float bat_base = sp.attack_interval;
        const float base_sp_atk = e.is_spawned_child ? std::max(50.0f, sp.atk * 0.65f) : sp.atk;
        const bool has_rev = (sp.has_revive != 0) && !e.is_spawned_child;

        if (has_rev && !e.revived_once) {
            atk_m += sp.phase1_atk_bonus;
            def_m += sp.phase1_def_bonus;
            res_m += sp.phase1_res_bonus;
        } else if (!e.is_spawned_child && e.revived_once) {
            atk_m += sp.phase_revive_atk_bonus;
            def_m = std::max(0.1f, def_m + sp.phase2_def_bonus);
            def_flat_add += sp.phase2_def_flat_bonus;
            res_m = std::max(0.0f, res_m + sp.phase2_res_bonus);
            aspd_v = std::max(20.0f, aspd_v + sp.phase2_aspd_bonus);
            spd_v = std::max(0.05f, spd_v + sp.phase2_move_speed_bonus);
            bat_base = std::max(0.5f, bat_base + sp.phase2_bat_delta);
        }
        if (sp.enrage_hp_ratio > 0.0f && hp_ratio <= sp.enrage_hp_ratio) {
            atk_m += sp.enrage_atk_bonus;
        }
        if (hp_ratio <= 0.5f) {
            def_m += sp.halfhp_def_bonus;
            res_m += sp.halfhp_res_bonus;
        }
        out_atk = std::max(0.0f, base_sp_atk * atk_m);
        float eff_def = std::max(0.0f, sp.defense * def_m + def_flat_add);
        if (e.shred_left > 0.0f) {
            eff_def = std::max(0.0f, (eff_def - e.def_shred_flat) * std::max(0.0f, 1.0f - e.def_shred_pct));
        }
        out_def = eff_def;
        float eff_res = sp.res * res_m + sp.refraction_res;
        if (e.shred_left > 0.0f) {
            eff_res = std::max(0.0f, (eff_res - e.res_shred_flat) * std::max(0.0f, 1.0f - e.res_shred_pct));
        }
        out_res = std::clamp(eff_res, 0.0f, 95.0f);
        out_bat = std::max(0.35f, bat_base / std::max(0.2f, aspd_v / 100.0f));
        out_spd = spd_v;
    }

    float ally_eff_def(int32_t u) const {
        const AllyState& al = allies[static_cast<size_t>(u)];
        const CAllySpec& sp = ally_specs[u];
        bool sk_on = (al.skill_left > 0.0f || al.infinite_on || al.ammo_left > 0);
        float d_val = (sk_on ? sp.skill_defense : sp.defense) * al.tile_def_mult;
        if (al.def_debuff_left > 0.0f && al.def_debuff_pct > 0.0f) {
            d_val *= std::max(0.10f, 1.0f - al.def_debuff_pct);
        }
        if (al.def_debuff_flat_left > 0.0f && al.def_debuff_flat > 0.0f) {
            d_val -= al.def_debuff_flat;
        }
        return std::max(0.0f, d_val);
    }

    void apply_damage_to_ally(int32_t u, float raw_atk, int32_t dmg_type, float def_ignore_pct, float res_ignore_flat, bool is_hazard) {
        AllyState& al = allies[static_cast<size_t>(u)];
        if (!al.deployed) return;
        const CAllySpec& sp = ally_specs[u];
        const bool sk_on = (al.skill_left > 0.0f || al.infinite_on || al.ammo_left > 0);
        if (!is_hazard && al.shield_stacks > 0) {
            al.shield_stacks--;
            if (sp.shield_break_heal_ratio > 0.0f) {
                al.hp = std::min(al.max_hp, al.hp + al.max_hp * sp.shield_break_heal_ratio);
            }
            if (sp.shield_break_sp > 0.0f && !sk_on && sp.sp_cost > 0.0f) {
                al.sp = std::min(sp.sp_cost, al.sp + sp.shield_break_sp);
            }
            return;
        }
        float dmg = 0.0f;
        if (is_hazard) {
            dmg = raw_atk;
        } else {
            float eff_def = (dmg_type == 1) ? 0.0f : ally_eff_def(u) * std::max(0.0f, 1.0f - def_ignore_pct);
            float eff_res = std::max(0.0f, std::clamp(sp.res - res_ignore_flat, 0.0f, 95.0f));
            dmg = calc_damage(raw_atk, dmg_type, eff_def, eff_res);
            if (dmg_type != 2) {
                if (sp.dmg_reduction > 0.0f) dmg *= std::max(0.20f, 1.0f - sp.dmg_reduction);
                if (sk_on && sp.skill_dmg_reduction > 0.0f) dmg *= std::max(0.20f, 1.0f - sp.skill_dmg_reduction);
                if (sp.dodge_prob > 0.0f) dmg *= std::max(0.25f, 1.0f - sp.dodge_prob);
            }
        }
        if (al.barrier_hp > 0.0f) {
            if (al.barrier_hp >= dmg) {
                al.barrier_hp -= dmg;
                dmg = 0.0f;
            } else {
                dmg -= al.barrier_hp;
                al.barrier_hp = 0.0f;
            }
        }
        al.hp -= dmg;
        if (!is_hazard && sp.sp_mode == 2 && !sk_on && sp.sp_cost > 0.0f) {
            al.sp = std::min(sp.sp_cost, al.sp + 1.0f);
        }
    }

    void damage_enemy(EnemyState& e, float raw_dmg, int32_t dmg_type) const {
        const CSpawnSpec& sp = sv->spawns[e.spec_idx];
        float dmg_eff = raw_dmg;
        if (dmg_type == 0) dmg_eff *= sp.phys_hitrate;
        else if (dmg_type == 1) dmg_eff *= sp.arts_hitrate;
        if (dmg_type != 2 && sp.damage_reduction > 0.0f) {
            dmg_eff *= std::max(0.15f, 1.0f - sp.damage_reduction);
        }
        e.hp -= dmg_eff;
    }

    bool is_ally_untargetable_ranged(int32_t u) const {
        const AllyState& al = allies[static_cast<size_t>(u)];
        const CAllySpec& sp = ally_specs[u];
        if (al.tile_camo || sp.innate_stealth != 0) return true;
        if (sp.skill_stealth != 0 && (al.skill_left > 0.0f || al.infinite_on || al.ammo_left > 0)) return true;
        return false;
    }

    bool enemy_in_ally_mask(const EnemyState& e, int32_t u, const std::vector<uint8_t>& mask) const {
        if (e.blocked_by == u) return true;
        int32_t er = 0, ec = 0;
        enemy_tile_rc(e.row, e.col, er, ec);
        if (er < 0 || er >= sv->rows || ec < 0 || ec >= sv->cols) return false;
        return mask[static_cast<size_t>(er * sv->cols + ec)] != 0;
    }

    void prune_blocked_eids(int32_t u) {
        auto& vec = allies[static_cast<size_t>(u)].blocked_eids;
        vec.erase(
            std::remove_if(vec.begin(), vec.end(), [&](int32_t eid) {
                if (eid < 0 || eid >= static_cast<int32_t>(eid_to_idx.size())) return true;
                int32_t idx = eid_to_idx[static_cast<size_t>(eid)];
                return idx < 0 || !enemies[static_cast<size_t>(idx)].alive;
            }),
            vec.end()
        );
    }

    void clear_blocked_enemies(int32_t u) {
        for (int32_t eid : allies[static_cast<size_t>(u)].blocked_eids) {
            if (eid >= 0 && eid < static_cast<int32_t>(eid_to_idx.size())) {
                int32_t idx = eid_to_idx[static_cast<size_t>(eid)];
                if (idx >= 0 && enemies[static_cast<size_t>(idx)].blocked_by == u) {
                    enemies[static_cast<size_t>(idx)].blocked_by = -1;
                }
            }
        }
        allies[static_cast<size_t>(u)].blocked_eids.clear();
    }

    void relocate_ally_to(int32_t u, int32_t nr, int32_t nc, int32_t ndir, bool use_redeploy_masks) {
        AllyState& a = allies[static_cast<size_t>(u)];
        const CAllySpec& sp = ally_specs[u];
        a.row = nr;
        a.col = nc;
        a.dir = ndir;
        const int32_t rows = sv->rows;
        const int32_t cols = sv->cols;
        const int32_t grid_size = sv->grid_size;
        if (use_redeploy_masks) {
            std::fill(a.base_mask.begin(), a.base_mask.end(), 0);
            std::fill(a.skill_mask.begin(), a.skill_mask.end(), 0);
            if (sp.redeploy_base_off >= 0 && sp.redeploy_base_len > 0 && sp.redeploy_base_off + sp.redeploy_base_len <= num_range_cells) {
                for (int32_t k = 0; k < sp.redeploy_base_len; ++k) {
                    int32_t c = range_cells[sp.redeploy_base_off + k];
                    if (c >= 0 && c < grid_size) a.base_mask[static_cast<size_t>(c)] = 1;
                }
            } else {
                a.base_mask[static_cast<size_t>(nr * cols + nc)] = 1;
            }
            if (sp.redeploy_skill_off >= 0 && sp.redeploy_skill_len > 0 && sp.redeploy_skill_off + sp.redeploy_skill_len <= num_range_cells) {
                for (int32_t k = 0; k < sp.redeploy_skill_len; ++k) {
                    int32_t c = range_cells[sp.redeploy_skill_off + k];
                    if (c >= 0 && c < grid_size) a.skill_mask[static_cast<size_t>(c)] = 1;
                }
            } else {
                a.skill_mask = a.base_mask;
            }
            a.tile_def_mult = sp.redeploy_tile_def_mult;
            a.tile_regen_hps = sp.redeploy_tile_regen_hps;
            a.tile_regen_pct = sp.redeploy_tile_regen_pct;
            a.tile_hazard_dps = sp.redeploy_tile_hazard_dps;
            a.tile_air_mult = sp.redeploy_tile_air_mult;
            a.tile_aspd_bonus = sp.redeploy_tile_aspd_bonus;
            a.tile_atk_mult = sp.redeploy_tile_atk_mult;
            a.tile_volcano_dmg = sp.redeploy_tile_volcano_dmg;
            a.tile_volcano_cd = sp.redeploy_tile_volcano_cd;
            a.tile_volcano_timer = (a.tile_volcano_cd > 0.0f) ? (a.tile_volcano_cd * 0.5f) : 0.0f;
            a.tile_camo = (sp.redeploy_tile_camo != 0);
        } else {
            std::fill(a.base_mask.begin(), a.base_mask.end(), 0);
            std::fill(a.skill_mask.begin(), a.skill_mask.end(), 0);
            if (sp.base_off_len > 0 && sp.base_off_offset >= 0 && sp.base_off_offset + sp.base_off_len <= num_range_offsets) {
                bool any_b = false;
                for (int32_t k = 0; k < sp.base_off_len; ++k) {
                    int32_t dr = 0, dc = 0;
                    rotate_offset_to_topdown(range_offsets[sp.base_off_offset + k].row_off, range_offsets[sp.base_off_offset + k].col_off, ndir, dr, dc);
                    int32_t rr = nr + dr, cc = nc + dc;
                    if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                        a.base_mask[static_cast<size_t>(rr * cols + cc)] = 1;
                        any_b = true;
                    }
                }
                if (!any_b) a.base_mask[static_cast<size_t>(nr * cols + nc)] = 1;
            } else {
                a.base_mask[static_cast<size_t>(nr * cols + nc)] = 1;
            }
            if (sp.skill_off_len > 0 && sp.skill_off_offset >= 0 && sp.skill_off_offset + sp.skill_off_len <= num_range_offsets) {
                bool any_s = false;
                for (int32_t k = 0; k < sp.skill_off_len; ++k) {
                    int32_t dr = 0, dc = 0;
                    rotate_offset_to_topdown(range_offsets[sp.skill_off_offset + k].row_off, range_offsets[sp.skill_off_offset + k].col_off, ndir, dr, dc);
                    int32_t rr = nr + dr, cc = nc + dc;
                    if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                        a.skill_mask[static_cast<size_t>(rr * cols + cc)] = 1;
                        any_s = true;
                    }
                }
                if (!any_s) a.skill_mask = a.base_mask;
            } else {
                a.skill_mask = a.base_mask;
            }
            const int32_t cell = nr * cols + nc;
            a.tile_def_mult = sv->tile_def_mult_grid ? sv->tile_def_mult_grid[cell] : 1.0f;
            a.tile_regen_hps = sv->tile_regen_hps_grid ? sv->tile_regen_hps_grid[cell] : 0.0f;
            a.tile_regen_pct = sv->tile_regen_pct_grid ? sv->tile_regen_pct_grid[cell] : 0.0f;
            a.tile_hazard_dps = sv->tile_hazard_dps_grid ? sv->tile_hazard_dps_grid[cell] : 0.0f;
            a.tile_air_mult = sv->tile_air_mult_grid ? sv->tile_air_mult_grid[cell] : 1.0f;
            a.tile_aspd_bonus = sv->tile_aspd_bonus_grid ? sv->tile_aspd_bonus_grid[cell] : 0.0f;
            a.tile_atk_mult = sv->tile_atk_mult_grid ? sv->tile_atk_mult_grid[cell] : 1.0f;
            a.tile_volcano_dmg = sv->tile_volcano_dmg_grid ? sv->tile_volcano_dmg_grid[cell] : 0.0f;
            a.tile_volcano_cd = sv->tile_volcano_cd_grid ? sv->tile_volcano_cd_grid[cell] : 0.0f;
            a.tile_volcano_timer = (a.tile_volcano_cd > 0.0f) ? (a.tile_volcano_cd * 0.5f) : 0.0f;
            a.tile_camo = sv->tile_camo_grid ? (sv->tile_camo_grid[cell] != 0) : false;
        }
    }

    void dismiss_unit(int32_t u, bool voluntary, float cur_t) {
        AllyState& a = allies[static_cast<size_t>(u)];
        if (!a.deployed) return;
        const CAllySpec& sp = ally_specs[u];
        a.deployed = false;
        a.skill_left = 0.0f;
        a.infinite_on = false;
        a.has_cast_skill = false;
        float eff_cd = sp.respawn_time;
        if (squad_respawn_mult < 1.0f) eff_cd *= squad_respawn_mult;
        a.cooldown_left = std::max(1.0f, round1(eff_cd));
        clear_blocked_enemies(u);
        if (voluntary) {
            float refund = retreat_refund_dp(u);
            dp = std::min(max_dp, dp + refund);
            retreats++;
            push_event(cur_t, 2, u, a.col, a.row, -1, -1, static_cast<int32_t>(std::lround(refund)));
        } else {
            ally_deaths++;
            push_event(cur_t, 4, u, a.col, a.row);
        }
    }

    int32_t next_waiting_unit(float cur_t) const {
        int32_t redep_cand = -1;
        for (int32_t i = 0; i < num_allies; ++i) {
            const AllyState& a = allies[static_cast<size_t>(i)];
            const CAllySpec& sp = ally_specs[i];
            if (a.deployed || a.permanently_retired || a.cooldown_left > 0.0f) continue;
            if (sp.unlock_at_sec > 0.0f && cur_t < sp.unlock_at_sec - 1e-6f) continue;
            if (sp.excluded != 0) continue;
            if (a.deploy_count == 0) return i;
            if (redep_cand < 0) redep_cand = i;
        }
        return redep_cand;
    }

    bool is_high_threat_spec(const CSpawnSpec& sp, int32_t u) const {
        if (sp.is_boss != 0 || sp.is_elite != 0) return true;
        if (cfg.has_distinct_high_hp != 0 && sp.max_hp >= cfg.high_hp_thresh) return true;
        if (sp.atk >= allies[static_cast<size_t>(u)].max_hp * 0.42f) return true;
        if (ally_specs[u].skill_dmg_type == 1 && sp.defense >= 220.0f) return true;
        return false;
    }

    bool compute_unit_lane_cov(int32_t u) {
        const AllyState& a = allies[static_cast<size_t>(u)];
        const CAllySpec& sp = ally_specs[u];
        const int32_t rows = sv->rows;
        const int32_t cols = sv->cols;
        const int32_t grid_size = sv->grid_size;
        std::fill(cov_scratch.begin(), cov_scratch.end(), 0);
        if (sp.is_pure_heal == 0) {
            for (int32_t c = 0; c < grid_size; ++c) {
                size_t cz = static_cast<size_t>(c);
                if (a.base_mask[cz] || a.skill_mask[cz]) cov_scratch[cz] = 1;
            }
            if (a.row >= 0 && a.row < rows && a.col >= 0 && a.col < cols) {
                cov_scratch[static_cast<size_t>(a.row * cols + a.col)] = 1;
            }
            return true;
        }
        bool any = false;
        for (int32_t j = 0; j < num_allies; ++j) {
            const AllyState& aj = allies[static_cast<size_t>(j)];
            if (j == u || aj.permanently_retired) continue;
            if (!(aj.deployed || aj.deploy_count == 0)) continue;
            int32_t cell = aj.row * cols + aj.col;
            if (cell < 0 || cell >= grid_size) continue;
            size_t cell_z = static_cast<size_t>(cell);
            if (a.base_mask[cell_z] || a.skill_mask[cell_z]) {
                for (int32_t c = 0; c < grid_size; ++c) {
                    size_t cz = static_cast<size_t>(c);
                    if (aj.base_mask[cz] || aj.skill_mask[cz]) {
                        cov_scratch[cz] = 1;
                        any = true;
                    }
                }
                cov_scratch[cell_z] = 1;
                any = true;
            }
        }
        return any;
    }

    bool is_unit_lane_finished(int32_t u, float cur_t) {
        prune_blocked_eids(u);
        const AllyState& a = allies[static_cast<size_t>(u)];
        if (!a.blocked_eids.empty()) return false;
        bool has_cov = compute_unit_lane_cov(u);
        if (!has_cov) {
            return (ally_specs[u].is_pure_heal != 0) && (cur_t - a.deployed_at_sec >= 5.0f);
        }
        for (int32_t si = next_spawn_idx; si < sv->num_spawns; ++si) {
            int32_t ridx = sv->spawns[si].route_idx;
            if (ridx >= 0 && ridx < sv->num_routes) {
                for (int32_t c : sv->route_unique_cells[static_cast<size_t>(ridx)]) {
                    if (cov_scratch[static_cast<size_t>(c)]) return false;
                }
            }
        }
        for (int32_t li : live_indices) {
            const EnemyState& en = enemies[static_cast<size_t>(li)];
            if (!en.alive) continue;
            int32_t er = static_cast<int32_t>(std::lround(en.row));
            int32_t ec = static_cast<int32_t>(std::lround(en.col));
            if (er >= 0 && er < sv->rows && ec >= 0 && ec < sv->cols && cov_scratch[static_cast<size_t>(er * sv->cols + ec)]) return false;
            if (en.route_idx >= 0 && en.route_idx < sv->num_routes) {
                const CRouteMeta& rm = sv->routes[en.route_idx];
                for (int32_t s_i = en.step_idx; s_i < rm.length; ++s_i) {
                    const CRouteStep& st = sv->route_steps[rm.offset + s_i];
                    int32_t sr = static_cast<int32_t>(std::lround(st.row));
                    int32_t sc = static_cast<int32_t>(std::lround(st.col));
                    if (sr >= 0 && sr < sv->rows && sc >= 0 && sc < sv->cols && cov_scratch[static_cast<size_t>(sr * sv->cols + sc)]) return false;
                }
            }
        }
        return true;
    }

    bool high_threat_approaching(int32_t u, float cur_t, float horizon_sec) {
        const AllyState& a = allies[static_cast<size_t>(u)];
        const CAllySpec& sp = ally_specs[u];
        if (sp.is_pure_heal != 0) {
            if (!compute_unit_lane_cov(u)) return false;
        } else {
            bool any_s = false;
            for (int32_t c = 0; c < sv->grid_size; ++c) {
                size_t cz = static_cast<size_t>(c);
                cov_scratch[cz] = a.skill_mask[cz];
                if (cov_scratch[cz]) any_s = true;
            }
            if (!any_s) return false;
        }
        for (int32_t li : live_indices) {
            const EnemyState& en = enemies[static_cast<size_t>(li)];
            if (!en.alive || en.invisible) continue;
            const CSpawnSpec& esp = sv->spawns[en.spec_idx];
            if (sp.can_hit_air == 0 && esp.is_aerial != 0) continue;
            if (!is_high_threat_spec(esp, u)) continue;
            int32_t er = static_cast<int32_t>(std::lround(en.row));
            int32_t ec = static_cast<int32_t>(std::lround(en.col));
            if (er >= 0 && er < sv->rows && ec >= 0 && ec < sv->cols && cov_scratch[static_cast<size_t>(er * sv->cols + ec)]) continue;
            if (en.route_idx < 0 || en.route_idx >= sv->num_routes) continue;
            const float spd = std::max(0.15f, esp.move_speed * 0.5f);
            float dist = 0.0f;
            float px = en.col, py = en.row;
            const CRouteMeta& rm = sv->routes[en.route_idx];
            for (int32_t s_i = en.step_idx; s_i < rm.length; ++s_i) {
                const CRouteStep& st = sv->route_steps[rm.offset + s_i];
                if (st.teleport_jump == 0) dist += std::hypot(st.col - px, st.row - py);
                px = st.col;
                py = st.row;
                if (dist / spd > horizon_sec) break;
                int32_t sr = static_cast<int32_t>(std::lround(st.row));
                int32_t sc = static_cast<int32_t>(std::lround(st.col));
                if (sr >= 0 && sr < sv->rows && sc >= 0 && sc < sv->cols && cov_scratch[static_cast<size_t>(sr * sv->cols + sc)]) return true;
            }
        }
        for (int32_t si = next_spawn_idx; si < sv->num_spawns; ++si) {
            const CSpawnSpec& esp = sv->spawns[si];
            if (esp.spawn_time > cur_t + horizon_sec) break;
            if (sp.can_hit_air == 0 && esp.is_aerial != 0) continue;
            if (!is_high_threat_spec(esp, u)) continue;
            int32_t ridx = esp.route_idx;
            if (ridx >= 0 && ridx < sv->num_routes) {
                for (int32_t c : sv->route_unique_cells[static_cast<size_t>(ridx)]) {
                    if (cov_scratch[static_cast<size_t>(c)]) return true;
                }
            }
        }
        return false;
    }

    bool select_dynamic_redeploy_tile(int32_t u, float cur_t, int32_t& out_r, int32_t& out_c, int32_t& out_dir) {
        const AllyState& a = allies[static_cast<size_t>(u)];
        const CAllySpec& sp = ally_specs[u];
        if (sp.pre_deployed != 0) {
            out_r = a.row;
            out_c = a.col;
            out_dir = a.dir;
            return true;
        }
        const int32_t rows = sv->rows;
        const int32_t cols = sv->cols;
        const int32_t grid_size = sv->grid_size;
        int32_t avail_cnt = 0;
        for (int32_t c = 0; c < grid_size; ++c) {
            size_t cz = static_cast<size_t>(c);
            if (occ_grid[cz] || (sv->tile_forbid && sv->tile_forbid[c])) continue;
            uint8_t bt = sv->tile_buildable ? sv->tile_buildable[c] : 0;
            bool ok = false;
            if (sp.is_ranged != 0) ok = (bt == 2 || bt == 3);
            else if (sp.can_high_melee != 0) ok = (bt == 1 || bt == 2 || bt == 3);
            else ok = (bt == 1 || bt == 3);
            if (ok) avail_cnt++;
        }
        if (avail_cnt == 0) return false;

        const bool is_helidrop = (sp.is_fast_redeploy != 0);
        if (is_helidrop && a.deploy_count >= 1 && live_indices.empty()) {
            bool imminent = false;
            int32_t lim = std::min(sv->num_spawns, next_spawn_idx + 4);
            for (int32_t si = next_spawn_idx; si < lim; ++si) {
                if (sv->spawns[si].spawn_time <= cur_t + 3.0f) {
                    imminent = true;
                    break;
                }
            }
            if (!imminent) return false;
        }

        std::fill(g_heat.begin(), g_heat.end(), 0.0f);
        std::fill(a_heat.begin(), a_heat.end(), 0.0f);
        std::fill(f_heat.begin(), f_heat.end(), 0.0f);
        int32_t nonzero_ga = 0;
        for (int32_t li : live_indices) {
            const EnemyState& en = enemies[static_cast<size_t>(li)];
            if (!en.alive || en.invisible) continue;
            const CSpawnSpec& esp = sv->spawns[en.spec_idx];
            float bw = (esp.is_boss != 0) ? 11.0f : ((esp.is_elite != 0) ? 6.0f : 2.5f);
            if (en.blocked_by < 0) bw *= 2.8f;
            bw *= 1.0f + 3.0f / std::max(1.0f, enemy_remaining_steps(en));
            auto& hmap = (esp.is_aerial != 0) ? a_heat : g_heat;
            int32_t er = 0, ec = 0;
            enemy_tile_rc(en.row, en.col, er, ec);
            if (er >= 0 && er < rows && ec >= 0 && ec < cols) {
                size_t hz = static_cast<size_t>(er * cols + ec);
                if (hmap[hz] == 0.0f) nonzero_ga++;
                hmap[hz] += bw;
            }
            if (en.route_idx >= 0 && en.route_idx < sv->num_routes) {
                const CRouteMeta& rm = sv->routes[en.route_idx];
                const float decays[3] = {0.85f, 0.65f, 0.45f};
                for (int32_t oi = 0; oi < 3; ++oi) {
                    int32_t si = en.step_idx + oi;
                    if (si < rm.length) {
                        const CRouteStep& st = sv->route_steps[rm.offset + si];
                        int32_t sr = static_cast<int32_t>(std::lround(st.row));
                        int32_t sc = static_cast<int32_t>(std::lround(st.col));
                        if (sr >= 0 && sr < rows && sc >= 0 && sc < cols) {
                            size_t idx_c = static_cast<size_t>(sr * cols + sc);
                            if (hmap[idx_c] == 0.0f) nonzero_ga++;
                            hmap[idx_c] = std::max(hmap[idx_c], bw * decays[oi]);
                        }
                    }
                }
            }
        }
        if (nonzero_ga < 3) {
            int32_t lim = std::min(sv->num_spawns, next_spawn_idx + 12);
            for (int32_t si = next_spawn_idx; si < lim; ++si) {
                const CSpawnSpec& esp = sv->spawns[si];
                if (esp.spawn_time > cur_t + 20.0f) break;
                if (esp.route_idx >= 0 && esp.route_idx < sv->num_routes) {
                    float wf = (esp.is_boss != 0 || esp.is_elite != 0) ? 1.6f : 0.7f;
                    for (int32_t c : sv->route_unique_cells[static_cast<size_t>(esp.route_idx)]) {
                        f_heat[static_cast<size_t>(c)] += wf;
                    }
                }
            }
        }

        const bool has_dist_sk = (sp.skill_off_len != sp.base_off_len) ||
            (sp.skill_off_len > 0 && std::memcmp(range_offsets + sp.base_off_offset, range_offsets + sp.skill_off_offset, static_cast<size_t>(sp.base_off_len) * sizeof(CRangeOffset)) != 0);

        bool found = false;
        float best_sc = -1e9f;
        int32_t best_r = a.row, best_c = a.col, best_d = a.dir;

        for (int32_t rc = 0; rc < rows; ++rc) {
            for (int32_t cc = 0; cc < cols; ++cc) {
                int32_t cell = rc * cols + cc;
                if (occ_grid[static_cast<size_t>(cell)] || (sv->tile_forbid && sv->tile_forbid[cell])) continue;
                uint8_t bt = sv->tile_buildable ? sv->tile_buildable[cell] : 0;
                bool ok = false;
                if (sp.is_ranged != 0) ok = (bt == 2 || bt == 3);
                else if (sp.can_high_melee != 0) ok = (bt == 1 || bt == 2 || bt == 3);
                else ok = (bt == 1 || bt == 3);
                if (!ok) continue;

                float base_sc = 0.0f;
                if (sv->tile_hazard_pen_grid && sv->tile_hazard_pen_grid[cell]) base_sc -= 3.2f;
                else if (sv->tile_defup_grid && sv->tile_defup_grid[cell] && sp.is_ranged == 0) base_sc += 1.4f;
                else if (sv->tile_heal_grid && sv->tile_heal_grid[cell]) base_sc += 1.1f;
                else if (sv->tile_gazebo_grid && sv->tile_gazebo_grid[cell] && sp.air_priority != 0) base_sc += 1.8f;

                for (int32_t d_c = 0; d_c < 4; ++d_c) {
                    float sc = base_sc;
                    auto score_range = [&](int32_t off_start, int32_t off_len, auto&& fn) {
                        for (int32_t k = 0; k < off_len; ++k) {
                            int32_t dr = 0, dc = 0;
                            rotate_offset_to_topdown(range_offsets[off_start + k].row_off, range_offsets[off_start + k].col_off, d_c, dr, dc);
                            int32_t rr = rc + dr, cc2 = cc + dc;
                            if (rr >= 0 && rr < rows && cc2 >= 0 && cc2 < cols) {
                                fn(rr * cols + cc2);
                            }
                        }
                    };

                    if (sp.is_pure_heal != 0) {
                        score_range(sp.base_off_offset, sp.base_off_len, [&](int32_t c_pt) {
                            int32_t al_u = occ_uid[static_cast<size_t>(c_pt)];
                            if (al_u >= 0 && ally_specs[al_u].cannot_be_healed == 0) {
                                float hpr = allies[static_cast<size_t>(al_u)].hp / std::max(1.0f, allies[static_cast<size_t>(al_u)].max_hp);
                                sc += (hpr < 0.75f) ? 7.5f : ((hpr < 0.95f) ? 4.0f : 2.0f);
                                if (ally_specs[al_u].is_ranged == 0) sc += 1.8f;
                            }
                        });
                    } else if (sp.is_ranged == 0) {
                        size_t cell_z = static_cast<size_t>(cell);
                        sc += g_heat[cell_z] * 4.5f + f_heat[cell_z] * 1.4f;
                        score_range(sp.base_off_offset, sp.base_off_len, [&](int32_t c_pt) {
                            size_t cpz = static_cast<size_t>(c_pt);
                            sc += g_heat[cpz] * 0.9f + ((sp.can_hit_air == 0) ? 0.0f : a_heat[cpz] * 0.6f) + f_heat[cpz] * 0.25f;
                        });
                        if (is_helidrop && has_dist_sk) {
                            score_range(sp.skill_off_offset, sp.skill_off_len, [&](int32_t c_pt) {
                                size_t cpz = static_cast<size_t>(c_pt);
                                sc += g_heat[cpz] * 0.55f + a_heat[cpz] * 0.45f;
                            });
                        }
                    } else {
                        const float air_w = (sp.air_priority != 0) ? 2.6f : 1.25f;
                        score_range(sp.base_off_offset, sp.base_off_len, [&](int32_t c_pt) {
                            size_t cpz = static_cast<size_t>(c_pt);
                            sc += g_heat[cpz] * 1.4f + a_heat[cpz] * air_w + f_heat[cpz] * 0.30f;
                        });
                        if (has_dist_sk) {
                            score_range(sp.skill_off_offset, sp.skill_off_len, [&](int32_t c_pt) {
                                size_t cpz = static_cast<size_t>(c_pt);
                                sc += g_heat[cpz] * 0.45f + a_heat[cpz] * (air_w * 0.4f);
                            });
                        }
                    }

                    if (rc == a.row && cc == a.col && sc > 0.8f) {
                        sc += 1.5f + ((d_c == (a.dir % 4)) ? 0.3f : 0.0f);
                    }
                    if (!found || sc > best_sc) {
                        found = true;
                        best_sc = sc;
                        best_r = rc;
                        best_c = cc;
                        best_d = d_c;
                    }
                }
            }
        }
        if (!found) return false;
        if (is_helidrop && a.deploy_count >= 1 && best_sc < 1.5f) return false;
        out_r = best_r;
        out_c = best_c;
        out_dir = best_d;
        return true;
    }

    bool try_block_along_segment(EnemyState& e, float x0, float y0, float x1, float y1) {
        const CSpawnSpec& esp = sv->spawns[e.spec_idx];
        const int32_t e_bcost = e.is_spawned_child ? 1 : esp.block_cost;
        if (esp.is_aerial != 0 || e.invisible || e_bcost <= 0) return false;
        bool found = false;
        float best_u = 2.0f, best_hx = x1, best_hy = y1;
        int32_t best_u_idx = -1;
        for (int32_t u = 0; u < num_allies; ++u) {
            const AllyState& al = allies[static_cast<size_t>(u)];
            const CAllySpec& asp = ally_specs[u];
            if (!al.deployed || asp.is_ranged != 0) continue;
            const float ac = static_cast<float>(al.col);
            const float ar = static_cast<float>(al.row);
            if (std::max(x0, x1) < ac - BLOCK_ENGAGE_RADIUS - 0.05f ||
                std::min(x0, x1) > ac + BLOCK_ENGAGE_RADIUS + 0.05f ||
                std::max(y0, y1) < ar - BLOCK_ENGAGE_RADIUS - 0.05f ||
                std::min(y0, y1) > ar + BLOCK_ENGAGE_RADIUS + 0.05f) {
                continue;
            }
            const int32_t cap = (al.skill_left > 0.0f || al.infinite_on || al.ammo_left > 0) ? asp.skill_block_cnt : asp.block_cnt;
            prune_blocked_eids(u);
            int32_t used_blk = 0;
            for (int32_t beid : allies[static_cast<size_t>(u)].blocked_eids) {
                int32_t bidx = (beid >= 0 && beid < static_cast<int32_t>(eid_to_idx.size())) ? eid_to_idx[static_cast<size_t>(beid)] : -1;
                if (bidx >= 0) {
                    const EnemyState& ben = enemies[static_cast<size_t>(bidx)];
                    used_blk += ben.is_spawned_child ? 1 : std::max(1, sv->spawns[ben.spec_idx].block_cost);
                }
            }
            if (used_blk + e_bcost > cap) continue;
            float u_h = 0.0f, hx = 0.0f, hy = 0.0f;
            if (segment_circle_entry(x0, y0, x1, y1, ac, ar, u_h, hx, hy)) {
                if (!found || u_h < best_u) {
                    found = true;
                    best_u = u_h;
                    best_hx = hx;
                    best_hy = hy;
                    best_u_idx = u;
                }
            }
        }
        if (!found) return false;
        e.col = best_hx;
        e.row = best_hy;
        if (e.charge_time >= 1.5f && esp.charge_atk_scale > 1.0f) {
            float catk = 0.0f, cd = 0.0f, cr = 0.0f, cb = 0.0f, cs = 0.0f;
            enemy_eff_stats(e, catk, cd, cr, cb, cs);
            apply_damage_to_ally(best_u_idx, catk * esp.charge_atk_scale, esp.dmg_type, esp.def_ignore_pct, esp.res_ignore_flat, false);
        }
        e.charge_time = 0.0f;
        allies[static_cast<size_t>(best_u_idx)].blocked_eids.push_back(e.eid);
        e.blocked_by = best_u_idx;
        return true;
    }

    void finish_tactical_retreat(int32_t u, bool allow_retire) {
        dismiss_unit(u, true, t);
        const CAllySpec& sp = ally_specs[u];
        AllyState& a = allies[static_cast<size_t>(u)];
        if (sp.has_redeploy_target != 0 && !a.relocated_once) {
            relocate_ally_to(u, sp.redeploy_row, sp.redeploy_col, sp.redeploy_dir, true);
            a.relocated_once = true;
            a.permanently_retired = false;
        } else if (allow_retire) {
            a.permanently_retired = true;
        }
    }

    float unit_power_proxy(int32_t u) const {
        const CAllySpec& sp = ally_specs[u];
        if (sp.is_pure_heal != 0) return sp.base_atk * 2.1f + sp.max_hp * 0.2f;
        return sp.base_atk * (1.0f + 0.35f * static_cast<float>(std::max(0, sp.block_cnt))) + sp.max_hp * 0.25f;
    }

    float deployed_necessity_score(int32_t a_u, int32_t w_u) {
        const AllyState& a = allies[static_cast<size_t>(a_u)];
        const CAllySpec& sp = ally_specs[a_u];
        float on_f = t - a.deployed_at_sec;
        float nec = 0.0f;
        prune_blocked_eids(a_u);
        if (!a.blocked_eids.empty()) {
            nec += 65.0f + 25.0f * static_cast<float>(a.blocked_eids.size());
            for (int32_t beid : a.blocked_eids) {
                int32_t bidx = (beid >= 0 && beid < static_cast<int32_t>(eid_to_idx.size())) ? eid_to_idx[static_cast<size_t>(beid)] : -1;
                if (bidx >= 0) {
                    const CSpawnSpec& bsp = sv->spawns[enemies[static_cast<size_t>(bidx)].spec_idx];
                    if (bsp.is_boss != 0 || bsp.is_elite != 0) nec += 50.0f;
                }
            }
        }
        if (a.skill_left > 0.0f || a.ammo_left > 0) nec += 35.0f;
        if (sp.is_pure_heal == 0) {
            int32_t in_cnt = 0;
            bool has_be = false;
            for (int32_t li : live_indices) {
                const EnemyState& en = enemies[static_cast<size_t>(li)];
                if (!en.alive || en.invisible) continue;
                if (enemy_in_ally_mask(en, a_u, a.base_mask)) {
                    in_cnt++;
                    const CSpawnSpec& esp = sv->spawns[en.spec_idx];
                    if (esp.is_boss != 0 || esp.is_elite != 0) has_be = true;
                }
            }
            nec += 20.0f * static_cast<float>(std::min(3, in_cnt));
            if (has_be) nec += 28.0f;
            if (in_cnt == 0) {
                bool approaching = false;
                for (int32_t li : live_indices) {
                    const EnemyState& en = enemies[static_cast<size_t>(li)];
                    if (!en.alive || en.route_idx < 0 || en.route_idx >= sv->num_routes) continue;
                    const CRouteMeta& rm = sv->routes[en.route_idx];
                    int32_t lim = std::min(rm.length, en.step_idx + 6);
                    for (int32_t s_i = en.step_idx; s_i < lim; ++s_i) {
                        int32_t sr = static_cast<int32_t>(std::lround(sv->route_steps[rm.offset + s_i].row));
                        int32_t sc = static_cast<int32_t>(std::lround(sv->route_steps[rm.offset + s_i].col));
                        if (sr >= 0 && sr < sv->rows && sc >= 0 && sc < sv->cols && a.base_mask[static_cast<size_t>(sr * sv->cols + sc)]) {
                            approaching = true;
                            break;
                        }
                    }
                    if (approaching) break;
                }
                if (approaching) nec += 14.0f;
            }
        } else {
            int32_t cov_cnt = 0;
            int32_t inj_cnt = 0;
            bool cov_melee = false;
            int32_t other_healers = 0;
            for (int32_t al = 0; al < num_allies; ++al) {
                const AllyState& oal = allies[static_cast<size_t>(al)];
                if (!oal.deployed) continue;
                if (al != a_u && ally_specs[al].is_pure_heal != 0) other_healers++;
                if (ally_specs[al].cannot_be_healed != 0) continue;
                int32_t cell = oal.row * sv->cols + oal.col;
                if (cell >= 0 && cell < sv->grid_size && a.base_mask[static_cast<size_t>(cell)]) {
                    cov_cnt++;
                    if (oal.hp < oal.max_hp * 0.80f) inj_cnt++;
                    if (ally_specs[al].is_ranged == 0) cov_melee = true;
                }
            }
            nec += 10.0f * static_cast<float>(std::min(4, cov_cnt)) + 32.0f * static_cast<float>(inj_cnt);
            if (other_healers == 0 && cov_melee) nec += 35.0f;
        }
        if (sp.is_vanguard != 0 && a.blocked_eids.empty() && on_f >= 16.0f && (t >= 25.0f || dp >= 24.0f)) {
            nec -= 35.0f;
        }
        int32_t same_role = 0;
        for (int32_t al = 0; al < num_allies; ++al) {
            if (al != a_u && allies[static_cast<size_t>(al)].deployed && ally_specs[al].is_vanguard == sp.is_vanguard &&
                ally_specs[al].is_pure_heal == sp.is_pure_heal && ally_specs[al].is_ranged == sp.is_ranged) {
                same_role++;
            }
        }
        if (same_role >= 1) nec -= 10.0f * static_cast<float>(std::min(2, same_role));
        float a_pw = unit_power_proxy(a_u);
        float w_pw = unit_power_proxy(w_u);
        if (w_pw > a_pw) nec -= std::min(22.0f, 18.0f * (w_pw - a_pw) / std::max(1.0f, w_pw));
        nec -= std::min(8.0f, on_f * 0.06f);
        return nec;
    }

    float incoming_urgency_score(int32_t w_u) const {
        const CAllySpec& wsp = ally_specs[w_u];
        float urg = (allies[static_cast<size_t>(w_u)].deploy_count == 0) ? 45.0f : 15.0f;
        bool unblocked_urgent = false;
        bool be_live = false;
        for (int32_t li : live_indices) {
            const EnemyState& en = enemies[static_cast<size_t>(li)];
            if (!en.alive || en.invisible) continue;
            const CSpawnSpec& esp = sv->spawns[en.spec_idx];
            if (en.blocked_by < 0 && enemy_remaining_steps(en) <= 6.5f) unblocked_urgent = true;
            if (esp.is_boss != 0 || esp.is_elite != 0) be_live = true;
        }
        if (unblocked_urgent && wsp.is_pure_heal == 0) {
            urg += (allies[static_cast<size_t>(w_u)].deploy_count >= 1) ? 42.0f : 28.0f;
        }
        if (be_live && (wsp.is_fast_redeploy != 0 || wsp.base_atk >= 650.0f)) urg += 32.0f;
        if (wsp.is_pure_heal != 0) {
            for (int32_t al = 0; al < num_allies; ++al) {
                const AllyState& oal = allies[static_cast<size_t>(al)];
                if (!oal.deployed || ally_specs[al].cannot_be_healed != 0) continue;
                if (oal.hp >= oal.max_hp * 0.72f) continue;
                int32_t cell = oal.row * sv->cols + oal.col;
                bool cov_h = false;
                for (int32_t h = 0; h < num_allies; ++h) {
                    if (allies[static_cast<size_t>(h)].deployed && ally_specs[h].is_pure_heal != 0 &&
                        cell >= 0 && cell < sv->grid_size && allies[static_cast<size_t>(h)].base_mask[static_cast<size_t>(cell)]) {
                        cov_h = true;
                        break;
                    }
                }
                if (!cov_h) {
                    urg += 45.0f;
                    break;
                }
            }
        }
        return urg;
    }

    void record_frame(float cur_t) {
        if (!record_frames || !fbuf.frames || frame_count >= fbuf.max_frames) return;
        CFrameHeader fh{};
        fh.time_sec = round1(cur_t);
        fh.dp = round1(dp);
        fh.life_points = life_points;
        fh.killed = killed;
        fh.total_enemies = total_enemies;
        fh.deploy_used = active_deploy_used();
        fh.deploy_limit = char_limit;
        int32_t nw = next_waiting_unit(cur_t);
        fh.next_deploy_uid = nw;
        fh.next_deploy_cost = (nw >= 0) ? static_cast<int32_t>(std::lround(current_deploy_cost(nw))) : 0;
        fh.retreat_count = retreats;

        fh.enemy_offset = frame_enemy_count;
        if (fbuf.enemies) {
            for (const EnemyState& e : enemies) {
                if (!e.alive || e.invisible) continue;
                if (frame_enemy_count >= fbuf.max_enemies) break;
                const CSpawnSpec& sp = sv->spawns[e.spec_idx];
                CFrameEnemy fe{};
                fe.col = round2(e.col);
                fe.row = round2(e.row);
                fe.hp_ratio = round2(std::clamp(e.hp / std::max(1.0f, e.max_hp), 0.0f, 1.0f));
                fe.spec_idx = e.spec_idx;
                fe.is_fly = (e.route_idx >= 0 && e.route_idx < sv->num_routes && sv->routes[e.route_idx].is_fly != 0) ? 1 : 0;
                fe.is_boss = (sp.is_boss != 0) ? 1 : 0;
                fe.is_stealth = (sp.is_stealth != 0) ? 1 : 0;
                fe.is_reviving = (e.revive_invuln > 0.0f) ? 1 : 0;
                fe.is_blocked = (e.blocked_by >= 0) ? 1 : 0;
                fe.is_waiting = (e.wait_left > 0.0f) ? 1 : 0;
                fbuf.enemies[frame_enemy_count++] = fe;
            }
        }
        fh.enemy_len = frame_enemy_count - fh.enemy_offset;

        fh.ally_offset = frame_ally_count;
        if (fbuf.allies) {
            for (int32_t i = 0; i < num_allies; ++i) {
                const AllyState& a = allies[static_cast<size_t>(i)];
                if (!a.deployed) continue;
                if (frame_ally_count >= fbuf.max_allies) break;
                const CAllySpec& sp = ally_specs[i];
                const bool own_active = (a.skill_left > 0.0f || a.infinite_on || a.ammo_left > 0);
                const bool has_sk = (sp.sp_cost > 0.0f || sp.is_ammo_skill != 0 || sp.skill_duration > 0.0f);
                const float sp_r = (has_sk && sp.sp_cost > 0.0f && !own_active)
                    ? round2(std::clamp(a.sp / sp.sp_cost, 0.0f, 1.0f))
                    : 0.0f;
                const bool sp_rdy = has_sk && sp.sp_cost > 0.0f && !own_active && (a.sp >= sp.sp_cost - 1e-6f);
                float sk_r = 0.0f;
                if (a.ammo_left > 0 && sp.ammo_max > 0) {
                    sk_r = round2(std::clamp(static_cast<float>(a.ammo_left) / static_cast<float>(sp.ammo_max), 0.0f, 1.0f));
                } else if (a.skill_left > 0.0f && sp.skill_duration > 0.0f) {
                    sk_r = round2(std::clamp(a.skill_left / sp.skill_duration, 0.0f, 1.0f));
                } else if (a.infinite_on) {
                    sk_r = 1.0f;
                }
                CFrameAlly fa{};
                fa.uid = i;
                fa.col = a.col;
                fa.row = a.row;
                fa.dir = a.dir;
                fa.deploy_order = a.deploy_order;
                fa.hp_ratio = round2(std::clamp(a.hp / std::max(1.0f, a.max_hp), 0.0f, 1.0f));
                fa.barrier_ratio = round2(std::clamp(a.barrier_hp / std::max(1.0f, a.max_hp), 0.0f, 3.0f));
                fa.sp_ratio = sp_r;
                fa.skill_ratio = sk_r;
                fa.shield_stacks = a.shield_stacks;
                fa.ammo_left = a.ammo_left;
                fa.ammo_max = (sp.is_ammo_skill != 0) ? sp.ammo_max : 0;
                fa.skill_active = own_active ? 1 : 0;
                fa.has_skill = has_sk ? 1 : 0;
                fa.sp_ready = sp_rdy ? 1 : 0;
                fa.is_infinite_active = a.infinite_on ? 1 : 0;
                fbuf.allies[frame_ally_count++] = fa;
            }
        }
        fh.ally_len = frame_ally_count - fh.ally_offset;

        fh.cd_offset = frame_cd_count;
        if (fbuf.cds) {
            for (int32_t i = 0; i < num_allies; ++i) {
                const AllyState& a = allies[static_cast<size_t>(i)];
                if (!a.deployed && a.cooldown_left > 1e-6f) {
                    if (frame_cd_count >= fbuf.max_cds) break;
                    fbuf.cds[frame_cd_count++] = CFrameCooldown{i, round1(a.cooldown_left)};
                }
            }
        }
        fh.cd_len = frame_cd_count - fh.cd_offset;

        fh.blast_offset = frame_blast_count;
        if (fbuf.blasts) {
            for (const ActiveBlast& ab : active_blasts) {
                if (ab.exp_t < cur_t - 1e-6f) continue;
                if (frame_blast_count >= fbuf.max_blasts) break;
                CFrameBlast fb{};
                fb.col = ab.col;
                fb.row = ab.row;
                fb.radius = ab.radius;
                fb.actor_idx = ab.actor_idx;
                fb.is_arts = ab.is_arts;
                fbuf.blasts[frame_blast_count++] = fb;
            }
        }
        fh.blast_len = frame_blast_count - fh.blast_offset;

        fbuf.frames[frame_count++] = fh;
    }

    void reset(
        const StageView* in_sv,
        const CStageConfig& in_cfg,
        const CAllySpec* in_ally_specs,
        int32_t in_num_allies,
        const int32_t* in_range_cells,
        int32_t in_num_range_cells,
        const CRangeOffset* in_range_offsets,
        int32_t in_num_range_offsets,
        CSimEvent* in_out_events,
        int32_t in_max_events,
        FrameBuffers in_fbuf,
        bool in_manual_control
    ) {
        sv = in_sv;
        cfg = in_cfg;
        ally_specs = in_ally_specs;
        num_allies = in_num_allies;
        range_cells = in_range_cells;
        num_range_cells = in_num_range_cells;
        range_offsets = in_range_offsets;
        num_range_offsets = in_num_range_offsets;
        out_events = in_out_events;
        max_events = in_max_events;
        event_count = 0;
        fbuf = in_fbuf;
        frame_count = 0;
        frame_enemy_count = 0;
        frame_ally_count = 0;
        frame_cd_count = 0;
        frame_blast_count = 0;

        dt = std::max(1.0f / 60.0f, cfg.dt > 0.0f ? cfg.dt : 0.20f);
        max_lp = std::max(1, cfg.max_lp);
        char_limit = std::max(1, cfg.char_limit);
        life_points = max_lp;
        dp = std::max(0.0f, cfg.initial_dp);
        max_dp = cfg.max_dp;
        dp_rate = cfg.dp_rate;
        t = 0.0f;
        snapshot_interval = (cfg.snapshot_interval > 0.0f) ? cfg.snapshot_interval : 0.60f;
        record_frames = (cfg.record_frames != 0) && (fbuf.frames != nullptr);
        next_snap_t = snapshot_interval;
        manual_control = in_manual_control;

        squad_respawn_mult = 1.0f;
        deploy_counter = 0;
        active_wave_idx = 0;
        wave_start_t = (!sv->wave_metas.empty() && sv->wave_metas[0].valid) ? sv->wave_metas[0].pre_delay : 0.0f;
        wave_spawns_done = false;
        wave_done_at_t = 0.0f;

        next_spawn_idx = 0;
        next_eid = 0;
        killed = 0;
        leaked = 0;
        ally_deaths = 0;
        retreats = 0;
        total_enemies = cfg.total_counted_enemies;
        peak_dp_wait = 0.0f;

        float last_spawn_t = (sv->num_spawns > 0) ? sv->spawns[sv->num_spawns - 1].spawn_time : 30.0f;
        max_t = std::min(480.0f, std::max(120.0f, last_spawn_t + 200.0f));
        if (cfg.max_time > max_t) max_t = cfg.max_time;

        allies.assign(static_cast<size_t>(std::max(0, num_allies)), AllyState{});
        for (int32_t i = 0; i < num_allies; ++i) {
            const CAllySpec& sp = ally_specs[i];
            squad_respawn_mult = std::min(squad_respawn_mult, sp.squad_respawn_mult);
            AllyState& a = allies[static_cast<size_t>(i)];
            a.uid = i;
            a.row = sp.row;
            a.col = sp.col;
            a.dir = sp.dir;
            a.orig_row = sp.row;
            a.orig_col = sp.col;
            a.max_hp = sp.max_hp;
            a.hp = sp.max_hp;
            a.tile_def_mult = sp.tile_def_mult;
            a.tile_regen_hps = sp.tile_regen_hps;
            a.tile_regen_pct = sp.tile_regen_pct_per_sec;
            a.tile_hazard_dps = sp.tile_hazard_dps;
            a.tile_air_mult = sp.tile_air_atk_mult;
            a.tile_aspd_bonus = sp.tile_aspd_bonus;
            a.tile_atk_mult = sp.tile_atk_mult;
            a.tile_volcano_dmg = sp.tile_volcano_dmg;
            a.tile_volcano_cd = sp.tile_volcano_cd;
            a.tile_volcano_timer = (sp.tile_volcano_cd > 0.0f) ? (sp.tile_volcano_cd * 0.5f) : 0.0f;
            a.tile_camo = (sp.tile_camo != 0);
            a.base_mask.assign(static_cast<size_t>(sv->grid_size), 0);
            a.skill_mask.assign(static_cast<size_t>(sv->grid_size), 0);
            if (sp.base_range_offset >= 0 && sp.base_range_len > 0 && sp.base_range_offset + sp.base_range_len <= num_range_cells) {
                for (int32_t k = 0; k < sp.base_range_len; ++k) {
                    int32_t cell = range_cells[sp.base_range_offset + k];
                    if (cell >= 0 && cell < sv->grid_size) a.base_mask[static_cast<size_t>(cell)] = 1;
                }
            } else if (a.row >= 0 && a.row < sv->rows && a.col >= 0 && a.col < sv->cols) {
                a.base_mask[static_cast<size_t>(a.row * sv->cols + a.col)] = 1;
            }
            if (sp.skill_range_offset >= 0 && sp.skill_range_len > 0 && sp.skill_range_offset + sp.skill_range_len <= num_range_cells) {
                for (int32_t k = 0; k < sp.skill_range_len; ++k) {
                    int32_t cell = range_cells[sp.skill_range_offset + k];
                    if (cell >= 0 && cell < sv->grid_size) a.skill_mask[static_cast<size_t>(cell)] = 1;
                }
            } else {
                a.skill_mask = a.base_mask;
            }
        }

        enemies.clear();
        enemies.reserve(static_cast<size_t>(std::max(16, sv->num_spawns + 8)));
        live_indices.clear();
        live_indices.reserve(static_cast<size_t>(std::max(16, sv->num_spawns + 8)));
        eid_to_idx.clear();
        eid_to_idx.reserve(static_cast<size_t>(std::max(16, sv->num_spawns + 16)));
        stealth_grid.assign(static_cast<size_t>(sv->grid_size), 0);
        cov_scratch.assign(static_cast<size_t>(sv->grid_size), 0);
        occ_grid.assign(static_cast<size_t>(sv->grid_size), 0);
        occ_uid.assign(static_cast<size_t>(sv->grid_size), -1);
        g_heat.assign(static_cast<size_t>(sv->grid_size), 0.0f);
        a_heat.assign(static_cast<size_t>(sv->grid_size), 0.0f);
        f_heat.assign(static_cast<size_t>(sv->grid_size), 0.0f);
        target_buf.clear();
        target_buf.reserve(64);
        cur_order.clear();
        cur_order.reserve(static_cast<size_t>(std::max(1, num_allies)));
        active_blasts.clear();

        for (int32_t i = 0; i < num_allies; ++i) {
            if (ally_specs[i].pre_deployed != 0) {
                AllyState& a = allies[static_cast<size_t>(i)];
                const CAllySpec& sp = ally_specs[i];
                a.deployed = true;
                a.last_paid_cost = 0.0f;
                a.deploy_count = 1;
                a.deployed_at_sec = 0.0f;
                a.hp = a.max_hp;
                a.sp = sp.init_sp;
                a.shield_stacks = sp.shield_init_stacks;
                a.barrier_hp = (sp.barrier_on_deploy_ratio > 0.0f) ? (a.max_hp * sp.barrier_on_deploy_ratio) : 0.0f;
                deploy_counter++;
                a.deploy_order = deploy_counter;
                push_event(0.0f, 0, i, a.col, a.row, -1, -1, 1);  // extra=1 => pre-deployed
            }
        }

        if (record_frames) {
            record_frame(0.0f);
        }
    }

    bool rl_deploy(int32_t u) {
        if (u < 0 || u >= num_allies) return false;
        AllyState& a = allies[static_cast<size_t>(u)];
        const CAllySpec& sp = ally_specs[u];
        if (a.deployed || a.permanently_retired || a.cooldown_left > 0.0f) return false;
        if (sp.excluded != 0) return false;
        if (sp.unlock_at_sec > 0.0f && t < sp.unlock_at_sec - 1e-6f) return false;
        if (sp.uses_deploy_limit != 0 && active_deploy_used() >= char_limit) return false;
        float req_cost = current_deploy_cost(u);
        if (dp < req_cost) return false;
        for (int32_t i = 0; i < num_allies; ++i) {
            const AllyState& o = allies[static_cast<size_t>(i)];
            if (o.deployed && o.row == a.row && o.col == a.col) return false;
        }
        int32_t cell = (a.row >= 0 && a.row < sv->rows && a.col >= 0 && a.col < sv->cols) ? (a.row * sv->cols + a.col) : -1;
        if (cell < 0 || (sv->tile_forbid && sv->tile_forbid[cell])) return false;

        dp -= req_cost;
        a.deployed = true;
        a.last_paid_cost = req_cost;
        a.deploy_count++;
        a.deployed_at_sec = t;
        a.has_cast_skill = false;
        a.hp = a.max_hp;
        a.sp = sp.init_sp;
        a.skill_left = 0.0f;
        a.ammo_left = 0;
        a.infinite_on = false;
        a.shield_stacks = sp.shield_init_stacks;
        a.shield_timer = sp.shield_interval;
        a.barrier_hp = (sp.barrier_on_deploy_ratio > 0.0f) ? (a.max_hp * sp.barrier_on_deploy_ratio) : 0.0f;
        a.def_debuff_pct = 0.0f;
        a.def_debuff_left = 0.0f;
        a.def_debuff_flat = 0.0f;
        a.def_debuff_flat_left = 0.0f;
        a.atk_cd = 0.0f;
        a.was_engaging = false;
        a.blocked_eids.clear();
        deploy_counter++;
        a.deploy_order = deploy_counter;
        push_event(t, (a.deploy_count > 1) ? 1 : 0, u, a.col, a.row);
        return true;
    }

    bool rl_cast_skill(int32_t u) {
        if (u < 0 || u >= num_allies) return false;
        AllyState& a = allies[static_cast<size_t>(u)];
        const CAllySpec& sp = ally_specs[u];
        if (!a.deployed) return false;
        if (a.skill_left > 0.0f || a.infinite_on || a.ammo_left > 0) return false;
        if (sp.sp_cost <= 0.0f || a.sp < sp.sp_cost || sp.is_power_strike != 0) return false;

        a.sp = (sp.max_charges > 1) ? std::max(0.0f, a.sp - sp.sp_cost) : 0.0f;
        a.has_cast_skill = true;
        if (sp.skill_cast_heal_ratio > 0.0f) {
            a.hp = std::min(a.max_hp, a.hp + a.max_hp * sp.skill_cast_heal_ratio);
        }
        if (sp.skill_cast_barrier_ratio > 0.0f) {
            float cap_b = a.max_hp * std::max({sp.barrier_max_ratio, sp.skill_cast_barrier_ratio, 3.0f});
            a.barrier_hp = std::min(cap_b, a.barrier_hp + a.max_hp * sp.skill_cast_barrier_ratio);
        }
        if (sp.is_ammo_skill != 0 && sp.ammo_max > 0) {
            a.ammo_left = sp.ammo_max;
        } else if (sp.is_infinite != 0) {
            a.infinite_on = true;
        } else if (sp.skill_duration > 0.0f) {
            a.skill_left = sp.skill_duration;
        } else if (sp.skill_dp_gain > 0.0f) {
            dp = std::min(max_dp, dp + sp.skill_dp_gain);
        }
        return true;
    }

    bool rl_retreat(int32_t u) {
        if (u < 0 || u >= num_allies) return false;
        if (!allies[static_cast<size_t>(u)].deployed || ally_specs[u].pre_deployed != 0) return false;
        dismiss_unit(u, true, t);
        return true;
    }

    bool is_done() const {
        if (life_points <= 0 || t > max_t) return true;
        if (next_spawn_idx >= sv->num_spawns) {
            for (const auto& en : enemies) {
                if (en.alive) return false;
            }
            return true;
        }
        return false;
    }

    void step_tick() {
        const int32_t rows = sv->rows;
        const int32_t cols = sv->cols;
        const int32_t grid_size = sv->grid_size;

        // 1) DP regen & cooldown ticks
        dp = std::min(max_dp, dp + dp_rate * dt);
        for (int32_t i = 0; i < num_allies; ++i) {
            AllyState& a = allies[static_cast<size_t>(i)];
            if (!a.deployed && a.cooldown_left > 0.0f) {
                a.cooldown_left = std::max(0.0f, a.cooldown_left - dt);
                if (a.cooldown_left <= 1e-6f) a.cooldown_left = 0.0f;
            }
        }

        // 2) Spawn scheduled enemies (dynamic multi-wave gating when stage has >= 2 waves)
        if (sv->use_dynamic_waves) {
            if (!wave_spawns_done) {
                if (next_spawn_idx >= sv->num_spawns || sv->spawns[next_spawn_idx].wave_idx > active_wave_idx) {
                    wave_spawns_done = true;
                    wave_done_at_t = t;
                }
            }
            if (wave_spawns_done && next_spawn_idx < sv->num_spawns) {
                WaveMeta cur_ws{};
                if (active_wave_idx >= 0 && active_wave_idx <= sv->max_w && sv->wave_metas[static_cast<size_t>(active_wave_idx)].valid) {
                    cur_ws = sv->wave_metas[static_cast<size_t>(active_wave_idx)];
                }
                bool wave_alive = false;
                for (const auto& en : enemies) {
                    if (en.alive && !en.is_spawned_child && en.wave_idx <= active_wave_idx) {
                        wave_alive = true;
                        break;
                    }
                }
                bool wait_expired = (cur_ws.max_wait >= 0.0f) && ((t - wave_done_at_t) >= cur_ws.max_wait - 1e-6f);
                if (!wave_alive || wait_expired) {
                    int32_t next_w = sv->spawns[next_spawn_idx].wave_idx;
                    WaveMeta nxt_ws{};
                    if (next_w >= 0 && next_w <= sv->max_w && sv->wave_metas[static_cast<size_t>(next_w)].valid) {
                        nxt_ws = sv->wave_metas[static_cast<size_t>(next_w)];
                    }
                    active_wave_idx = next_w;
                    wave_start_t = t + cur_ws.post_delay + nxt_ws.pre_delay;
                    wave_spawns_done = false;
                    float rem_rel = 0.0f;
                    for (int32_t si = next_spawn_idx; si < sv->num_spawns; ++si) {
                        if (sv->spawns[si].wave_idx == active_wave_idx) {
                            rem_rel = std::max(rem_rel, sv->spawns[si].rel_spawn_time);
                        }
                    }
                    max_t = std::max(max_t, std::min(900.0f, wave_start_t + rem_rel + 120.0f));
                }
            }
            while (next_spawn_idx < sv->num_spawns) {
                const CSpawnSpec& sp = sv->spawns[next_spawn_idx];
                if (sp.wave_idx > active_wave_idx) break;
                if (wave_start_t + sp.rel_spawn_time > t + 1e-6f) break;
                int32_t sp_i = next_spawn_idx++;
                if (sp.route_idx < 0 || sp.route_idx >= sv->num_routes || sv->routes[sp.route_idx].length <= 0) continue;
                const CRouteStep& s0 = sv->route_steps[sv->routes[sp.route_idx].offset];
                spawn_enemy(sp_i, s0.col, s0.row, 0, sp.wave_idx, s0.wait_sec, s0.wait_until_play_time, false);
                if (sp.is_boss != 0) {
                    push_event(t, 5, sp_i, static_cast<int32_t>(s0.col), static_cast<int32_t>(s0.row));
                }
            }
        } else {
            while (next_spawn_idx < sv->num_spawns && sv->spawns[next_spawn_idx].spawn_time <= t + 1e-6f) {
                const CSpawnSpec& sp = sv->spawns[next_spawn_idx];
                int32_t sp_i = next_spawn_idx++;
                if (sp.route_idx < 0 || sp.route_idx >= sv->num_routes || sv->routes[sp.route_idx].length <= 0) continue;
                const CRouteStep& s0 = sv->route_steps[sv->routes[sp.route_idx].offset];
                spawn_enemy(sp_i, s0.col, s0.row, 0, sp.wave_idx, s0.wait_sec, s0.wait_until_play_time, false);
                if (sp.is_boss != 0) {
                    push_event(t, 5, sp_i, static_cast<int32_t>(s0.col), static_cast<int32_t>(s0.row));
                }
            }
        }

        live_indices.clear();
        for (int32_t ei = 0; ei < static_cast<int32_t>(enemies.size()); ++ei) {
            if (enemies[static_cast<size_t>(ei)].alive) live_indices.push_back(ei);
        }

        if (!manual_control) {
            // 2.5) Tactical Retreats
            for (int32_t u = 0; u < num_allies; ++u) {
                const AllyState& a = allies[static_cast<size_t>(u)];
                const CAllySpec& sp = ally_specs[u];
                if (!a.deployed || sp.retreat_policy == 1) continue;
                const float on_field_a = t - a.deployed_at_sec;
                prune_blocked_eids(u);
                const bool auto_helldrop = (sp.retreat_policy == 0 && sp.is_fast_redeploy != 0 && sp.dp_on_hit <= 0.0f);
                if ((sp.retreat_policy == 3 || auto_helldrop) && a.has_cast_skill) {
                    if (a.skill_left <= 0.0f && a.ammo_left <= 0 && !a.infinite_on && on_field_a >= 3.0f) {
                        if (a.blocked_eids.empty() || on_field_a >= std::max(8.0f, sp.skill_duration + 2.0f)) {
                            finish_tactical_retreat(u, false);
                            continue;
                        }
                    }
                }
                if (on_field_a >= 4.0f && a.blocked_eids.empty()) {
                    if (sp.has_redeploy_target != 0 && !a.relocated_once && is_unit_lane_finished(u, t)) {
                        finish_tactical_retreat(u, false);
                        continue;
                    }
                    if (sp.retreat_policy == 4 && is_unit_lane_finished(u, t)) {
                        finish_tactical_retreat(u, true);
                        continue;
                    }
                }
                if ((sp.retreat_policy == 0 || sp.retreat_policy == 2) && sp.is_vanguard != 0 &&
                    a.hp < a.max_hp * 0.28f && !a.blocked_eids.empty() && on_field_a >= 6.0f) {
                    bool covered_by_healer = false;
                    const int32_t ucell = a.row * cols + a.col;
                    if (ucell >= 0 && ucell < grid_size) {
                        for (int32_t h = 0; h < num_allies; ++h) {
                            if (allies[static_cast<size_t>(h)].deployed && ally_specs[h].is_pure_heal != 0 && allies[static_cast<size_t>(h)].base_mask[static_cast<size_t>(ucell)]) {
                                covered_by_healer = true;
                                break;
                            }
                        }
                    }
                    if (!covered_by_healer) {
                        bool safe_handoff = true;
                        for (int32_t beid : a.blocked_eids) {
                            int32_t bidx = (beid >= 0 && beid < static_cast<int32_t>(eid_to_idx.size())) ? eid_to_idx[static_cast<size_t>(beid)] : -1;
                            if (bidx < 0 || !enemies[static_cast<size_t>(bidx)].alive) continue;
                            const EnemyState& ben = enemies[static_cast<size_t>(bidx)];
                            if (ben.route_idx < 0 || ben.route_idx >= sv->num_routes) continue;
                            const CRouteMeta& rm = sv->routes[ben.route_idx];
                            bool has_rear = false;
                            for (int32_t al = 0; al < num_allies; ++al) {
                                if (al == u || !allies[static_cast<size_t>(al)].deployed || ally_specs[al].is_ranged != 0) continue;
                                prune_blocked_eids(al);
                                if (static_cast<int32_t>(allies[static_cast<size_t>(al)].blocked_eids.size()) >= ally_specs[al].block_cnt) continue;
                                for (int32_t s_i = ben.step_idx + 1; s_i < rm.length; ++s_i) {
                                    int32_t sr = static_cast<int32_t>(std::lround(sv->route_steps[rm.offset + s_i].row));
                                    int32_t sc = static_cast<int32_t>(std::lround(sv->route_steps[rm.offset + s_i].col));
                                    if (sr == allies[static_cast<size_t>(al)].row && sc == allies[static_cast<size_t>(al)].col) {
                                        has_rear = true;
                                        break;
                                    }
                                }
                                if (has_rear) break;
                            }
                            if (!has_rear) {
                                safe_handoff = false;
                                break;
                            }
                        }
                        if (safe_handoff) {
                            finish_tactical_retreat(u, sp.has_redeploy_target == 0);
                            continue;
                        }
                    }
                }
            }

            // (D) Deploy-Cap & DP-Funding Swap-out Retreat
            for (int32_t ret_iter = 0; ret_iter < num_allies; ++ret_iter) {
                int32_t waiting_op = next_waiting_unit(t);
                if (waiting_op < 0) break;
                bool need_slot = (ally_specs[waiting_op].uses_deploy_limit != 0) && (active_deploy_used() >= char_limit);
                float w_cost = current_deploy_cost(waiting_op);
                bool need_dp = (dp < w_cost);
                if (!need_slot && !need_dp) break;

                float inc_urg = need_slot ? incoming_urgency_score(waiting_op) : 0.0f;
                bool has_cand = false;
                int32_t best_prio = 99;
                float best_sec = 0.0f;
                int32_t best_u = -1;
                bool best_retire = false;

                for (int32_t a_u = 0; a_u < num_allies; ++a_u) {
                    const AllyState& a = allies[static_cast<size_t>(a_u)];
                    const CAllySpec& sp = ally_specs[a_u];
                    if (!a.deployed || sp.retreat_policy == 1 || sp.pre_deployed != 0) continue;
                    float on_field = t - a.deployed_at_sec;
                    prune_blocked_eids(a_u);
                    bool lane_done = (on_field >= 4.0f) && a.blocked_eids.empty() && is_unit_lane_finished(a_u, t);
                    int32_t prio = -1;
                    float sec_val = 0.0f;
                    bool retire_flag = false;

                    if (lane_done) {
                        prio = 0;
                        sec_val = -retreat_refund_dp(a_u);
                        retire_flag = true;
                    } else if (sp.retreat_policy == 2 && on_field >= 10.0f) {
                        if (need_slot || (a.blocked_eids.empty() && (dp + retreat_refund_dp(a_u) >= w_cost || retreat_refund_dp(a_u) >= 5.0f))) {
                            prio = 1;
                            sec_val = a.deployed_at_sec;
                            retire_flag = false;
                        }
                    } else if (need_slot && on_field >= 8.0f && (dp + retreat_refund_dp(a_u) >= w_cost)) {
                        float nec_sc = deployed_necessity_score(a_u, waiting_op);
                        if (inc_urg > nec_sc + 18.0f) {
                            prio = 2;
                            sec_val = nec_sc;
                            retire_flag = false;
                        }
                    } else if (need_dp && sp.retreat_policy == 0 && sp.retreat_refund_ratio >= 0.95f &&
                               on_field >= 10.0f && a.blocked_eids.empty() && (dp + retreat_refund_dp(a_u) >= w_cost) &&
                               ally_specs[waiting_op].block_cnt >= sp.block_cnt) {
                        bool near_threat = false;
                        for (int32_t li : live_indices) {
                            const EnemyState& en = enemies[static_cast<size_t>(li)];
                            if (en.alive && !en.invisible && std::hypot(en.col - static_cast<float>(a.col), en.row - static_cast<float>(a.row)) <= 2.2f) {
                                near_threat = true;
                                break;
                            }
                        }
                        if (!near_threat) {
                            prio = 3;
                            sec_val = a.deployed_at_sec;
                            retire_flag = false;
                        }
                    }

                    if (prio >= 0) {
                        if (!has_cand || prio < best_prio || (prio == best_prio && sec_val < best_sec)) {
                            has_cand = true;
                            best_prio = prio;
                            best_sec = sec_val;
                            best_u = a_u;
                            best_retire = retire_flag;
                        }
                    }
                }
                if (!has_cand) break;
                finish_tactical_retreat(best_u, best_retire);
            }

            // 3) Deployment Loop
            bool any_injured = false;
            for (int32_t i = 0; i < num_allies; ++i) {
                const AllyState& a = allies[static_cast<size_t>(i)];
                if (a.deployed && a.hp < a.max_hp * 0.72f) {
                    any_injured = true;
                    break;
                }
            }
            cur_order.clear();
            if (cfg.respect_input_order != 0 || !any_injured) {
                for (int32_t i = 0; i < num_allies; ++i) cur_order.push_back(i);
            } else {
                for (int32_t i = 0; i < num_allies; ++i) {
                    if (ally_specs[i].is_pure_heal != 0) cur_order.push_back(i);
                }
                for (int32_t i = 0; i < num_allies; ++i) {
                    if (ally_specs[i].is_pure_heal == 0) cur_order.push_back(i);
                }
            }

            std::fill(occ_grid.begin(), occ_grid.end(), 0);
            std::fill(occ_uid.begin(), occ_uid.end(), -1);
            for (int32_t i = 0; i < num_allies; ++i) {
                const AllyState& a = allies[static_cast<size_t>(i)];
                if (a.deployed && a.row >= 0 && a.row < rows && a.col >= 0 && a.col < cols) {
                    size_t c = static_cast<size_t>(a.row * cols + a.col);
                    occ_grid[c] = 1;
                    occ_uid[c] = i;
                }
            }

            for (int32_t u : cur_order) {
                AllyState& a = allies[static_cast<size_t>(u)];
                const CAllySpec& sp = ally_specs[u];
                if (a.deployed || a.permanently_retired || a.cooldown_left > 0.0f) continue;
                if (sp.unlock_at_sec > 0.0f && t < sp.unlock_at_sec - 1e-6f) continue;
                if (sp.excluded != 0) continue;
                if (sp.uses_deploy_limit != 0 && active_deploy_used() >= char_limit) break;
                float req_cost = current_deploy_cost(u);
                if (dp < req_cost) break;

                int32_t prev_r = a.row;
                int32_t prev_c = a.col;
                int32_t prev_cell = (prev_r >= 0 && prev_r < rows && prev_c >= 0 && prev_c < cols) ? (prev_r * cols + prev_c) : -1;
                bool prev_forbid = (prev_cell >= 0 && sv->tile_forbid && sv->tile_forbid[prev_cell] != 0);
                bool prev_occ = (prev_cell >= 0 && occ_grid[static_cast<size_t>(prev_cell)] != 0);
                bool explicit_planned_ok = (sp.has_redeploy_target != 0 && a.relocated_once && a.deploy_count == 1 && !prev_occ && !prev_forbid);

                if (a.deploy_count == 0 && prev_forbid) continue;

                bool need_dyn_tile = (sp.pre_deployed == 0 && !explicit_planned_ok && (a.deploy_count >= 1 || prev_occ));
                if (need_dyn_tile) {
                    int32_t dr = 0, dc = 0, dd = 0;
                    if (!select_dynamic_redeploy_tile(u, t, dr, dc, dd)) continue;
                    if (dr != a.row || dc != a.col || dd != a.dir) {
                        relocate_ally_to(u, dr, dc, dd, false);
                        if (dr != prev_r || dc != prev_c) a.relocated_once = true;
                    }
                } else if (prev_forbid) {
                    continue;
                } else if (prev_cell >= 0 && occ_grid[static_cast<size_t>(prev_cell)] != 0) {
                    continue;
                }

                dp -= req_cost;
                a.deployed = true;
                if (a.row >= 0 && a.row < rows && a.col >= 0 && a.col < cols) {
                    size_t cell = static_cast<size_t>(a.row * cols + a.col);
                    occ_grid[cell] = 1;
                    occ_uid[cell] = u;
                }
                a.last_paid_cost = req_cost;
                a.deploy_count++;
                a.deployed_at_sec = t;
                a.has_cast_skill = false;
                a.hp = a.max_hp;
                a.sp = sp.init_sp;
                a.skill_left = 0.0f;
                a.ammo_left = 0;
                a.infinite_on = false;
                a.shield_stacks = sp.shield_init_stacks;
                a.shield_timer = sp.shield_interval;
                a.barrier_hp = (sp.barrier_on_deploy_ratio > 0.0f) ? (a.max_hp * sp.barrier_on_deploy_ratio) : 0.0f;
                a.def_debuff_pct = 0.0f;
                a.def_debuff_left = 0.0f;
                a.def_debuff_flat = 0.0f;
                a.def_debuff_flat_left = 0.0f;
                a.atk_cd = 0.0f;
                a.was_engaging = false;
                a.blocked_eids.clear();
                deploy_counter++;
                a.deploy_order = deploy_counter;
                if (t > peak_dp_wait && a.deploy_count == 1) peak_dp_wait = t;
                if (a.deploy_count > 1) {
                    int32_t moved = (prev_r != a.row || prev_c != a.col || (a.relocated_once && (a.orig_row != a.row || a.orig_col != a.col))) ? 1 : 0;
                    int32_t pr_ev = (prev_r != a.row || prev_c != a.col) ? prev_r : a.orig_row;
                    int32_t pc_ev = (prev_r != a.row || prev_c != a.col) ? prev_c : a.orig_col;
                    push_event(t, 1, u, a.col, a.row, pc_ev, pr_ev, moved);
                } else {
                    push_event(t, 0, u, a.col, a.row, -1, -1, 0);
                }
            }
        }

        // 4) Ally tile effects, shields, SP & skill activation
        std::fill(stealth_grid.begin(), stealth_grid.end(), 0);
        float global_aura_hps = 0.0f;
        float max_sp_aura = 0.0f;
        for (int32_t i = 0; i < num_allies; ++i) {
            const AllyState& a = allies[static_cast<size_t>(i)];
            if (!a.deployed) continue;
            const CAllySpec& sp = ally_specs[i];
            if (sp.global_regen_hps > 0.0f) global_aura_hps += sp.global_regen_hps;
            if (sp.sp_aura_bonus > max_sp_aura) max_sp_aura = sp.sp_aura_bonus;
            if (sp.reveals_stealth != 0) {
                for (int32_t dr = -1; dr <= 1; ++dr) {
                    for (int32_t dc = -1; dc <= 1; ++dc) {
                        int32_t rr = a.row + dr, cc = a.col + dc;
                        if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) stealth_grid[static_cast<size_t>(rr * cols + cc)] = 1;
                    }
                }
                for (int32_t c = 0; c < grid_size; ++c) {
                    size_t cz = static_cast<size_t>(c);
                    if (a.base_mask[cz]) stealth_grid[cz] = 1;
                }
            }
        }

        for (int32_t i = 0; i < num_allies; ++i) {
            AllyState& a = allies[static_cast<size_t>(i)];
            if (!a.deployed) continue;
            const CAllySpec& sp = ally_specs[i];

            if (a.def_debuff_left > 0.0f) {
                a.def_debuff_left = std::max(0.0f, a.def_debuff_left - dt);
                if (a.def_debuff_left <= 0.0f) a.def_debuff_pct = 0.0f;
            }
            if (a.def_debuff_flat_left > 0.0f) {
                a.def_debuff_flat_left = std::max(0.0f, a.def_debuff_flat_left - dt);
                if (a.def_debuff_flat_left <= 0.0f) a.def_debuff_flat = 0.0f;
            }
            if (sp.shield_interval > 0.0f && a.shield_stacks < sp.shield_max_stacks) {
                a.shield_timer -= dt;
                if (a.shield_timer <= 1e-6f) {
                    a.shield_stacks = std::min(sp.shield_max_stacks, a.shield_stacks + 1);
                    a.shield_timer = sp.shield_interval;
                }
            }

            const bool sk_on_now = (a.skill_left > 0.0f || a.infinite_on || a.ammo_left > 0);
            prune_blocked_eids(i);
            float unblk_hps = a.blocked_eids.empty() ? sp.unblocked_regen_hps : 0.0f;
            float sk_hps = sk_on_now ? sp.skill_regen_hps : 0.0f;
            float tile_pct_hps = (a.tile_regen_pct > 0.0f) ? (a.max_hp * a.tile_regen_pct) : 0.0f;
            float total_hps = a.tile_regen_hps + tile_pct_hps + sp.self_hps + unblk_hps + global_aura_hps + sk_hps;
            if (total_hps > 0.0f) a.hp = std::min(a.max_hp, a.hp + total_hps * dt);
            if (a.tile_hazard_dps > 0.0f) a.hp -= a.tile_hazard_dps * dt;
            if (cfg.global_periodic_true_dps > 0.0f) a.hp -= cfg.global_periodic_true_dps * dt;
            if (a.tile_volcano_dmg > 0.0f && a.tile_volcano_cd > 0.0f) {
                a.tile_volcano_timer -= dt;
                if (a.tile_volcano_timer <= 1e-6f) {
                    a.tile_volcano_timer = a.tile_volcano_cd;
                    apply_damage_to_ally(i, a.tile_volcano_dmg, 2, 0.0f, 0.0f, false);
                }
            }

            if (a.skill_left > 0.0f) {
                a.skill_left = std::max(0.0f, a.skill_left - dt);
                if (sp.skill_dp_gain > 0.0f && sp.skill_duration > 0.0f) {
                    dp = std::min(max_dp, dp + (sp.skill_dp_gain / sp.skill_duration) * dt);
                }
            } else if (a.ammo_left > 0) {
                // Ammo stays loaded
            } else if (!a.infinite_on && sp.sp_cost > 0.0f) {
                const float sp_cap = sp.sp_cost * static_cast<float>(std::max(1, sp.max_charges));
                if (sp.sp_mode == 0) {
                    a.sp = std::min(sp_cap, a.sp + dt * (1.0f + max_sp_aura));
                }
                if (!manual_control && a.sp >= sp.sp_cost) {
                    bool should_cast = false;
                    const int32_t timing = sp.skill_timing;
                    if (sp.skill_dp_gain > 0.0f || sp.is_infinite != 0) {
                        should_cast = true;
                    } else if (sp.skill_type == 1 && sp.is_power_strike == 0 && sp.is_pure_heal == 0 && sp.is_hybrid_heal == 0) {
                        should_cast = true;
                    } else if (sp.is_pure_heal != 0 || (sp.is_hybrid_heal != 0 && sp.skill_dmg_type == 3)) {
                        int32_t heal_cnt = 0;
                        bool any_lt85 = false;
                        bool crit_low = false;
                        int32_t inj78 = 0;
                        bool heavy_under_fire = false;
                        const float crit_thr = (timing == 2 || timing == 3) ? 0.55f : 0.62f;
                        for (int32_t al = 0; al < num_allies; ++al) {
                            const AllyState& oal = allies[static_cast<size_t>(al)];
                            if (!oal.deployed || ally_specs[al].cannot_be_healed != 0) continue;
                            int32_t cell = oal.row * cols + oal.col;
                            if (cell < 0 || cell >= grid_size || !a.skill_mask[static_cast<size_t>(cell)]) continue;
                            heal_cnt++;
                            float hpr = oal.hp / std::max(1.0f, oal.max_hp);
                            if (hpr < 0.85f) any_lt85 = true;
                            if (hpr < crit_thr) crit_low = true;
                            if (hpr < 0.78f) inj78++;
                            if (hpr < 0.84f) {
                                prune_blocked_eids(al);
                                for (int32_t beid : allies[static_cast<size_t>(al)].blocked_eids) {
                                    int32_t bidx = (beid >= 0 && beid < static_cast<int32_t>(eid_to_idx.size())) ? eid_to_idx[static_cast<size_t>(beid)] : -1;
                                    if (bidx >= 0) {
                                        const CSpawnSpec& bsp = sv->spawns[enemies[static_cast<size_t>(bidx)].spec_idx];
                                        float d_est = calc_damage(bsp.atk, (bsp.dmg_type == 1) ? 1 : 0, ally_eff_def(al), ally_specs[al].res);
                                        if (d_est >= oal.max_hp * 0.18f) heavy_under_fire = true;
                                    }
                                }
                            }
                        }
                        if (heal_cnt > 0) {
                            if (timing == 1) should_cast = any_lt85;
                            else if (crit_low || inj78 >= 2 || heavy_under_fire) should_cast = true;
                            else if (timing == 0 && any_lt85) should_cast = !high_threat_approaching(i, t, 14.0f);
                        }
                    } else if (sp.is_power_strike == 0) {
                        int32_t in_cnt = 0;
                        bool high_in = false;
                        bool urgent_in = false;
                        bool danger_in = false;
                        for (int32_t li : live_indices) {
                            const EnemyState& en = enemies[static_cast<size_t>(li)];
                            if (!en.alive || en.invisible || en.revive_invuln > 0.0f) continue;
                            const CSpawnSpec& esp = sv->spawns[en.spec_idx];
                            if (sp.can_hit_air == 0 && esp.is_aerial != 0) continue;
                            if (!enemy_in_ally_mask(en, i, a.skill_mask)) continue;
                            in_cnt++;
                            if (is_high_threat_spec(esp, i)) high_in = true;
                            if (enemy_remaining_steps(en) <= 3.0f) urgent_in = true;
                            if (sv->tile_threat) {
                                int32_t tr = static_cast<int32_t>(std::lround(en.row));
                                int32_t tc = static_cast<int32_t>(std::lround(en.col));
                                if (tr >= 0 && tr < rows && tc >= 0 && tc < cols && sv->tile_threat[tr * cols + tc] >= 0.65f) {
                                    danger_in = true;
                                }
                            }
                        }
                        if (in_cnt > 0) {
                            const bool is_def_skill = (sp.is_ranged == 0) && (sp.skill_defense > sp.defense * 1.15f || sp.skill_dmg_reduction > 0.0f) && (sp.skill_atk <= sp.base_atk * 1.15f);
                            if (timing == 1) {
                                should_cast = true;
                            } else if (is_def_skill) {
                                bool blk_heavy = false;
                                for (int32_t beid : a.blocked_eids) {
                                    int32_t bidx = (beid >= 0 && beid < static_cast<int32_t>(eid_to_idx.size())) ? eid_to_idx[static_cast<size_t>(beid)] : -1;
                                    if (bidx >= 0) {
                                        const CSpawnSpec& bsp = sv->spawns[enemies[static_cast<size_t>(bidx)].spec_idx];
                                        float d_est = calc_damage(bsp.atk, (bsp.dmg_type == 1) ? 1 : 0, ally_eff_def(i), sp.res);
                                        if (d_est >= a.max_hp * 0.14f) blk_heavy = true;
                                    }
                                }
                                if (timing == 3) should_cast = (a.hp < a.max_hp * 0.60f || blk_heavy || a.blocked_eids.size() >= 2);
                                else if (timing == 2) should_cast = (high_in || a.hp < a.max_hp * 0.55f || a.blocked_eids.size() >= 2);
                                else should_cast = (a.hp < a.max_hp * 0.65f || blk_heavy || high_in || a.blocked_eids.size() >= 2 || !high_threat_approaching(i, t, 14.0f));
                            } else {
                                bool multi_in = (in_cnt >= 2);
                                bool end_cleanup = (next_spawn_idx >= sv->num_spawns && static_cast<int32_t>(live_indices.size()) <= in_cnt);
                                if (timing == 2) {
                                    should_cast = high_in || urgent_in || multi_in || danger_in || end_cleanup;
                                } else if (timing == 3) {
                                    bool ally_low = false;
                                    for (int32_t al = 0; al < num_allies; ++al) {
                                        const AllyState& oal = allies[static_cast<size_t>(al)];
                                        if (!oal.deployed) continue;
                                        int32_t cell = oal.row * cols + oal.col;
                                        if (cell >= 0 && cell < grid_size && a.skill_mask[static_cast<size_t>(cell)] && oal.hp < oal.max_hp * 0.55f) {
                                            ally_low = true;
                                            break;
                                        }
                                    }
                                    should_cast = high_in || urgent_in || ally_low || end_cleanup;
                                } else {
                                    should_cast = high_in || danger_in || urgent_in || multi_in || !high_threat_approaching(i, t, 12.0f);
                                }
                            }
                        }
                    }

                    if (should_cast) {
                        a.sp = (sp.max_charges > 1) ? std::max(0.0f, a.sp - sp.sp_cost) : 0.0f;
                        a.has_cast_skill = true;
                        if (sp.skill_cast_heal_ratio > 0.0f) {
                            a.hp = std::min(a.max_hp, a.hp + a.max_hp * sp.skill_cast_heal_ratio);
                        }
                        if (sp.skill_cast_barrier_ratio > 0.0f) {
                            float cap_b = a.max_hp * std::max({sp.barrier_max_ratio, sp.skill_cast_barrier_ratio, 3.0f});
                            a.barrier_hp = std::min(cap_b, a.barrier_hp + a.max_hp * sp.skill_cast_barrier_ratio);
                        }
                        if (sp.is_ammo_skill != 0 && sp.ammo_max > 0) {
                            a.ammo_left = sp.ammo_max;
                        } else if (sp.is_infinite != 0) {
                            a.infinite_on = true;
                        } else if (sp.skill_duration > 0.0f) {
                            a.skill_left = sp.skill_duration;
                        } else if (sp.skill_dp_gain > 0.0f) {
                            dp = std::min(max_dp, dp + sp.skill_dp_gain);
                        }
                    }
                }
            }
        }

        // 5) Enemy movement, debuffs, revive timers, regen, aura, blocking & leak
        for (int32_t li : live_indices) {
            EnemyState& e = enemies[static_cast<size_t>(li)];
            const CSpawnSpec& sp = sv->spawns[e.spec_idx];
            if (e.slow_left > 0.0f) e.slow_left = std::max(0.0f, e.slow_left - dt);
            if (e.sluggish_left > 0.0f) e.sluggish_left = std::max(0.0f, e.sluggish_left - dt);
            if (e.shred_left > 0.0f) {
                e.shred_left = std::max(0.0f, e.shred_left - dt);
                if (e.shred_left <= 0.0f) {
                    e.def_shred_flat = 0.0f;
                    e.def_shred_pct = 0.0f;
                    e.res_shred_flat = 0.0f;
                    e.res_shred_pct = 0.0f;
                }
            }
            if (e.revive_invuln > 0.0f) {
                e.revive_invuln = std::max(0.0f, e.revive_invuln - dt);
                if (sp.aura_active_during_revive != 0 && sp.aura_dps > 0.0f && sp.aura_radius > 0.0f) {
                    float a_rad = sp.aura_radius + 0.25f;
                    int32_t a_dt = (sp.dmg_type == 2) ? 2 : 1;
                    for (int32_t u = 0; u < num_allies; ++u) {
                        const AllyState& oal = allies[static_cast<size_t>(u)];
                        if (oal.deployed && std::hypot(static_cast<float>(oal.col) - e.col, static_cast<float>(oal.row) - e.row) <= a_rad) {
                            apply_damage_to_ally(u, sp.aura_dps * dt, a_dt, 0.0f, 0.0f, true);
                        }
                    }
                }
                if (e.revive_invuln_total > 0.0f) {
                    float prog = 1.0f - (e.revive_invuln / e.revive_invuln_total);
                    e.hp = std::clamp(e.max_hp * prog, 1.0f, e.max_hp);
                }
                if (e.revive_invuln <= 0.0f) e.hp = e.max_hp;
                continue;
            }

            if (sp.hp_regen > 0.0f && e.hp < e.max_hp) {
                e.hp = std::min(e.max_hp, e.hp + sp.hp_regen * dt);
            }
            bool aura_active = (sp.aura_dps > 0.0f && sp.aura_radius > 0.0f && !e.invisible &&
                                (sp.has_revive == 0 || e.revived_once || sp.phase1_def_bonus <= 0.0f));
            if (aura_active) {
                float a_rad = sp.aura_radius + 0.25f;
                int32_t a_dt = (sp.dmg_type == 2) ? 2 : 1;
                for (int32_t u = 0; u < num_allies; ++u) {
                    const AllyState& oal = allies[static_cast<size_t>(u)];
                    if (oal.deployed && std::hypot(static_cast<float>(oal.col) - e.col, static_cast<float>(oal.row) - e.row) <= a_rad) {
                        apply_damage_to_ally(u, sp.aura_dps * dt, a_dt, 0.0f, 0.0f, true);
                    }
                }
            }
            if (e.blocked_by >= 0 && !allies[static_cast<size_t>(e.blocked_by)].deployed) e.blocked_by = -1;
            if (e.blocked_by >= 0) continue;

            if (try_block_along_segment(e, e.col, e.row, e.col, e.row)) continue;

            if (e.firing_halt_left > 0.0f) {
                e.firing_halt_left = std::max(0.0f, e.firing_halt_left - dt);
                continue;
            }
            if (e.wait_until_play_time > 0.0f) {
                if (t < e.wait_until_play_time - 1e-6f) continue;
                e.wait_until_play_time = 0.0f;
                if (e.wait_left <= 0.0f) e.invisible = false;
            }
            if (e.wait_left > 0.0f) {
                e.wait_left = std::max(0.0f, e.wait_left - dt);
                if (e.wait_left <= 0.0f) e.invisible = false;
                continue;
            }

            if (e.route_idx >= 0 && e.route_idx < sv->num_routes) {
                const CRouteMeta& rm = sv->routes[e.route_idx];
                float eatk = 0.0f, edef = 0.0f, eres = 0.0f, ebat = 1.0f, eff_move_spd = 1.0f;
                enemy_eff_stats(e, eatk, edef, eres, ebat, eff_move_spd);
                if (sp.charge_speed_bonus > 0.0f) e.charge_time = std::min(6.0f, e.charge_time + dt);
                float charge_spd = (sp.charge_speed_bonus > 0.0f) ? (sp.charge_speed_bonus * 0.5f * std::min(1.0f, e.charge_time / 4.0f)) : 0.0f;
                float spd_mult = (e.sluggish_left > 0.0f) ? 0.20f : ((e.slow_left > 0.0f) ? 0.55f : 1.0f);
                int32_t er_spd = 0, ec_spd = 0;
                enemy_tile_rc(e.row, e.col, er_spd, ec_spd);
                if (sv->tile_icestr && er_spd >= 0 && er_spd < rows && ec_spd >= 0 && ec_spd < cols && sv->tile_icestr[er_spd * cols + ec_spd]) {
                    spd_mult *= 1.50f;
                }
                float speed = (std::max(0.08f, eff_move_spd * 0.5f) + charge_spd) * spd_mult;
                float move_rem = speed * dt;

                while (move_rem > 1e-6f && e.step_idx < rm.length - 1) {
                    const CRouteStep& nxt = sv->route_steps[rm.offset + e.step_idx + 1];
                    if (nxt.teleport_jump != 0) {
                        e.col = nxt.col;
                        e.row = nxt.row;
                        e.step_idx++;
                        e.wait_left = nxt.wait_sec;
                        e.wait_until_play_time = nxt.wait_until_play_time;
                        e.invisible = (nxt.wait_sec > 0.0f) || (nxt.wait_until_play_time > t);
                        break;
                    }
                    float prev_c = e.col, prev_r = e.row;
                    float dx = nxt.col - prev_c, dy = nxt.row - prev_r;
                    float seg_d = std::hypot(dx, dy);
                    float cand_c = nxt.col, cand_r = nxt.row;
                    bool reached_nxt = true;
                    float consumed = seg_d;
                    if (seg_d > move_rem + 1e-6f) {
                        cand_c = prev_c + (dx / seg_d) * move_rem;
                        cand_r = prev_r + (dy / seg_d) * move_rem;
                        reached_nxt = false;
                        consumed = move_rem;
                    }
                    if (try_block_along_segment(e, prev_c, prev_r, cand_c, cand_r)) {
                        move_rem = 0.0f;
                        break;
                    }
                    e.col = cand_c;
                    e.row = cand_r;
                    move_rem = std::max(0.0f, move_rem - consumed);
                    if (reached_nxt) {
                        e.step_idx++;
                        if (nxt.wait_sec > 0.0f || nxt.wait_until_play_time > t) {
                            e.wait_left = nxt.wait_sec;
                            e.wait_until_play_time = nxt.wait_until_play_time;
                            break;
                        }
                    }
                }

                if (e.step_idx >= rm.length - 1 && e.wait_left <= 0.0f && e.wait_until_play_time <= t && e.blocked_by < 0) {
                    e.alive = false;
                    e.leaked = true;
                    if (sp.not_count_in_total == 0) leaked++;
                    int32_t lp_loss = std::max(0, sp.lp_reduce);
                    if (lp_loss > 0) {
                        life_points = std::max(0, life_points - lp_loss);
                        push_event(t, 3, e.spec_idx, static_cast<int32_t>(std::lround(e.col)), static_cast<int32_t>(std::lround(e.row)), -1, -1, life_points);
                    }
                }
            }
        }

        // 6) Ally attacks & healing
        for (int32_t u = 0; u < num_allies; ++u) {
            AllyState& a = allies[static_cast<size_t>(u)];
            if (!a.deployed) continue;
            const CAllySpec& sp = ally_specs[u];
            a.atk_cd = std::max(0.0f, a.atk_cd - dt);
            if (a.atk_cd > 1e-6f) continue;

            const bool sk_on = (a.skill_left > 0.0f || a.infinite_on || a.ammo_left > 0);
            if (sk_on && sp.skill_stops_attacking != 0) continue;
            const bool ps_trigger = (sp.is_power_strike != 0 && sp.sp_cost > 0.0f && a.sp >= sp.sp_cost);
            const bool use_active = sk_on || ps_trigger;
            const auto& cur_mask = use_active ? a.skill_mask : a.base_mask;
            float cur_atk = (use_active ? sp.skill_atk : sp.base_atk) * sp.talent_crit_mult * a.tile_atk_mult;
            float cur_bat = use_active ? sp.skill_interval : sp.base_interval;
            if (std::abs(a.tile_aspd_bonus) > 1e-6f) {
                cur_bat = std::max(0.20f, cur_bat / std::max(0.20f, 1.0f + a.tile_aspd_bonus / 100.0f));
            }
            int32_t cur_targets = use_active ? sp.skill_targets : sp.base_targets;
            int32_t cur_dmg_t = use_active ? sp.skill_dmg_type : sp.base_dmg_type;

            if (sp.is_pure_heal != 0 || (sp.is_hybrid_heal != 0 && cur_dmg_t == 3)) {
                target_buf.clear();
                for (int32_t al = 0; al < num_allies; ++al) {
                    const AllyState& oal = allies[static_cast<size_t>(al)];
                    if (!oal.deployed || ally_specs[al].cannot_be_healed != 0) continue;
                    if (oal.hp >= oal.max_hp) continue;
                    int32_t cell = oal.row * cols + oal.col;
                    if (cell >= 0 && cell < grid_size && cur_mask[static_cast<size_t>(cell)]) target_buf.push_back(al);
                }
                if (!target_buf.empty()) {
                    std::sort(target_buf.begin(), target_buf.end(), [&](int32_t i1, int32_t i2) {
                        return (allies[static_cast<size_t>(i1)].hp / allies[static_cast<size_t>(i1)].max_hp) <
                               (allies[static_cast<size_t>(i2)].hp / allies[static_cast<size_t>(i2)].max_hp);
                    });
                    int32_t cnt = std::min(cur_targets, static_cast<int32_t>(target_buf.size()));
                    for (int32_t k = 0; k < cnt; ++k) {
                        AllyState& tgt = allies[static_cast<size_t>(target_buf[static_cast<size_t>(k)])];
                        tgt.hp = std::min(tgt.max_hp, tgt.hp + cur_atk);
                    }
                    a.atk_cd = cur_bat;
                    if (ps_trigger) a.sp = 0.0f;
                    else if (sp.sp_mode == 1 && !sk_on && sp.sp_cost > 0.0f) a.sp = std::min(sp.sp_cost, a.sp + 1.0f);
                }
                continue;
            }

            target_buf.clear();
            for (int32_t li : live_indices) {
                const EnemyState& en = enemies[static_cast<size_t>(li)];
                if (!en.alive || en.invisible || en.revive_invuln > 0.0f) continue;
                const CSpawnSpec& esp = sv->spawns[en.spec_idx];
                if (sp.can_hit_air == 0 && esp.is_aerial != 0) continue;
                if (!enemy_in_ally_mask(en, u, cur_mask)) continue;
                if (esp.is_stealth != 0 && en.blocked_by < 0) {
                    int32_t er = 0, ec = 0;
                    enemy_tile_rc(en.row, en.col, er, ec);
                    if (er < 0 || er >= rows || ec < 0 || ec >= cols || !stealth_grid[static_cast<size_t>(er * cols + ec)]) continue;
                }
                target_buf.push_back(li);
            }
            if (target_buf.empty()) {
                a.was_engaging = false;
                continue;
            }
            if (!a.was_engaging && sp.frontswing_sec > 0.0f) {
                a.was_engaging = true;
                a.atk_cd = sp.frontswing_sec;
                continue;
            }
            a.was_engaging = true;

            std::sort(target_buf.begin(), target_buf.end(), [&](int32_t i1, int32_t i2) {
                const EnemyState& e1 = enemies[static_cast<size_t>(i1)];
                const EnemyState& e2 = enemies[static_cast<size_t>(i2)];
                int32_t b1 = (e1.blocked_by == u) ? 0 : 1;
                int32_t b2 = (e2.blocked_by == u) ? 0 : 1;
                if (b1 != b2) return b1 < b2;
                int32_t a1 = (sp.air_priority != 0 && sv->spawns[e1.spec_idx].is_aerial != 0) ? 0 : 1;
                int32_t a2 = (sp.air_priority != 0 && sv->spawns[e2.spec_idx].is_aerial != 0) ? 0 : 1;
                if (a1 != a2) return a1 < a2;
                int32_t t1 = e1.revived_once ? 0 : sv->spawns[e1.spec_idx].taunt_level;
                int32_t t2 = e2.revived_once ? 0 : sv->spawns[e2.spec_idx].taunt_level;
                if (t1 != t2) return t1 > t2;
                return enemy_remaining_steps(e1) < enemy_remaining_steps(e2);
            });

            const int32_t hits_n = use_active ? std::max(1, sp.skill_hits) : 1;
            int32_t hit_count_targets = std::min(cur_targets, static_cast<int32_t>(target_buf.size()));
            if (sp.ally_splash_radius > 0.0f) {
                const int32_t prim_li = target_buf[0];
                const float pc = enemies[static_cast<size_t>(prim_li)].col;
                const float pr = enemies[static_cast<size_t>(prim_li)].row;
                const float sp_r_a = sp.ally_splash_radius + 0.10f;
                target_buf.clear();
                target_buf.push_back(prim_li);
                for (int32_t li : live_indices) {
                    if (li == prim_li) continue;
                    const EnemyState& en = enemies[static_cast<size_t>(li)];
                    if (!en.alive || en.invisible || en.revive_invuln > 0.0f) continue;
                    if (sp.can_hit_air == 0 && sv->spawns[en.spec_idx].is_aerial != 0) continue;
                    if (std::hypot(en.col - pc, en.row - pr) <= sp_r_a) target_buf.push_back(li);
                }
                hit_count_targets = static_cast<int32_t>(target_buf.size());
                if (record_frames) {
                    active_blasts.push_back(ActiveBlast{t + 0.6f, round2(pc), round2(pr), sp.ally_splash_radius, u, (cur_dmg_t == 1) ? uint8_t(1) : uint8_t(0)});
                }
            }

            for (int32_t ti = 0; ti < hit_count_targets; ++ti) {
                EnemyState& tgt = enemies[static_cast<size_t>(target_buf[static_cast<size_t>(ti)])];
                const CSpawnSpec& tsp = sv->spawns[tgt.spec_idx];
                float eff_atk = cur_atk * ((tsp.is_aerial != 0) ? a.tile_air_mult : 1.0f);
                if (sp.lord_ranged_penalty != 0 && !use_active && tgt.blocked_by != u) eff_atk *= 0.80f;

                if (use_active && (sp.skill_def_shred_flat > 0.0f || sp.skill_def_shred_pct > 0.0f ||
                                   sp.skill_res_shred_flat > 0.0f || sp.skill_res_shred_pct > 0.0f)) {
                    tgt.def_shred_flat = std::max(tgt.def_shred_flat, sp.skill_def_shred_flat);
                    tgt.def_shred_pct = std::max(tgt.def_shred_pct, sp.skill_def_shred_pct);
                    tgt.res_shred_flat = std::max(tgt.res_shred_flat, sp.skill_res_shred_flat);
                    tgt.res_shred_pct = std::max(tgt.res_shred_pct, sp.skill_res_shred_pct);
                    tgt.shred_left = std::max(tgt.shred_left, 4.0f);
                }
                float slug_d = std::max(sp.basic_sluggish_sec, use_active ? sp.skill_sluggish_sec : 0.0f);
                if (slug_d > 0.0f) tgt.sluggish_left = std::max(tgt.sluggish_left, slug_d);

                float _ta = 0.0f, base_ed = 0.0f, base_er = 0.0f, _tb = 0.0f, _ts = 0.0f;
                enemy_eff_stats(tgt, _ta, base_ed, base_er, _tb, _ts);
                float eff_e_def = std::max(0.0f, (base_ed - sp.talent_def_ignore_flat) * std::max(0.0f, 1.0f - sp.talent_def_ignore_pct));
                float eff_e_res = std::clamp((base_er - sp.talent_res_ignore_flat) * std::max(0.0f, 1.0f - sp.talent_res_ignore_pct), 0.0f, 95.0f);
                float per_hit_dmg = calc_damage(eff_atk, cur_dmg_t, eff_e_def, eff_e_res);
                bool was_alive = (tgt.hp > 0.0f);
                for (int32_t hi = 0; hi < hits_n; ++hi) {
                    if (tgt.hp <= 0.0f) break;
                    damage_enemy(tgt, per_hit_dmg, cur_dmg_t);
                }
                if (sp.dp_on_hit > 0.0f) dp = std::min(max_dp, dp + sp.dp_on_hit);
                if (was_alive && tgt.hp <= 0.0f) {
                    if (sp.dp_on_kill > 0.0f) dp = std::min(max_dp, dp + sp.dp_on_kill);
                    if (sp.barrier_on_kill_ratio > 0.0f) {
                        float cap_b = a.max_hp * std::max(sp.barrier_max_ratio, 1.0f);
                        a.barrier_hp = std::min(cap_b, a.barrier_hp + a.max_hp * sp.barrier_on_kill_ratio);
                    }
                }
            }

            if (sp.lifesteal_flat_per_hit > 0.0f && hit_count_targets > 0) {
                int32_t heal_hits = std::min(hit_count_targets, std::max(1, sp.lifesteal_max_targets));
                a.hp = std::min(a.max_hp, a.hp + sp.lifesteal_flat_per_hit * static_cast<float>(heal_hits));
            }
            if (sp.is_hybrid_heal != 0) {
                int32_t best_al = -1;
                float best_hpr = 2.0f;
                for (int32_t al = 0; al < num_allies; ++al) {
                    const AllyState& oal = allies[static_cast<size_t>(al)];
                    if (!oal.deployed || ally_specs[al].cannot_be_healed != 0) continue;
                    if (oal.hp >= oal.max_hp) continue;
                    int32_t cell = oal.row * cols + oal.col;
                    if (cell >= 0 && cell < grid_size && cur_mask[static_cast<size_t>(cell)]) {
                        float r = oal.hp / oal.max_hp;
                        if (r < best_hpr) {
                            best_hpr = r;
                            best_al = al;
                        }
                    }
                }
                if (best_al >= 0) {
                    AllyState& bal = allies[static_cast<size_t>(best_al)];
                    bal.hp = std::min(bal.max_hp, bal.hp + cur_atk * 0.5f);
                }
            }

            a.atk_cd = cur_bat;
            if (a.ammo_left > 0) {
                a.ammo_left--;
            } else if (ps_trigger) {
                a.sp = (sp.max_charges > 1) ? std::max(0.0f, a.sp - sp.sp_cost) : 0.0f;
                a.has_cast_skill = true;
                if (sp.skill_cast_heal_ratio > 0.0f) a.hp = std::min(a.max_hp, a.hp + a.max_hp * sp.skill_cast_heal_ratio);
                if (sp.skill_cast_barrier_ratio > 0.0f) {
                    float cap_b = a.max_hp * std::max({sp.barrier_max_ratio, sp.skill_cast_barrier_ratio, 3.0f});
                    a.barrier_hp = std::min(cap_b, a.barrier_hp + a.max_hp * sp.skill_cast_barrier_ratio);
                }
            } else if (sp.sp_mode == 1 && !sk_on && sp.sp_cost > 0.0f) {
                a.sp = std::min(sp.sp_cost * static_cast<float>(std::max(1, sp.max_charges)), a.sp + 1.0f);
            }
        }

        // 7) Enemy deaths, Phase 2 revives, death booms & child splits
        for (int32_t li : live_indices) {
            EnemyState& e = enemies[static_cast<size_t>(li)];
            if (!e.alive || e.hp > 0.0f) continue;
            const CSpawnSpec& sp = sv->spawns[e.spec_idx];
            if (sp.has_revive != 0 && !e.revived_once && !e.is_spawned_child) {
                e.revived_once = true;
                if (e.blocked_by >= 0) {
                    auto& vec = allies[static_cast<size_t>(e.blocked_by)].blocked_eids;
                    vec.erase(std::remove(vec.begin(), vec.end(), e.eid), vec.end());
                    e.blocked_by = -1;
                }
                float rev_dur = std::max(3.0f, (sp.revive_invuln > 0.0f) ? sp.revive_invuln : 5.0f);
                e.max_hp = std::max(100.0f, sp.max_hp * std::max(0.25f, sp.revive_hp_ratio));
                e.revive_invuln = rev_dur;
                e.revive_invuln_total = rev_dur;
                e.hp = std::max(1.0f, e.max_hp * 0.01f);
                push_event(t, 7, e.spec_idx, static_cast<int32_t>(std::lround(e.col)), static_cast<int32_t>(std::lround(e.row)), -1, -1, static_cast<int32_t>(std::lround(rev_dur)));
                continue;
            }
            e.alive = false;
            if (sp.not_count_in_total == 0) killed++;
            if (cfg.global_kill_dp > 0.0f) dp = std::min(max_dp, dp + cfg.global_kill_dp);
            if (e.blocked_by >= 0) {
                auto& vec = allies[static_cast<size_t>(e.blocked_by)].blocked_eids;
                vec.erase(std::remove(vec.begin(), vec.end(), e.eid), vec.end());
                e.blocked_by = -1;
            }
            if (sp.is_boss != 0) {
                push_event(t, 6, e.spec_idx, static_cast<int32_t>(std::lround(e.col)), static_cast<int32_t>(std::lround(e.row)));
            }
            if (sp.death_boom_atk_scale > 0.0f) {
                float raw_r = (sp.death_boom_radius > 0.0f) ? sp.death_boom_radius : 1.45f;
                float b_rad = std::max(1.0f, raw_r) + 0.1f;
                for (int32_t u = 0; u < num_allies; ++u) {
                    const AllyState& oal = allies[static_cast<size_t>(u)];
                    if (oal.deployed && std::hypot(static_cast<float>(oal.col) - e.col, static_cast<float>(oal.row) - e.row) <= b_rad) {
                        apply_damage_to_ally(u, sp.atk * sp.death_boom_atk_scale, 1, 0.0f, 0.0f, false);
                    }
                }
                if (record_frames) {
                    active_blasts.push_back(ActiveBlast{t + 0.8f, round2(e.col), round2(e.row), raw_r, -(e.spec_idx + 1), 1});
                }
            }
            if (sp.death_spawn_count > 0 && !e.is_spawned_child) {
                float ch_hp = std::max(200.0f, sp.max_hp * 0.35f);
                for (int32_t ci = 0; ci < sp.death_spawn_count; ++ci) {
                    int32_t cidx = spawn_enemy(e.spec_idx, e.col, e.row, e.step_idx, e.wave_idx, 0.0f, 0.0f, true);
                    enemies[static_cast<size_t>(cidx)].max_hp = ch_hp;
                    enemies[static_cast<size_t>(cidx)].hp = ch_hp;
                    if (sp.not_count_in_total == 0) total_enemies++;
                }
            }
        }

        // 8) Enemy standard attacks (using live_indices snapshot from Step 2)
        for (int32_t li : live_indices) {
            EnemyState& e = enemies[static_cast<size_t>(li)];
            if (!e.alive || e.invisible || e.revive_invuln > 0.0f) continue;
            const CSpawnSpec& sp = sv->spawns[e.spec_idx];
            float eff_ranged_rad = (!e.is_spawned_child && e.revived_once && sp.phase2_range_radius > 0.5f)
                ? sp.phase2_range_radius
                : (sp.is_ranged != 0 ? sp.range_radius : 0.0f);
            if (eff_ranged_rad <= 0.5f && e.blocked_by < 0) continue;
            e.atk_cd = std::max(0.0f, e.atk_cd - dt);
            if (e.atk_cd > 1e-6f) continue;

            float eff_e_atk = 0.0f, _ed = 0.0f, _er = 0.0f, eff_e_bat = 1.0f, _es = 1.0f;
            enemy_eff_stats(e, eff_e_atk, _ed, _er, eff_e_bat, _es);
            const int32_t e_dmg_t = (sp.dmg_type == 2) ? 2 : ((sp.dmg_type == 1) ? 1 : 0);

            target_buf.clear();
            bool is_ranged_shot = false;
            if (e.blocked_by >= 0 && allies[static_cast<size_t>(e.blocked_by)].deployed) {
                target_buf.push_back(e.blocked_by);
            } else if (eff_ranged_rad > 0.5f) {
                float r_rad = eff_ranged_rad + 0.35f;
                for (int32_t u = 0; u < num_allies; ++u) {
                    const AllyState& oal = allies[static_cast<size_t>(u)];
                    if (!oal.deployed || is_ally_untargetable_ranged(u)) continue;
                    if (std::hypot(static_cast<float>(oal.col) - e.col, static_cast<float>(oal.row) - e.row) <= r_rad) {
                        target_buf.push_back(u);
                    }
                }
                if (!target_buf.empty()) {
                    std::sort(target_buf.begin(), target_buf.end(), [&](int32_t a1, int32_t a2) {
                        if (ally_specs[a1].taunt_level != ally_specs[a2].taunt_level) {
                            return ally_specs[a1].taunt_level > ally_specs[a2].taunt_level;
                        }
                        return allies[static_cast<size_t>(a1)].deploy_order > allies[static_cast<size_t>(a2)].deploy_order;
                    });
                    int32_t mcnt = std::max(1, sp.multi_target_count);
                    if (static_cast<int32_t>(target_buf.size()) > mcnt) target_buf.resize(static_cast<size_t>(mcnt));
                    is_ranged_shot = true;
                }
            }

            if (!target_buf.empty()) {
                const bool has_rev_atk = (sp.has_revive != 0) && !e.is_spawned_child;
                int32_t e_hits = (has_rev_atk && !e.revived_once && sp.phase1_hit_count > 1) ? sp.phase1_hit_count : std::max(1, sp.hit_count);
                if (is_ranged_shot && sp.splash_radius > 0.0f) {
                    int32_t pri_u = target_buf[0];
                    float sp_r = sp.splash_radius + 0.08f;
                    float tc = static_cast<float>(allies[static_cast<size_t>(pri_u)].col);
                    float tr = static_cast<float>(allies[static_cast<size_t>(pri_u)].row);
                    target_buf.clear();
                    target_buf.push_back(pri_u);
                    for (int32_t u = 0; u < num_allies; ++u) {
                        const AllyState& oal = allies[static_cast<size_t>(u)];
                        if (u == pri_u || !oal.deployed) continue;
                        if (std::hypot(static_cast<float>(oal.col) - tc, static_cast<float>(oal.row) - tr) <= sp_r) {
                            target_buf.push_back(u);
                        }
                    }
                    if (record_frames) {
                        active_blasts.push_back(ActiveBlast{t + 0.95f, tc, tr, sp.splash_radius, -(e.spec_idx + 1), (e_dmg_t == 1) ? uint8_t(1) : uint8_t(0)});
                    }
                }
                for (int32_t tu : target_buf) {
                    AllyState& tal = allies[static_cast<size_t>(tu)];
                    for (int32_t eh = 0; eh < e_hits; ++eh) {
                        apply_damage_to_ally(tu, eff_e_atk, e_dmg_t, sp.def_ignore_pct, sp.res_ignore_flat, false);
                    }
                    if (sp.splash_def_down_pct > 0.0f) {
                        tal.def_debuff_pct = std::max(tal.def_debuff_pct, sp.splash_def_down_pct);
                        tal.def_debuff_left = std::max(tal.def_debuff_left, 5.0f);
                    }
                    if (sp.def_down_flat > 0.0f) {
                        tal.def_debuff_flat = std::min(400.0f, tal.def_debuff_flat + sp.def_down_flat);
                        tal.def_debuff_flat_left = std::max(tal.def_debuff_flat_left, 10.0f);
                    }
                }
                e.atk_cd = eff_e_bat;
                if (is_ranged_shot && sp.range_radius <= 4.5f) {
                    e.firing_halt_left = std::min(1.4f, e.atk_cd * 0.45f);
                }
            }
        }

        // 9) Process ally deaths
        for (int32_t u = 0; u < num_allies; ++u) {
            AllyState& a = allies[static_cast<size_t>(u)];
            if (a.deployed && a.hp <= 0.0f) {
                dismiss_unit(u, false, t);
            }
        }

        if (record_frames && !active_blasts.empty()) {
            active_blasts.erase(
                std::remove_if(active_blasts.begin(), active_blasts.end(), [&](const ActiveBlast& ab) { return ab.exp_t <= t; }),
                active_blasts.end()
            );
        }

        t += dt;
        if (record_frames && t >= next_snap_t - 1e-6f) {
            record_frame(t);
            next_snap_t += snapshot_interval;
        }
    }

    void run_to_end() {
        while (t <= max_t && life_points > 0) {
            step_tick();
            if (life_points <= 0) break;
            if (next_spawn_idx >= sv->num_spawns) {
                bool any_alive = false;
                for (const auto& en : enemies) {
                    if (en.alive) {
                        any_alive = true;
                        break;
                    }
                }
                if (!any_alive) break;
            }
        }
        if (record_frames) {
            record_frame(t);
        }
    }

    void finalize_result(CSimResult* out_result) const {
        if (!out_result) return;
        bool all_resolved = (next_spawn_idx >= sv->num_spawns);
        if (all_resolved) {
            for (const auto& en : enemies) {
                if (en.alive) {
                    all_resolved = false;
                    break;
                }
            }
        }
        const bool cleared = (life_points > 0) && all_resolved;
        const int32_t stars = !cleared ? 0 : ((life_points >= max_lp) ? 3 : 2);

        float unkilled_dmg_prog = 0.0f;
        float boss_dmg_prog = 0.0f;
        for (const auto& en : enemies) {
            const CSpawnSpec& sp = sv->spawns[en.spec_idx];
            if (sp.not_count_in_total != 0) continue;
            const bool is_killed_e = (!en.alive) && (!en.leaked);
            const bool has_rev = (sp.has_revive != 0) && !en.is_spawned_child;
            const float rem_hp_ratio = is_killed_e ? 0.0f : std::clamp(en.hp / std::max(1.0f, en.max_hp), 0.0f, 1.0f);
            if (!is_killed_e) {
                if (has_rev) {
                    if (!en.revived_once) unkilled_dmg_prog += 0.5f * (1.0f - rem_hp_ratio);
                    else if (en.revive_invuln > 0.0f) unkilled_dmg_prog += 0.5f;
                    else unkilled_dmg_prog += 0.5f + 0.5f * (1.0f - rem_hp_ratio);
                } else {
                    unkilled_dmg_prog += 1.0f - rem_hp_ratio;
                }
            }
            if (sp.is_boss != 0) {
                if (is_killed_e) {
                    boss_dmg_prog += has_rev ? 2.0f : 1.0f;
                } else if (has_rev) {
                    if (!en.revived_once) boss_dmg_prog += 1.0f - rem_hp_ratio;
                    else if (en.revive_invuln > 0.0f) boss_dmg_prog += 1.0f;
                    else boss_dmg_prog += 1.0f + (1.0f - rem_hp_ratio);
                } else {
                    boss_dmg_prog += 1.0f - rem_hp_ratio;
                }
            }
        }

        out_result->cleared = cleared ? 1 : 0;
        out_result->stars = stars;
        out_result->life_points_left = life_points;
        out_result->max_life_points = max_lp;
        out_result->enemies_killed = killed;
        out_result->total_enemies = total_enemies;
        out_result->leaked_count = leaked;
        out_result->ally_deaths = ally_deaths;
        out_result->retreats = retreats;
        out_result->duration_sec = round1(t);
        out_result->peak_dp_wait_sec = round1(peak_dp_wait);
        out_result->unkilled_damage_progress = std::round(unkilled_dmg_prog * 10000.0f) / 10000.0f;
        out_result->boss_damage_progress = std::round(boss_dmg_prog * 10000.0f) / 10000.0f;
        out_result->event_count = event_count;
        out_result->frame_count = frame_count;
        out_result->frame_enemy_count = frame_enemy_count;
        out_result->frame_ally_count = frame_ally_count;
        out_result->frame_cd_count = frame_cd_count;
        out_result->frame_blast_count = frame_blast_count;
    }

    void extract_obs(float* out_obs) const {
        if (!out_obs) return;
        int32_t act_e = 0;
        float boss_hp_r = 0.0f;
        for (const EnemyState& e : enemies) {
            if (!e.alive) continue;
            if (!e.invisible) act_e++;
            if (sv->spawns[e.spec_idx].is_boss != 0) {
                float r = std::clamp(e.hp / std::max(1.0f, e.max_hp), 0.0f, 1.0f);
                if (r > boss_hp_r) boss_hp_r = r;
            }
        }
        int32_t dep_used = active_deploy_used();

        int32_t idx = 0;
        out_obs[idx++] = t / 300.0f;
        out_obs[idx++] = dp / 99.0f;
        out_obs[idx++] = static_cast<float>(life_points) / static_cast<float>(std::max(1, max_lp));
        out_obs[idx++] = static_cast<float>(killed) / static_cast<float>(std::max(1, total_enemies));
        out_obs[idx++] = static_cast<float>(leaked) / static_cast<float>(std::max(1, max_lp));
        out_obs[idx++] = static_cast<float>(dep_used) / static_cast<float>(std::max(1, char_limit));
        out_obs[idx++] = std::min(1.5f, static_cast<float>(act_e) / 20.0f);
        out_obs[idx++] = boss_hp_r;

        const bool can_more = (dep_used < char_limit);
        for (int32_t i = 0; i < num_allies; ++i) {
            const AllyState& a = allies[static_cast<size_t>(i)];
            const CAllySpec& sp = ally_specs[i];
            float hp_r = a.deployed ? std::clamp(a.hp / std::max(1.0f, a.max_hp), 0.0f, 1.0f) : 0.0f;
            float sp_r = (a.deployed && sp.sp_cost > 0.0f) ? std::clamp(a.sp / sp.sp_cost, 0.0f, 1.0f) : 0.0f;
            bool sk_act = a.deployed && (a.skill_left > 0.0f || a.infinite_on || a.ammo_left > 0);
            float cd_r = std::clamp(a.cooldown_left / std::max(1.0f, sp.respawn_time), 0.0f, 1.0f);
            float cost = current_deploy_cost(i);
            bool tile_occ = false;
            for (int32_t j = 0; j < num_allies; ++j) {
                const AllyState& o = allies[static_cast<size_t>(j)];
                if (o.deployed && o.row == a.row && o.col == a.col) {
                    tile_occ = true;
                    break;
                }
            }
            bool ready_dep = (!a.deployed && !a.permanently_retired && a.cooldown_left <= 0.0f &&
                              sp.excluded == 0 && (sp.unlock_at_sec <= 0.0f || t >= sp.unlock_at_sec - 1e-6f) &&
                              dp >= cost && (sp.uses_deploy_limit == 0 || can_more) && !tile_occ);
            out_obs[idx++] = a.deployed ? 1.0f : 0.0f;
            out_obs[idx++] = hp_r;
            out_obs[idx++] = sp_r;
            out_obs[idx++] = sk_act ? 1.0f : 0.0f;
            out_obs[idx++] = cd_r;
            out_obs[idx++] = cost / 40.0f;
            out_obs[idx++] = std::min(1.5f, static_cast<float>(a.blocked_eids.size()) / 4.0f);
            out_obs[idx++] = static_cast<float>(a.row) / static_cast<float>(std::max(1, sv->rows));
            out_obs[idx++] = static_cast<float>(a.col) / static_cast<float>(std::max(1, sv->cols));
            out_obs[idx++] = ready_dep ? 1.0f : 0.0f;
        }

        std::vector<std::pair<float, int32_t>> live_rem;
        live_rem.reserve(enemies.size());
        for (int32_t ei = 0; ei < static_cast<int32_t>(enemies.size()); ++ei) {
            const EnemyState& e = enemies[static_cast<size_t>(ei)];
            if (e.alive && !e.invisible) {
                live_rem.emplace_back(enemy_remaining_steps(e), ei);
            }
        }
        std::sort(live_rem.begin(), live_rem.end(), [](const auto& p1, const auto& p2) {
            return p1.first < p2.first;
        });

        constexpr int32_t MAX_E = 12;
        for (int32_t i = 0; i < MAX_E; ++i) {
            if (i < static_cast<int32_t>(live_rem.size())) {
                const float rem = live_rem[static_cast<size_t>(i)].first;
                const EnemyState& e = enemies[static_cast<size_t>(live_rem[static_cast<size_t>(i)].second)];
                const CSpawnSpec& sp = sv->spawns[e.spec_idx];
                out_obs[idx++] = 1.0f;
                out_obs[idx++] = std::clamp(e.hp / std::max(1.0f, e.max_hp), 0.0f, 1.0f);
                out_obs[idx++] = std::min(2.0f, rem / 20.0f);
                out_obs[idx++] = e.row / static_cast<float>(std::max(1, sv->rows));
                out_obs[idx++] = e.col / static_cast<float>(std::max(1, sv->cols));
                out_obs[idx++] = (sp.is_boss != 0) ? 1.0f : 0.0f;
                out_obs[idx++] = (e.blocked_by >= 0) ? 1.0f : 0.0f;
            } else {
                for (int32_t z = 0; z < 7; ++z) out_obs[idx++] = 0.0f;
            }
        }
    }

    void compute_action_mask(uint8_t* out_mask) const {
        if (!out_mask) return;
        const int32_t n_act = 1 + 3 * num_allies;
        std::memset(out_mask, 0, static_cast<size_t>(n_act));
        out_mask[0] = 1;  // NOOP always valid
        const int32_t dep_used = active_deploy_used();
        for (int32_t i = 0; i < num_allies; ++i) {
            const AllyState& a = allies[static_cast<size_t>(i)];
            const CAllySpec& sp = ally_specs[i];
            if (!a.deployed && !a.permanently_retired && a.cooldown_left <= 0.0f &&
                sp.excluded == 0 && (sp.unlock_at_sec <= 0.0f || t >= sp.unlock_at_sec - 1e-6f) &&
                (sp.uses_deploy_limit == 0 || dep_used < char_limit) && dp >= current_deploy_cost(i)) {
                bool occ = false;
                for (int32_t j = 0; j < num_allies; ++j) {
                    const AllyState& o = allies[static_cast<size_t>(j)];
                    if (o.deployed && o.row == a.row && o.col == a.col) {
                        occ = true;
                        break;
                    }
                }
                int32_t cell = (a.row >= 0 && a.row < sv->rows && a.col >= 0 && a.col < sv->cols) ? (a.row * sv->cols + a.col) : -1;
                if (!occ && cell >= 0 && (!sv->tile_forbid || sv->tile_forbid[cell] == 0)) {
                    out_mask[1 + i] = 1;
                }
            }
            bool sk_act = (a.skill_left > 0.0f || a.infinite_on || a.ammo_left > 0);
            if (a.deployed && !sk_act && sp.sp_cost > 0.0f && a.sp >= sp.sp_cost && sp.is_power_strike == 0) {
                out_mask[1 + num_allies + i] = 1;
            }
            if (a.deployed && sp.pre_deployed == 0) {
                out_mask[1 + 2 * num_allies + i] = 1;
            }
        }
    }
};

struct CppEnvHandle {
    StageView sv;
    CStageConfig cfg{};
    std::vector<CAllySpec> ally_specs;
    std::vector<int32_t> range_cells;
    std::vector<CRangeOffset> range_offsets;
    SimWorld world;
    int32_t prev_killed = 0;
    int32_t prev_lp = 0;
    int32_t prev_ally_deaths = 0;

    void reset_env(float* out_obs, uint8_t* out_mask) {
        world.reset(
            &sv,
            cfg,
            ally_specs.empty() ? nullptr : ally_specs.data(),
            static_cast<int32_t>(ally_specs.size()),
            range_cells.empty() ? nullptr : range_cells.data(),
            static_cast<int32_t>(range_cells.size()),
            range_offsets.empty() ? nullptr : range_offsets.data(),
            static_cast<int32_t>(range_offsets.size()),
            nullptr,
            0,
            FrameBuffers{},
            true
        );
        prev_killed = 0;
        prev_lp = world.life_points;
        prev_ally_deaths = 0;
        world.extract_obs(out_obs);
        world.compute_action_mask(out_mask);
    }

    void step_env(int32_t action, int32_t ticks_per_step, float* out_obs, float* out_reward, uint8_t* out_done, uint8_t* out_mask) {
        const int32_t k = static_cast<int32_t>(ally_specs.size());
        if (action >= 1 && action <= k) {
            world.rl_deploy(action - 1);
        } else if (action > k && action <= 2 * k) {
            world.rl_cast_skill(action - 1 - k);
        } else if (action > 2 * k && action <= 3 * k) {
            world.rl_retreat(action - 1 - 2 * k);
        }

        const int32_t n_ticks = std::max(1, ticks_per_step);
        for (int32_t tk = 0; tk < n_ticks; ++tk) {
            if (world.is_done()) break;
            world.step_tick();
        }

        const int32_t dk = world.killed - prev_killed;
        const int32_t dlp = world.life_points - prev_lp;  // <= 0
        const int32_t ddeath = world.ally_deaths - prev_ally_deaths;
        prev_killed = world.killed;
        prev_lp = world.life_points;
        prev_ally_deaths = world.ally_deaths;

        const float total_e = static_cast<float>(std::max(1, world.total_enemies));
        float reward = (static_cast<float>(dk) / total_e) * 10.0f + static_cast<float>(dlp) * 4.0f - static_cast<float>(ddeath) * 0.5f;
        const bool done = world.is_done();
        if (done) {
            CSimResult tmp_res{};
            world.finalize_result(&tmp_res);
            if (tmp_res.cleared != 0) {
                reward += (tmp_res.stars == 3) ? 15.0f : 8.0f;
            } else {
                reward -= 10.0f;
            }
        }
        world.extract_obs(out_obs);
        world.compute_action_mask(out_mask);
        if (out_reward) *out_reward = reward;
        if (out_done) *out_done = done ? 1 : 0;
    }
};

}  // namespace

extern "C" {

STONEFISH_API int32_t fast_sim_abi_version() {
    return FAST_SIM_ABI_VERSION;
}

STONEFISH_API void simulate_upstream_battle(
    const CStageConfig* cfg_ptr,
    const CRouteStep* route_steps,
    const float* route_cum_dist,
    int32_t num_route_steps,
    const CRouteMeta* routes,
    int32_t num_routes,
    const CSpawnSpec* spawns,
    int32_t num_spawns,
    const CAllySpec* ally_specs,
    int32_t num_allies,
    const int32_t* range_cells,
    int32_t num_range_cells,
    const CRangeOffset* range_offsets,
    int32_t num_range_offsets,
    const uint8_t* tile_icestr,
    const uint8_t* tile_forbid,
    const uint8_t* tile_buildable,
    const float* tile_threat,
    const float* tile_def_mult_grid,
    const float* tile_regen_hps_grid,
    const float* tile_regen_pct_grid,
    const float* tile_hazard_dps_grid,
    const float* tile_air_mult_grid,
    const float* tile_aspd_bonus_grid,
    const float* tile_atk_mult_grid,
    const float* tile_volcano_dmg_grid,
    const float* tile_volcano_cd_grid,
    const uint8_t* tile_camo_grid,
    const uint8_t* tile_hazard_pen_grid,
    const uint8_t* tile_defup_grid,
    const uint8_t* tile_heal_grid,
    const uint8_t* tile_gazebo_grid,
    CSimEvent* out_events,
    int32_t max_events,
    CFrameHeader* out_frames,
    int32_t max_frames,
    CFrameEnemy* out_f_enemies,
    int32_t max_f_enemies,
    CFrameAlly* out_f_allies,
    int32_t max_f_allies,
    CFrameCooldown* out_f_cds,
    int32_t max_f_cds,
    CFrameBlast* out_f_blasts,
    int32_t max_f_blasts,
    CSimResult* out_result
) {
    if (!cfg_ptr || !out_result) return;
    StageView sv;
    sv.init(
        cfg_ptr->rows, cfg_ptr->cols,
        route_steps, route_cum_dist, num_route_steps,
        routes, num_routes,
        spawns, num_spawns,
        tile_icestr, tile_forbid, tile_buildable, tile_threat,
        tile_def_mult_grid, tile_regen_hps_grid, tile_regen_pct_grid,
        tile_hazard_dps_grid, tile_air_mult_grid, tile_aspd_bonus_grid,
        tile_atk_mult_grid, tile_volcano_dmg_grid, tile_volcano_cd_grid,
        tile_camo_grid, tile_hazard_pen_grid, tile_defup_grid,
        tile_heal_grid, tile_gazebo_grid
    );
    FrameBuffers fb{
        out_frames, max_frames,
        out_f_enemies, max_f_enemies,
        out_f_allies, max_f_allies,
        out_f_cds, max_f_cds,
        out_f_blasts, max_f_blasts,
    };
    SimWorld world;
    world.reset(
        &sv, *cfg_ptr,
        ally_specs, num_allies,
        range_cells, num_range_cells,
        range_offsets, num_range_offsets,
        out_events, max_events,
        fb, false
    );
    world.run_to_end();
    world.finalize_result(out_result);
}

STONEFISH_API void simulate_upstream_batch(
    int32_t rows,
    int32_t cols,
    const CRouteStep* route_steps,
    const float* route_cum_dist,
    int32_t num_route_steps,
    const CRouteMeta* routes,
    int32_t num_routes,
    const CSpawnSpec* spawns,
    int32_t num_spawns,
    const CAllySpec* ally_specs,
    const int32_t* range_cells,
    int32_t num_range_cells,
    const CRangeOffset* range_offsets,
    int32_t num_range_offsets,
    const uint8_t* tile_icestr,
    const uint8_t* tile_forbid,
    const uint8_t* tile_buildable,
    const float* tile_threat,
    const float* tile_def_mult_grid,
    const float* tile_regen_hps_grid,
    const float* tile_regen_pct_grid,
    const float* tile_hazard_dps_grid,
    const float* tile_air_mult_grid,
    const float* tile_aspd_bonus_grid,
    const float* tile_atk_mult_grid,
    const float* tile_volcano_dmg_grid,
    const float* tile_volcano_cd_grid,
    const uint8_t* tile_camo_grid,
    const uint8_t* tile_hazard_pen_grid,
    const uint8_t* tile_defup_grid,
    const uint8_t* tile_heal_grid,
    const uint8_t* tile_gazebo_grid,
    const CEpisodeSlice* slices,
    int32_t num_episodes,
    CSimEvent* out_events,
    CSimResult* out_results,
    int32_t num_threads
) {
    if (!slices || !out_results || num_episodes <= 0) return;

    StageView sv;
    sv.init(
        rows, cols,
        route_steps, route_cum_dist, num_route_steps,
        routes, num_routes,
        spawns, num_spawns,
        tile_icestr, tile_forbid, tile_buildable, tile_threat,
        tile_def_mult_grid, tile_regen_hps_grid, tile_regen_pct_grid,
        tile_hazard_dps_grid, tile_air_mult_grid, tile_aspd_bonus_grid,
        tile_atk_mult_grid, tile_volcano_dmg_grid, tile_volcano_cd_grid,
        tile_camo_grid, tile_hazard_pen_grid, tile_defup_grid,
        tile_heal_grid, tile_gazebo_grid
    );

    int32_t n_threads = num_threads;
    if (n_threads <= 0) {
        unsigned int hc = std::thread::hardware_concurrency();
        n_threads = (hc > 0) ? static_cast<int32_t>(hc) : 2;
    }
    n_threads = std::max(1, std::min(n_threads, num_episodes));

    auto run_one = [&](int32_t idx, SimWorld& w) {
        const CEpisodeSlice& sl = slices[idx];
        CSimEvent* ev_ptr = (out_events && sl.max_events > 0) ? (out_events + sl.ev_offset) : nullptr;
        w.reset(
            &sv,
            sl.cfg,
            ally_specs + sl.ally_offset,
            sl.num_allies,
            range_cells,
            num_range_cells,
            range_offsets,
            num_range_offsets,
            ev_ptr,
            sl.max_events,
            FrameBuffers{},
            false
        );
        w.run_to_end();
        w.finalize_result(&out_results[idx]);
    };

    if (n_threads <= 1) {
        SimWorld w;
        for (int32_t i = 0; i < num_episodes; ++i) {
            run_one(i, w);
        }
        return;
    }

    std::atomic<int32_t> next_ep{0};
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(n_threads));
    for (int32_t t_i = 0; t_i < n_threads; ++t_i) {
        workers.emplace_back([&]() {
            SimWorld w;
            while (true) {
                int32_t idx = next_ep.fetch_add(1, std::memory_order_relaxed);
                if (idx >= num_episodes) break;
                run_one(idx, w);
            }
        });
    }
    for (auto& th : workers) {
        th.join();
    }
}

STONEFISH_API void* cpp_env_create(
    const CStageConfig* cfg_ptr,
    const CRouteStep* route_steps,
    const float* route_cum_dist,
    int32_t num_route_steps,
    const CRouteMeta* routes,
    int32_t num_routes,
    const CSpawnSpec* spawns,
    int32_t num_spawns,
    const CAllySpec* ally_specs,
    int32_t num_allies,
    const int32_t* range_cells,
    int32_t num_range_cells,
    const CRangeOffset* range_offsets,
    int32_t num_range_offsets,
    const uint8_t* tile_icestr,
    const uint8_t* tile_forbid,
    const uint8_t* tile_buildable,
    const float* tile_threat,
    const float* tile_def_mult_grid,
    const float* tile_regen_hps_grid,
    const float* tile_regen_pct_grid,
    const float* tile_hazard_dps_grid,
    const float* tile_air_mult_grid,
    const float* tile_aspd_bonus_grid,
    const float* tile_atk_mult_grid,
    const float* tile_volcano_dmg_grid,
    const float* tile_volcano_cd_grid,
    const uint8_t* tile_camo_grid,
    const uint8_t* tile_hazard_pen_grid,
    const uint8_t* tile_defup_grid,
    const uint8_t* tile_heal_grid,
    const uint8_t* tile_gazebo_grid
) {
    if (!cfg_ptr) return nullptr;
    auto* h = new CppEnvHandle();
    h->cfg = *cfg_ptr;
    h->cfg.record_frames = 0;
    h->sv.init(
        h->cfg.rows, h->cfg.cols,
        route_steps, route_cum_dist, num_route_steps,
        routes, num_routes,
        spawns, num_spawns,
        tile_icestr, tile_forbid, tile_buildable, tile_threat,
        tile_def_mult_grid, tile_regen_hps_grid, tile_regen_pct_grid,
        tile_hazard_dps_grid, tile_air_mult_grid, tile_aspd_bonus_grid,
        tile_atk_mult_grid, tile_volcano_dmg_grid, tile_volcano_cd_grid,
        tile_camo_grid, tile_hazard_pen_grid, tile_defup_grid,
        tile_heal_grid, tile_gazebo_grid
    );
    if (ally_specs && num_allies > 0) {
        h->ally_specs.assign(ally_specs, ally_specs + num_allies);
    }
    if (range_cells && num_range_cells > 0) {
        h->range_cells.assign(range_cells, range_cells + num_range_cells);
    }
    if (range_offsets && num_range_offsets > 0) {
        h->range_offsets.assign(range_offsets, range_offsets + num_range_offsets);
    }
    h->world.reset(
        &h->sv, h->cfg,
        h->ally_specs.empty() ? nullptr : h->ally_specs.data(),
        static_cast<int32_t>(h->ally_specs.size()),
        h->range_cells.empty() ? nullptr : h->range_cells.data(),
        static_cast<int32_t>(h->range_cells.size()),
        h->range_offsets.empty() ? nullptr : h->range_offsets.data(),
        static_cast<int32_t>(h->range_offsets.size()),
        nullptr, 0, FrameBuffers{}, true
    );
    h->prev_killed = 0;
    h->prev_lp = h->world.life_points;
    h->prev_ally_deaths = 0;
    return static_cast<void*>(h);
}

STONEFISH_API void cpp_env_destroy(void* handle) {
    delete static_cast<CppEnvHandle*>(handle);
}

STONEFISH_API void cpp_env_reset(void* handle, float* out_obs, uint8_t* out_mask) {
    auto* h = static_cast<CppEnvHandle*>(handle);
    if (!h) return;
    h->reset_env(out_obs, out_mask);
}

STONEFISH_API void cpp_env_step(
    void* handle,
    int32_t action,
    int32_t ticks_per_step,
    float* out_obs,
    float* out_reward,
    uint8_t* out_done,
    uint8_t* out_mask
) {
    auto* h = static_cast<CppEnvHandle*>(handle);
    if (!h) return;
    h->step_env(action, ticks_per_step, out_obs, out_reward, out_done, out_mask);
}

STONEFISH_API int32_t cpp_env_is_done(void* handle) {
    auto* h = static_cast<CppEnvHandle*>(handle);
    return (h && h->world.is_done()) ? 1 : 0;
}

STONEFISH_API float cpp_env_current_time(void* handle) {
    auto* h = static_cast<CppEnvHandle*>(handle);
    return h ? h->world.t : 0.0f;
}

STONEFISH_API void cpp_vec_env_reset_batch(
    void** handles,
    int32_t n_envs,
    int32_t obs_stride,
    int32_t mask_stride,
    float* out_obs_flat,
    uint8_t* out_masks_flat,
    int32_t num_threads
) {
    if (!handles || n_envs <= 0) return;
    int32_t n_threads = num_threads;
    if (n_threads <= 0) {
        unsigned int hc = std::thread::hardware_concurrency();
        n_threads = (hc > 0) ? static_cast<int32_t>(hc) : 2;
    }
    n_threads = std::max(1, std::min(n_threads, n_envs));
    if (n_threads <= 1) {
        for (int32_t i = 0; i < n_envs; ++i) {
            auto* h = static_cast<CppEnvHandle*>(handles[i]);
            if (h) h->reset_env(out_obs_flat + static_cast<size_t>(i) * obs_stride, out_masks_flat + static_cast<size_t>(i) * mask_stride);
        }
        return;
    }
    std::atomic<int32_t> next_i{0};
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(n_threads));
    for (int32_t ti = 0; ti < n_threads; ++ti) {
        workers.emplace_back([&]() {
            while (true) {
                int32_t i = next_i.fetch_add(1, std::memory_order_relaxed);
                if (i >= n_envs) break;
                auto* h = static_cast<CppEnvHandle*>(handles[i]);
                if (h) h->reset_env(out_obs_flat + static_cast<size_t>(i) * obs_stride, out_masks_flat + static_cast<size_t>(i) * mask_stride);
            }
        });
    }
    for (auto& th : workers) th.join();
}

STONEFISH_API void cpp_vec_env_step_batch(
    void** handles,
    const int32_t* actions,
    int32_t n_envs,
    int32_t ticks_per_step,
    int32_t obs_stride,
    int32_t mask_stride,
    float* out_obs_flat,
    float* out_rewards,
    uint8_t* out_dones,
    uint8_t* out_masks_flat,
    int32_t num_threads
) {
    if (!handles || !actions || n_envs <= 0) return;
    int32_t n_threads = num_threads;
    if (n_threads <= 0) {
        unsigned int hc = std::thread::hardware_concurrency();
        n_threads = (hc > 0) ? static_cast<int32_t>(hc) : 2;
    }
    n_threads = std::max(1, std::min(n_threads, n_envs));
    if (n_threads <= 1) {
        for (int32_t i = 0; i < n_envs; ++i) {
            auto* h = static_cast<CppEnvHandle*>(handles[i]);
            if (h) {
                h->step_env(
                    actions[i],
                    ticks_per_step,
                    out_obs_flat + static_cast<size_t>(i) * obs_stride,
                    out_rewards + i,
                    out_dones + i,
                    out_masks_flat + static_cast<size_t>(i) * mask_stride
                );
            }
        }
        return;
    }
    std::atomic<int32_t> next_i{0};
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(n_threads));
    for (int32_t ti = 0; ti < n_threads; ++ti) {
        workers.emplace_back([&]() {
            while (true) {
                int32_t i = next_i.fetch_add(1, std::memory_order_relaxed);
                if (i >= n_envs) break;
                auto* h = static_cast<CppEnvHandle*>(handles[i]);
                if (h) {
                    h->step_env(
                        actions[i],
                        ticks_per_step,
                        out_obs_flat + static_cast<size_t>(i) * obs_stride,
                        out_rewards + i,
                        out_dones + i,
                        out_masks_flat + static_cast<size_t>(i) * mask_stride
                    );
                }
            }
        });
    }
    for (auto& th : workers) th.join();
}

}  // extern "C"
