// Lightweight C++17 tactical Arknights rollout simulator (v3: open-loop + interactive real-time SimSession).
// Compiled with:
//   g++ -std=c++17 -O3 -march=native -Wall -Wextra -fno-exceptions -fno-rtti -shared -fPIC src/fast_sim.cpp -o src/libstonefish_sim.so

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

extern "C" {

// dmg_type encoding: 0 = PHYS, 1 = ARTS, 2 = TRUE
// sp_mode encoding: 0 = TIME, 1 = ATTACK, 2 = DEFENSIVE, 3 = PASSIVE
// skill_trigger encoding: 0 = AUTO_OR_PASSIVE (0 clicks), 1 = MANUAL_INFINITE (1 click), 2 = MANUAL_TIMED

// rt_advance event wakeup bitmask
static constexpr int32_t EV_DONE           = 1 << 0;
static constexpr int32_t EV_LEAK           = 1 << 1;
static constexpr int32_t EV_ALLY_DEATH     = 1 << 2;
static constexpr int32_t EV_LOW_HP         = 1 << 3;
static constexpr int32_t EV_DP_UNLOCK      = 1 << 4;
static constexpr int32_t EV_SKILL_READY    = 1 << 5;
static constexpr int32_t EV_REDEPLOY_READY = 1 << 6;
static constexpr int32_t EV_NEAR_GOAL      = 1 << 7;

struct CRouteStep {
    float col;
    float row;
    float wait_sec;
    int32_t teleport_jump;
};

struct CRouteMeta {
    int32_t offset;
    int32_t length;
    int32_t is_fly;
};

struct CSpawnSpec {
    float spawn_time;
    int32_t route_idx;
    int32_t type_slot;  // index into top-Ne ENEMY token array, or -1
    float max_hp;
    float atk;
    float defense;
    float res;
    float move_speed;
    float attack_interval;
    float range_radius;
    int32_t block_cost;
    int32_t lp_reduce;
    int32_t dmg_type;
    int32_t is_aerial;
    int32_t is_stealth;
    int32_t is_ranged;
    int32_t has_revive;
    float revive_hp_ratio;
    float revive_invuln;
    float splash_radius;
    float hp_regen;
    int32_t death_spawn_count;
    float death_boom_atk_scale;
    float death_boom_radius;
    int32_t wave_idx;
    float rel_spawn_time;
    float wave_pre_delay;
    float wave_post_delay;
    float wave_max_wait;
    int32_t multi_target_count;
    int32_t hit_count;
    float def_ignore_pct;
    float res_ignore_flat;
};

struct CAllySpec {
    int32_t row;
    int32_t col;
    float cost;
    float max_hp;
    float defense;
    float skill_defense;
    float res;
    float skill_res;
    int32_t block_cnt;
    int32_t skill_block_cnt;
    float base_atk;         // per-hit ATK
    int32_t base_hits;
    float base_interval;
    int32_t base_targets;
    int32_t base_dmg_type;
    float base_splash;
    float skill_atk;        // per-hit ATK
    int32_t skill_hits;
    float skill_interval;
    int32_t skill_targets;
    int32_t skill_dmg_type;
    float skill_splash;
    float sp_cost;
    float init_sp;
    int32_t sp_mode;
    int32_t skill_trigger;
    float skill_duration;
    float skill_dp_gain;
    float hp_regen;
    float skill_hp_regen;
    float respawn_time;
    float retreat_refund_ratio;  // 0.5 normal, 1.0 charger vanguard
    float dp_on_kill;            // 1.0 charger vanguard
    float dp_on_hit;             // 1.0 agent vanguard
    int32_t can_hit_air;
    int32_t air_priority;
    int32_t is_heal;
    int32_t skill_is_heal;
    int32_t reveals_stealth;
    int32_t is_fast_redeploy;
    int32_t cannot_be_healed;
    int32_t no_redeploy_cost_inc;
    int32_t uses_deploy_limit;   // 0 for 1* robots
    int32_t base_range_offset;
    int32_t base_range_len;
    int32_t skill_range_offset;
    int32_t skill_range_len;
    int32_t taunt_level;
    float dmg_reduction;
    float skill_dmg_reduction;
    float dodge_prob;
    int32_t innate_stealth;
    int32_t skill_stealth;
    float global_regen_hps;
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
    int32_t manual_skill_casts;
    int32_t deployed_count;          // total deploy events (incl. redeploys)
    int32_t unique_deployed_count;   // distinct operators ever deployed
    int32_t retreat_count;
    int32_t redeploy_count;
    int32_t save_retreat_count;      // retreats while HP < 38% & recently damaged
    float duration_sec;
    float damage_ratio;
    float total_dp_spent;
    float min_ally_hp_ratio;
    float peak_dp_wait_sec;
};

struct CStepDelta {
    int32_t event_mask;
    int32_t delta_kills;
    int32_t delta_leaks;
    int32_t delta_deaths;
    float delta_damage_ratio;
    float elapsed_sec;
    float cur_time;
    float cur_dp;
};

struct CFailDiag {
    int32_t kind = 0;            // 0 = none, 1 = first leak, 2 = first ally death
    int32_t route_idx = -1;      // packed route index (for leak) or -1
    int32_t ally_u = -1;         // dying ally pool slot u (for ally death) or -1
    int32_t row = -1;            // leaking enemy row or dying ally row
    int32_t col = -1;            // leaking enemy col or dying ally col
    int32_t enemy_fly = 0;       // 1 if leaking enemy is aerial
    int32_t enemy_stealth = 0;   // 1 if leaking enemy is stealth
    float fail_time = -1.0f;     // simulation time t of first failure
    float enemy_def = 0.0f;
    float enemy_res = 0.0f;
    float enemy_hp_rem = 0.0f;
    float enemy_max_hp = 0.0f;
};

static inline float calc_hit_damage(float atk_per_hit, int32_t hits, int32_t dmg_type, float target_def, float target_res) {
    if (atk_per_hit <= 0.0f || hits <= 0) return 0.0f;
    float one = 0.0f;
    if (dmg_type == 2) {
        one = atk_per_hit;  // TRUE
    } else if (dmg_type == 1) {
        float r = std::clamp(target_res, 0.0f, 95.0f);
        one = std::max(atk_per_hit * 0.05f, atk_per_hit * (1.0f - r * 0.01f));
    } else {
        one = std::max(atk_per_hit * 0.05f, atk_per_hit - std::max(0.0f, target_def));
    }
    return one * static_cast<float>(hits);
}

static inline float next_deploy_cost(const CAllySpec& as, int32_t deploy_count) {
    if (deploy_count <= 0 || as.no_redeploy_cost_inc != 0) return as.cost;
    if (deploy_count == 1) return std::floor(as.cost * 1.5f);
    return std::floor(as.cost * 2.0f);
}

// =========================================================================
// Shared Interactive Battle Engine (`SimSession`)
// =========================================================================

struct PoolSlotState {
    int32_t state;           // 0 = READY, 1 = DEPLOYED, 2 = COOLDOWN
    int32_t tile_idx;        // index in env's deployable tile array (-1 if not deployed)
    int32_t row;
    int32_t col;
    int32_t dir;
    int32_t deploy_seq;
    int32_t deploy_count;
    int32_t used_block;
    bool ever_deployed;
    bool inf_active;
    bool power_strike_ready;
    bool low_hp_notified;
    bool skill_ready_notified;
    float last_paid_cost;
    float cooldown_left;
    float hp;
    float recent_dmg;        // decaying ~2s window of damage taken
    float atk_cd;
    float sp;
    float skill_left;
    float time_on_field;
    float tile_def_mult;
    float tile_regen_hps;
    float tile_hazard_dps;
    float tile_air_mult;
    bool tile_camo;
};

struct EnemyState {
    int32_t spec_idx;
    int32_t route_idx;
    int32_t step_idx;
    int32_t block_cost;
    int32_t wave_idx;
    float col;
    float row;
    float hp;
    float max_hp;
    float atk;
    float move_speed;
    float wait_left;
    float atk_cd;
    float revive_invuln;
    int32_t blocked_by;  // pool slot index u, or -1
    bool alive;
    bool leaked;
    bool revived;
    bool stealth;
    bool near_goal_notified;
    bool is_spawned_child;
};

struct PendingBoom {
    float col;
    float row;
    float radius;
    float arts_atk;
};

struct SimSnapshot {
    int32_t num_pool = 0;
    std::vector<PoolSlotState> slots;
    std::vector<uint8_t> base_mask;
    std::vector<uint8_t> skill_mask;
    std::vector<int32_t> occ_grid;
    std::vector<uint8_t> dmg_cov_cnt;
    std::vector<uint8_t> heal_cov_cnt;
    std::vector<uint8_t> stealth_grid;
    std::vector<EnemyState> enemies;
    std::vector<uint8_t> was_affordable;
    int32_t next_spawn = 0;
    int32_t deploy_seq = 0;
    int32_t active_deploy_used = 0;
    int32_t lp = 1;
    int32_t killed = 0;
    int32_t leaked = 0;
    int32_t ally_deaths = 0;
    int32_t manual_casts = 0;
    int32_t total_deploys = 0;
    int32_t unique_deployed = 0;
    int32_t retreat_count = 0;
    int32_t redeploy_count = 0;
    int32_t save_retreat_count = 0;
    int32_t alive_enemies = 0;
    int32_t spawned_extra = 0;
    float extra_enemy_hp = 0.0f;
    float dp = 0.0f;
    float total_dp_spent = 0.0f;
    float damage_dealt = 0.0f;
    float min_hp_ratio = 1.0f;
    float cur_dp_wait = 0.0f;
    float peak_dp_wait = 0.0f;
    float t = 0.0f;
    bool done = false;
    bool any_reveal_ally = false;
    int32_t active_wave_idx = 0;
    float wave_start_t = 0.0f;
    bool wave_spawns_done = false;
    float wave_done_at_t = 0.0f;
    float max_t = 90.0f;
    CFailDiag first_fail{};
};

struct WaveMeta {
    float pre_delay = 0.0f;
    float post_delay = 0.0f;
    float max_wait = -1.0f;
    bool valid = false;
};

struct SimSession {
    CStageConfig cfg{};
    int32_t rows = 1;
    int32_t cols = 1;
    int32_t grid_size = 1;
    int32_t max_lp = 1;
    int32_t char_limit = 1;
    int32_t num_enemy_types = 1;
    float dt = 0.25f;
    float last_spawn_t = 0.0f;
    float base_max_t = 90.0f;
    float max_t = 90.0f;
    float total_enemy_hp = 1.0f;

    // Immutable stage data
    std::vector<CRouteStep> route_steps;
    std::vector<CRouteMeta> routes;
    std::vector<CSpawnSpec> spawns;
    std::vector<WaveMeta> wave_metas;
    bool use_dynamic_waves = false;
    std::vector<int32_t> type_total_counts;
    std::vector<float> tile_def_mult;
    std::vector<float> tile_regen_hps;
    std::vector<float> tile_hazard_dps;
    std::vector<float> tile_air_mult;
    std::vector<uint8_t> tile_camo;
    // Per-route unique flat cell list for fast upcoming-wave threat projection
    std::vector<std::vector<int32_t>> route_cells;

    // Active pool (re-loaded on rt_reset)
    int32_t num_pool = 0;
    std::vector<CAllySpec> specs;
    std::vector<PoolSlotState> slots;
    std::vector<uint8_t> base_mask;    // [num_pool * grid_size]
    std::vector<uint8_t> skill_mask;   // [num_pool * grid_size]
    std::vector<int32_t> occ_grid;     // [grid_size] -> slot u or -1
    std::vector<uint8_t> dmg_cov_cnt;  // [grid_size] live count of deployed non-healers covering cell
    std::vector<uint8_t> heal_cov_cnt; // [grid_size] live count of deployed healers covering cell
    std::vector<uint8_t> stealth_grid; // [grid_size]

    // Battle state
    std::vector<EnemyState> enemies;
    std::vector<EnemyState> pending_children;
    std::vector<PendingBoom> pending_booms;
    std::vector<int32_t> target_buf;
    int32_t next_spawn = 0;
    int32_t deploy_seq = 0;
    int32_t active_deploy_used = 0;
    int32_t lp = 1;
    int32_t killed = 0;
    int32_t leaked = 0;
    int32_t ally_deaths = 0;
    int32_t manual_casts = 0;
    int32_t total_deploys = 0;
    int32_t unique_deployed = 0;
    int32_t retreat_count = 0;
    int32_t redeploy_count = 0;
    int32_t save_retreat_count = 0;
    int32_t alive_enemies = 0;
    int32_t spawned_extra = 0;
    float extra_enemy_hp = 0.0f;
    float dp = 0.0f;
    float total_dp_spent = 0.0f;
    float damage_dealt = 0.0f;
    float min_hp_ratio = 1.0f;
    float cur_dp_wait = 0.0f;
    float peak_dp_wait = 0.0f;
    float t = 0.0f;
    bool done = false;
    bool any_reveal_ally = false;
    bool auto_fire_manual_skills = false;  // false in interactive v3; true in legacy open-loop simulate_battle
    int32_t active_wave_idx = 0;
    float wave_start_t = 0.0f;
    bool wave_spawns_done = false;
    float wave_done_at_t = 0.0f;
    CFailDiag first_fail{};
    std::vector<uint8_t> was_affordable;

    // Reusable zero-malloc scratch buffers for rt_fill_obs
    mutable std::vector<float> scr_ecnt;
    mutable std::vector<float> scr_ehp;
    mutable std::vector<int32_t> scr_t_alive;
    mutable std::vector<int32_t> scr_t_rem;
    mutable std::vector<int32_t> scr_t_unblk;
    mutable std::vector<float> scr_t_prog;

    // Helpers
    void rebuild_reveal_flag() {
        any_reveal_ally = false;
        for (int32_t u = 0; u < num_pool; ++u) {
            if (slots[u].state == 1 && specs[u].reveals_stealth != 0) {
                any_reveal_ally = true;
                return;
            }
        }
    }

    void add_slot_coverage(int32_t u, int delta) {
        const uint8_t* bm = base_mask.data() + static_cast<size_t>(u) * grid_size;
        uint8_t* dst = (specs[u].is_heal != 0) ? heal_cov_cnt.data() : dmg_cov_cnt.data();
        for (int32_t c = 0; c < grid_size; ++c) {
            if (bm[c]) {
                int v = static_cast<int>(dst[c]) + delta;
                dst[c] = static_cast<uint8_t>(std::clamp(v, 0, 255));
            }
        }
    }

    void remove_slot_from_field(int32_t u, bool voluntary, bool& was_save_retreat) {
        PoolSlotState& s = slots[u];
        const CAllySpec& as = specs[u];
        was_save_retreat = false;
        if (s.state != 1) return;

        if (voluntary) {
            float hpr = s.hp / std::max(1.0f, as.max_hp);
            if (hpr < 0.38f && s.recent_dmg > 1.0f) {
                was_save_retreat = true;
                save_retreat_count++;
            }
            float refund = std::floor(s.last_paid_cost * std::clamp(as.retreat_refund_ratio, 0.0f, 1.0f));
            dp = std::min(cfg.max_dp, dp + refund);
            retreat_count++;
        } else if (as.uses_deploy_limit >= 0) {
            ally_deaths++;
            min_hp_ratio = 0.0f;
        }

        if (s.row >= 0 && s.row < rows && s.col >= 0 && s.col < cols) {
            int32_t cell = s.row * cols + s.col;
            if (occ_grid[cell] == u) occ_grid[cell] = -1;
        }
        add_slot_coverage(u, -1);

        if (as.uses_deploy_limit > 0) {
            active_deploy_used = std::max(0, active_deploy_used - 1);
        }
        s.state = 2;  // COOLDOWN
        s.tile_idx = -1;
        s.used_block = 0;
        s.skill_left = 0.0f;
        s.inf_active = false;
        s.power_strike_ready = false;
        s.low_hp_notified = false;
        s.skill_ready_notified = false;
        s.hp = 0.0f;
        s.recent_dmg = 0.0f;
        s.sp = 0.0f;
        s.time_on_field = 0.0f;
        s.cooldown_left = std::max(1.0f, as.respawn_time);

        for (auto& e : enemies) {
            if (e.alive && e.blocked_by == u) {
                e.blocked_by = -1;
            }
        }
        if (as.reveals_stealth != 0) rebuild_reveal_flag();
    }

    int32_t count_enemies_in_range(int32_t u, bool use_skill_mask, float* out_hp_sum = nullptr) const {
        const PoolSlotState& s = slots[u];
        const CAllySpec& as = specs[u];
        if (s.state != 1) {
            if (out_hp_sum) *out_hp_sum = 0.0f;
            return 0;
        }
        const uint8_t* m = (use_skill_mask ? skill_mask.data() : base_mask.data())
                           + static_cast<size_t>(u) * grid_size;
        int32_t cnt = 0;
        float hp_sum = 0.0f;
        for (const auto& e : enemies) {
            if (!e.alive || e.revive_invuln > 0.0f) continue;
            const CSpawnSpec& sp = spawns[e.spec_idx];
            if (sp.is_aerial && !as.can_hit_air) continue;
            int32_t er = std::clamp(static_cast<int32_t>(std::lround(e.row)), 0, rows - 1);
            int32_t ec = std::clamp(static_cast<int32_t>(std::lround(e.col)), 0, cols - 1);
            int32_t cell = er * cols + ec;
            if (e.stealth && e.blocked_by < 0 && (!any_reveal_ally || !stealth_grid[cell])) continue;
            if (e.blocked_by != u && !m[cell]) continue;
            cnt++;
            hp_sum += e.hp;
        }
        if (out_hp_sum) *out_hp_sum = hp_sum;
        return cnt;
    }

    int32_t count_injured_allies_in_range(int32_t u, bool use_skill_mask, float thresh, float* out_min_hpr = nullptr) const {
        const PoolSlotState& s = slots[u];
        if (s.state != 1) {
            if (out_min_hpr) *out_min_hpr = 1.0f;
            return 0;
        }
        const uint8_t* m = (use_skill_mask ? skill_mask.data() : base_mask.data())
                           + static_cast<size_t>(u) * grid_size;
        int32_t cnt = 0;
        float mh = 1.0f;
        for (int32_t v = 0; v < num_pool; ++v) {
            const PoolSlotState& al = slots[v];
            if (al.state != 1) continue;
            const CAllySpec& als = specs[v];
            if (als.cannot_be_healed != 0 && v != u) continue;
            int32_t cell = al.row * cols + al.col;
            if (cell < 0 || cell >= grid_size || !m[cell]) continue;
            float r = al.hp / std::max(1.0f, als.max_hp);
            if (r < mh) mh = r;
            if (r < thresh) cnt++;
        }
        if (out_min_hpr) *out_min_hpr = mh;
        return cnt;
    }

    bool can_activate_manual_skill(int32_t u) const {
        if (u < 0 || u >= num_pool) return false;
        const PoolSlotState& s = slots[u];
        const CAllySpec& as = specs[u];
        if (s.state != 1) return false;
        if (as.skill_trigger == 0) return false;  // AUTO/PASSIVE/S0 fires automatically
        if (as.sp_cost <= 0.0f || as.sp_mode == 3) return false;
        if (s.skill_left > 0.0f || s.inf_active || s.power_strike_ready) return false;
        return (s.sp + 1e-4f >= as.sp_cost);
    }

    bool trigger_skill_now(int32_t u, bool count_manual) {
        PoolSlotState& s = slots[u];
        const CAllySpec& as = specs[u];
        if (as.skill_trigger == 1 || as.skill_duration >= 900.0f) {
            s.sp = 0.0f;
            s.inf_active = true;
            if (count_manual && as.skill_trigger != 0) manual_casts++;
            return true;
        }
        if (as.skill_duration > 0.0f) {
            s.sp = 0.0f;
            s.skill_left = as.skill_duration;
            if (count_manual && as.skill_trigger == 2) manual_casts++;
            return true;
        }
        if (as.skill_dp_gain > 0.0f) {
            s.sp = 0.0f;
            dp = std::min(cfg.max_dp, dp + as.skill_dp_gain);
            if (count_manual && as.skill_trigger == 2) manual_casts++;
            if (as.skill_atk * as.skill_hits > as.base_atk * as.base_hits * 1.05f || as.skill_targets > as.base_targets) {
                s.power_strike_ready = true;
            }
            return true;
        }
        // Power-strike / instant nuke / instant heal
        s.power_strike_ready = true;
        if (count_manual && as.skill_trigger == 2) {
            s.sp = 0.0f;
            manual_casts++;
        }
        return true;
    }

    void deal_enemy_dmg(EnemyState& e, float raw_dmg, int32_t attacker_u) {
        if (!e.alive || e.revive_invuln > 0.0f || raw_dmg <= 0.0f) return;
        float actual = std::min(e.hp, raw_dmg);
        e.hp -= raw_dmg;
        damage_dealt += actual;
        if (e.hp <= 0.0f) {
            const CSpawnSpec& sp = spawns[e.spec_idx];
            if (sp.has_revive && !e.revived && !e.is_spawned_child) {
                e.revived = true;
                e.hp = std::max(1.0f, e.max_hp * sp.revive_hp_ratio);
                e.revive_invuln = std::max(0.0f, sp.revive_invuln);
                if (e.blocked_by >= 0 && slots[e.blocked_by].state == 1) {
                    slots[e.blocked_by].used_block = std::max(0, slots[e.blocked_by].used_block - e.block_cost);
                }
                e.blocked_by = -1;
            } else {
                e.alive = false;
                killed++;
                if (cfg.global_kill_dp > 0.0f) {
                    dp = std::min(cfg.max_dp, dp + cfg.global_kill_dp);
                }
                if (attacker_u >= 0 && attacker_u < num_pool && specs[attacker_u].dp_on_kill > 0.0f) {
                    dp = std::min(cfg.max_dp, dp + specs[attacker_u].dp_on_kill);
                }
                if (e.blocked_by >= 0 && slots[e.blocked_by].state == 1) {
                    slots[e.blocked_by].used_block = std::max(0, slots[e.blocked_by].used_block - e.block_cost);
                }
                e.blocked_by = -1;
                if (sp.death_boom_atk_scale > 0.0f) {
                    float brad = std::max(1.0f, sp.death_boom_radius > 0.0f ? sp.death_boom_radius : 1.45f) + 0.1f;
                    pending_booms.push_back(PendingBoom{e.col, e.row, brad, e.atk * sp.death_boom_atk_scale});
                }
                // Match battle_sim.py exact death-split / summon on death (buffered to avoid reallocation mid-loop)
                if (sp.death_spawn_count > 0 && !e.is_spawned_child) {
                    float ch_hp = std::max(200.0f, sp.max_hp * 0.35f);
                    float ch_atk = std::max(50.0f, sp.atk * 0.65f);
                    float ch_spd = std::min(1.1f, std::max(0.05f, sp.move_speed) * 1.1f);
                    for (int32_t ci = 0; ci < sp.death_spawn_count; ++ci) {
                        EnemyState ch{};
                        ch.spec_idx = e.spec_idx;
                        ch.route_idx = e.route_idx;
                        ch.step_idx = e.step_idx;
                        ch.block_cost = 1;
                        ch.col = e.col;
                        ch.row = e.row;
                        ch.hp = ch_hp;
                        ch.max_hp = ch_hp;
                        ch.atk = ch_atk;
                        ch.move_speed = ch_spd;
                        ch.blocked_by = -1;
                        ch.alive = true;
                        ch.stealth = (sp.is_stealth != 0);
                        ch.is_spawned_child = true;
                        pending_children.push_back(ch);
                        spawned_extra++;
                        extra_enemy_hp += ch_hp;
                    }
                }
            }
        }
    }

    bool is_ally_untargetable_ranged(int32_t u) const {
        const PoolSlotState& s = slots[u];
        const CAllySpec& as = specs[u];
        if (s.tile_camo && s.used_block == 0) return true;
        if (as.innate_stealth != 0) return true;
        if (as.skill_stealth != 0 && (s.skill_left > 0.0f || s.inf_active)) return true;
        return false;
    }

    int32_t deal_ally_dmg(
        int32_t u,
        float raw_atk,
        int32_t dmg_type,
        bool is_hazard = false,
        float def_ignore_pct = 0.0f,
        float res_ignore_flat = 0.0f
    ) {
        PoolSlotState& s = slots[u];
        if (s.state != 1) return 0;
        const CAllySpec& as = specs[u];
        const bool sk_on = (s.skill_left > 0.0f || s.inf_active);
        float d = 0.0f;
        if (is_hazard) {
            d = raw_atk;
        } else {
            float raw_def = (sk_on ? as.skill_defense : as.defense) * s.tile_def_mult;
            float eff_def = (dmg_type == 1) ? 0.0f : raw_def * std::max(0.0f, 1.0f - def_ignore_pct);
            float eff_res = std::max(0.0f, (sk_on ? as.skill_res : as.res) - res_ignore_flat);
            d = calc_hit_damage(raw_atk, 1, dmg_type, eff_def, eff_res);
            if (dmg_type != 2) {
                if (as.dmg_reduction > 0.0f) d *= std::max(0.20f, 1.0f - as.dmg_reduction);
                if (sk_on && as.skill_dmg_reduction > 0.0f) d *= std::max(0.20f, 1.0f - as.skill_dmg_reduction);
                if (as.dodge_prob > 0.0f) d *= std::max(0.25f, 1.0f - as.dodge_prob);
            }
        }
        if (d <= 0.0f) return 0;
        s.hp -= d;
        s.recent_dmg += d;
        const bool is_helper = (as.uses_deploy_limit < 0);
        float ratio = std::max(0.0f, s.hp / std::max(1.0f, as.max_hp));
        if (!is_helper && ratio < min_hp_ratio) min_hp_ratio = ratio;

        int32_t ev = 0;
        if (!is_hazard && as.sp_mode == 2 && s.skill_left <= 0.0f && !s.inf_active && !s.power_strike_ready && as.sp_cost > 0.0f) {
            s.sp = std::min(as.sp_cost, s.sp + 1.0f);
        }
        if (s.hp <= 0.0f) {
            int32_t d_row = s.row;
            int32_t d_col = s.col;
            bool dummy = false;
            remove_slot_from_field(u, false, dummy);
            if (!is_helper) {
                if (first_fail.kind == 0) {
                    first_fail.kind = 2;
                    first_fail.route_idx = -1;
                    first_fail.ally_u = u;
                    first_fail.row = d_row;
                    first_fail.col = d_col;
                    first_fail.enemy_fly = 0;
                    first_fail.enemy_stealth = 0;
                    first_fail.fail_time = t;
                    first_fail.enemy_def = 0.0f;
                    first_fail.enemy_res = 0.0f;
                    first_fail.enemy_hp_rem = 0.0f;
                    first_fail.enemy_max_hp = 0.0f;
                }
                ev |= EV_ALLY_DEATH;
            }
        } else if (!is_helper && ratio < 0.38f && !s.low_hp_notified) {
            s.low_hp_notified = true;
            ev |= EV_LOW_HP;
        }
        return ev;
    }

    int32_t tick_one() {
        if (done) return EV_DONE;
        int32_t ev = 0;

        t += dt;
        dp = std::min(cfg.max_dp, dp + cfg.dp_rate * dt);

        // Cooldown decay + redeploy wakeup & recent_dmg decay
        const float dmg_decay = std::exp(-dt * 0.5f);
        for (int32_t u = 0; u < num_pool; ++u) {
            PoolSlotState& s = slots[u];
            if (s.state == 2) {
                s.cooldown_left = std::max(0.0f, s.cooldown_left - dt);
                if (s.cooldown_left <= 0.0f) {
                    s.state = 0;
                    float nc = next_deploy_cost(specs[u], s.deploy_count);
                    if (specs[u].uses_deploy_limit >= 0) {
                        bool slot_ok = (specs[u].uses_deploy_limit == 0) || (active_deploy_used < char_limit);
                        if (slot_ok && dp + 1e-4f >= nc) {
                            ev |= EV_REDEPLOY_READY;
                        }
                        was_affordable[u] = (dp + 1e-4f >= nc) ? 1 : 0;
                    }
                }
            } else if (s.state == 1) {
                s.time_on_field += dt;
                s.recent_dmg *= dmg_decay;
                if (s.low_hp_notified && s.hp >= specs[u].max_hp * 0.55f) {
                    s.low_hp_notified = false;
                }
            } else {
                float nc = next_deploy_cost(specs[u], s.deploy_count);
                uint8_t aff = (dp + 1e-4f >= nc) ? 1 : 0;
                if (aff && !was_affordable[u] && specs[u].uses_deploy_limit >= 0) {
                    bool slot_ok = (specs[u].uses_deploy_limit == 0) || (active_deploy_used < char_limit);
                    if (slot_ok) ev |= EV_DP_UNLOCK;
                }
                was_affordable[u] = aff;
            }
        }

        // Spawn enemies due at time t (dynamic multi-wave gating when stage has >= 2 waves)
        auto spawn_from_spec = [&](int32_t spec_i) {
            const CSpawnSpec& sp = spawns[spec_i];
            EnemyState e{};
            e.spec_idx = spec_i;
            e.route_idx = sp.route_idx;
            e.step_idx = 0;
            e.block_cost = sp.block_cost;
            e.wave_idx = sp.wave_idx;
            if (sp.route_idx >= 0 && sp.route_idx < static_cast<int32_t>(routes.size()) && routes[sp.route_idx].length > 0) {
                const CRouteStep& s0 = route_steps[routes[sp.route_idx].offset];
                e.col = s0.col;
                e.row = s0.row;
                e.wait_left = s0.wait_sec;
            }
            e.max_hp = std::max(1.0f, sp.max_hp);
            e.hp = e.max_hp;
            e.atk = sp.atk;
            e.move_speed = std::max(0.05f, sp.move_speed);
            e.blocked_by = -1;
            e.alive = true;
            e.stealth = (sp.is_stealth != 0);
            e.is_spawned_child = false;
            enemies.push_back(e);
        };

        if (use_dynamic_waves) {
            if (!wave_spawns_done) {
                if (next_spawn >= static_cast<int32_t>(spawns.size()) || spawns[next_spawn].wave_idx > active_wave_idx) {
                    wave_spawns_done = true;
                    wave_done_at_t = t;
                }
            }
            if (wave_spawns_done && next_spawn < static_cast<int32_t>(spawns.size())) {
                WaveMeta cur_ws{};
                if (active_wave_idx >= 0 && active_wave_idx < static_cast<int32_t>(wave_metas.size()) && wave_metas[active_wave_idx].valid) {
                    cur_ws = wave_metas[active_wave_idx];
                }
                bool wave_alive = false;
                for (const auto& en : enemies) {
                    if (en.alive && !en.is_spawned_child && en.wave_idx <= active_wave_idx) {
                        wave_alive = true;
                        break;
                    }
                }
                bool wait_expired = (cur_ws.max_wait >= 0.0f) && ((t - wave_done_at_t) >= cur_ws.max_wait - 1e-5f);
                if (!wave_alive || wait_expired) {
                    int32_t next_w = spawns[next_spawn].wave_idx;
                    WaveMeta nxt_ws{};
                    if (next_w >= 0 && next_w < static_cast<int32_t>(wave_metas.size()) && wave_metas[next_w].valid) {
                        nxt_ws = wave_metas[next_w];
                    }
                    active_wave_idx = next_w;
                    wave_start_t = t + cur_ws.post_delay + nxt_ws.pre_delay;
                    wave_spawns_done = false;
                    float rem_rel = 0.0f;
                    for (int32_t k = next_spawn; k < static_cast<int32_t>(spawns.size()); ++k) {
                        if (spawns[k].wave_idx == active_wave_idx) {
                            rem_rel = std::max(rem_rel, spawns[k].rel_spawn_time);
                        }
                    }
                    max_t = std::max(max_t, std::min(900.0f, wave_start_t + rem_rel + 120.0f));
                }
            }
            while (next_spawn < static_cast<int32_t>(spawns.size()) && spawns[next_spawn].wave_idx <= active_wave_idx) {
                const CSpawnSpec& sp = spawns[next_spawn];
                if (wave_start_t + sp.rel_spawn_time > t + 1e-5f) break;
                spawn_from_spec(next_spawn);
                next_spawn++;
            }
        } else {
            while (next_spawn < static_cast<int32_t>(spawns.size()) && spawns[next_spawn].spawn_time <= t + 1e-5f) {
                spawn_from_spec(next_spawn);
                next_spawn++;
            }
        }

        // Stealth reveal grid
        if (any_reveal_ally) {
            std::fill(stealth_grid.begin(), stealth_grid.end(), 0);
            for (int32_t u = 0; u < num_pool; ++u) {
                const PoolSlotState& s = slots[u];
                if (s.state != 1 || !specs[u].reveals_stealth) continue;
                const bool sk_on = (s.skill_left > 0.0f || s.inf_active);
                const uint8_t* m = (sk_on ? skill_mask.data() : base_mask.data())
                                   + static_cast<size_t>(u) * grid_size;
                for (int32_t c = 0; c < grid_size; ++c) stealth_grid[c] |= m[c];
            }
        }

        // Dynamic block-cap release when an active skill lowers block count (e.g., Flagbearer S1: block 1 -> 0).
        for (int32_t u = 0; u < num_pool; ++u) {
            PoolSlotState& s = slots[u];
            if (s.state != 1 || s.used_block <= 0) continue;
            const CAllySpec& as = specs[u];
            int32_t cap = (s.skill_left > 0.0f || s.inf_active) ? as.skill_block_cnt : as.block_cnt;
            if (s.used_block <= cap) continue;
            for (auto& be : enemies) {
                if (be.alive && be.blocked_by == u) {
                    be.blocked_by = -1;
                    s.used_block = std::max(0, s.used_block - be.block_cost);
                    if (s.used_block <= cap) break;
                }
            }
        }

        // Enemy movement, revive timers, regen, blocking & leaks
        alive_enemies = 0;
        for (auto& e : enemies) {
            if (!e.alive) continue;
            const CSpawnSpec& sp = spawns[e.spec_idx];
            if (e.revive_invuln > 0.0f) {
                e.revive_invuln = std::max(0.0f, e.revive_invuln - dt);
                alive_enemies++;
                continue;
            }
            if (sp.hp_regen > 0.0f && e.hp < e.max_hp) {
                e.hp = std::min(e.max_hp, e.hp + sp.hp_regen * dt);
            } else if (sp.hp_regen < 0.0f) {
                deal_enemy_dmg(e, -sp.hp_regen * dt, -1);
                if (!e.alive || e.revive_invuln > 0.0f) {
                    if (e.alive) alive_enemies++;
                    continue;
                }
            }

            if (e.blocked_by < 0 && !sp.is_aerial && e.block_cost > 0) {
                int32_t best_u = -1;
                float best_d2 = 0.54f * 0.54f;
                for (int32_t u = 0; u < num_pool; ++u) {
                    const PoolSlotState& s = slots[u];
                    if (s.state != 1) continue;
                    const CAllySpec& as = specs[u];
                    int32_t cap = (s.skill_left > 0.0f || s.inf_active) ? as.skill_block_cnt : as.block_cnt;
                    if (s.used_block + e.block_cost > cap) continue;
                    float dc = e.col - static_cast<float>(s.col);
                    float dr = e.row - static_cast<float>(s.row);
                    float d2 = dc * dc + dr * dr;
                    if (d2 <= best_d2) {
                        best_d2 = d2;
                        best_u = u;
                    }
                }
                if (best_u >= 0) {
                    e.blocked_by = best_u;
                    slots[best_u].used_block += e.block_cost;
                }
            }

            if (e.blocked_by < 0) {
                if (e.wait_left > 0.0f) {
                    e.wait_left = std::max(0.0f, e.wait_left - dt);
                } else if (e.route_idx >= 0 && e.route_idx < static_cast<int32_t>(routes.size())) {
                    const CRouteMeta& rm = routes[e.route_idx];
                    float move_rem = std::max(0.05f, e.move_speed) * dt;
                    while (move_rem > 1e-5f && e.step_idx + 1 < rm.length) {
                        const CRouteStep& nxt = route_steps[rm.offset + e.step_idx + 1];
                        if (nxt.teleport_jump) {
                            e.col = nxt.col;
                            e.row = nxt.row;
                            e.step_idx++;
                            e.wait_left = nxt.wait_sec;
                            if (e.wait_left > 0.0f) break;
                            continue;
                        }
                        float dc = nxt.col - e.col;
                        float dr = nxt.row - e.row;
                        float dist = std::sqrt(dc * dc + dr * dr);
                        if (dist <= move_rem) {
                            e.col = nxt.col;
                            e.row = nxt.row;
                            move_rem -= dist;
                            e.step_idx++;
                            e.wait_left = nxt.wait_sec;
                            if (e.wait_left > 0.0f) break;
                        } else {
                            float inv = move_rem / dist;
                            e.col += dc * inv;
                            e.row += dr * inv;
                            move_rem = 0.0f;
                        }
                    }
                    if (e.step_idx + 1 >= rm.length && e.wait_left <= 0.0f) {
                        e.alive = false;
                        e.leaked = true;
                        leaked++;
                        if (first_fail.kind == 0) {
                            first_fail.kind = 1;
                            first_fail.route_idx = e.route_idx;
                            first_fail.ally_u = -1;
                            first_fail.row = std::clamp(static_cast<int32_t>(std::lround(e.row)), 0, rows - 1);
                            first_fail.col = std::clamp(static_cast<int32_t>(std::lround(e.col)), 0, cols - 1);
                            first_fail.enemy_fly = (sp.is_aerial != 0 || rm.is_fly != 0) ? 1 : 0;
                            first_fail.enemy_stealth = e.stealth ? 1 : 0;
                            first_fail.fail_time = t;
                            first_fail.enemy_def = sp.defense;
                            first_fail.enemy_res = sp.res;
                            first_fail.enemy_hp_rem = std::max(0.0f, e.hp);
                            first_fail.enemy_max_hp = std::max(1.0f, e.max_hp);
                        }
                        lp -= std::max(1, sp.lp_reduce);
                        ev |= EV_LEAK;
                        continue;
                    }
                    if (!e.near_goal_notified && rm.length > 0) {
                        const CRouteStep& g = route_steps[rm.offset + rm.length - 1];
                        float gdc = g.col - e.col;
                        float gdr = g.row - e.row;
                        if (gdc * gdc + gdr * gdr <= 2.4f * 2.4f && (rm.length - 1 - e.step_idx) <= 3) {
                            e.near_goal_notified = true;
                            ev |= EV_NEAR_GOAL;
                        }
                    }
                }
            }
            alive_enemies++;
        }

        if (lp <= 0) {
            lp = 0;
            done = true;
            return ev | EV_DONE;
        }
        if (next_spawn >= static_cast<int32_t>(spawns.size()) && alive_enemies == 0) {
            done = true;
            return ev | EV_DONE;
        }

        // Ally regen, tile hazard, SP, auto-skills, manual-skill wakeup, and attack/heal
        float total_global_regen = 0.0f;
        for (int32_t v = 0; v < num_pool; ++v) {
            if (slots[v].state == 1 && specs[v].global_regen_hps > 0.0f) {
                total_global_regen += specs[v].global_regen_hps;
            }
        }
        for (int32_t u = 0; u < num_pool; ++u) {
            PoolSlotState& s = slots[u];
            if (s.state != 1) continue;
            const CAllySpec& as = specs[u];

            const bool sk_timed = (s.skill_left > 0.0f || s.inf_active);
            float g_hps = (as.cannot_be_healed != 0) ? 0.0f : total_global_regen;
            float hps = (sk_timed ? as.skill_hp_regen : as.hp_regen) + s.tile_regen_hps + g_hps;
            if (hps > 0.0f && s.hp < as.max_hp) {
                s.hp = std::min(as.max_hp, s.hp + hps * dt);
            }
            if (s.tile_hazard_dps > 0.0f) {
                ev |= deal_ally_dmg(u, s.tile_hazard_dps * dt, 2, true);
                if (s.state != 1) continue;
            }

            if (s.skill_left > 0.0f) {
                if (as.skill_dp_gain > 0.0f && as.skill_duration > 0.0f && !s.inf_active) {
                    dp = std::min(cfg.max_dp, dp + (as.skill_dp_gain / as.skill_duration) * dt);
                }
                s.skill_left = std::max(0.0f, s.skill_left - dt);
                s.skill_ready_notified = false;
            } else if (!s.inf_active && !s.power_strike_ready && as.sp_cost > 0.0f && as.sp_mode != 3) {
                if (as.sp_mode == 0) {
                    s.sp = std::min(as.sp_cost, s.sp + dt);
                }
                if (s.sp + 1e-4f >= as.sp_cost) {
                    if (as.skill_trigger == 0 || auto_fire_manual_skills) {
                        bool should = (as.skill_dp_gain > 0.0f)
                                      || (as.skill_duration <= 0.0f)
                                      || (alive_enemies > 0);
                        if (should) {
                            trigger_skill_now(u, auto_fire_manual_skills && as.skill_trigger != 0);
                        }
                    } else if (!s.skill_ready_notified) {
                        // Interactive mode: wake agent when a manual skill becomes useful!
                        bool useful = (as.skill_dp_gain > 0.0f)
                                      || (as.skill_trigger == 1 && alive_enemies > 0)
                                      || (as.skill_is_heal != 0 && count_injured_allies_in_range(u, true, 0.80f) > 0)
                                      || (as.skill_is_heal == 0 && count_enemies_in_range(u, true) > 0);
                        if (useful) {
                            s.skill_ready_notified = true;
                            ev |= EV_SKILL_READY;
                        }
                    }
                }
            }

            s.atk_cd -= dt;
            if (s.atk_cd > 0.0f) continue;

            const bool use_ps = s.power_strike_ready;
            const bool sk_on = (s.skill_left > 0.0f || s.inf_active || use_ps);
            const bool healing = sk_on ? (as.skill_is_heal != 0) : (as.is_heal != 0);
            const float atk = sk_on ? as.skill_atk : as.base_atk;
            const int32_t hits = std::max(1, sk_on ? as.skill_hits : as.base_hits);
            const float interval = std::max(0.15f, (s.skill_left > 0.0f || s.inf_active) ? as.skill_interval : as.base_interval);
            const int32_t max_tgt = std::max(1, sk_on ? as.skill_targets : as.base_targets);
            const int32_t dmg_type = sk_on ? as.skill_dmg_type : as.base_dmg_type;
            const float splash = sk_on ? as.skill_splash : as.base_splash;
            const uint8_t* mask = (sk_on ? skill_mask.data() : base_mask.data())
                                  + static_cast<size_t>(u) * grid_size;

            target_buf.clear();
            if (healing) {
                for (int32_t v = 0; v < num_pool; ++v) {
                    const PoolSlotState& al = slots[v];
                    if (al.state != 1) continue;
                    const CAllySpec& als = specs[v];
                    if (als.cannot_be_healed != 0 && v != u) continue;
                    if (al.hp >= als.max_hp - 0.5f) continue;
                    int32_t cell = al.row * cols + al.col;
                    if (cell < 0 || cell >= grid_size || !mask[cell]) continue;
                    target_buf.push_back(v);
                }
                if (!target_buf.empty()) {
                    std::sort(target_buf.begin(), target_buf.end(), [&](int32_t i, int32_t j) {
                        return (slots[i].hp / specs[i].max_hp) < (slots[j].hp / specs[j].max_hp);
                    });
                    int32_t cnt = std::min(max_tgt, static_cast<int32_t>(target_buf.size()));
                    float heal_amt = atk * static_cast<float>(hits);
                    for (int32_t k = 0; k < cnt; ++k) {
                        int32_t vi = target_buf[k];
                        slots[vi].hp = std::min(specs[vi].max_hp, slots[vi].hp + heal_amt);
                    }
                    s.atk_cd = interval;
                    if (use_ps) {
                        s.power_strike_ready = false;
                        s.sp = 0.0f;
                    } else if (!sk_on && as.sp_mode == 1 && as.sp_cost > 0.0f) {
                        s.sp = std::min(as.sp_cost, s.sp + 1.0f);
                    }
                } else {
                    s.atk_cd = 0.0f;
                }
            } else {
                if (atk <= 0.0f) {
                    s.atk_cd = 0.0f;
                    continue;
                }
                for (int32_t ei = 0; ei < static_cast<int32_t>(enemies.size()); ++ei) {
                    const EnemyState& e = enemies[ei];
                    if (!e.alive || e.revive_invuln > 0.0f) continue;
                    const CSpawnSpec& sp = spawns[e.spec_idx];
                    if (sp.is_aerial && !as.can_hit_air) continue;
                    int32_t er = std::clamp(static_cast<int32_t>(std::lround(e.row)), 0, rows - 1);
                    int32_t ec = std::clamp(static_cast<int32_t>(std::lround(e.col)), 0, cols - 1);
                    int32_t cell = er * cols + ec;
                    if (e.stealth && e.blocked_by < 0 && (!any_reveal_ally || !stealth_grid[cell])) continue;
                    if (e.blocked_by != u && !mask[cell]) continue;
                    target_buf.push_back(ei);
                }
                if (!target_buf.empty()) {
                    auto prio = [&](int32_t ei) -> float {
                        const EnemyState& e = enemies[ei];
                        const CSpawnSpec& sp = spawns[e.spec_idx];
                        float score = 0.0f;
                        if (e.blocked_by == u) score -= 1000.0f;
                        if (as.air_priority && sp.is_aerial) score -= 500.0f;
                        int32_t rlen = (e.route_idx >= 0 && e.route_idx < static_cast<int32_t>(routes.size()))
                                           ? routes[e.route_idx].length
                                           : 1;
                        score += static_cast<float>(std::max(0, rlen - 1 - e.step_idx));
                        return score;
                    };
                    if (splash > 0.05f) {
                        auto best_it = std::min_element(
                            target_buf.begin(),
                            target_buf.end(),
                            [&](int32_t i, int32_t j) { return prio(i) < prio(j); }
                        );
                        int32_t ti = *best_it;
                        EnemyState& te = enemies[ti];
                        if (te.alive) {
                            const CSpawnSpec& tsp = spawns[te.spec_idx];
                            float atk_eff = tsp.is_aerial ? (atk * s.tile_air_mult) : atk;
                            float tc = te.col;
                            float tr = te.row;
                            deal_enemy_dmg(te, calc_hit_damage(atk_eff, hits, dmg_type, tsp.defense, tsp.res), u);
                            if (as.dp_on_hit > 0.0f) {
                                dp = std::min(cfg.max_dp, dp + as.dp_on_hit);
                            }
                            float sp_r = splash + 0.10f;
                            float s2 = sp_r * sp_r;
                            for (int32_t oi = 0; oi < static_cast<int32_t>(enemies.size()); ++oi) {
                                if (oi == ti) continue;
                                EnemyState& oe = enemies[oi];
                                if (!oe.alive || oe.revive_invuln > 0.0f) continue;
                                const CSpawnSpec& osp = spawns[oe.spec_idx];
                                if (osp.is_aerial && !as.can_hit_air) continue;
                                if (oe.stealth && oe.blocked_by < 0) continue;
                                float dc = oe.col - tc;
                                float dr = oe.row - tr;
                                if (dc * dc + dr * dr <= s2) {
                                    float oa = osp.is_aerial ? (atk * s.tile_air_mult) : atk;
                                    deal_enemy_dmg(oe, calc_hit_damage(oa, hits, dmg_type, osp.defense, osp.res), u);
                                }
                            }
                        }
                    } else {
                        if (static_cast<int32_t>(target_buf.size()) > max_tgt) {
                            std::partial_sort(
                                target_buf.begin(),
                                target_buf.begin() + max_tgt,
                                target_buf.end(),
                                [&](int32_t i, int32_t j) { return prio(i) < prio(j); }
                            );
                        }
                        int32_t cnt = std::min(max_tgt, static_cast<int32_t>(target_buf.size()));
                        for (int32_t k = 0; k < cnt; ++k) {
                            int32_t ti = target_buf[k];
                            EnemyState& te = enemies[ti];
                            if (!te.alive) continue;
                            const CSpawnSpec& tsp = spawns[te.spec_idx];
                            float atk_eff = tsp.is_aerial ? (atk * s.tile_air_mult) : atk;
                            float d = calc_hit_damage(atk_eff, hits, dmg_type, tsp.defense, tsp.res);
                            deal_enemy_dmg(te, d, u);
                            if (as.dp_on_hit > 0.0f) {
                                dp = std::min(cfg.max_dp, dp + as.dp_on_hit);
                            }
                        }
                    }
                    s.atk_cd = interval;
                    if (use_ps) {
                        s.power_strike_ready = false;
                        s.sp = 0.0f;
                    } else if (!sk_on && as.sp_mode == 1 && as.sp_cost > 0.0f) {
                        s.sp = std::min(as.sp_cost, s.sp + 1.0f);
                    }
                } else {
                    s.atk_cd = 0.0f;
                }
            }
        }

        // Flush buffered death explosions & death-split children safely after ally attack loop
        if (!pending_booms.empty()) {
            for (const auto& b : pending_booms) {
                float r2 = b.radius * b.radius;
                for (int32_t u = 0; u < num_pool; ++u) {
                    if (slots[u].state != 1) continue;
                    float dc = static_cast<float>(slots[u].col) - b.col;
                    float dr = static_cast<float>(slots[u].row) - b.row;
                    if (dc * dc + dr * dr <= r2) {
                        ev |= deal_ally_dmg(u, b.arts_atk, 1, false);  // ARTS
                    }
                }
            }
            pending_booms.clear();
        }
        if (!pending_children.empty()) {
            alive_enemies += static_cast<int32_t>(pending_children.size());
            enemies.insert(enemies.end(), pending_children.begin(), pending_children.end());
            pending_children.clear();
        }

        // Enemy attacks against deployed allies
        for (auto& e : enemies) {
            if (!e.alive || e.revive_invuln > 0.0f) continue;
            const CSpawnSpec& sp = spawns[e.spec_idx];
            if (e.atk <= 0.0f) continue;
            e.atk_cd -= dt;
            if (e.atk_cd > 0.0f) continue;

            target_buf.clear();
            bool is_ranged_shot = false;
            if (e.blocked_by >= 0 && slots[e.blocked_by].state == 1) {
                target_buf.push_back(e.blocked_by);
            } else if (sp.is_ranged && sp.range_radius > 0.5f) {
                float r_rad = sp.range_radius + 0.35f;
                float r2 = r_rad * r_rad;
                for (int32_t u = 0; u < num_pool; ++u) {
                    const PoolSlotState& s = slots[u];
                    if (s.state != 1) continue;
                    if (is_ally_untargetable_ranged(u)) continue;
                    float dc = static_cast<float>(s.col) - e.col;
                    float dr = static_cast<float>(s.row) - e.row;
                    if (dc * dc + dr * dr <= r2) {
                        target_buf.push_back(u);
                    }
                }
                if (!target_buf.empty()) {
                    std::sort(target_buf.begin(), target_buf.end(), [&](int32_t a, int32_t b) {
                        if (specs[a].taunt_level != specs[b].taunt_level) {
                            return specs[a].taunt_level > specs[b].taunt_level;
                        }
                        return slots[a].deploy_seq > slots[b].deploy_seq;
                    });
                    int32_t mcnt = std::max(1, sp.multi_target_count);
                    if (static_cast<int32_t>(target_buf.size()) > mcnt) {
                        target_buf.resize(static_cast<size_t>(mcnt));
                    }
                    is_ranged_shot = true;
                }
            }

            if (!target_buf.empty()) {
                int32_t e_hits = std::max(1, sp.hit_count);
                if (is_ranged_shot && sp.splash_radius > 0.05f) {
                    int32_t pri_u = target_buf[0];
                    float tc = static_cast<float>(slots[pri_u].col);
                    float tr = static_cast<float>(slots[pri_u].row);
                    float sp_r = sp.splash_radius + 0.08f;
                    float s2 = sp_r * sp_r;
                    for (int32_t u = 0; u < num_pool; ++u) {
                        if (slots[u].state != 1) continue;
                        float dc = static_cast<float>(slots[u].col) - tc;
                        float dr = static_cast<float>(slots[u].row) - tr;
                        if (u == pri_u || dc * dc + dr * dr <= s2) {
                            for (int32_t eh = 0; eh < e_hits; ++eh) {
                                ev |= deal_ally_dmg(u, e.atk, sp.dmg_type, false, sp.def_ignore_pct, sp.res_ignore_flat);
                            }
                        }
                    }
                } else {
                    for (int32_t tu : target_buf) {
                        for (int32_t eh = 0; eh < e_hits; ++eh) {
                            ev |= deal_ally_dmg(tu, e.atk, sp.dmg_type, false, sp.def_ignore_pct, sp.res_ignore_flat);
                        }
                    }
                }
                e.atk_cd = std::max(0.25f, sp.attack_interval);
            } else {
                e.atk_cd = 0.0f;
            }
        }

        if (t >= max_t) {
            done = true;
            ev |= EV_DONE;
        }
        return ev;
    }

    void fill_result(CSimResult* out) const {
        const int32_t num_spawns = static_cast<int32_t>(spawns.size());
        const int32_t tot_enemies = num_spawns + spawned_extra;
        bool cleared = (lp > 0) && (next_spawn >= num_spawns) && (killed + leaked >= tot_enemies);
        int32_t stars = 0;
        if (cleared) {
            if (leaked == 0 && ally_deaths == 0) stars = 3;
            else if (leaked == 0) stars = 2;
            else stars = 1;
        }
        out->cleared = cleared ? 1 : 0;
        out->stars = stars;
        out->life_points_left = lp;
        out->max_life_points = max_lp;
        out->enemies_killed = killed;
        out->total_enemies = tot_enemies;
        out->leaked_count = leaked;
        out->ally_deaths = ally_deaths;
        out->manual_skill_casts = manual_casts;
        out->deployed_count = total_deploys;
        out->unique_deployed_count = unique_deployed;
        out->retreat_count = retreat_count;
        out->redeploy_count = redeploy_count;
        out->save_retreat_count = save_retreat_count;
        out->duration_sec = t;
        const float denom_hp = total_enemy_hp + extra_enemy_hp;
        out->damage_ratio = (denom_hp > 0.0f) ? std::clamp(damage_dealt / denom_hp, 0.0f, 1.0f) : 1.0f;
        out->total_dp_spent = total_dp_spent;
        out->min_ally_hp_ratio = (total_deploys == 0) ? 0.0f : std::clamp(min_hp_ratio, 0.0f, 1.0f);
        out->peak_dp_wait_sec = peak_dp_wait;
    }
};

// Precompute unique flat grid cells traversed by each route (for O(spawns) upcoming threat).
static void build_route_cells(SimSession* ss) {
    ss->route_cells.assign(ss->routes.size(), {});
    std::vector<uint8_t> seen(static_cast<size_t>(ss->grid_size), 0);
    for (size_t ri = 0; ri < ss->routes.size(); ++ri) {
        const CRouteMeta& rm = ss->routes[ri];
        if (rm.length <= 0) continue;
        std::fill(seen.begin(), seen.end(), 0);
        auto& out = ss->route_cells[ri];
        for (int32_t k = 0; k < rm.length; ++k) {
            const CRouteStep& a = ss->route_steps[rm.offset + k];
            int32_t ar = std::clamp(static_cast<int32_t>(std::lround(a.row)), 0, ss->rows - 1);
            int32_t ac = std::clamp(static_cast<int32_t>(std::lround(a.col)), 0, ss->cols - 1);
            int32_t c0 = ar * ss->cols + ac;
            if (!seen[c0]) {
                seen[c0] = 1;
                out.push_back(c0);
            }
            if (k + 1 < rm.length) {
                const CRouteStep& b = ss->route_steps[rm.offset + k + 1];
                if (b.teleport_jump) continue;
                float dist = std::hypot(b.col - a.col, b.row - a.row);
                int32_t nsub = std::max(1, static_cast<int32_t>(std::ceil(dist * 2.0f)));
                for (int32_t j = 1; j <= nsub; ++j) {
                    float f = static_cast<float>(j) / static_cast<float>(nsub);
                    int32_t rr = std::clamp(static_cast<int32_t>(std::lround(a.row + (b.row - a.row) * f)), 0, ss->rows - 1);
                    int32_t cc = std::clamp(static_cast<int32_t>(std::lround(a.col + (b.col - a.col) * f)), 0, ss->cols - 1);
                    int32_t ci = rr * ss->cols + cc;
                    if (!seen[ci]) {
                        seen[ci] = 1;
                        out.push_back(ci);
                    }
                }
            }
        }
    }
}

void rt_reset(SimSession* ss, const CAllySpec* pool_specs, int32_t num_pool) {
    if (!ss) return;
    ss->num_pool = std::max(0, num_pool);
    ss->specs.assign(pool_specs, pool_specs + ss->num_pool);
    ss->slots.assign(static_cast<size_t>(ss->num_pool), PoolSlotState{});
    for (int32_t u = 0; u < ss->num_pool; ++u) {
        ss->slots[u].tile_idx = -1;
        ss->slots[u].hp = std::max(1.0f, ss->specs[u].max_hp);
        ss->slots[u].tile_def_mult = 1.0f;
        ss->slots[u].tile_air_mult = 1.0f;
    }
    const size_t mask_sz = static_cast<size_t>(ss->num_pool) * static_cast<size_t>(ss->grid_size);
    ss->base_mask.assign(mask_sz, 0);
    ss->skill_mask.assign(mask_sz, 0);
    ss->occ_grid.assign(static_cast<size_t>(ss->grid_size), -1);
    ss->dmg_cov_cnt.assign(static_cast<size_t>(ss->grid_size), 0);
    ss->heal_cov_cnt.assign(static_cast<size_t>(ss->grid_size), 0);
    ss->stealth_grid.assign(static_cast<size_t>(ss->grid_size), 0);

    ss->enemies.clear();
    ss->pending_children.clear();
    ss->pending_booms.clear();
    ss->next_spawn = 0;
    ss->deploy_seq = 0;
    ss->active_deploy_used = 0;
    ss->lp = ss->max_lp;
    ss->killed = 0;
    ss->leaked = 0;
    ss->ally_deaths = 0;
    ss->manual_casts = 0;
    ss->total_deploys = 0;
    ss->unique_deployed = 0;
    ss->retreat_count = 0;
    ss->redeploy_count = 0;
    ss->save_retreat_count = 0;
    ss->alive_enemies = 0;
    ss->spawned_extra = 0;
    ss->extra_enemy_hp = 0.0f;
    ss->dp = ss->cfg.initial_dp;
    ss->total_dp_spent = 0.0f;
    ss->damage_dealt = 0.0f;
    ss->min_hp_ratio = 1.0f;
    ss->cur_dp_wait = 0.0f;
    ss->peak_dp_wait = 0.0f;
    ss->t = 0.0f;
    ss->done = false;
    ss->any_reveal_ally = false;
    ss->auto_fire_manual_skills = false;
    ss->max_t = ss->base_max_t;
    ss->active_wave_idx = 0;
    ss->wave_start_t = (ss->use_dynamic_waves && !ss->wave_metas.empty() && ss->wave_metas[0].valid)
                             ? ss->wave_metas[0].pre_delay
                             : 0.0f;
    ss->wave_spawns_done = false;
    ss->wave_done_at_t = 0.0f;
    ss->first_fail = CFailDiag{};
    ss->was_affordable.assign(static_cast<size_t>(ss->num_pool), 0);
    for (int32_t u = 0; u < ss->num_pool; ++u) {
        ss->was_affordable[u] = (ss->dp + 1e-4f >= ss->specs[u].cost) ? 1 : 0;
    }
}

SimSession* rt_create(
    const CStageConfig* cfg,
    const CRouteStep* route_steps,
    int32_t num_route_steps,
    const CRouteMeta* routes,
    int32_t num_routes,
    const CSpawnSpec* spawns,
    int32_t num_spawns,
    const float* tile_def_mult,
    const float* tile_regen_hps,
    const float* tile_hazard_dps,
    const float* tile_air_mult,
    const uint8_t* tile_camo,
    int32_t num_enemy_types
) {
    auto* ss = new SimSession();
    ss->cfg = *cfg;
    ss->rows = std::max(1, cfg->rows);
    ss->cols = std::max(1, cfg->cols);
    ss->grid_size = ss->rows * ss->cols;
    ss->max_lp = std::max(1, cfg->max_lp);
    ss->char_limit = std::max(1, cfg->char_limit);
    ss->dt = std::max(0.05f, cfg->dt);
    ss->num_enemy_types = std::max(1, num_enemy_types);

    if (num_route_steps > 0 && route_steps) {
        ss->route_steps.assign(route_steps, route_steps + num_route_steps);
    }
    if (num_routes > 0 && routes) {
        ss->routes.assign(routes, routes + num_routes);
    }
    if (num_spawns > 0 && spawns) {
        ss->spawns.assign(spawns, spawns + num_spawns);
    }
    ss->type_total_counts.assign(static_cast<size_t>(ss->num_enemy_types), 0);
    ss->total_enemy_hp = 0.0f;
    for (const auto& sp : ss->spawns) {
        ss->total_enemy_hp += std::max(1.0f, sp.max_hp);
        if (sp.has_revive) {
            ss->total_enemy_hp += std::max(1.0f, sp.max_hp * sp.revive_hp_ratio);
        }
        if (sp.type_slot >= 0 && sp.type_slot < ss->num_enemy_types) {
            ss->type_total_counts[sp.type_slot]++;
        }
    }
    if (ss->total_enemy_hp <= 0.0f) ss->total_enemy_hp = 1.0f;

    ss->last_spawn_t = ss->spawns.empty() ? 0.0f : ss->spawns.back().spawn_time;
    float default_max_t = std::min(780.0f, std::max(120.0f, ss->last_spawn_t + 200.0f));
    ss->base_max_t = std::max(cfg->max_time, default_max_t);
    ss->max_t = ss->base_max_t;

    int32_t max_w = 0;
    for (const auto& sp : ss->spawns) {
        if (sp.wave_idx > max_w) max_w = sp.wave_idx;
    }
    ss->wave_metas.assign(static_cast<size_t>(max_w + 1), WaveMeta{});
    int32_t distinct_waves = 0;
    for (const auto& sp : ss->spawns) {
        if (sp.wave_idx >= 0 && sp.wave_idx <= max_w && !ss->wave_metas[sp.wave_idx].valid) {
            WaveMeta wm{};
            wm.pre_delay = sp.wave_pre_delay;
            wm.post_delay = sp.wave_post_delay;
            wm.max_wait = sp.wave_max_wait;
            wm.valid = true;
            ss->wave_metas[sp.wave_idx] = wm;
            distinct_waves++;
        }
    }
    ss->use_dynamic_waves = (distinct_waves >= 2);

    const size_t gs = static_cast<size_t>(ss->grid_size);
    ss->tile_def_mult.assign(gs, 1.0f);
    ss->tile_regen_hps.assign(gs, 0.0f);
    ss->tile_hazard_dps.assign(gs, 0.0f);
    ss->tile_air_mult.assign(gs, 1.0f);
    ss->tile_camo.assign(gs, 0);
    if (tile_def_mult) std::memcpy(ss->tile_def_mult.data(), tile_def_mult, gs * sizeof(float));
    if (tile_regen_hps) std::memcpy(ss->tile_regen_hps.data(), tile_regen_hps, gs * sizeof(float));
    if (tile_hazard_dps) std::memcpy(ss->tile_hazard_dps.data(), tile_hazard_dps, gs * sizeof(float));
    if (tile_air_mult) std::memcpy(ss->tile_air_mult.data(), tile_air_mult, gs * sizeof(float));
    if (tile_camo) std::memcpy(ss->tile_camo.data(), tile_camo, gs * sizeof(uint8_t));

    build_route_cells(ss);
    ss->enemies.reserve(static_cast<size_t>(std::max(1, num_spawns)));
    ss->target_buf.reserve(16);
    rt_reset(ss, nullptr, 0);
    return ss;
}

void rt_destroy(SimSession* ss) {
    delete ss;
}

int32_t rt_deploy(
    SimSession* ss,
    int32_t u,
    int32_t tile_idx,
    int32_t row,
    int32_t col,
    int32_t dir,
    const int32_t* base_cells,
    int32_t base_len,
    const int32_t* skill_cells,
    int32_t skill_len
) {
    if (!ss || ss->done || u < 0 || u >= ss->num_pool) return 0;
    if (row < 0 || row >= ss->rows || col < 0 || col >= ss->cols) return 0;
    PoolSlotState& s = ss->slots[u];
    const CAllySpec& as = ss->specs[u];
    if (s.state != 0) return 0;
    int32_t cell = row * ss->cols + col;
    if (ss->occ_grid[cell] >= 0) return 0;
    const bool is_helper = (as.uses_deploy_limit < 0);
    if (as.uses_deploy_limit > 0 && ss->active_deploy_used >= ss->char_limit) return 0;
    float cost = is_helper ? 0.0f : next_deploy_cost(as, s.deploy_count);
    if (!is_helper && ss->dp + 1e-4f < cost) return 0;

    if (!is_helper) {
        ss->dp = std::max(0.0f, ss->dp - cost);
        ss->total_dp_spent += cost;
        if (s.deploy_count > 0) ss->redeploy_count++;
        if (!s.ever_deployed) {
            s.ever_deployed = true;
            ss->unique_deployed++;
        }
        ss->total_deploys++;
    }
    s.deploy_count++;
    s.last_paid_cost = cost;
    s.state = 1;
    s.tile_idx = tile_idx;
    s.row = row;
    s.col = col;
    s.dir = dir & 3;
    s.deploy_seq = ss->deploy_seq++;
    s.used_block = 0;
    s.hp = std::max(1.0f, as.max_hp);
    s.recent_dmg = 0.0f;
    s.atk_cd = 0.0f;
    s.sp = std::clamp(as.init_sp, 0.0f, std::max(0.0f, as.sp_cost));
    s.skill_left = 0.0f;
    s.inf_active = false;
    s.power_strike_ready = false;
    s.low_hp_notified = false;
    s.skill_ready_notified = false;
    s.time_on_field = 0.0f;
    s.tile_def_mult = ss->tile_def_mult[cell];
    s.tile_regen_hps = ss->tile_regen_hps[cell];
    s.tile_hazard_dps = ss->tile_hazard_dps[cell];
    s.tile_air_mult = ss->tile_air_mult[cell];
    s.tile_camo = (ss->tile_camo[cell] != 0);

    // Authentic Arknights on-deploy passive/timed skills (e.g., Utage S2, Gravel S1/S2, robots)
    if (as.sp_cost <= 0.0f && as.skill_duration > 0.0f && as.skill_duration < 900.0f) {
        s.skill_left = as.skill_duration;
    }

    uint8_t* bm = ss->base_mask.data() + static_cast<size_t>(u) * ss->grid_size;
    uint8_t* sm = ss->skill_mask.data() + static_cast<size_t>(u) * ss->grid_size;
    std::memset(bm, 0, static_cast<size_t>(ss->grid_size));
    std::memset(sm, 0, static_cast<size_t>(ss->grid_size));
    for (int32_t k = 0; k < base_len; ++k) {
        int32_t ci = base_cells[k];
        if (ci >= 0 && ci < ss->grid_size) bm[ci] = 1;
    }
    for (int32_t k = 0; k < skill_len; ++k) {
        int32_t ci = skill_cells[k];
        if (ci >= 0 && ci < ss->grid_size) sm[ci] = 1;
    }
    bm[cell] = 1;
    sm[cell] = 1;

    ss->occ_grid[cell] = u;
    ss->add_slot_coverage(u, +1);
    if (as.uses_deploy_limit > 0) ss->active_deploy_used++;
    if (as.reveals_stealth != 0) ss->any_reveal_ally = true;

    // Refresh affordability flags after spending DP
    for (int32_t v = 0; v < ss->num_pool; ++v) {
        if (ss->slots[v].state == 0) {
            ss->was_affordable[v] = (ss->dp + 1e-4f >= next_deploy_cost(ss->specs[v], ss->slots[v].deploy_count)) ? 1 : 0;
        }
    }
    return 1;
}

int32_t rt_retreat(SimSession* ss, int32_t u) {
    if (!ss || ss->done || u < 0 || u >= ss->num_pool) return 0;
    if (ss->slots[u].state != 1) return 0;
    bool was_save = false;
    ss->remove_slot_from_field(u, true, was_save);
    for (int32_t v = 0; v < ss->num_pool; ++v) {
        if (ss->slots[v].state == 0) {
            ss->was_affordable[v] = (ss->dp + 1e-4f >= next_deploy_cost(ss->specs[v], ss->slots[v].deploy_count)) ? 1 : 0;
        }
    }
    return was_save ? 2 : 1;
}

int32_t rt_activate_skill(SimSession* ss, int32_t u) {
    if (!ss || ss->done || !ss->can_activate_manual_skill(u)) return 0;
    ss->trigger_skill_now(u, true);
    ss->slots[u].skill_ready_notified = false;
    return 1;
}

void rt_advance(
    SimSession* ss,
    float max_wait_sec,
    float min_wait_sec,
    int32_t wake_on_events,
    float auto_skip_idle_sec,
    CStepDelta* out
) {
    CStepDelta d{};
    if (!ss) {
        if (out) *out = d;
        return;
    }
    const int32_t k0 = ss->killed;
    const int32_t l0 = ss->leaked;
    const int32_t ad0 = ss->ally_deaths;
    const float dmg0 = ss->damage_dealt;
    const float t0 = ss->t;

    const float cap_sec = std::max(ss->dt, std::max(max_wait_sec, auto_skip_idle_sec));
    const int32_t max_ticks = std::max(1, static_cast<int32_t>(std::ceil(cap_sec / ss->dt)));
    int32_t acc_ev = 0;

    for (int32_t i = 0; i < max_ticks; ++i) {
        if (ss->done) {
            acc_ev |= EV_DONE;
            break;
        }
        int32_t ev = ss->tick_one();
        acc_ev |= ev;
        if (ev & EV_DONE) break;

        float elapsed = ss->t - t0;
        // Urgent safety events wake immediately (even before min_wait_sec)
        if ((wake_on_events != 0) && (ev & (EV_LOW_HP | EV_LEAK | EV_ALLY_DEATH | EV_NEAR_GOAL))) {
            break;
        }
        if ((wake_on_events != 0) && elapsed + 1e-5f >= min_wait_sec) {
            if (ev & (EV_DP_UNLOCK | EV_SKILL_READY | EV_REDEPLOY_READY)) {
                break;
            }
        }
        if (elapsed + 1e-5f >= max_wait_sec) {
            // Optional idle skip: if nothing can be deployed or skilled and no ally is hurt, keep ticking up to auto_skip_idle_sec
            if (auto_skip_idle_sec > max_wait_sec + 1e-4f) {
                bool any_actionable = false;
                for (int32_t u = 0; u < ss->num_pool; ++u) {
                    const PoolSlotState& s = ss->slots[u];
                    const CAllySpec& as = ss->specs[u];
                    if (as.uses_deploy_limit < 0) continue;
                    if (s.state == 0) {
                        bool slot_ok = (as.uses_deploy_limit == 0) || (ss->active_deploy_used < ss->char_limit);
                        if (slot_ok && ss->dp + 1e-4f >= next_deploy_cost(as, s.deploy_count)) {
                            any_actionable = true;
                            break;
                        }
                    } else if (s.state == 1) {
                        if (ss->can_activate_manual_skill(u) || s.hp < as.max_hp * 0.50f) {
                            any_actionable = true;
                            break;
                        }
                    }
                }
                if (!any_actionable) continue;
            }
            break;
        }
    }

    d.event_mask = acc_ev;
    d.delta_kills = ss->killed - k0;
    d.delta_leaks = ss->leaked - l0;
    d.delta_deaths = ss->ally_deaths - ad0;
    d.delta_damage_ratio = (ss->damage_dealt - dmg0) / std::max(1.0f, ss->total_enemy_hp);
    d.elapsed_sec = ss->t - t0;
    d.cur_time = ss->t;
    d.cur_dp = ss->dp;
    if (out) *out = d;
}

void rt_run_to_end(SimSession* ss, CStepDelta* out) {
    CStepDelta d{};
    if (!ss) {
        if (out) *out = d;
        return;
    }
    const int32_t k0 = ss->killed;
    const int32_t l0 = ss->leaked;
    const int32_t ad0 = ss->ally_deaths;
    const float dmg0 = ss->damage_dealt;
    const float t0 = ss->t;
    int32_t acc_ev = 0;
    const int32_t safety = static_cast<int32_t>(std::ceil((ss->max_t - ss->t) / ss->dt)) + 4;
    for (int32_t i = 0; i < safety && !ss->done; ++i) {
        acc_ev |= ss->tick_one();
    }
    d.event_mask = acc_ev | EV_DONE;
    d.delta_kills = ss->killed - k0;
    d.delta_leaks = ss->leaked - l0;
    d.delta_deaths = ss->ally_deaths - ad0;
    d.delta_damage_ratio = (ss->damage_dealt - dmg0) / std::max(1.0f, ss->total_enemy_hp);
    d.elapsed_sec = ss->t - t0;
    d.cur_time = ss->t;
    d.cur_dp = ss->dp;
    if (out) *out = d;
}

void rt_get_result(const SimSession* ss, CSimResult* out) {
    if (!ss || !out) return;
    ss->fill_result(out);
}

void rt_get_fail_diag(const SimSession* ss, CFailDiag* out) {
    if (!out) return;
    if (!ss) {
        *out = CFailDiag{};
        return;
    }
    *out = ss->first_fail;
}

// Fast mutable-only battle snapshots (< 2 us reuse, zero stage-data copy) for rollback/beam search.
SimSnapshot* rt_snapshot_create() {
    return new SimSnapshot();
}

void rt_snapshot_destroy(SimSnapshot* snap) {
    delete snap;
}

void rt_snapshot_save(const SimSession* ss, SimSnapshot* snap) {
    if (!ss || !snap) return;
    snap->num_pool = ss->num_pool;
    snap->slots = ss->slots;
    snap->base_mask = ss->base_mask;
    snap->skill_mask = ss->skill_mask;
    snap->occ_grid = ss->occ_grid;
    snap->dmg_cov_cnt = ss->dmg_cov_cnt;
    snap->heal_cov_cnt = ss->heal_cov_cnt;
    snap->stealth_grid = ss->stealth_grid;
    snap->enemies = ss->enemies;
    snap->was_affordable = ss->was_affordable;
    snap->next_spawn = ss->next_spawn;
    snap->deploy_seq = ss->deploy_seq;
    snap->active_deploy_used = ss->active_deploy_used;
    snap->lp = ss->lp;
    snap->killed = ss->killed;
    snap->leaked = ss->leaked;
    snap->ally_deaths = ss->ally_deaths;
    snap->manual_casts = ss->manual_casts;
    snap->total_deploys = ss->total_deploys;
    snap->unique_deployed = ss->unique_deployed;
    snap->retreat_count = ss->retreat_count;
    snap->redeploy_count = ss->redeploy_count;
    snap->save_retreat_count = ss->save_retreat_count;
    snap->alive_enemies = ss->alive_enemies;
    snap->spawned_extra = ss->spawned_extra;
    snap->extra_enemy_hp = ss->extra_enemy_hp;
    snap->dp = ss->dp;
    snap->total_dp_spent = ss->total_dp_spent;
    snap->damage_dealt = ss->damage_dealt;
    snap->min_hp_ratio = ss->min_hp_ratio;
    snap->cur_dp_wait = ss->cur_dp_wait;
    snap->peak_dp_wait = ss->peak_dp_wait;
    snap->t = ss->t;
    snap->done = ss->done;
    snap->any_reveal_ally = ss->any_reveal_ally;
    snap->active_wave_idx = ss->active_wave_idx;
    snap->wave_start_t = ss->wave_start_t;
    snap->wave_spawns_done = ss->wave_spawns_done;
    snap->wave_done_at_t = ss->wave_done_at_t;
    snap->max_t = ss->max_t;
    snap->first_fail = ss->first_fail;
}

int32_t rt_snapshot_restore(SimSession* ss, const SimSnapshot* snap) {
    if (!ss || !snap || ss->num_pool != snap->num_pool) return 0;
    ss->slots = snap->slots;
    ss->base_mask = snap->base_mask;
    ss->skill_mask = snap->skill_mask;
    ss->occ_grid = snap->occ_grid;
    ss->dmg_cov_cnt = snap->dmg_cov_cnt;
    ss->heal_cov_cnt = snap->heal_cov_cnt;
    ss->stealth_grid = snap->stealth_grid;
    ss->enemies = snap->enemies;
    ss->was_affordable = snap->was_affordable;
    ss->next_spawn = snap->next_spawn;
    ss->deploy_seq = snap->deploy_seq;
    ss->active_deploy_used = snap->active_deploy_used;
    ss->lp = snap->lp;
    ss->killed = snap->killed;
    ss->leaked = snap->leaked;
    ss->ally_deaths = snap->ally_deaths;
    ss->manual_casts = snap->manual_casts;
    ss->total_deploys = snap->total_deploys;
    ss->unique_deployed = snap->unique_deployed;
    ss->retreat_count = snap->retreat_count;
    ss->redeploy_count = snap->redeploy_count;
    ss->save_retreat_count = snap->save_retreat_count;
    ss->alive_enemies = snap->alive_enemies;
    ss->spawned_extra = snap->spawned_extra;
    ss->extra_enemy_hp = snap->extra_enemy_hp;
    ss->pending_children.clear();
    ss->pending_booms.clear();
    ss->dp = snap->dp;
    ss->total_dp_spent = snap->total_dp_spent;
    ss->damage_dealt = snap->damage_dealt;
    ss->min_hp_ratio = snap->min_hp_ratio;
    ss->cur_dp_wait = snap->cur_dp_wait;
    ss->peak_dp_wait = snap->peak_dp_wait;
    ss->t = snap->t;
    ss->done = snap->done;
    ss->any_reveal_ally = snap->any_reveal_ally;
    ss->active_wave_idx = snap->active_wave_idx;
    ss->wave_start_t = snap->wave_start_t;
    ss->wave_spawns_done = snap->wave_spawns_done;
    ss->wave_done_at_t = snap->wave_done_at_t;
    ss->max_t = snap->max_t;
    ss->first_fail = snap->first_fail;
    return 1;
}

// Fill live observation vectors & legal action masks in a single native C++ pass.
// Buffer layouts:
//   meta_dyn          : float[12]
//   tile_dyn          : float[num_tiles * 11]  (occ, dmg_cov, heal_cov, blk_free, blk_used, ally_hp, live_cnt, live_hp, unblk_near, upcoming, buff)
//   unit_dyn          : float[num_pool * 20]
//   enemy_dyn         : float[num_enemy_types * 4]
//   live_enemy_pad    : float[grid_size + 1]   (trailing sentinel = 0)
//   upcoming_enemy_pad: float[grid_size + 1]   (trailing sentinel = 0)
//   ally_cells_pad    : float[grid_size + 1]   (trailing sentinel = 0)
//   dmg_cov_pad       : float[grid_size + 1]   (trailing sentinel = 0)
//   heal_cov_pad      : float[grid_size + 1]   (trailing sentinel = 0)
//   legal_deploy      : uint8[num_pool]
//   legal_skill       : uint8[num_pool]
//   legal_retreat     : uint8[num_pool]
void rt_fill_obs(
    const SimSession* ss,
    const int32_t* tile_rows,
    const int32_t* tile_cols,
    int32_t num_tiles,
    float retreat_min_stay_sec,
    float* meta_dyn,
    float* tile_dyn,
    float* unit_dyn,
    float* enemy_dyn,
    float* live_enemy_pad,
    float* upcoming_enemy_pad,
    float* ally_cells_pad,
    float* dmg_cov_pad,
    float* heal_cov_pad,
    uint8_t* legal_deploy,
    uint8_t* legal_skill,
    uint8_t* legal_retreat
) {
    if (!ss) return;
    const int32_t gs = ss->grid_size;
    const int32_t rows = ss->rows;
    const int32_t cols = ss->cols;
    const int32_t num_spawns = static_cast<int32_t>(ss->spawns.size());

    std::memset(live_enemy_pad, 0, static_cast<size_t>(gs + 1) * sizeof(float));
    std::memset(upcoming_enemy_pad, 0, static_cast<size_t>(gs + 1) * sizeof(float));
    std::memset(ally_cells_pad, 0, static_cast<size_t>(gs + 1) * sizeof(float));
    for (int32_t c = 0; c < gs; ++c) {
        dmg_cov_pad[c] = static_cast<float>(ss->dmg_cov_cnt[c]);
        heal_cov_pad[c] = static_cast<float>(ss->heal_cov_cnt[c]);
    }
    dmg_cov_pad[gs] = 0.0f;
    heal_cov_pad[gs] = 0.0f;

    // Reusable per-cell live counts & HP (zero heap allocation)
    ss->scr_ecnt.assign(static_cast<size_t>(gs), 0.0f);
    ss->scr_ehp.assign(static_cast<size_t>(gs), 0.0f);
    auto& cell_ecnt = ss->scr_ecnt;
    auto& cell_ehp = ss->scr_ehp;

    const int32_t ne = ss->num_enemy_types;
    std::memset(enemy_dyn, 0, static_cast<size_t>(ne * 4) * sizeof(float));
    ss->scr_t_alive.assign(static_cast<size_t>(ne), 0);
    ss->scr_t_rem.assign(static_cast<size_t>(ne), 0);
    ss->scr_t_unblk.assign(static_cast<size_t>(ne), 0);
    ss->scr_t_prog.assign(static_cast<size_t>(ne), 0.0f);
    auto& type_alive = ss->scr_t_alive;
    auto& type_rem = ss->scr_t_rem;
    auto& type_unblk = ss->scr_t_unblk;
    auto& type_prog = ss->scr_t_prog;

    int32_t unblocked_now = 0;
    int32_t alive_now = 0;
    float total_live_w = 0.0f;
    for (const auto& e : ss->enemies) {
        if (!e.alive) continue;
        alive_now++;
        bool unblk = (e.blocked_by < 0);
        if (unblk) unblocked_now++;
        const CSpawnSpec& sp = ss->spawns[e.spec_idx];
        int32_t er = std::clamp(static_cast<int32_t>(std::lround(e.row)), 0, rows - 1);
        int32_t ec = std::clamp(static_cast<int32_t>(std::lround(e.col)), 0, cols - 1);
        int32_t ci = er * cols + ec;
        cell_ecnt[ci] += 1.0f;
        cell_ehp[ci] += e.hp;
        float w = std::log1p(std::max(1.0f, e.hp)) * (unblk ? 1.5f : 0.8f);
        live_enemy_pad[ci] += w;
        total_live_w += w;

        if (sp.type_slot >= 0 && sp.type_slot < ne) {
            type_alive[sp.type_slot]++;
            type_rem[sp.type_slot]++;
            if (unblk) type_unblk[sp.type_slot]++;
            if (e.route_idx >= 0 && e.route_idx < static_cast<int32_t>(ss->routes.size())) {
                int32_t rlen = std::max(2, ss->routes[e.route_idx].length);
                float pr = std::clamp(static_cast<float>(e.step_idx) / static_cast<float>(rlen - 1), 0.0f, 1.0f);
                if (pr > type_prog[sp.type_slot]) type_prog[sp.type_slot] = pr;
            }
        }
    }
    if (total_live_w > 1e-4f) {
        float inv_lw = 1.0f / total_live_w;
        for (int32_t c = 0; c < gs; ++c) live_enemy_pad[c] *= inv_lw;
    }

    // Upcoming wave route threat (enemies spawning within next 24s)
    const float horizon = ss->t + 24.0f;
    float total_up_w = 0.0f;
    for (int32_t si = ss->next_spawn; si < num_spawns; ++si) {
        const CSpawnSpec& sp = ss->spawns[si];
        if (sp.type_slot >= 0 && sp.type_slot < ne) {
            type_rem[sp.type_slot]++;
        }
        if (sp.spawn_time <= horizon && sp.route_idx >= 0 && sp.route_idx < static_cast<int32_t>(ss->route_cells.size())) {
            float decay = 1.0f - 0.65f * std::clamp((sp.spawn_time - ss->t) / 24.0f, 0.0f, 1.0f);
            float w = decay * std::log1p(std::max(1.0f, sp.max_hp)) * 0.15f;
            for (int32_t ci : ss->route_cells[sp.route_idx]) {
                upcoming_enemy_pad[ci] += w;
                total_up_w += w;
            }
        }
    }
    if (total_up_w > 1e-4f) {
        float inv_uw = 1.0f / total_up_w;
        for (int32_t c = 0; c < gs; ++c) upcoming_enemy_pad[c] *= inv_uw;
    }

    for (int32_t k = 0; k < ne; ++k) {
        int32_t tot_k = std::max(1, ss->type_total_counts[k]);
        float* ed = enemy_dyn + k * 4;
        ed[0] = static_cast<float>(type_rem[k]) / static_cast<float>(tot_k);
        ed[1] = std::min(1.5f, static_cast<float>(type_alive[k]) / static_cast<float>(std::min(10, tot_k)));
        ed[2] = type_prog[k];
        ed[3] = std::min(1.5f, static_cast<float>(type_unblk[k]) / static_cast<float>(std::min(8, tot_k)));
    }

    // Min live ally HP & ally_cells_pad
    float min_live_hp = 1.0f;
    for (int32_t u = 0; u < ss->num_pool; ++u) {
        const PoolSlotState& s = ss->slots[u];
        if (s.state == 1) {
            float r = std::clamp(s.hp / std::max(1.0f, ss->specs[u].max_hp), 0.0f, 1.0f);
            if (r < min_live_hp) min_live_hp = r;
            if (ss->specs[u].cannot_be_healed == 0) {
                ally_cells_pad[s.row * cols + s.col] = 1.0f;
            }
        }
    }

    // meta_dyn[12]
    float est_dur = std::max(20.0f, ss->last_spawn_t + 30.0f);
    float next_sp_in = (ss->next_spawn < num_spawns) ? std::max(0.0f, ss->spawns[ss->next_spawn].spawn_time - ss->t) : 20.0f;
    int32_t rem_total = (num_spawns - ss->next_spawn) + alive_now;
    meta_dyn[0] = std::min(1.5f, ss->t / est_dur);
    meta_dyn[1] = std::clamp(ss->dp / std::max(1.0f, ss->cfg.max_dp), 0.0f, 1.0f);
    meta_dyn[2] = std::clamp(ss->dp / 40.0f, 0.0f, 2.0f);
    meta_dyn[3] = std::clamp(static_cast<float>(ss->lp) / static_cast<float>(ss->max_lp), 0.0f, 1.0f);
    meta_dyn[4] = std::min(1.0f, static_cast<float>(ss->ally_deaths) / 3.0f);
    meta_dyn[5] = std::min(1.0f, static_cast<float>(ss->leaked) / static_cast<float>(ss->max_lp));
    meta_dyn[6] = std::clamp(static_cast<float>(ss->active_deploy_used) / static_cast<float>(ss->char_limit), 0.0f, 1.0f);
    meta_dyn[7] = std::min(1.5f, static_cast<float>(alive_now) / static_cast<float>(std::max(1, std::min(20, num_spawns))));
    meta_dyn[8] = static_cast<float>(rem_total) / static_cast<float>(std::max(1, num_spawns));
    meta_dyn[9] = std::min(1.5f, static_cast<float>(unblocked_now) / static_cast<float>(std::max(1, std::min(12, num_spawns))));
    meta_dyn[10] = min_live_hp;
    meta_dyn[11] = std::min(1.0f, next_sp_in / 20.0f);

    // tile_dyn[num_tiles * 11]
    for (int32_t ti = 0; ti < num_tiles; ++ti) {
        int32_t r = tile_rows[ti];
        int32_t c = tile_cols[ti];
        int32_t ci = r * cols + c;
        float* td = tile_dyn + ti * 11;
        int32_t occ_u = ss->occ_grid[ci];
        td[0] = (occ_u >= 0) ? 1.0f : 0.0f;
        td[1] = std::min(1.0f, static_cast<float>(ss->dmg_cov_cnt[ci]) / 3.0f);
        td[2] = std::min(1.0f, static_cast<float>(ss->heal_cov_cnt[ci]) / 2.0f);
        if (occ_u >= 0) {
            const PoolSlotState& s = ss->slots[occ_u];
            const CAllySpec& as = ss->specs[occ_u];
            int32_t cap = (s.skill_left > 0.0f || s.inf_active) ? as.skill_block_cnt : as.block_cnt;
            td[3] = std::min(1.0f, static_cast<float>(std::max(0, cap - s.used_block)) / 4.0f);
            td[4] = std::min(1.0f, static_cast<float>(s.used_block) / 4.0f);
            td[5] = std::clamp(s.hp / std::max(1.0f, as.max_hp), 0.0f, 1.0f);
        } else {
            td[3] = 0.0f;
            td[4] = 0.0f;
            td[5] = 0.0f;
        }
        td[6] = std::min(1.5f, cell_ecnt[ci] / 4.0f);
        td[7] = std::min(1.2f, std::log1p(cell_ehp[ci]) / 10.0f);
        // Count live unblocked enemies within 1.65 tiles
        float un_near = 0.0f;
        for (const auto& e : ss->enemies) {
            if (!e.alive || e.blocked_by >= 0) continue;
            float dr = e.row - static_cast<float>(r);
            float dc = e.col - static_cast<float>(c);
            if (dr * dr + dc * dc <= 1.65f * 1.65f) un_near += 1.0f;
        }
        td[8] = std::min(1.5f, un_near / 4.0f);
        td[9] = std::min(1.0f, upcoming_enemy_pad[ci] * 6.0f);
        float bsc = 0.0f;
        if (ss->tile_def_mult[ci] > 1.05f) bsc += 0.4f;
        if (ss->tile_def_mult[ci] < 0.95f) bsc -= 0.4f;
        if (ss->tile_regen_hps[ci] > 1.0f) bsc += 0.5f;
        if (ss->tile_hazard_dps[ci] > 1.0f) bsc -= 0.5f;
        if (ss->tile_air_mult[ci] > 1.05f) bsc += 0.25f;
        if (ss->tile_camo[ci] != 0) bsc += 0.45f;
        td[10] = std::clamp(bsc, -1.0f, 1.0f);
    }

    // unit_dyn[num_pool * 20] + legal action masks
    const float inv_r = 1.0f / std::max(1.0f, static_cast<float>(rows - 1));
    const float inv_c = 1.0f / std::max(1.0f, static_cast<float>(cols - 1));
    for (int32_t u = 0; u < ss->num_pool; ++u) {
        const PoolSlotState& s = ss->slots[u];
        const CAllySpec& as = ss->specs[u];
        float* ud = unit_dyn + u * 20;
        std::memset(ud, 0, 20 * sizeof(float));

        float nc = next_deploy_cost(as, s.deploy_count);
        ud[0] = (s.state == 0) ? 1.0f : 0.0f;
        ud[1] = (s.state == 1) ? 1.0f : 0.0f;
        ud[2] = (s.state == 2) ? 1.0f : 0.0f;
        ud[3] = std::clamp((ss->dp - nc) / 20.0f, -1.0f, 1.0f);
        ud[4] = std::clamp(nc / 40.0f, 0.0f, 2.0f);
        ud[5] = (s.state == 2) ? std::clamp(s.cooldown_left / std::max(1.0f, as.respawn_time), 0.0f, 1.0f) : 0.0f;

        bool can_dep = false;
        bool can_sk = false;
        bool can_ret = false;

        if (s.state == 0) {
            ud[6] = 1.0f;  // full HP ready
            bool slot_ok = (as.uses_deploy_limit == 0) || (ss->active_deploy_used < ss->char_limit);
            can_dep = (!ss->done) && slot_ok && (ss->dp + 1e-4f >= nc);
        } else if (s.state == 1) {
            float hpr = std::clamp(s.hp / std::max(1.0f, as.max_hp), 0.0f, 1.0f);
            ud[6] = hpr;
            ud[7] = std::clamp(s.recent_dmg / std::max(1.0f, as.max_hp), 0.0f, 1.5f);
            ud[8] = (as.sp_cost > 0.0f) ? std::clamp(s.sp / as.sp_cost, 0.0f, 1.0f) : 0.0f;
            can_sk = (!ss->done) && ss->can_activate_manual_skill(u);
            ud[9] = can_sk ? 1.0f : 0.0f;
            ud[10] = s.inf_active ? 1.0f : ((as.skill_duration > 0.0f) ? std::clamp(s.skill_left / as.skill_duration, 0.0f, 1.0f) : 0.0f);
            int32_t cap = (s.skill_left > 0.0f || s.inf_active) ? as.skill_block_cnt : as.block_cnt;
            ud[11] = (cap > 0) ? std::clamp(static_cast<float>(s.used_block) / static_cast<float>(cap), 0.0f, 1.0f) : 0.0f;

            float hp_sum = 0.0f;
            int32_t e_in = ss->count_enemies_in_range(u, can_sk || s.skill_left > 0.0f || s.inf_active, &hp_sum);
            ud[12] = std::min(1.5f, static_cast<float>(e_in) / 4.0f);
            ud[13] = std::min(1.2f, std::log1p(hp_sum) / 10.5f);

            float min_ahp = 1.0f;
            int32_t inj = ss->count_injured_allies_in_range(u, can_sk || s.skill_left > 0.0f || s.inf_active, 0.85f, &min_ahp);
            ud[14] = (as.is_heal != 0 || as.skill_is_heal != 0)
                         ? std::min(1.0f, 0.5f * (static_cast<float>(inj) / 3.0f) + 0.5f * (1.0f - min_ahp))
                         : 0.0f;
            ud[15] = static_cast<float>(s.row) * inv_r;
            ud[16] = static_cast<float>(s.col) * inv_c;
            ud[17] = static_cast<float>(s.dir) / 3.0f;
            // Allow immediate emergency retreat when hurt (< 55% HP) or fast-redeploy helidrop cycling (>= 1.5s)
            const float min_stay = (as.is_fast_redeploy != 0) ? std::min(retreat_min_stay_sec, 1.5f) : retreat_min_stay_sec;
            can_ret = (!ss->done) && (s.time_on_field >= min_stay || hpr < 0.55f);
        }
        ud[18] = std::min(1.0f, static_cast<float>(s.deploy_count) / 3.0f);
        ud[19] = (s.state == 1) ? std::min(1.0f, s.time_on_field / 40.0f) : 0.0f;

        legal_deploy[u] = can_dep ? 1 : 0;
        legal_skill[u] = can_sk ? 1 : 0;
        legal_retreat[u] = can_ret ? 1 : 0;
    }
}

// =========================================================================
// Legacy Open-Loop Single-Call Wrapper (shares exact physics with SimSession)
// =========================================================================
void simulate_battle(
    const CStageConfig* cfg,
    const CRouteStep* route_steps,
    int32_t num_route_steps,
    const CRouteMeta* routes,
    int32_t num_routes,
    const CSpawnSpec* spawns,
    int32_t num_spawns,
    const CAllySpec* allies,
    int32_t num_allies,
    const int32_t* range_cells,
    int32_t num_range_cells,
    const float* tile_def_mult,
    const float* tile_regen_hps,
    const float* tile_hazard_dps,
    const float* tile_air_mult,
    const uint8_t* tile_camo,
    CSimResult* out
) {
    SimSession* ss = rt_create(
        cfg, route_steps, num_route_steps, routes, num_routes, spawns, num_spawns,
        tile_def_mult, tile_regen_hps, tile_hazard_dps, tile_air_mult, tile_camo, 1
    );
    rt_reset(ss, allies, num_allies);
    ss->auto_fire_manual_skills = true;

    int32_t next_dep = 0;
    for (int32_t step = 0; step < 4000 && !ss->done; ++step) {
        bool deployed_any = false;
        while (next_dep < num_allies) {
            const CAllySpec& a = allies[next_dep];
            bool slot_ok = (a.uses_deploy_limit <= 0) || (ss->active_deploy_used < ss->char_limit);
            if (!slot_ok || ss->dp + 1e-4f < a.cost) break;
            const int32_t* bp = (a.base_range_offset >= 0 && a.base_range_offset + a.base_range_len <= num_range_cells)
                                    ? (range_cells + a.base_range_offset)
                                    : nullptr;
            int32_t bl = bp ? a.base_range_len : 0;
            const int32_t* sp = (a.skill_range_offset >= 0 && a.skill_range_offset + a.skill_range_len <= num_range_cells)
                                    ? (range_cells + a.skill_range_offset)
                                    : nullptr;
            int32_t sl = sp ? a.skill_range_len : 0;
            int32_t ok = rt_deploy(ss, next_dep, next_dep, a.row, a.col, 0, bp, bl, sp, sl);
            next_dep++;
            if (ok) deployed_any = true;
        }
        if (deployed_any) {
            ss->cur_dp_wait = 0.0f;
        } else if (next_dep < num_allies && ss->active_deploy_used < ss->char_limit) {
            ss->cur_dp_wait += ss->dt;
            if (ss->cur_dp_wait > ss->peak_dp_wait) ss->peak_dp_wait = ss->cur_dp_wait;
        }
        ss->tick_one();
    }
    ss->fill_result(out);
    rt_destroy(ss);
}

}  // extern "C"
