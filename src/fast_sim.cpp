// Lightweight C++17 tactical Arknights rollout simulator for Stonefish RL.
// Compiled with: g++ -std=c++17 -O3 -march=native -fno-exceptions -fno-rtti -shared -fPIC src/fast_sim.cpp -o src/libstonefish_sim.so

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

extern "C" {

// dmg_type encoding: 0 = PHYS, 1 = ARTS, 2 = TRUE
// sp_mode encoding: 0 = TIME, 1 = ATTACK, 2 = DEFENSIVE, 3 = PASSIVE
// skill_trigger encoding: 0 = AUTO_OR_PASSIVE (0 clicks), 1 = MANUAL_INFINITE (1 click), 2 = MANUAL_TIMED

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
};

struct CAllySpec {
    int32_t row;
    int32_t col;
    float cost;
    float max_hp;
    float defense;
    float res;
    int32_t block_cnt;
    int32_t skill_block_cnt;
    float base_atk;
    float base_interval;
    int32_t base_targets;
    int32_t base_dmg_type;
    float base_splash;
    float skill_atk;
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
    int32_t can_hit_air;
    int32_t air_priority;
    int32_t is_heal;
    int32_t skill_is_heal;
    int32_t reveals_stealth;
    int32_t is_fast_redeploy;
    int32_t base_range_offset;
    int32_t base_range_len;
    int32_t skill_range_offset;
    int32_t skill_range_len;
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
    int32_t deployed_count;
    float duration_sec;
    float damage_ratio;
    float total_dp_spent;
    float min_ally_hp_ratio;
    float peak_dp_wait_sec;
};

static inline float calc_damage(float atk, int32_t dmg_type, float target_def, float target_res) {
    if (atk <= 0.0f) return 0.0f;
    if (dmg_type == 2) return atk;  // TRUE
    if (dmg_type == 1) {            // ARTS
        float r = std::clamp(target_res, 0.0f, 95.0f);
        return std::max(atk * 0.05f, atk * (1.0f - r * 0.01f));
    }
    return std::max(atk * 0.05f, atk - std::max(0.0f, target_def));  // PHYS
}

struct AllyState {
    int32_t spec_idx;
    int32_t deploy_seq;
    bool alive;
    bool inf_active;
    bool power_strike_ready;
    float hp;
    float atk_cd;
    float sp;
    float skill_left;
    int32_t used_block;
};

struct EnemyState {
    int32_t spec_idx;
    int32_t route_idx;
    int32_t step_idx;
    float col;
    float row;
    float hp;
    float wait_left;
    float atk_cd;
    float revive_invuln;
    int32_t blocked_by;
    bool alive;
    bool leaked;
    bool revived;
    bool stealth;
};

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
    CSimResult* out
) {
    (void)num_route_steps;
    const int32_t rows = std::max(1, cfg->rows);
    const int32_t cols = std::max(1, cfg->cols);
    const int32_t grid_size = rows * cols;
    const float dt = std::max(0.05f, cfg->dt);
    const int32_t max_lp = std::max(1, cfg->max_lp);
    const int32_t char_limit = std::max(1, cfg->char_limit);

    // Precompute O(1) cell lookup bitmaps per ally for base and skill range.
    std::vector<uint8_t> base_mask(static_cast<size_t>(num_allies) * grid_size, 0);
    std::vector<uint8_t> skill_mask(static_cast<size_t>(num_allies) * grid_size, 0);
    for (int32_t i = 0; i < num_allies; ++i) {
        const CAllySpec& a = allies[i];
        uint8_t* bm = base_mask.data() + static_cast<size_t>(i) * grid_size;
        uint8_t* sm = skill_mask.data() + static_cast<size_t>(i) * grid_size;
        for (int32_t k = 0; k < a.base_range_len; ++k) {
            int32_t off = a.base_range_offset + k;
            if (off >= 0 && off < num_range_cells) {
                int32_t cell = range_cells[off];
                if (cell >= 0 && cell < grid_size) bm[cell] = 1;
            }
        }
        for (int32_t k = 0; k < a.skill_range_len; ++k) {
            int32_t off = a.skill_range_offset + k;
            if (off >= 0 && off < num_range_cells) {
                int32_t cell = range_cells[off];
                if (cell >= 0 && cell < grid_size) sm[cell] = 1;
            }
        }
        if (a.row >= 0 && a.row < rows && a.col >= 0 && a.col < cols) {
            bm[a.row * cols + a.col] = 1;
            sm[a.row * cols + a.col] = 1;
        }
    }

    float total_enemy_hp = 0.0f;
    for (int32_t i = 0; i < num_spawns; ++i) {
        total_enemy_hp += std::max(1.0f, spawns[i].max_hp);
        if (spawns[i].has_revive) {
            total_enemy_hp += std::max(1.0f, spawns[i].max_hp * spawns[i].revive_hp_ratio);
        }
    }

    std::vector<AllyState> deployed;
    deployed.reserve(static_cast<size_t>(num_allies));
    std::vector<EnemyState> enemies;
    enemies.reserve(static_cast<size_t>(num_spawns));

    std::vector<uint8_t> stealth_reveal_grid(grid_size, 0);
    std::vector<int32_t> target_buf;
    target_buf.reserve(16);

    int32_t next_spawn = 0;
    int32_t next_deploy = 0;
    int32_t deploy_seq = 0;
    int32_t active_allies = 0;
    int32_t lp = max_lp;
    int32_t killed = 0;
    int32_t leaked = 0;
    int32_t ally_deaths = 0;
    int32_t manual_casts = 0;
    float dp = cfg->initial_dp;
    float total_dp_spent = 0.0f;
    float damage_dealt = 0.0f;
    float min_hp_ratio = 1.0f;
    float cur_dp_wait = 0.0f;
    float peak_dp_wait = 0.0f;
    float t = 0.0f;

    float last_spawn_t = (num_spawns > 0) ? spawns[num_spawns - 1].spawn_time : 0.0f;
    const float max_t = std::max(cfg->max_time, last_spawn_t + 90.0f);
    const int32_t max_steps = static_cast<int32_t>(std::ceil(max_t / dt));

    auto deal_enemy_dmg = [&](EnemyState& e, float raw_dmg) {
        if (!e.alive || e.revive_invuln > 0.0f || raw_dmg <= 0.0f) return;
        float actual = std::min(e.hp, raw_dmg);
        e.hp -= raw_dmg;
        damage_dealt += actual;
        if (e.hp <= 0.0f) {
            const CSpawnSpec& sp = spawns[e.spec_idx];
            if (sp.has_revive && !e.revived) {
                e.revived = true;
                e.hp = std::max(1.0f, sp.max_hp * sp.revive_hp_ratio);
                e.revive_invuln = std::max(0.0f, sp.revive_invuln);
                if (e.blocked_by >= 0 && deployed[e.blocked_by].alive) {
                    deployed[e.blocked_by].used_block = std::max(0, deployed[e.blocked_by].used_block - sp.block_cost);
                }
                e.blocked_by = -1;
            } else {
                e.alive = false;
                killed++;
                if (e.blocked_by >= 0 && deployed[e.blocked_by].alive) {
                    deployed[e.blocked_by].used_block = std::max(0, deployed[e.blocked_by].used_block - sp.block_cost);
                }
                e.blocked_by = -1;
            }
        }
    };

    auto deal_ally_dmg = [&](int32_t uid, float raw_atk, int32_t dmg_type) {
        AllyState& a = deployed[uid];
        if (!a.alive) return;
        const CAllySpec& as = allies[a.spec_idx];
        float d = calc_damage(raw_atk, dmg_type, as.defense, as.res);
        a.hp -= d;
        float ratio = std::max(0.0f, a.hp / std::max(1.0f, as.max_hp));
        if (ratio < min_hp_ratio) min_hp_ratio = ratio;
        if (as.sp_mode == 2 && a.skill_left <= 0.0f && !a.inf_active && !a.power_strike_ready && as.sp_cost > 0.0f) {
            a.sp = std::min(as.sp_cost, a.sp + 1.0f);
        }
        if (a.hp <= 0.0f) {
            a.alive = false;
            a.used_block = 0;
            active_allies--;
            ally_deaths++;
            min_hp_ratio = 0.0f;
            for (auto& e : enemies) {
                if (e.alive && e.blocked_by == uid) {
                    e.blocked_by = -1;
                }
            }
        }
    };

    bool any_reveal_ally = false;
    for (int32_t i = 0; i < num_allies; ++i) {
        if (allies[i].reveals_stealth) {
            any_reveal_ally = true;
            break;
        }
    }

    for (int32_t step = 0; step < max_steps; ++step) {
        t = step * dt;
        dp = std::min(cfg->max_dp, dp + cfg->dp_rate * dt);

        // 1. Deploy queued allies in order when DP & char_limit permit.
        bool deployed_any_this_tick = false;
        while (next_deploy < num_allies && active_allies < char_limit) {
            const CAllySpec& as = allies[next_deploy];
            if (dp + 1e-4f < as.cost) break;
            dp -= as.cost;
            total_dp_spent += as.cost;
            AllyState st{};
            st.spec_idx = next_deploy;
            st.deploy_seq = deploy_seq++;
            st.alive = true;
            st.inf_active = false;
            st.power_strike_ready = false;
            st.hp = std::max(1.0f, as.max_hp);
            st.atk_cd = 0.0f;
            st.sp = std::clamp(as.init_sp, 0.0f, std::max(0.0f, as.sp_cost));
            st.skill_left = 0.0f;
            st.used_block = 0;
            deployed.push_back(st);
            active_allies++;
            next_deploy++;
            deployed_any_this_tick = true;
        }
        if (deployed_any_this_tick) {
            cur_dp_wait = 0.0f;
        } else if (next_deploy < num_allies && active_allies < char_limit) {
            cur_dp_wait += dt;
            if (cur_dp_wait > peak_dp_wait) peak_dp_wait = cur_dp_wait;
        }

        // 2. Spawn enemies due at time t.
        while (next_spawn < num_spawns && spawns[next_spawn].spawn_time <= t + 1e-5f) {
            const CSpawnSpec& sp = spawns[next_spawn];
            EnemyState e{};
            e.spec_idx = next_spawn;
            e.route_idx = sp.route_idx;
            e.step_idx = 0;
            if (sp.route_idx >= 0 && sp.route_idx < num_routes && routes[sp.route_idx].length > 0) {
                const CRouteStep& s0 = route_steps[routes[sp.route_idx].offset];
                e.col = s0.col;
                e.row = s0.row;
                e.wait_left = s0.wait_sec;
            } else {
                e.col = 0.0f;
                e.row = 0.0f;
                e.wait_left = 0.0f;
            }
            e.hp = std::max(1.0f, sp.max_hp);
            e.atk_cd = 0.0f;
            e.revive_invuln = 0.0f;
            e.blocked_by = -1;
            e.alive = true;
            e.leaked = false;
            e.revived = false;
            e.stealth = (sp.is_stealth != 0);
            enemies.push_back(e);
            next_spawn++;
        }

        // 3. Update stealth reveal overlay if any ally reveals stealth.
        if (any_reveal_ally) {
            std::fill(stealth_reveal_grid.begin(), stealth_reveal_grid.end(), 0);
            for (const auto& a : deployed) {
                if (!a.alive) continue;
                const CAllySpec& as = allies[a.spec_idx];
                if (!as.reveals_stealth) continue;
                const bool sk_on = (a.skill_left > 0.0f || a.inf_active);
                const uint8_t* m = (sk_on ? skill_mask.data() : base_mask.data())
                                   + static_cast<size_t>(a.spec_idx) * grid_size;
                for (int32_t c = 0; c < grid_size; ++c) stealth_reveal_grid[c] |= m[c];
            }
        }

        // 4. Advance enemy movement, revive timers, regen, blocking, and leaks.
        int32_t alive_enemies = 0;
        for (auto& e : enemies) {
            if (!e.alive) continue;
            const CSpawnSpec& sp = spawns[e.spec_idx];
            if (e.revive_invuln > 0.0f) {
                e.revive_invuln = std::max(0.0f, e.revive_invuln - dt);
                alive_enemies++;
                continue;
            }
            if (sp.hp_regen > 0.0f && e.hp < sp.max_hp) {
                e.hp = std::min(sp.max_hp, e.hp + sp.hp_regen * dt);
            }

            // Acquire block if unblocked ground unit.
            if (e.blocked_by < 0 && !sp.is_aerial && sp.block_cost > 0) {
                int32_t best_uid = -1;
                float best_d2 = 0.54f * 0.54f;
                for (int32_t u = 0; u < static_cast<int32_t>(deployed.size()); ++u) {
                    const AllyState& a = deployed[u];
                    if (!a.alive) continue;
                    const CAllySpec& as = allies[a.spec_idx];
                    int32_t cap = (a.skill_left > 0.0f || a.inf_active) ? as.skill_block_cnt : as.block_cnt;
                    if (a.used_block + sp.block_cost > cap) continue;
                    float dc = e.col - static_cast<float>(as.col);
                    float dr = e.row - static_cast<float>(as.row);
                    float d2 = dc * dc + dr * dr;
                    if (d2 <= best_d2) {
                        best_d2 = d2;
                        best_uid = u;
                    }
                }
                if (best_uid >= 0) {
                    e.blocked_by = best_uid;
                    deployed[best_uid].used_block += sp.block_cost;
                }
            }

            if (e.blocked_by < 0) {
                if (e.wait_left > 0.0f) {
                    e.wait_left = std::max(0.0f, e.wait_left - dt);
                } else if (e.route_idx >= 0 && e.route_idx < num_routes) {
                    const CRouteMeta& rm = routes[e.route_idx];
                    float move_rem = std::max(0.05f, sp.move_speed) * dt;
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
                        lp -= std::max(1, sp.lp_reduce);
                        continue;
                    }
                }
            }
            alive_enemies++;
        }

        if (lp <= 0) {
            lp = 0;
            break;
        }
        if (next_spawn >= num_spawns && alive_enemies == 0) {
            break;
        }

        // 5. Ally SP, skill activation (tracking manual clicks), regen, and attack/heal actions.
        for (int32_t u = 0; u < static_cast<int32_t>(deployed.size()); ++u) {
            AllyState& a = deployed[u];
            if (!a.alive) continue;
            const CAllySpec& as = allies[a.spec_idx];

            if (as.hp_regen > 0.0f && a.hp < as.max_hp) {
                a.hp = std::min(as.max_hp, a.hp + as.hp_regen * dt);
            }

            if (a.skill_left > 0.0f) {
                if (as.skill_dp_gain > 0.0f && as.skill_duration > 0.0f && !a.inf_active) {
                    dp = std::min(cfg->max_dp, dp + (as.skill_dp_gain / as.skill_duration) * dt);
                }
                a.skill_left = std::max(0.0f, a.skill_left - dt);
            } else if (!a.inf_active && !a.power_strike_ready && as.sp_cost > 0.0f && as.sp_mode != 3) {
                if (as.sp_mode == 0) {
                    a.sp = std::min(as.sp_cost, a.sp + dt);
                }
                if (a.sp + 1e-4f >= as.sp_cost) {
                    if (as.skill_trigger == 1) {
                        if (as.skill_dp_gain > 0.0f || alive_enemies > 0) {
                            a.sp = 0.0f;
                            a.inf_active = true;
                            manual_casts++;
                        }
                    } else if (as.skill_duration >= 900.0f) {
                        if (as.skill_dp_gain > 0.0f || alive_enemies > 0) {
                            a.sp = 0.0f;
                            a.inf_active = true;
                        }
                    } else if (as.skill_duration > 0.0f) {
                        if (as.skill_dp_gain > 0.0f || alive_enemies > 0) {
                            a.sp = 0.0f;
                            a.skill_left = as.skill_duration;
                            if (as.skill_trigger == 2) manual_casts++;
                        }
                    } else if (as.skill_dp_gain > 0.0f) {
                        // Instant DP-generation skill (e.g., Fang/Scavenger/Courier S1/S2)
                        a.sp = 0.0f;
                        dp = std::min(cfg->max_dp, dp + as.skill_dp_gain);
                        if (as.skill_trigger == 2) manual_casts++;
                        if (as.skill_atk > as.base_atk * 1.05f || as.skill_targets > as.base_targets) {
                            a.power_strike_ready = true;
                        }
                    } else {
                        // Power-strike / instant nuke / instant heal: hold charge until actual strike
                        a.power_strike_ready = true;
                    }
                }
            }

            a.atk_cd -= dt;
            if (a.atk_cd > 0.0f) continue;

            const bool use_ps = a.power_strike_ready;
            const bool sk_on = (a.skill_left > 0.0f || a.inf_active || use_ps);
            const bool healing = sk_on ? (as.skill_is_heal != 0) : (as.is_heal != 0);
            const float atk = sk_on ? as.skill_atk : as.base_atk;
            const float interval = std::max(0.15f, (a.skill_left > 0.0f || a.inf_active) ? as.skill_interval : as.base_interval);
            const int32_t max_tgt = std::max(1, sk_on ? as.skill_targets : as.base_targets);
            const int32_t dmg_type = sk_on ? as.skill_dmg_type : as.base_dmg_type;
            const float splash = sk_on ? as.skill_splash : as.base_splash;
            const uint8_t* mask = (sk_on ? skill_mask.data() : base_mask.data())
                                  + static_cast<size_t>(a.spec_idx) * grid_size;

            target_buf.clear();
            if (healing) {
                for (int32_t v = 0; v < static_cast<int32_t>(deployed.size()); ++v) {
                    const AllyState& al = deployed[v];
                    if (!al.alive) continue;
                    const CAllySpec& als = allies[al.spec_idx];
                    if (al.hp >= als.max_hp - 0.5f) continue;
                    int32_t cell = als.row * cols + als.col;
                    if (cell < 0 || cell >= grid_size || !mask[cell]) continue;
                    target_buf.push_back(v);
                }
                if (!target_buf.empty()) {
                    std::sort(target_buf.begin(), target_buf.end(), [&](int32_t i, int32_t j) {
                        return (deployed[i].hp / allies[deployed[i].spec_idx].max_hp)
                             < (deployed[j].hp / allies[deployed[j].spec_idx].max_hp);
                    });
                    int32_t cnt = std::min(max_tgt, static_cast<int32_t>(target_buf.size()));
                    for (int32_t k = 0; k < cnt; ++k) {
                        AllyState& al = deployed[target_buf[k]];
                        al.hp = std::min(allies[al.spec_idx].max_hp, al.hp + atk);
                    }
                    a.atk_cd = interval;
                    if (use_ps) {
                        a.power_strike_ready = false;
                        a.sp = 0.0f;
                        if (as.skill_trigger == 2 && as.skill_dp_gain <= 0.0f) manual_casts++;
                    } else if (!sk_on && as.sp_mode == 1 && as.sp_cost > 0.0f) {
                        a.sp = std::min(as.sp_cost, a.sp + 1.0f);
                    }
                } else {
                    a.atk_cd = 0.0f;
                }
            } else {
                for (int32_t ei = 0; ei < static_cast<int32_t>(enemies.size()); ++ei) {
                    const EnemyState& e = enemies[ei];
                    if (!e.alive || e.revive_invuln > 0.0f) continue;
                    const CSpawnSpec& sp = spawns[e.spec_idx];
                    if (sp.is_aerial && !as.can_hit_air) continue;
                    int32_t er = std::clamp(static_cast<int32_t>(std::lround(e.row)), 0, rows - 1);
                    int32_t ec = std::clamp(static_cast<int32_t>(std::lround(e.col)), 0, cols - 1);
                    int32_t cell = er * cols + ec;
                    if (e.stealth && e.blocked_by < 0 && (!any_reveal_ally || !stealth_reveal_grid[cell])) continue;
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
                        int32_t rlen = (e.route_idx >= 0 && e.route_idx < num_routes) ? routes[e.route_idx].length : 1;
                        score += static_cast<float>(std::max(0, rlen - 1 - e.step_idx));
                        return score;
                    };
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
                        float d = calc_damage(atk, dmg_type, tsp.defense, tsp.res);
                        float tc = te.col;
                        float tr = te.row;
                        deal_enemy_dmg(te, d);
                        if (splash > 0.05f) {
                            float s2 = splash * splash;
                            for (int32_t oi = 0; oi < static_cast<int32_t>(enemies.size()); ++oi) {
                                if (oi == ti) continue;
                                EnemyState& oe = enemies[oi];
                                if (!oe.alive || oe.revive_invuln > 0.0f) continue;
                                const CSpawnSpec& osp = spawns[oe.spec_idx];
                                if (osp.is_aerial && !as.can_hit_air) continue;
                                float dc = oe.col - tc;
                                float dr = oe.row - tr;
                                if (dc * dc + dr * dr <= s2) {
                                    deal_enemy_dmg(oe, calc_damage(atk, dmg_type, osp.defense, osp.res));
                                }
                            }
                        }
                    }
                    a.atk_cd = interval;
                    if (use_ps) {
                        a.power_strike_ready = false;
                        a.sp = 0.0f;
                        if (as.skill_trigger == 2 && as.skill_dp_gain <= 0.0f) manual_casts++;
                    } else if (!sk_on && as.sp_mode == 1 && as.sp_cost > 0.0f) {
                        a.sp = std::min(as.sp_cost, a.sp + 1.0f);
                    }
                } else {
                    a.atk_cd = 0.0f;
                }
            }
        }

        // 6. Enemy melee & ranged attacks against deployed allies.
        for (auto& e : enemies) {
            if (!e.alive || e.revive_invuln > 0.0f) continue;
            const CSpawnSpec& sp = spawns[e.spec_idx];
            if (sp.atk <= 0.0f) continue;
            e.atk_cd -= dt;
            if (e.atk_cd > 0.0f) continue;

            int32_t tgt_uid = -1;
            if (e.blocked_by >= 0 && deployed[e.blocked_by].alive) {
                tgt_uid = e.blocked_by;
            } else if (sp.is_ranged && sp.range_radius > 0.05f) {
                float r2 = sp.range_radius * sp.range_radius;
                int32_t best_seq = -1;
                for (int32_t u = 0; u < static_cast<int32_t>(deployed.size()); ++u) {
                    const AllyState& a = deployed[u];
                    if (!a.alive) continue;
                    const CAllySpec& as = allies[a.spec_idx];
                    float dc = static_cast<float>(as.col) - e.col;
                    float dr = static_cast<float>(as.row) - e.row;
                    if (dc * dc + dr * dr <= r2 && a.deploy_seq > best_seq) {
                        best_seq = a.deploy_seq;
                        tgt_uid = u;
                    }
                }
            }

            if (tgt_uid >= 0) {
                float tc = static_cast<float>(allies[deployed[tgt_uid].spec_idx].col);
                float tr = static_cast<float>(allies[deployed[tgt_uid].spec_idx].row);
                deal_ally_dmg(tgt_uid, sp.atk, sp.dmg_type);
                if (sp.splash_radius > 0.05f) {
                    float s2 = sp.splash_radius * sp.splash_radius;
                    for (int32_t u = 0; u < static_cast<int32_t>(deployed.size()); ++u) {
                        if (u == tgt_uid || !deployed[u].alive) continue;
                        const CAllySpec& as = allies[deployed[u].spec_idx];
                        float dc = static_cast<float>(as.col) - tc;
                        float dr = static_cast<float>(as.row) - tr;
                        if (dc * dc + dr * dr <= s2) {
                            deal_ally_dmg(u, sp.atk, sp.dmg_type);
                        }
                    }
                }
                e.atk_cd = std::max(0.25f, sp.attack_interval);
            } else {
                e.atk_cd = 0.0f;
            }
        }
    }

    bool cleared = (lp > 0) && (next_spawn >= num_spawns) && (killed + leaked >= num_spawns);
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
    out->total_enemies = num_spawns;
    out->leaked_count = leaked;
    out->ally_deaths = ally_deaths;
    out->manual_skill_casts = manual_casts;
    out->deployed_count = static_cast<int32_t>(deployed.size());
    out->duration_sec = t;
    out->damage_ratio = (total_enemy_hp > 0.0f) ? std::clamp(damage_dealt / total_enemy_hp, 0.0f, 1.0f) : 1.0f;
    out->total_dp_spent = total_dp_spent;
    out->min_ally_hp_ratio = deployed.empty() ? 0.0f : std::clamp(min_hp_ratio, 0.0f, 1.0f);
    out->peak_dp_wait_sec = peak_dp_wait;
}

}  // extern "C"
