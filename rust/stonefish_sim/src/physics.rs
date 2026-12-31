use crate::engine::GridMask;
use crate::types::{DamageType, TileCellSpec, BLOCK_STOP_OFFSET};
use std::cmp::Ordering;
use std::collections::BinaryHeap;

pub const SHIFT_DIR_VECTORS: [(f64, f64); 4] = [
    (1.0, 0.0),  // 0: RIGHT (+col)
    (0.0, 1.0),  // 1: DOWN (+row)
    (-1.0, 0.0), // 2: LEFT (-col)
    (0.0, -1.0), // 3: UP (-row)
];

/// Final Force (-2..=+3) -> (push_dist, push_v0, push_duration)
#[inline]
pub fn shift_push_params(ff: i32) -> (f64, f64, f64) {
    match ff.clamp(-2, 3) {
        -2 => (0.102, 1.00, 0.20),
        -1 => (0.406, 2.00, 0.41),
        0 => (1.633, 4.00, 0.82),
        1 => (2.066, 4.50, 0.92),
        2 => (2.866, 5.30, 1.08),
        _ => (3.433, 5.80, 1.18),
    }
}

/// Final Force (-2..=+3) -> (pull_max_dist, pull_speed, min_dur)
#[inline]
pub fn shift_pull_params(ff: i32) -> (f64, f64, f64) {
    match ff.clamp(-2, 3) {
        -2 => (0.03, 0.30, 0.20),
        -1 => (0.35, 1.00, 0.40),
        0 => (99.0, 2.60, 0.25),
        1 => (99.0, 3.40, 0.25),
        2 => (99.0, 4.40, 0.25),
        _ => (99.0, 5.40, 0.25),
    }
}

#[inline]
pub fn calc_damage(atk: f64, dmg_type: DamageType, target_def: f64, target_res: f64) -> f64 {
    match dmg_type {
        DamageType::True => atk.max(0.0),
        DamageType::Arts => {
            let res_clamped = target_res.clamp(0.0, 95.0);
            (atk * (1.0 - res_clamped / 100.0)).max(atk * 0.05)
        }
        DamageType::Physical | DamageType::Heal => (atk - target_def.max(0.0)).max(atk * 0.05),
    }
}

#[inline]
pub fn enemy_tile_rc(row: f64, col: f64) -> (i32, i32) {
    ((row + 0.5).floor() as i32, (col + 0.5).floor() as i32)
}

#[inline]
pub fn segment_circle_entry(
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    cx: f64,
    cy: f64,
    radius: f64,
) -> Option<(f64, f64, f64)> {
    let stop_offset = BLOCK_STOP_OFFSET;
    let sx = x0 - cx;
    let sy = y0 - cy;
    let vx = x1 - x0;
    let vy = y1 - y0;
    let d0_sq = sx * sx + sy * sy;
    let r_sq = radius * radius;

    if d0_sq <= r_sq + 1e-9 {
        let d0 = d0_sq.sqrt();
        if d0 > 1e-4 {
            return Some((0.0, cx + (sx / d0) * stop_offset, cy + (sy / d0) * stop_offset));
        }
        let vlen = vx.hypot(vy);
        if vlen > 1e-6 {
            return Some((0.0, cx - (vx / vlen) * stop_offset, cy - (vy / vlen) * stop_offset));
        }
        return Some((0.0, cx, cy));
    }

    let a_q = vx * vx + vy * vy;
    if a_q <= 1e-12 {
        return None;
    }
    let b_q = 2.0 * (sx * vx + sy * vy);
    let c_q = d0_sq - r_sq;
    let disc = b_q * b_q - 4.0 * a_q * c_q;
    if disc < 0.0 {
        return None;
    }
    let u = (-b_q - disc.sqrt()) / (2.0 * a_q);
    if (0.0..=1.0).contains(&u) {
        let mut hx = x0 + u * vx;
        let mut hy = y0 + u * vy;
        let rx = hx - cx;
        let ry = hy - cy;
        let rlen = rx.hypot(ry);
        if rlen > 1e-6 {
            hx = cx + (rx / rlen) * stop_offset;
            hy = cy + (ry / rlen) * stop_offset;
        }
        return Some((u, hx, hy));
    }
    None
}

#[derive(Clone, Copy)]
struct PathNode {
    cost: f64,
    r: i32,
    c: i32,
}

impl PartialEq for PathNode {
    fn eq(&self, other: &Self) -> bool {
        self.cost == other.cost && self.r == other.r && self.c == other.c
    }
}
impl Eq for PathNode {}
impl PartialOrd for PathNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for PathNode {
    fn cmp(&self, other: &Self) -> Ordering {
        other.cost.total_cmp(&self.cost)
    }
}

/// Shortest ground walkable path `(col, row)` avoiding walls, highlands, holes (+1,000,000), and dynamic Crates.
pub fn find_ground_path_rs(
    tiles: &[TileCellSpec],
    rows: i32,
    cols: i32,
    crate_mask: &GridMask,
    start_xy: (i32, i32),
    goal_xy: (i32, i32),
) -> Option<Vec<(i32, i32)>> {
    let (sc, sr) = start_xy;
    let (gc, gr) = goal_xy;
    if rows <= 0 || cols <= 0 || sr < 0 || sr >= rows || sc < 0 || sc >= cols || gr < 0 || gr >= rows || gc < 0 || gc >= cols {
        return None;
    }
    if start_xy == goal_xy {
        return Some(vec![start_xy]);
    }
    let n = (rows * cols) as usize;
    let idx = |r: i32, c: i32| -> usize { (r * cols + c) as usize };
    let mut walkable = vec![false; n];
    let mut is_hole = vec![false; n];
    let mut is_pw = vec![false; n];
    let mut is_stairs = vec![false; n];
    let mut has_pw = false;
    for r in 0..rows {
        for c in 0..cols {
            let i = idx(r, c);
            let cell = &tiles[i];
            let ok = cell
                .is_ground_walkable
                .unwrap_or(!cell.is_wall && !cell.is_highland && !cell.is_fly_only)
                && !crate_mask.contains(r, c);
            walkable[i] = ok;
            is_hole[i] = cell.is_hole;
            is_pw[i] = cell.is_passable_wall;
            is_stairs[i] = cell.is_stairs;
            if cell.is_passable_wall {
                has_pw = true;
            }
        }
    }
    walkable[idx(sr, sc)] = true;
    walkable[idx(gr, gc)] = true;

    // Authentic Arknights ground pathfinding (SPFA): 4-directional orthogonal shortest distance
    // computed backward from `goal_xy`, traced forward with cardinal tie-break (R, D, L, U).
    let ortho = [(0, 1), (1, 0), (0, -1), (-1, 0)];
    let s_idx = idx(sr, sc);
    let g_idx = idx(gr, gc);

    let run_spfa_backward = |enforce_elev: bool| -> Option<Vec<(i32, i32)>> {
        let elev_ok = |i0: usize, i1: usize| -> bool {
            !enforce_elev || is_pw[i0] == is_pw[i1] || is_stairs[i0] || is_stairs[i1]
        };
        let mut dist = vec![f64::INFINITY; n];
        let mut pq = BinaryHeap::new();
        dist[g_idx] = 0.0;
        pq.push(PathNode { cost: 0.0, r: gr, c: gc });

        while let Some(PathNode { cost, r, c }) = pq.pop() {
            let cur = idx(r, c);
            if cost > dist[cur] + 1e-9 {
                continue;
            }
            let enter_cur_cost = 1.0 + if is_hole[cur] { 1_000_000.0 } else { 0.0 };
            for (dr, dc) in ortho {
                let nr = r + dr;
                let nc = c + dc;
                if nr < 0 || nr >= rows || nc < 0 || nc >= cols {
                    continue;
                }
                let ni = idx(nr, nc);
                if !walkable[ni] || !elev_ok(ni, cur) {
                    continue;
                }
                let nd = cost + enter_cur_cost;
                if nd + 1e-9 < dist[ni] {
                    dist[ni] = nd;
                    pq.push(PathNode { cost: nd, r: nr, c: nc });
                }
            }
        }

        if !dist[s_idx].is_finite() {
            return None;
        }
        let mut path = Vec::with_capacity(32);
        path.push((sc, sr));
        let mut cur_r = sr;
        let mut cur_c = sc;
        let max_steps = n + 2;
        while (cur_r != gr || cur_c != gc) && path.len() < max_steps {
            let cur_i = idx(cur_r, cur_c);
            let mut best_rc: Option<(i32, i32)> = None;
            let mut best_val = f64::INFINITY;
            for (dr, dc) in ortho {
                let nr = cur_r + dr;
                let nc = cur_c + dc;
                if nr < 0 || nr >= rows || nc < 0 || nc >= cols {
                    continue;
                }
                let ni = idx(nr, nc);
                if !walkable[ni] || !elev_ok(cur_i, ni) || !dist[ni].is_finite() {
                    continue;
                }
                let step_c = 1.0 + if is_hole[ni] { 1_000_000.0 } else { 0.0 };
                let cand = dist[ni] + step_c;
                if cand + 1e-9 < best_val {
                    best_val = cand;
                    best_rc = Some((nr, nc));
                }
            }
            let (nr, nc) = best_rc?;
            cur_r = nr;
            cur_c = nc;
            path.push((cur_c, cur_r));
        }
        if cur_r == gr && cur_c == gc {
            Some(path)
        } else {
            None
        }
    };

    if has_pw {
        run_spfa_backward(true).or_else(|| run_spfa_backward(false))
    } else {
        run_spfa_backward(false)
    }
}
