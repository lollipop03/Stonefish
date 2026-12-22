use crate::engine::GridMask;
use crate::types::{DamageType, TileCellSpec, BLOCK_ENGAGE_RADIUS, BLOCK_STOP_OFFSET};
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
) -> Option<(f64, f64, f64)> {
    let radius = BLOCK_ENGAGE_RADIUS;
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

/// Shortest ground walkable path `(col, row)` avoiding walls, highlands, holes (+1000), and dynamic Crates.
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
    let mut is_endpoint = vec![false; n];
    for r in 0..rows {
        for c in 0..cols {
            let i = idx(r, c);
            let cell = &tiles[i];
            let ok = !cell.is_wall && !cell.is_highland && !cell.is_fly_only && !cell.is_forbidden && !crate_mask.contains(r, c);
            walkable[i] = ok;
            is_hole[i] = cell.is_hole;
            is_endpoint[i] = cell.is_endpoint;
        }
    }
    walkable[idx(sr, sc)] = true;
    walkable[idx(gr, gc)] = true;

    let mut dist = vec![f64::INFINITY; n];
    let mut parent = vec![-1_i32; n];
    let mut pq = BinaryHeap::new();
    let s_idx = idx(sr, sc);
    let g_idx = idx(gr, gc);
    dist[s_idx] = 0.0;
    pq.push(PathNode { cost: 0.0, r: sr, c: sc });

    let ortho = [(1, 0), (-1, 0), (0, 1), (0, -1)];
    let diag = [(1, 1), (1, -1), (-1, 1), (-1, -1)];
    let diag_cost = std::f64::consts::SQRT_2;

    while let Some(PathNode { cost, r, c }) = pq.pop() {
        let cur = idx(r, c);
        if cost > dist[cur] + 1e-9 {
            continue;
        }
        if cur == g_idx {
            break;
        }
        for (dr, dc) in ortho {
            let nr = r + dr;
            let nc = c + dc;
            if nr < 0 || nr >= rows || nc < 0 || nc >= cols {
                continue;
            }
            let ni = idx(nr, nc);
            if !walkable[ni] {
                continue;
            }
            let step_c = 1.0 + if is_hole[ni] { 1000.0 } else { 0.0 };
            let nd = cost + step_c;
            if nd + 1e-9 < dist[ni] {
                dist[ni] = nd;
                parent[ni] = cur as i32;
                pq.push(PathNode { cost: nd, r: nr, c: nc });
            }
        }
        for (dr, dc) in diag {
            let nr = r + dr;
            let nc = c + dc;
            if nr < 0 || nr >= rows || nc < 0 || nc >= cols {
                continue;
            }
            let ni = idx(nr, nc);
            let a1 = idx(r + dr, c);
            let a2 = idx(r, c + dc);
            if !walkable[ni]
                || !walkable[a1]
                || !walkable[a2]
                || is_hole[ni]
                || is_hole[a1]
                || is_hole[a2]
                || is_endpoint[a1]
                || is_endpoint[a2]
            {
                continue;
            }
            let nd = cost + diag_cost;
            if nd + 1e-9 < dist[ni] {
                dist[ni] = nd;
                parent[ni] = cur as i32;
                pq.push(PathNode { cost: nd, r: nr, c: nc });
            }
        }
    }

    if !dist[g_idx].is_finite() {
        return None;
    }
    let mut rev = Vec::new();
    let mut cur = g_idx as i32;
    while cur >= 0 {
        let r = cur / cols;
        let c = cur % cols;
        rev.push((c, r));
        cur = parent[cur as usize];
    }
    rev.reverse();
    Some(rev)
}
