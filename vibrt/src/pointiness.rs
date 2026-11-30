// SPDX-FileCopyrightText: 2011-2022 Blender Foundation
// SPDX-License-Identifier: Apache-2.0
//! Cycles' welded-vertex curvature attribute, adapted from
//! blender-v5.1-release/intern/cycles/blender/mesh.cpp (attr_create_pointiness).

use std::collections::{HashMap, HashSet};

// A power-of-two cell wider than sqrt(f32::EPSILON). Any weldable pair
// lies in the same or an adjacent cell; the original distance test still
// decides whether it welds. Use f64 so cell boundaries are exact for f32s.
fn cell(p: &[f32; 3]) -> [i64; 3] {
    p.map(|x| (f64::from(x) * 2048.0).floor() as i64)
}

fn weld_vertices(positions: &[[f32; 3]]) -> Vec<usize> {
    let n = positions.len();
    let sums: Vec<f32> = positions.iter().map(|p| p.iter().sum()).collect();
    let mut sorted: Vec<usize> = (0..n).collect();
    // Preserve the original total order, including coincident-vertex ties.
    sorted.sort_unstable_by(|&a, &b| sums[a].total_cmp(&sums[b]).then_with(|| b.cmp(&a)));
    let mut original: Vec<usize> = (0..n).collect();
    let mut grid: Option<HashMap<[i64; 3], Vec<usize>>> = None;
    let mut can_index = None;
    for (order, &a) in sorted.iter().enumerate() {
        // Short runs cost less to scan than to index. Check ahead once rather
        // than adding an indexing branch to every distance comparison.
        let long_run = order + 1024 < n
            && sums[sorted[order + 1024]] - sums[a] <= 3.0 * f32::EPSILON
            && *can_index.get_or_insert_with(|| {
                // Avoid integer conversion of unusual coordinates and sums.
                positions
                    .iter()
                    .flatten()
                    .all(|x| x.is_finite() && x.abs() < 1e12)
                    && sums.iter().all(|x| x.is_finite())
            });
        let tail = &sorted[order + 1..];
        let scan = if long_run { &tail[..16] } else { tail };
        for &b in scan {
            if sums[b] - sums[a] > 3.0 * f32::EPSILON {
                break;
            }
            if squared_distance(positions[a], positions[b]) < f32::EPSILON {
                original[a] = b;
                break;
            }
        }
        if !long_run || original[a] != a {
            continue;
        }
        // Most vertices finish within a few comparisons. Build the
        // index only when an equal-sum run makes the scan expensive.
        let grid = grid.get_or_insert_with(|| {
            let mut cells: HashMap<_, Vec<usize>> = HashMap::new();
            for (rank, &vertex) in sorted.iter().enumerate() {
                cells
                    .entry(cell(&positions[vertex]))
                    .or_default()
                    .push(rank);
            }
            cells
        });
        // 0.75 cells is slightly wider than the weld radius. Search
        // only cells intersecting that cube (8--27, depending on the
        // point's position within its cell).
        let lower = positions[a].map(|x| (f64::from(x) * 2048.0 - 0.75).floor() as i64);
        let upper = positions[a].map(|x| (f64::from(x) * 2048.0 + 0.75).floor() as i64);
        let start = order + 17;
        // Match the first vertex in the original scan, not the nearest one
        // or whichever bucket happens to be visited first.
        let mut best = n;
        for x in lower[0]..=upper[0] {
            for y in lower[1]..=upper[1] {
                for z in lower[2]..=upper[2] {
                    let key = [x, y, z];
                    let Some(ranks) = grid.get(&key) else {
                        continue;
                    };
                    let first = ranks.partition_point(|&rank| rank < start);
                    for &rank in &ranks[first..] {
                        let candidate = sorted[rank];
                        if rank >= best || sums[candidate] - sums[a] > 3.0 * f32::EPSILON {
                            break;
                        }
                        if squared_distance(positions[a], positions[candidate]) < f32::EPSILON {
                            best = rank;
                            break;
                        }
                    }
                }
            }
        }
        if best < n {
            original[a] = sorted[best];
        }
    }
    original
}

fn squared_distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    (0..3).map(|k| (b[k] - a[k]).powi(2)).sum()
}

pub fn compute(positions: &[[f32; 3]], normals: &[[f32; 3]], edges: &[[u32; 2]]) -> Vec<f32> {
    let n = positions.len();
    let mut original = weld_vertices(positions);
    for i in 0..n {
        let mut root = original[i];
        while root != original[root] {
            root = original[root];
        }
        original[i] = root;
    }
    let mut normal = vec![[0.0f32; 3]; n];
    for i in 0..n {
        for k in 0..3 {
            normal[original[i]][k] += normals[i][k];
        }
    }
    for v in &mut normal {
        let length = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if length > 0.0 {
            for x in v {
                *x /= length;
            }
        }
    }
    let mut visited = HashSet::new();
    let mut unique_edges = Vec::new();
    let mut accumulated = vec![[0.0f32; 3]; n];
    let mut count = vec![0u32; n];
    for edge in edges {
        let a = original[edge[0] as usize];
        let b = original[edge[1] as usize];
        if !visited.insert((a.min(b), a.max(b))) {
            continue;
        }
        unique_edges.push((a, b));
        let delta = std::array::from_fn::<_, 3, _>(|k| positions[b][k] - positions[a][k]);
        let length = delta.iter().map(|x| x * x).sum::<f32>().sqrt();
        if length > 0.0 {
            for k in 0..3 {
                accumulated[a][k] += delta[k] / length;
                accumulated[b][k] -= delta[k] / length;
            }
        }
        count[a] += 1;
        count[b] += 1;
    }
    let raw: Vec<f32> = (0..n)
        .map(|i| {
            if count[i] == 0 {
                return 0.0;
            }
            let cosine: f32 = (0..3)
                .map(|k| normal[i][k] * accumulated[i][k])
                .sum::<f32>()
                / count[i] as f32;
            cosine.clamp(-1.0, 1.0).acos() / std::f32::consts::PI
        })
        .collect();
    let mut blurred = raw.clone();
    for (a, b) in unique_edges {
        blurred[a] += raw[b];
        blurred[b] += raw[a];
    }
    for i in 0..n {
        blurred[i] /= (count[i] + 1) as f32;
    }
    original.into_iter().map(|i| blurred[i]).collect()
}

#[cfg(test)]
mod tests {
    use super::{compute, weld_vertices};

    fn reference_weld(positions: &[[f32; 3]]) -> Vec<usize> {
        let sums: Vec<f32> = positions.iter().map(|p| p.iter().sum()).collect();
        let mut sorted: Vec<usize> = (0..positions.len()).collect();
        sorted.sort_unstable_by(|&a, &b| sums[a].total_cmp(&sums[b]).then_with(|| b.cmp(&a)));
        let mut original: Vec<usize> = (0..positions.len()).collect();
        for (order, &a) in sorted.iter().enumerate() {
            for &b in &sorted[order + 1..] {
                if sums[b] - sums[a] > 3.0 * f32::EPSILON {
                    break;
                }
                let distance: f32 = (0..3)
                    .map(|k| (positions[b][k] - positions[a][k]).powi(2))
                    .sum();
                if distance < f32::EPSILON {
                    original[a] = b;
                    break;
                }
            }
        }
        original
    }

    #[test]
    fn spatial_welding_preserves_first_match_and_tolerances() {
        // Long equal-sum runs force the indexed path. Include near matches,
        // multiple possible matches, negative cells, and cell boundaries.
        for scale in [0.0001, 0.000244140625, 0.01, 1.0, 1e13] {
            let mut positions = Vec::new();
            for i in 0..2048 {
                let x = ((i * 137 % 2053) as f32 - 1026.0) * scale;
                positions.push([x, -x, 0.0]);
                if i % 7 == 0 {
                    positions.push([x + 0.0001, -x - 0.0001, 0.0]);
                }
                if i % 11 == 0 {
                    positions.push([x, -x, 2.0 * f32::EPSILON]);
                }
            }
            assert_eq!(weld_vertices(&positions), reference_weld(&positions));
        }
    }

    #[test]
    fn spatial_welding_matches_scan_on_all_axes() {
        let mut seed = 7u32;
        let mut positions = Vec::new();
        for i in 0..4096 {
            let p = std::array::from_fn(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed % 100) as f32 * 0.00005 - 0.0025
            });
            positions.push(if i % 2 == 0 {
                [p[0], p[1], -p[0] - p[1]]
            } else {
                p
            });
        }
        assert_eq!(weld_vertices(&positions), reference_weld(&positions));
        assert_eq!(weld_vertices(&[]), Vec::<usize>::new());
        let extreme = [[f32::MAX; 3]; 40];
        assert_eq!(weld_vertices(&extreme), reference_weld(&extreme));
    }

    #[test]
    fn flat_patch_and_welded_seam_are_neutral() {
        let positions = [
            [0., 0., 0.],
            [1., 0., 0.],
            [1., 1., 0.],
            [0., 1., 0.],
            [0., 0., 0.],
        ];
        let normals = [[0., 0., 1.]; 5];
        let edges = [[0, 1], [1, 2], [2, 3], [3, 4], [4, 1]];
        for value in compute(&positions, &normals, &edges) {
            assert!((value - 0.5).abs() < 1e-6);
        }
        assert_eq!(compute(&[[0., 0., 0.]], &[[0., 0., 1.]], &[]), [0.0]);
    }

    #[test]
    fn distinct_and_coincident_equal_sum_vertices_sort_consistently() {
        // A comparator that only tie-breaks coincident vertices violates
        // transitivity on this mix (the Barbershop export used to panic).
        let positions: Vec<_> = (0..128)
            .map(|i| {
                let x = (i % 17) as f32;
                [x, -x, 0.0]
            })
            .collect();
        let edges: Vec<_> = (1..128).map(|i| [i - 1, i]).collect();
        let values = compute(&positions, &vec![[0., 0., 1.]; 128], &edges);
        assert!(values.iter().all(|v| (*v - 0.5).abs() < 1e-6));
    }
}
