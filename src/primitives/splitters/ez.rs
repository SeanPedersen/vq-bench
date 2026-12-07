//! `split(ez)`: EZPQ's segmentation (the EZPQ paper, Sec. 4-5) -- the equal-slope Extended
//! Zador bits of the principal axes, LPT-packed into segments of C = 8 bits.
//! -
//! Fit: x --> eigenpairs (s_j^2, u_j) of the second moment --> LB bits b_j in [0, C]
//!      summing to m C --> drop b_j = 0 --> LPT-pack the rest into m segments
//! Model: segment widths, U' (the d x d' funded eigenvectors, segment-contiguous), and
//!        the certificate (LB, ALG)
//! Code for vector x: empty
//! Apply: x --> x U', cut into the m segments
//! Reconstruct: (y_1, ..., y_m) --> [y_1, ..., y_m] U'^T
//! Score: (s_1, ..., s_m) --> s_1 + ... + s_m
//!
//! Expects centered input. U' holds only the funded axes, so a dropped axis reconstructs
//! to 0, its mean. The segment count is `m = round(bits * dim / C)`, capped at fit by the
//! number of axes with any variance, since each segment needs a funded axis.

use ndarray::{s, Array2, ArrayView2, Axis};

use crate::math::{ez_allocate, ez_distortion, ez_phi, ez_segment_cost, EZ_CAPACITY};
use crate::{coding, math, Splitter};

/// A fitted model: `(widths, (U', LB, ALG))`.
type Layout = (Vec<usize>, (Array2<f32>, f32, f32));

pub struct EzSplit {
    dim: usize,
    segments: usize,
    local_search: bool,
}

impl EzSplit {
    /// Segments for `bits` average bits per input dim over `dim` coordinates:
    /// `round(bits * dim / C)`.
    pub fn segment_count(dim: usize, bits: f64) -> usize {
        (bits * dim as f64 / EZ_CAPACITY).round() as usize
    }

    /// The EZPQ split of a `dim`-dimensional input at `bits` bits per dim.
    pub fn new(dim: usize, bits: f64) -> Self {
        // Always checked, not `debug_assert`: benchmarks run in release, where a segmentless
        // split would panic deep inside `Split` instead of here.
        let segments = Self::segment_count(dim, bits);
        assert!(segments >= 1, "EzSplit: {bits} bits over {dim} dims rounds to 0 segments");
        Self { dim, segments, local_search: true }
    }

    /// After LPT, improve the packing by single-item moves and pairwise swaps that lower the
    /// certificate `F = sum_g W_g 2^(2 eps_g)` (Lemma 3), until none does; then
    /// polish with moves and swaps scored by the exact EZ cost, letting axes enter or leave the
    /// dropped set. The result is kept only if its EZ cost does not exceed LPT's. On by default;
    /// `false` gives plain LPT.
    pub fn local_search(mut self, on: bool) -> Self {
        self.local_search = on;
        self
    }

    /// `(LB, ALG)` of a fitted model; `ALG / LB >= 1` is the optimality certificate the
    /// paper's `fit` returns (Algorithm 1).
    pub fn certificate(model: &[u8]) -> (f32, f32) {
        let (_, (_, lb, alg)) = Self::unpack(model);
        (lb, alg)
    }

    /// The segment widths and the funded-axis count `d'` (the columns of U') of a fitted model.
    pub fn layout(model: &[u8]) -> (Vec<usize>, usize) {
        let (widths, (basis, ..)) = Self::unpack(model);
        (widths, basis.ncols())
    }

    fn unpack(model: &[u8]) -> Layout {
        coding::unpack_model(model)
    }

    /// The LB bits of `variances` (descending, as the eigenvalues come) and their LPT
    /// packing into `m` segments, members ascending: each funded axis, by descending bits,
    /// to the least-loaded segment (ties to the lowest). LPT leaves no single move that
    /// lowers the larger of two loads, so the packing is locally optimal as Theorem
    /// thm:second-order assumes; local search would never move an item.
    pub(crate) fn pack(&self, variances: &[f64]) -> (Vec<f64>, Vec<Vec<usize>>) {
        // Only an axis with variance earns bits; past that count a segment would sit empty.
        let m = self.segments.min(variances.iter().filter(|&&s| s > 0.0).count());
        assert!(m >= 1, "EzSplit: no principal axis has any variance");
        let bits = ez_allocate(variances, m as f64 * EZ_CAPACITY);
        let mut items: Vec<usize> = (0..bits.len()).filter(|&j| bits[j] > 0.0).collect();
        assert!(items.len() >= m, "EzSplit: {} funded axes for {m} segments", items.len());
        items.sort_by(|&a, &b| {
            bits[b].total_cmp(&bits[a]).then(variances[b].total_cmp(&variances[a])).then(a.cmp(&b))
        });
        let mut segments = vec![Vec::new(); m];
        let mut loads = vec![0f64; m];
        for j in items {
            let g = (0..m).min_by(|&a, &b| loads[a].total_cmp(&loads[b])).unwrap();
            segments[g].push(j);
            loads[g] += bits[j];
        }
        if self.local_search {
            let lpt = segments.clone();
            segments = ez_polish(fbar_local_search(segments, &bits, variances), variances);
            // Keep the guarantee of Theorem thm:second-order, which covers the LPT packing.
            let alg = |s: &[Vec<usize>]| Self::certify(variances, &bits, s).1;
            if alg(&segments) > alg(&lpt) {
                segments = lpt;
            }
        }
        for segment in &mut segments {
            segment.sort_unstable();
        }
        (bits, segments)
    }

    /// `(LB, ALG)` (Lemma 2): LB is `sum_j D_j(b_j)` at the LB bits; ALG is the EZ
    /// cost of every segment plus the full variance of every dropped axis.
    pub(crate) fn certify(
        variances: &[f64],
        bits: &[f64],
        segments: &[Vec<usize>],
    ) -> (f64, f64) {
        let lb = variances.iter().zip(bits).map(|(&s, &b)| ez_distortion(s, b)).sum();
        let mut in_segment = vec![false; variances.len()];
        for g in segments {
            for &j in g {
                in_segment[j] = true;
            }
        }
        let dropped: f64 =
            variances.iter().zip(&in_segment).filter(|(_, &i)| !i).map(|(s, _)| s).sum();
        let alg = segments
            .iter()
            .map(|g| ez_segment_cost(&g.iter().map(|&j| variances[j]).collect::<Vec<_>>()))
            .sum::<f64>();
        (lb, alg + dropped)
    }

    /// Project onto U' and cut the result into the segments.
    fn segments_of(&self, model: &[u8], x: ArrayView2<f32>) -> Vec<Array2<f32>> {
        let (widths, (basis, ..)) = Self::unpack(model);
        let y = math::matmul(x, basis.view());
        let mut start = 0;
        widths
            .iter()
            .map(|&w| {
                start += w;
                y.slice(s![.., start - w..start]).to_owned()
            })
            .collect()
    }
}

/// Local search over single-item moves and pairwise swaps between segments that strictly lower
/// `F = sum_g W_g 2^(2 eps_g)`, with `W_g = sum_{j in g} D_j(b_j)` and
/// `eps_g = (sum_{j in g} b_j - C) / sum_{j in g} 1/phi'(b_j)` at the LB bits `b`. Each item in
/// turn takes its best improving move or swap (each unordered pair is tried once per pass), until
/// a pass changes nothing. Segments are never emptied; zero-bit axes stay dropped.
fn fbar_local_search(
    mut segments: Vec<Vec<usize>>,
    bits: &[f64],
    variances: &[f64],
) -> Vec<Vec<usize>> {
    const MAX_PASSES: usize = 1000;
    let m = segments.len();
    let dist: Vec<f64> = variances.iter().zip(bits).map(|(&s, &b)| ez_distortion(s, b)).collect();
    let inv: Vec<f64> =
        bits.iter().map(|&b| if b > 0.0 { 1.0 / ez_phi(b).1 } else { 0.0 }).collect();
    let term = |sb: f64, sip: f64, sd: f64| sd * (2.0 * (sb - EZ_CAPACITY) / sip).exp2();
    let mut owner = vec![usize::MAX; bits.len()];
    let (mut sb, mut sip) = (vec![0.0; m], vec![0.0; m]);
    let (mut sd, mut cost) = (vec![0.0; m], vec![0.0; m]);
    for (g, seg) in segments.iter().enumerate() {
        for &j in seg {
            owner[j] = g;
            sb[g] += bits[j];
            sip[g] += inv[j];
            sd[g] += dist[j];
        }
        cost[g] = term(sb[g], sip[g], sd[g]);
    }
    let mut items: Vec<usize> = segments.iter().flatten().copied().collect();
    items.sort_by(|&a, &b| bits[b].total_cmp(&bits[a]).then(a.cmp(&b)));
    for _ in 0..MAX_PASSES {
        let mut improved = false;
        for (pos, &j) in items.iter().enumerate() {
            let a = owner[j];
            let tol = 1e-12 * cost.iter().sum::<f64>();
            let (mut best, mut step) = (-tol, None);
            if segments[a].len() > 1 {
                let ca = term(sb[a] - bits[j], sip[a] - inv[j], sd[a] - dist[j]);
                for b in (0..m).filter(|&b| b != a) {
                    let cb = term(sb[b] + bits[j], sip[b] + inv[j], sd[b] + dist[j]);
                    let d = ca + cb - cost[a] - cost[b];
                    if d < best {
                        (best, step) = (d, Some((b, None)));
                    }
                }
            }
            for &i in &items[pos + 1..] {
                let b = owner[i];
                if b == a {
                    continue;
                }
                let (db, di, dd) = (bits[i] - bits[j], inv[i] - inv[j], dist[i] - dist[j]);
                let d = term(sb[a] + db, sip[a] + di, sd[a] + dd)
                    + term(sb[b] - db, sip[b] - di, sd[b] - dd)
                    - cost[a]
                    - cost[b];
                if d < best {
                    (best, step) = (d, Some((b, Some(i))));
                }
            }
            let Some((b, swap)) = step else { continue };
            segments[a].retain(|&x| x != j);
            segments[b].push(j);
            owner[j] = b;
            if let Some(i) = swap {
                segments[b].retain(|&x| x != i);
                segments[a].push(i);
                owner[i] = a;
            }
            for g in [a, b] {
                sb[g] = segments[g].iter().map(|&x| bits[x]).sum();
                sip[g] = segments[g].iter().map(|&x| inv[x]).sum();
                sd[g] = segments[g].iter().map(|&x| dist[x]).sum();
                cost[g] = term(sb[g], sip[g], sd[g]);
            }
            improved = true;
        }
        if !improved {
            break;
        }
    }
    segments
}

/// Exact-EZ local search over single-item moves and pairwise swaps, with the axes in no segment
/// as an extra pseudo-segment g0 whose cost is their variance. Run after `fbar_local_search`, it
/// lets axes enter or leave g0, which F cannot score. Each unordered pair is tried once per pass;
/// a move or swap delta is cached until one of its two segments changes. Real segments are never
/// emptied.
fn ez_polish(mut segments: Vec<Vec<usize>>, variances: &[f64]) -> Vec<Vec<usize>> {
    use rayon::prelude::*;
    const MAX_PASSES: usize = 1000;
    const STALE: (u64, u64, f64) = (u64::MAX, u64::MAX, 0.0);
    let d = variances.len();
    let m = segments.len();
    let mut in_segment = vec![false; d];
    for g in &segments {
        for &j in g {
            in_segment[j] = true;
        }
    }
    segments.push((0..d).filter(|&j| !in_segment[j]).collect());
    let g0 = m;
    let seg_cost = |g: usize, members: &mut dyn Iterator<Item = usize>| -> f64 {
        if g == g0 {
            return members.map(|j| variances[j]).sum();
        }
        let mut stack = [0f64; 64];
        let mut n = 0;
        let mut heap = Vec::new();
        for j in members {
            if n < stack.len() {
                stack[n] = variances[j];
            } else {
                if heap.is_empty() {
                    heap.extend_from_slice(&stack);
                }
                heap.push(variances[j]);
            }
            n += 1;
        }
        ez_segment_cost(if heap.is_empty() { &stack[..n] } else { &heap })
    };
    let mut owner = vec![0usize; d];
    for (g, seg) in segments.iter().enumerate() {
        for &j in seg {
            owner[j] = g;
        }
    }
    let mut cost: Vec<f64> =
        segments.iter().enumerate().map(|(g, s)| seg_cost(g, &mut s.iter().copied())).collect();
    let mut stamp: Vec<u64> = (0..=m as u64).collect();
    let mut clock = m as u64;
    let mut items: Vec<usize> = (0..d).collect();
    items.sort_by(|&a, &b| variances[b].total_cmp(&variances[a]).then(a.cmp(&b)));
    let mut move_cache = vec![STALE; d * (m + 1)];
    let mut swap_cache = vec![STALE; d * d];
    for _ in 0..MAX_PASSES {
        let mut improved = false;
        for pos in 0..d {
            let j = items[pos];
            let a = owner[j];
            let tol = 1e-12 * cost.iter().sum::<f64>();
            let (mut best, mut step) = (-tol, None);
            if a == g0 || segments[a].len() > 1 {
                let targets: Vec<usize> = (0..=m).filter(|&b| b != a).collect();
                let fresh = |b: &usize| {
                    let (sa, sb, _) = move_cache[j * (m + 1) + *b];
                    sa != stamp[a] || sb != stamp[*b]
                };
                if targets.iter().any(fresh) {
                    let ca = seg_cost(a, &mut segments[a].iter().copied().filter(|&x| x != j));
                    let new: Vec<(usize, f64)> = targets
                        .par_iter()
                        .filter(|b| fresh(b))
                        .map(|&b| {
                            let cb = seg_cost(b, &mut segments[b].iter().copied().chain([j]));
                            (b, ca + cb - cost[a] - cost[b])
                        })
                        .collect();
                    for (b, v) in new {
                        move_cache[j * (m + 1) + b] = (stamp[a], stamp[b], v);
                    }
                }
                for &b in &targets {
                    let v = move_cache[j * (m + 1) + b].2;
                    if v < best {
                        (best, step) = (v, Some((b, None)));
                    }
                }
            }
            let partners: Vec<usize> =
                items[pos + 1..].iter().copied().filter(|&i| owner[i] != a).collect();
            let new: Vec<(usize, f64)> = partners
                .par_iter()
                .filter_map(|&i| {
                    let b = owner[i];
                    let (sa, sb, _) = swap_cache[j * d + i];
                    if sa == stamp[a] && sb == stamp[b] {
                        return None;
                    }
                    let ma = &mut segments[a].iter().copied().filter(|&x| x != j).chain([i]);
                    let mb = &mut segments[b].iter().copied().filter(|&x| x != i).chain([j]);
                    Some((i, seg_cost(a, ma) + seg_cost(b, mb) - cost[a] - cost[b]))
                })
                .collect();
            for (i, v) in new {
                swap_cache[j * d + i] = (stamp[a], stamp[owner[i]], v);
            }
            for &i in &partners {
                let v = swap_cache[j * d + i].2;
                if v < best {
                    (best, step) = (v, Some((owner[i], Some(i))));
                }
            }
            let Some((b, swap)) = step else { continue };
            segments[a].retain(|&x| x != j);
            segments[b].push(j);
            owner[j] = b;
            if let Some(i) = swap {
                segments[b].retain(|&x| x != i);
                segments[a].push(i);
                owner[i] = a;
            }
            for g in [a, b] {
                cost[g] = seg_cost(g, &mut segments[g].iter().copied());
                clock += 1;
                stamp[g] = clock;
            }
            improved = true;
        }
        if !improved {
            break;
        }
    }
    segments.truncate(m);
    segments
}

impl Splitter for EzSplit {
    fn describe() -> &'static str {
        "equal-slope extended Zador bits over the PCA axes, LPT-packed into equal-bit segments"
    }

    fn n_branches(&self, model: &[u8]) -> usize {
        coding::unpack_model_head::<Vec<usize>>(model).len()
    }

    fn fit(&self, vectors: ArrayView2<f32>, _queries: Option<ArrayView2<f32>>) -> Vec<u8> {
        assert_eq!(vectors.ncols(), self.dim, "EzSplit built for another dim");
        // Axis j is eigenvector j, largest variance first, with s_j^2 its eigenvalue.
        let (eigenvalues, axes) = math::symmetric_eigen(math::second_moment(vectors).view());
        let variances: Vec<f64> = eigenvalues.iter().map(|&v| (v as f64).max(0.0)).collect();
        let (bits, segments) = self.pack(&variances);
        let (lb, alg) = Self::certify(&variances, &bits, &segments);
        let widths: Vec<usize> = segments.iter().map(Vec::len).collect();
        let order: Vec<usize> = segments.into_iter().flatten().collect();
        coding::pack_model((widths, (axes.select(Axis(1), &order), lb as f32, alg as f32)))
    }

    // encode omitted: the layout owns no per-vector bits.

    fn code_bytes(&self, _model: &[u8], _in_dim: usize) -> Option<usize> {
        Some(0)
    }

    fn apply(&self, model: &[u8], vectors: ArrayView2<f32>, _codes: &[&[u8]]) -> Vec<Array2<f32>> {
        self.segments_of(model, vectors)
    }

    fn apply_queries(&self, model: &[u8], queries: ArrayView2<f32>) -> Vec<Array2<f32>> {
        self.segments_of(model, queries)
    }

    fn reconstruct(
        &self,
        model: &[u8],
        _codes: &[&[u8]],
        child_recons: &[Array2<f32>],
    ) -> Array2<f32> {
        let (widths, (basis, ..)) = Self::unpack(model);
        let mut y = Array2::zeros((child_recons[0].nrows(), basis.ncols()));
        let mut start = 0;
        for (block, &w) in child_recons.iter().zip(&widths) {
            y.slice_mut(s![.., start..start + w]).assign(block);
            start += w;
        }
        math::matmul(y.view(), basis.t())
    }

    fn score(
        &self,
        _model: &[u8],
        _codes: &[&[u8]],
        _query: ArrayView2<f32>,
        child_scores: &[Array2<f32>],
    ) -> Array2<f32> {
        // The segments span orthonormal axes and a dropped axis reconstructs to 0, so the
        // full dot is the sum over segments.
        let mut out = child_scores[0].clone();
        for child_score in &child_scores[1..] {
            out += child_score;
        }
        out
    }

    fn branch_in_dim(&self, model: &[u8], _in_dim: usize, branch: usize) -> usize {
        // Called once per branch on every Split call, so read the widths, not the basis.
        coding::unpack_model_head::<Vec<usize>>(model)[branch]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::testing::{assert_close, assert_pipeline_scores, with_variances};
    use crate::{Kmeans, Pipeline, Split};

    /// A steep spectrum, variance `2^(-j/4)`, whose tail earns no bits at 1 bit/dim.
    fn steep(d: usize) -> Vec<f32> {
        (0..d).map(|j| 2f32.powf(-(j as f32) / 4.0)).collect()
    }

    /// The spectra of the reference checks, as in the paper's Python reference code.
    fn python_spectrum(name: &str, d: usize) -> Vec<f64> {
        match name {
            "power_law" => (1..=d).map(|j| (j as f64).powf(-1.35)).collect(),
            "exp_decay" => {
                let rate = 1000f64.ln() / (d - 1) as f64;
                (0..d).map(|j| (-(j as f64) * rate).exp()).collect()
            }
            _ => unreachable!(),
        }
    }

    /// Partitions and certificates against `algos.ezpq(s2, m, "lpt")` of the ez-numerics
    /// reference, run on this file's spline table (Table 12).
    #[test]
    fn lpt_and_certificate_match_the_python_reference() {
        let cases: [(&str, usize, f64, &str); 4] = [
            ("power_law", 8, 1.0000044476204668, "0,17,24,35,41,51|1,14,22,30,38,46|\
                2,13,21,29,37,40|3,12,20,28,31,45,47|4,11,19,25,34,42,50|5,10,18,23,36,39|\
                6,9,16,26,32,44,48|7,8,15,27,33,43,49"),
            ("power_law", 16, 1.0039537070965023, "0,41,57|1,30,46,63|2,29,45,61|\
                3,28,44,60|4,27,43,59|5,26,42,58|6,25,40,56|7,24,39,55|8,23,38,54,62|\
                9,22,37,51|10,21,36,49|11,20,35,47|12,19,34,48|13,18,33,50|14,17,32,52|\
                15,16,31,53"),
            ("exp_decay", 8, 1.0004027427635462, "0,15,16,31,32|1,14,17,30,33|\
                2,13,18,29,34|3,12,19,28,35|4,11,20,27|5,10,21,26|6,9,22,25|7,8,23,24"),
            ("exp_decay", 16, 1.0085945712932642, "0,31,32|1,30,33|2,29,34|3,28,35|\
                4,27,36|5,26,37|6,25,38|7,24,41|8,23,44|9,22,47,48|10,21,46,49|11,20,45,50|\
                12,19,43|13,18,42|14,17,39|15,16,40"),
        ];
        for (spectrum, m, ratio, want) in cases {
            let d = 64;
            let split = EzSplit::new(d, m as f64 * EZ_CAPACITY / d as f64).local_search(false);
            let variances = python_spectrum(spectrum, d);
            let (bits, segments) = split.pack(&variances);
            let mut sorted = segments.clone();
            sorted.sort();
            let got: Vec<String> = sorted
                .iter()
                .map(|g| g.iter().map(|j| j.to_string()).collect::<Vec<_>>().join(","))
                .collect();
            assert_eq!(got.join("|"), want, "{spectrum} m={m}");
            let (lb, alg) = EzSplit::certify(&variances, &bits, &segments);
            assert!((alg / lb - ratio).abs() < 1e-7, "{spectrum} m={m}: {} vs {ratio}", alg / lb);
        }
    }

    /// No move of one item between two segments lowers the larger load: the packing is
    /// locally optimal (Sec. 4.3.1), and so over-packing stays below the smallest
    /// item of its segment (eq. (13)).
    #[test]
    fn local_search_never_raises_alg() {
        for (d, p) in [(48usize, 1.0f64), (96, 1.5), (60, 0.8)] {
            let var: Vec<f64> = (1..=d).map(|j| (j as f64).powf(-p)).collect();
            for m in [d / 4, d / 3, d / 2] {
                let plain = EzSplit::new(d, m as f64 * EZ_CAPACITY / d as f64).local_search(false);
                let ls = EzSplit::new(d, m as f64 * EZ_CAPACITY / d as f64);
                let (b0, s0) = plain.pack(&var);
                let (b1, s1) = ls.pack(&var);
                let (_, a0) = EzSplit::certify(&var, &b0, &s0);
                let (_, a1) = EzSplit::certify(&var, &b1, &s1);
                assert!(a1 <= a0 * (1.0 + 1e-9), "d {d} p {p} m {m}: ls {a1} > lpt {a0}");
                assert_eq!(s1.len(), m);
                assert!(s1.iter().all(|g| !g.is_empty()));
            }
        }
    }

    #[test]
    fn lpt_is_locally_optimal() {
        for (d, p, m) in [(64, 1.35, 8), (64, 0.5, 20), (128, 2.0, 30), (12, 1.0, 5)] {
            let variances: Vec<f64> = (1..=d).map(|j| (j as f64).powf(-p)).collect();
            let split = EzSplit::new(d, m as f64 * EZ_CAPACITY / d as f64).local_search(false);
            let (bits, segments) = split.pack(&variances);
            let loads: Vec<f64> =
                segments.iter().map(|g| g.iter().map(|&j| bits[j]).sum()).collect();
            let lightest = loads.iter().copied().fold(f64::INFINITY, f64::min);
            for (g, members) in segments.iter().enumerate() {
                for &j in members {
                    assert!(loads[g] - lightest <= bits[j] + 1e-9, "d={d} p={p} m={m}");
                }
            }
        }
    }

    /// An axis that earns the full `C` bits holds a segment alone.
    #[test]
    fn a_capped_axis_is_a_singleton() {
        let mut variances: Vec<f64> = (1..=24).map(|j| (j as f64).powf(-1.0)).collect();
        variances[0] = 1e9;
        let split = EzSplit::new(24, 1.0);
        let (bits, segments) = split.pack(&variances);
        assert_eq!(bits[0], EZ_CAPACITY);
        assert!(segments.contains(&vec![0]), "{segments:?}");
    }

    /// U' keeps only the funded axes: a `d x d'` basis whose pass-through is the
    /// projection onto them, and the same layout whatever rotation the data arrives in. With
    /// local search the layout may differ between near-tied packings, but not the certificate.
    #[test]
    fn projects_onto_the_funded_axes() {
        let d = 64;
        let x = with_variances(2000, &steep(d), 10);
        let rotation = math::random_orthogonal(&mut math::seed(11), d);
        let rotated = math::matmul(x.view(), rotation.view());
        let split = EzSplit::new(d, 1.0).local_search(false);
        let model = split.fit(rotated.view(), None);
        let (widths, (basis, ..)) = EzSplit::unpack(&model);
        let kept = basis.ncols();
        assert!(kept < d, "a steep spectrum at 1 bit/dim must drop axes");
        assert_eq!((basis.nrows(), widths.iter().sum::<usize>()), (d, kept));
        assert_eq!(widths, EzSplit::unpack(&split.fit(x.view(), None)).0);
        let ls = EzSplit::new(d, 1.0);
        let (lb, alg) = EzSplit::certificate(&ls.fit(rotated.view(), None));
        let (lb0, alg0) = EzSplit::certificate(&ls.fit(x.view(), None));
        assert!((alg / lb / (alg0 / lb0) - 1.0).abs() < 1e-5, "{alg}/{lb} vs {alg0}/{lb0}");

        let recon = split.reconstruct(&model, &[], &split.apply(&model, rotated.view(), &[]));
        let y = math::matmul(rotated.view(), basis.view());
        assert_close(&recon, &math::matmul(y.view(), basis.t()), 1e-4);
    }

    /// Through `Split` with a k-means child per segment, the score is the exact dot with
    /// the reconstruction -- dropped axes contribute 0 to both.
    #[test]
    fn composes_in_pipeline() {
        let v = with_variances(600, &steep(16), 7);
        let q = math::gaussian(&mut math::seed(8), (5, 16));
        let split = Split::from_factory(EzSplit::new(16, 1.0), |b, branch_dim| {
            Pipeline::new(branch_dim, vec![Box::new(Kmeans::new(256, 42 + b as u64))]).unwrap()
        });
        assert_pipeline_scores(vec![Box::new(split)], v.view(), q.view(), None, 1e-3);
    }

    /// A fitted model carries `(LB, ALG)` with ALG >= LB (Lemma 2).
    #[test]
    fn fitted_model_stores_the_certificate() {
        let x = with_variances(4000, &steep(32), 5);
        let model = EzSplit::new(32, 1.0).fit(x.view(), None);
        let (lb, alg) = EzSplit::certificate(&model);
        assert!(lb > 0.0 && alg >= lb * (1.0 - 1e-5), "LB {lb}, ALG {alg}");
    }

    #[test]
    fn deterministic_model() {
        let v = with_variances(500, &steep(32), 5);
        let split = EzSplit::new(32, 2.0);
        assert_eq!(split.fit(v.view(), None), split.fit(v.view(), None));
    }

    /// 3 segments asked for, but only one axis has any variance: one segment, holding it.
    #[test]
    fn caps_segments_at_axes_with_variance() {
        let v = with_variances(200, &[1.0, 0.0, 0.0, 0.0], 6);
        let split = EzSplit::new(4, 6.0);
        let model = split.fit(v.view(), None);
        assert_eq!(split.n_branches(&model), 1);
        assert_eq!(EzSplit::unpack(&model).0, vec![1]);
    }

    #[test]
    #[should_panic(expected = "no principal axis has any variance")]
    fn refuses_data_without_variance() {
        EzSplit::new(4, 1.0).fit(Array2::zeros((20, 4)).view(), None);
    }
}
