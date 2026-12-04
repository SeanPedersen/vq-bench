//! The Extended Zador (EZ) model of k-means distortion (the EZPQ paper, Sec. 3 and App. A): a
//! coordinate of variance `s^2` given `b` bits costs `D(b) = s^2 2^(-2 phi(b))`, and a bit
//! budget is spent at equal slopes `D_j(b_j) phi'(b_j) = lambda` (eq. (11) of the paper).

use std::f64::consts::LN_2;
use std::sync::OnceLock;

/// Bits per segment the effective rate is fitted at: `C = 8`, a 256-codeword k-means.
pub const EZ_CAPACITY: f64 = 8.0;

const OUTER_STEPS: usize = 400;
const REF_TOL: f64 = 1e-10;
const CERT_MARGIN: f64 = 2e-12;
const NEWTON_OUTER_STEPS: usize = 60;
const NEWTON_OUTER_TOL: f64 = 1e-2;
const NEWTON_STEPS: usize = 30;
const NEWTON_TOL: f64 = 1e-15;
const INNER_STEPS: usize = 200;
const INNER_TOL: f64 = 1e-12;
/// Segments up to this size are solved on the stack.
const STACK_DIM: usize = 32;

/// `(b_k, alpha_k, beta_k, gamma_k)` of the quadratic spline
/// `phi(b) = alpha_k + beta_k (b - b_k) + gamma_k (b - b_k)^2 / 2` on `[b_k, b_{k+1}]`:
/// Table 12 of the paper (C = 8) verbatim. Knots are 0, the measured rates `8/d`,
/// and the geometric midpoints between them.
const SPLINE: [(f64, f64, f64, f64); 34] = [
    (0.000000, 0.000000, 0.743971, 0.000000),
    (0.031250, 0.023249, 0.743971, 0.000000), // d = 256
    (0.044194, 0.032879, 0.743971, 0.000000),
    (0.062500, 0.046498, 0.743971, 0.000000), // d = 128
    (0.072169, 0.053691, 0.743971, 0.000000),
    (0.083333, 0.061998, 0.743971, 0.248356), // d = 96
    (0.102062, 0.075975, 0.748622, 0.342799),
    (0.125000, 0.093237, 0.756485, 0.297052), // d = 64
    (0.144338, 0.107921, 0.762230, 0.199398),
    (0.166667, 0.124991, 0.766682, 0.153413), // d = 48
    (0.204124, 0.153816, 0.772428, 0.205083),
    (0.250000, 0.189468, 0.781837, 0.229027), // d = 32
    (0.288675, 0.219877, 0.790695, 0.303623),
    (0.333333, 0.255490, 0.804254, 0.258723), // d = 24
    (0.365148, 0.281209, 0.812485, 0.114047),
    (0.400000, 0.309594, 0.816460, 0.051888), // d = 20
    (0.447214, 0.348200, 0.818910, 0.113962),
    (0.500000, 0.391586, 0.824925, 0.137013), // d = 16
    (0.577350, 0.455804, 0.835523, 0.108886),
    (0.666667, 0.530865, 0.845248, 0.000000), // d = 12
    (0.730297, 0.584648, 0.845248, 0.000000),
    (0.800000, 0.643564, 0.845248, 0.000000), // d = 10
    (0.894427, 0.723379, 0.845248, 0.000000),
    (1.000000, 0.812614, 0.845248, 0.000000), // d = 8
    (1.154701, 0.943375, 0.845248, 0.069457),
    (1.333333, 1.095472, 0.857656, 0.052201), // d = 6
    (1.632993, 1.354821, 0.873298, 0.000000),
    (2.000000, 1.675327, 0.873298, 0.054752), // d = 4
    (2.309401, 1.948147, 0.890239, 0.035710),
    (2.666667, 2.268478, 0.902997, 0.000000), // d = 3
    (3.265986, 2.809662, 0.902997, 0.053167),
    (4.000000, 3.486796, 0.942022, 0.000000), // d = 2
    (5.656854, 5.047589, 0.942022, 0.010518),
    (8.000000, 7.283759, 0.966668, 0.000000), // d = 1
];

/// The effective rate `phi(b)` and its slope `phi'(b)`, with `b` clamped to `[0, C]`.
pub fn ez_phi(b: f64) -> (f64, f64) {
    let b = b.clamp(0.0, EZ_CAPACITY);
    // The piece of the last knot <= b; b = C reads the final row, as the reference does.
    let k = SPLINE.partition_point(|&(knot, ..)| knot <= b) - 1;
    let (knot, alpha, beta, gamma) = SPLINE[k];
    let x = b - knot;
    (alpha + beta * x + 0.5 * gamma * x * x, beta + gamma * x)
}

/// `D(b) = s2 2^(-2 phi(b))`: the EZ distortion of a variance-`s2` coordinate at `b` bits.
pub fn ez_distortion(s2: f64, b: f64) -> f64 {
    s2 * (-2.0 * ez_phi(b).0).exp2()
}

/// `log2(s^2 / (D(b) phi'(b)))`, strictly increasing in `b` by property (c) of `phi`.
fn slope_level(b: f64) -> f64 {
    let (phi, dphi) = ez_phi(b);
    2.0 * phi - dphi.log2()
}

/// `slope_level` on piece `k` at offset `x`, by that piece's own formula.
fn piece_level(k: usize, x: f64) -> f64 {
    let (_, alpha, beta, gamma) = SPLINE[k];
    2.0 * (alpha + beta * x + 0.5 * gamma * x * x) - (beta + gamma * x).log2()
}

/// `slope_level` at the start and at the end of each piece. The table is C^1 only to its
/// 6 decimals, so the two need not agree at a knot: where `slope_level` jumps up across
/// knot `k + 1`, a level in the gap pins `b` to the knot, at `pinned[k]`, the point the
/// bisection of `bisect_bits` settles on; where it jumps down, the level has three
/// crossings and `bisect_bits` picks one.
struct Levels {
    start: [f64; 34],
    end: [f64; 33],
    pinned: [f64; 33],
}

/// Bisection on `[0, C]` for the boundary of `below(b)`, to `INNER_TOL`.
fn bisect(below: impl Fn(f64) -> bool) -> f64 {
    let (mut lo, mut hi) = (0.0, EZ_CAPACITY);
    for _ in 0..INNER_STEPS {
        let mid = 0.5 * (lo + hi);
        if below(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
        if hi - lo < INNER_TOL {
            break;
        }
    }
    0.5 * (lo + hi)
}

/// `coordinate_bits` as the reference computes it, all by bisection.
fn bisect_coordinate_bits(lv: &Levels, t: f64) -> f64 {
    if t <= lv.start[0] {
        0.0
    } else if t >= lv.start[33] {
        EZ_CAPACITY
    } else {
        bisect_bits(t)
    }
}

/// The `b` with `slope_level(b) = t`, by bisection.
fn bisect_bits(t: f64) -> f64 {
    bisect(|b| slope_level(b) < t)
}

fn levels() -> &'static Levels {
    static LEVELS: OnceLock<Levels> = OnceLock::new();
    LEVELS.get_or_init(|| {
        let mut start = [0.0; 34];
        let mut end = [0.0; 33];
        let mut pinned = [0.0; 33];
        for k in 0..34 {
            start[k] = piece_level(k, 0.0);
            if k < 33 {
                let next = SPLINE[k + 1].0;
                end[k] = piece_level(k, next - SPLINE[k].0);
                pinned[k] = bisect(|b| b < next);
            }
        }
        Levels { start, end, pinned }
    })
}

/// The `b` in `[0, C]` whose slope `D(b) phi'(b)` meets `lambda`, given
/// `t = log2(s^2 / lambda)`, and `db/dt` there (0 where `b` is pinned to 0, `C` or a knot).
/// On a piece, `slope_level` is increasing and convex, so Newton from the piece's right end
/// descends monotonically onto the root.
fn coordinate_bits(lv: &Levels, t: f64) -> (f64, f64) {
    if t <= lv.start[0] {
        return (0.0, 0.0);
    }
    if t >= lv.start[33] {
        return (EZ_CAPACITY, 0.0);
    }
    let k = lv.start.partition_point(|&l| l <= t) - 1;
    let (knot, alpha, beta, gamma) = SPLINE[k];
    let h = SPLINE[k + 1].0 - knot;
    if t >= lv.end[k] {
        return (lv.pinned[k], 0.0);
    }
    if k > 0 && t < lv.end[k - 1] {
        return (bisect_bits(t), 0.0);
    }
    let (x, deriv) = if gamma == 0.0 {
        ((t + beta.log2() - 2.0 * alpha) / (2.0 * beta), 2.0 * beta)
    } else {
        piece_newton(SPLINE[k], h, t)
    };
    (knot + x.clamp(0.0, h), 1.0 / deriv)
}

/// The root `x` in `[0, h]` of `slope_level = t` on the piece `(_, alpha, beta, gamma)`,
/// and `d slope_level / db` there.
fn piece_newton((_, alpha, beta, gamma): (f64, f64, f64, f64), h: f64, t: f64) -> (f64, f64) {
    let mut x = h;
    let mut deriv = 0.0;
    for _ in 0..NEWTON_STEPS {
        let dphi = beta + gamma * x;
        let f = 2.0 * (alpha + beta * x + 0.5 * gamma * x * x) - dphi.log2() - t;
        deriv = 2.0 * dphi - gamma / (dphi * LN_2);
        let step = f / deriv;
        x = (x - step).clamp(0.0, h);
        if step.abs() <= NEWTON_TOL {
            break;
        }
    }
    (x, deriv)
}

/// What the totals evaluated so far prove about others, totals being nonincreasing in
/// `log lambda`: at or left of `above` the total exceeds the band around the budget, at or
/// right of `below` it falls short of it, and on `[in_lo, in_hi]` it is inside.
struct Certificates {
    budget: f64,
    band: f64,
    margin: f64,
    above: f64,
    below: f64,
    in_lo: f64,
    in_hi: f64,
}

impl Certificates {
    fn new(budget: f64, band: f64, margin: f64) -> Self {
        let (above, below) = (f64::NEG_INFINITY, f64::INFINITY);
        Self { budget, band, margin, above, below, in_lo: below, in_hi: above }
    }

    fn record(&mut self, x: f64, sum: f64) {
        let gap = sum - self.budget;
        if gap >= self.band + self.margin {
            self.above = self.above.max(x);
        } else if -gap >= self.band + self.margin {
            self.below = self.below.min(x);
        } else if gap.abs() < self.band - self.margin {
            self.in_lo = self.in_lo.min(x);
            self.in_hi = self.in_hi.max(x);
        }
    }
}

/// Writes into `bits` the allocation `ez_allocate` returns; `logs[j]` is `log2 s_j^2`, or
/// `NaN` for a zero variance.
fn allocate_into(variances: &[f64], logs: &mut [f64], budget: f64, bits: &mut [f64]) {
    let mut live = 0usize;
    let (mut log_min, mut log_max, mut log_sum) = (f64::INFINITY, f64::NEG_INFINITY, 0.0);
    for (l, &s) in logs.iter_mut().zip(variances) {
        if s > 0.0 {
            *l = s.log2();
            live += 1;
            log_min = log_min.min(*l);
            log_max = log_max.max(*l);
            log_sum += *l;
        } else {
            *l = f64::NAN;
        }
    }
    if live == 0 || budget <= 0.0 {
        bits.fill(0.0);
        return;
    }
    if live as f64 * EZ_CAPACITY <= budget {
        for (b, &s) in bits.iter_mut().zip(variances) {
            *b = if s > 0.0 { EZ_CAPACITY } else { 0.0 };
        }
        return;
    }
    let lv = levels();
    // Fills `bits` at `log_lambda`, returning `(sum_j b_j, d sum_j b_j / d log_lambda)`.
    let evaluate = |log_lambda: f64, bits: &mut [f64]| -> (f64, f64) {
        let (mut sum, mut slope) = (0.0, 0.0);
        for (b, &l) in bits.iter_mut().zip(logs.iter()) {
            if l.is_nan() {
                *b = 0.0;
            } else {
                let (bj, dbj) = coordinate_bits(lv, l - log_lambda);
                *b = bj;
                sum += bj;
                slope -= dbj;
            }
        }
        (sum, slope)
    };

    // The result is defined as the point where the bisection of the reference solver on
    // `log lambda` stops: the first midpoint whose total is within `REF_TOL` of the budget
    // (or `hi` once the bracket collapses). The table is C^1 only to its 6 decimals, so
    // other points within that band can read a different spline piece, and the cost
    // differs at the 1e-6 level. A Newton solve locates the root first; its evaluations
    // certify which side of the band, or that inside it, each later midpoint lies, so only
    // the few midpoints near the root are evaluated while the bisection is replayed.
    let band = REF_TOL * budget;
    // Newton and bisection bits differ by up to ~INNER_TOL / 2 per coordinate.
    let margin = CERT_MARGIN * live as f64;
    let mut cert = Certificates::new(budget, band, margin);
    // At `lo` every live coordinate is capped (total > budget); at `hi` none is funded.
    let (lo0, hi0) = (log_min - lv.start[33] - 1.0, log_max - lv.start[0] + 1.0);
    let (mut lo, mut hi) = (lo0, hi0);
    // Exact for an isotropic segment: every live coordinate at `budget / live` bits.
    let mut x = log_sum / live as f64 - slope_level(budget / live as f64);
    if !(lo < x && x < hi) {
        x = 0.5 * (lo + hi);
    }
    let mut last_slope = 0.0;
    for _ in 0..NEWTON_OUTER_STEPS {
        let (sum, slope) = evaluate(x, bits);
        cert.record(x, sum);
        let gap = sum - budget;
        last_slope = slope;
        if gap.abs() <= NEWTON_OUTER_TOL * band {
            break;
        }
        if gap > 0.0 {
            lo = x;
        } else {
            hi = x;
        }
        if hi - lo < INNER_TOL {
            break;
        }
        let newton = x - gap / slope;
        x = if slope < 0.0 && lo < newton && newton < hi { newton } else { 0.5 * (lo + hi) };
    }
    if last_slope < 0.0 {
        let delta = 2.0 * band / -last_slope;
        for probe in [x - delta, x + delta] {
            cert.record(probe, evaluate(probe, bits).0);
        }
    }

    let (mut lo, mut hi) = (lo0, hi0);
    for _ in 0..OUTER_STEPS {
        let mid = 0.5 * (lo + hi);
        if mid <= cert.above {
            lo = mid;
        } else if mid >= cert.below {
            hi = mid;
        } else if cert.in_lo <= mid && mid <= cert.in_hi {
            evaluate(mid, bits);
            return;
        } else {
            let mut sum = evaluate(mid, bits).0;
            if ((sum - budget).abs() - band).abs() < margin {
                // Too close to the band's edge to tell: decide as the reference would.
                sum = 0.0;
                for (b, &l) in bits.iter_mut().zip(logs.iter()) {
                    *b = if l.is_nan() { 0.0 } else { bisect_coordinate_bits(lv, l - mid) };
                    sum += *b;
                }
            }
            if (sum - budget).abs() < band {
                return;
            }
            cert.record(mid, sum);
            if sum > budget {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        if hi - lo < INNER_TOL {
            break;
        }
    }
    evaluate(hi, bits);
}

/// The bits `b_j` in `[0, C]` minimizing `sum_j D_j(b_j)` subject to `sum_j b_j <= budget`
/// (eq. (9)): equal slopes across the interior coordinates. The budget binds unless
/// every coordinate is already capped; a zero variance gets no bits.
pub fn ez_allocate(variances: &[f64], budget: f64) -> Vec<f64> {
    let mut logs = vec![0.0; variances.len()];
    let mut bits = vec![0.0; variances.len()];
    allocate_into(variances, &mut logs, budget, &mut bits);
    bits
}

/// The EZ cost `c(g) = d_g e^2(g)` of one segment (eq. (8)): the least
/// `sum_j D_j(b_j)` over `sum_j b_j <= C`.
pub fn ez_segment_cost(variances: &[f64]) -> f64 {
    let d = variances.len();
    if d == 1 {
        let s = variances[0];
        return if s > 0.0 { ez_distortion(s, EZ_CAPACITY) } else { s };
    }
    let cost = |bits: &[f64]| -> f64 {
        variances.iter().zip(bits).map(|(&s, &b)| ez_distortion(s, b)).sum()
    };
    if d <= STACK_DIM {
        let (mut logs, mut bits) = ([0.0; STACK_DIM], [0.0; STACK_DIM]);
        allocate_into(variances, &mut logs[..d], EZ_CAPACITY, &mut bits[..d]);
        cost(&bits[..d])
    } else {
        cost(&ez_allocate(variances, EZ_CAPACITY))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::LN_2;

    /// `j^-p` for `j = 1..=d`.
    fn power_law(d: usize, p: f64) -> Vec<f64> {
        (1..=d).map(|j| (j as f64).powf(-p)).collect()
    }

    /// The spline's `z(d) = 2^(2 (b - phi(b)))` at `b = 8/d` reproduces the Zador
    /// constants of the paper's spline to 3 decimals.
    #[test]
    fn spline_reproduces_the_table_zador_constants() {
        let table = [
            (256, 1.011), (128, 1.022), (96, 1.030), (64, 1.045), (48, 1.059), (32, 1.088),
            (24, 1.114), (20, 1.134), (16, 1.162), (12, 1.207), (10, 1.242), (8, 1.297),
            (6, 1.391), (4, 1.568), (3, 1.737), (2, 2.037), (1, 2.699),
        ];
        for (d, want) in table {
            let b = EZ_CAPACITY / d as f64;
            let z = (2.0 * (b - ez_phi(b).0)).exp2();
            assert!((z - want).abs() < 6e-4, "z({d}) = {z}, table {want}");
        }
    }

    /// The table is C^1 to its 6 decimals, and meets properties (a)-(c) of Sec. 3.3:
    /// `phi(0) = 0`, `0 < phi' <= 1`, `0 <= phi'' < 2 ln2 phi'^2` (checked at the knots,
    /// which suffices since `phi'` is piecewise linear with `gamma_k >= 0`).
    #[test]
    fn spline_is_c1_and_has_the_phi_properties() {
        assert_eq!(ez_phi(0.0), (0.0, SPLINE[0].2));
        for w in SPLINE.windows(2) {
            let ((b0, a0, be0, g0), (b1, a1, be1, _)) = (w[0], w[1]);
            let h = b1 - b0;
            assert!((a0 + be0 * h + 0.5 * g0 * h * h - a1).abs() < 2e-6, "phi jumps at {b1}");
            assert!((be0 + g0 * h - be1).abs() < 2e-6, "phi' jumps at {b1}");
        }
        for (_, _, beta, gamma) in SPLINE {
            assert!(beta > 0.0 && beta <= 1.0);
            assert!((0.0..2.0 * LN_2 * beta * beta).contains(&gamma));
        }
    }

    /// `phi`, `phi'` against the ez-numerics reference (ezmodel.Phi) on the same table.
    #[test]
    fn phi_matches_the_python_reference() {
        let reference = [
            (0.1, 0.07443225992565825, 0.7481103494520001),
            (0.5, 0.391586, 0.824925),
            (1.0, 0.812614, 0.845248),
            (8.0 / 3.0, 2.268477819826381, 0.9029969569566667),
            (8.0, 7.283759, 0.966668),
        ];
        for (b, phi, dphi) in reference {
            let (got, dgot) = ez_phi(b);
            assert!((got - phi).abs() < 1e-12 && (dgot - dphi).abs() < 1e-12, "phi({b})");
        }
    }

    /// LB bits and value against ezmodel.lb on `j^-1.35`, d = 12, m = 3.
    #[test]
    fn allocation_matches_the_python_reference() {
        let s2 = power_law(12, 1.35);
        let want = [
            3.856811792, 3.092261694, 2.654611958, 2.331888033, 2.073521414, 1.866583899,
            1.694689672, 1.540980176, 1.401326112, 1.274181928, 1.156767208, 1.056376112,
        ];
        let bits = ez_allocate(&s2, 3.0 * EZ_CAPACITY);
        for (j, (&got, want)) in bits.iter().zip(want).enumerate() {
            assert!((got - want).abs() < 1e-6, "b_{j} = {got}, reference {want}");
        }
        let lb: f64 = s2.iter().zip(&bits).map(|(&s, &b)| ez_distortion(s, b)).sum();
        assert!((lb / 0.12260191404154099 - 1.0).abs() < 1e-8, "LB {lb}");
    }

    /// The KKT conditions of eq. (11): the budget binds, interior coordinates share the
    /// slope `lambda`, unfunded ones sit below it at `b = 0`, capped ones above it at `C`.
    /// (Slopes agree to the table's 6-decimal C^1 continuity, not to machine precision.)
    #[test]
    fn allocation_meets_the_kkt_conditions() {
        let mut s2 = power_law(64, 2.0);
        s2[0] = 1e6; // capped
        for budget in [24.0, 64.0, 160.0] {
            let bits = ez_allocate(&s2, budget);
            assert!((bits.iter().sum::<f64>() - budget).abs() < 1e-6 * budget, "{budget}");
            let slope = |j: usize| ez_distortion(s2[j], bits[j]) * ez_phi(bits[j]).1;
            let interior: Vec<usize> =
                (0..64).filter(|&j| bits[j] > 0.0 && bits[j] < EZ_CAPACITY).collect();
            assert!(interior.len() > 1, "{budget}: {bits:?}");
            let lambda = slope(interior[0]);
            for &j in &interior {
                assert!((slope(j) / lambda - 1.0).abs() < 1e-5, "{budget}: slope {j}");
            }
            for j in 0..64 {
                if bits[j] == 0.0 {
                    assert!(s2[j] * ez_phi(0.0).1 <= lambda * (1.0 + 1e-6), "{budget}: {j}");
                } else if bits[j] == EZ_CAPACITY {
                    assert!(slope(j) >= lambda * (1.0 - 1e-6), "{budget}: {j}");
                }
            }
            assert_eq!(bits[0], EZ_CAPACITY);
        }
    }

    #[test]
    fn allocation_caps_every_coordinate_when_the_budget_allows() {
        assert_eq!(ez_allocate(&[3.0, 0.0, 1.0], 24.0), vec![8.0, 0.0, 8.0]);
        assert_eq!(ez_allocate(&[0.0, 0.0], 4.0), vec![0.0, 0.0]);
        assert_eq!(ez_allocate(&[1.0, 2.0], 0.0), vec![0.0, 0.0]);
    }

    /// An isotropic segment splits `C` evenly, so its cost is Zador's `d z(d) 2^(-2C/d)`;
    /// a singleton takes all `C` bits.
    #[test]
    fn segment_cost_reduces_to_zador_on_isotropic_segments() {
        for d in [1usize, 2, 4, 8, 32] {
            let b = EZ_CAPACITY / d as f64;
            let want = d as f64 * (-2.0 * ez_phi(b).0).exp2();
            let got = ez_segment_cost(&vec![1.0; d]);
            assert!((got / want - 1.0).abs() < 1e-8, "d = {d}: {got} vs {want}");
        }
        assert!((ez_segment_cost(&[5.0]) - ez_distortion(5.0, EZ_CAPACITY)).abs() < 1e-15);
    }
    /// The original bisection-based solver, kept as the reference for the fast one.
    mod reference {
        use super::super::{ez_distortion, ez_phi, EZ_CAPACITY};

        fn slope_level(b: f64) -> f64 {
            let (phi, dphi) = ez_phi(b);
            2.0 * phi - dphi.log2()
        }

        fn coordinate_bits(t: f64) -> f64 {
            if t <= slope_level(0.0) {
                return 0.0;
            }
            if t >= slope_level(EZ_CAPACITY) {
                return EZ_CAPACITY;
            }
            let (mut lo, mut hi) = (0.0, EZ_CAPACITY);
            for _ in 0..200 {
                let mid = 0.5 * (lo + hi);
                if slope_level(mid) < t {
                    lo = mid;
                } else {
                    hi = mid;
                }
                if hi - lo < 1e-12 {
                    break;
                }
            }
            0.5 * (lo + hi)
        }

        pub fn ez_allocate(variances: &[f64], budget: f64) -> Vec<f64> {
            let logs: Vec<Option<f64>> =
                variances.iter().map(|&s| (s > 0.0).then(|| s.log2())).collect();
            let live = logs.iter().flatten().count();
            if live == 0 || budget <= 0.0 {
                return vec![0.0; variances.len()];
            }
            if live as f64 * EZ_CAPACITY <= budget {
                return logs.iter().map(|l| if l.is_some() { EZ_CAPACITY } else { 0.0 }).collect();
            }
            let allocate = |log_lambda: f64| -> Vec<f64> {
                logs.iter().map(|l| l.map_or(0.0, |ls| coordinate_bits(ls - log_lambda))).collect()
            };
            let total = |log_lambda: f64| allocate(log_lambda).iter().sum::<f64>();
            let log_min = logs.iter().flatten().copied().fold(f64::INFINITY, f64::min);
            let log_max = logs.iter().flatten().copied().fold(f64::NEG_INFINITY, f64::max);
            let (mut lo, mut hi) =
                (log_min - slope_level(EZ_CAPACITY) - 1.0, log_max - slope_level(0.0) + 1.0);
            for _ in 0..400 {
                let mid = 0.5 * (lo + hi);
                let sum = total(mid);
                if (sum - budget).abs() < 1e-10 * budget {
                    return allocate(mid);
                }
                if sum > budget {
                    lo = mid;
                } else {
                    hi = mid;
                }
                if hi - lo < 1e-12 {
                    break;
                }
            }
            allocate(hi)
        }

        pub fn ez_segment_cost(variances: &[f64]) -> f64 {
            let bits = ez_allocate(variances, EZ_CAPACITY);
            variances.iter().zip(&bits).map(|(&s, &b)| ez_distortion(s, b)).sum()
        }
    }

    /// xorshift64*, uniform in [0, 1).
    struct Rng(u64);

    impl Rng {
        fn uniform(&mut self) -> f64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            (self.0.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 / (1u64 << 53) as f64
        }

        fn below(&mut self, n: usize) -> usize {
            (self.uniform() * n as f64) as usize
        }

        /// A segment of `d` variances: log-uniform over a random span of up to 24 decades,
        /// with occasional zeros, huge outliers and exact ties.
        fn segment(&mut self, d: usize) -> Vec<f64> {
            let span = 24.0 * self.uniform();
            let center = 8.0 * (self.uniform() - 0.5);
            let mut s: Vec<f64> =
                (0..d).map(|_| 10f64.powf(center + span * (self.uniform() - 0.5))).collect();
            for v in s.iter_mut() {
                match self.below(20) {
                    0 => *v = 0.0,
                    1 => *v *= 1e8,
                    2 => *v = s_first(center),
                    _ => {}
                }
            }
            s
        }
    }

    fn s_first(center: f64) -> f64 {
        10f64.powf(center)
    }

    #[test]
    fn levels_increase_across_pieces() {
        let lv = levels();
        assert!(lv.start.windows(2).all(|w| w[0] < w[1]));
    }

    /// The Newton solver against the original bisection solver.
    #[test]
    fn fast_solver_matches_the_bisection_reference() {
        let mut rng = Rng(0x9E3779B97F4A7C15);
        let (mut cost_err, mut bits_err) = (0.0f64, 0.0f64);
        let (mut zeros, mut caps) = (0usize, 0usize);
        for trial in 0..20_000 {
            let d = 1 + trial % 20;
            let s2 = rng.segment(d);
            let (got, want) = (ez_segment_cost(&s2), reference::ez_segment_cost(&s2));
            let rel = if want == 0.0 { got.abs() } else { (got / want - 1.0).abs() };
            cost_err = cost_err.max(rel);
            assert!(rel <= 1e-9, "{s2:?}: cost {got} vs {want}");

            let budget = match rng.below(4) {
                0 => EZ_CAPACITY,
                1 => EZ_CAPACITY * (1 + rng.below(3)) as f64,
                2 => 8.0 * d as f64 * rng.uniform(),
                _ => 8.0 * d as f64 * (0.9 + 0.2 * rng.uniform()),
            };
            let (got, want) = (ez_allocate(&s2, budget), reference::ez_allocate(&s2, budget));
            for (j, (&g, &w)) in got.iter().zip(&want).enumerate() {
                bits_err = bits_err.max((g - w).abs());
                assert!((g - w).abs() <= 1e-7, "{s2:?}, {budget}: b_{j} = {g} vs {w}");
                zeros += (w == 0.0 && s2[j] > 0.0) as usize;
                caps += (w == EZ_CAPACITY) as usize;
            }
        }
        assert!(zeros > 1000 && caps > 1000, "{zeros} unfunded, {caps} capped");
        eprintln!(
            "max cost rel err {cost_err:.3e}, max bits abs err {bits_err:.3e}, \
             {zeros} unfunded, {caps} capped"
        );
    }

    /// Microseconds per `ez_segment_cost` call, reference vs fast:
    /// `cargo test --release --lib ez_segment_cost_timing -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn ez_segment_cost_timing() {
        use std::hint::black_box;
        use std::time::Instant;
        let mut rng = Rng(42);
        for d in [1usize, 2, 3, 4, 8, 16] {
            let segments: Vec<Vec<f64>> = (0..200).map(|_| rng.segment(d)).collect();
            let time = |f: &dyn Fn(&[f64]) -> f64, reps: usize| {
                let start = Instant::now();
                let mut acc = 0.0;
                for _ in 0..reps {
                    for s in &segments {
                        acc += f(black_box(s));
                    }
                }
                black_box(acc);
                start.elapsed().as_secs_f64() * 1e6 / (reps * segments.len()) as f64
            };
            let old = time(&reference::ez_segment_cost, 2);
            let new = time(&ez_segment_cost, 200);
            eprintln!("d = {d:2}: old {old:9.3} us, new {new:7.3} us, speedup {:6.0}x", old / new);
        }
    }
}
