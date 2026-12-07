//! CAST(ALLOC, bits): one 1-D codebook per coordinate, integer bit widths allocated by variance
//! -
//! Fit: greedy allocation of round(bits * d) bits over the coordinate variances (Brandt's rule by default),
//!      then a codebook per coded coordinate
//! Model: input dim d, the per-coordinate widths b_j (0 = dropped), then the levels (kmeans) or sigmas (normal)
//! Code for vector x: a b_j-bit level for each coordinate with b_j >= 1
//! Apply: x --> x - codeword             (residual for the next stage)
//! Reconstruct: y --> codeword + y       (dropped coordinates reconstruct as 0)
//! Score: s --> sum_j q_j * level_j(code) + s
//!
//! Assumes a centered, decorrelated input: compose `center` and `pca_rotate` in front
//! (Brandt, "Transform coding for fast approximate nearest neighbor search", CVPR 2010).

use ndarray::{Array1, Array2, ArrayView2};

use crate::coding::MixedLayout;
use crate::{codebooks, coding, math, Primitive};

/// The 1-D codebook a coded coordinate gets: Lloyd k-means learned on that coordinate
/// (Brandt), or the fixed Lloyd-Max N(0,1) grid scaled by the coordinate's sigma.
#[derive(Clone, Copy)]
pub enum AllocCodebook {
    Kmeans,
    Normal,
}

/// The distortion model the greedy allocation spends bits against.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AllocRule {
    /// Brandt's Algorithm 1: H(i) = log2 sigma_i, each bit to argmax H, then H(i) -= 1.
    /// Equivalently greedy on the high-rate model `sigma^2 4^-b`.
    Brandt,
    /// Greedy on the exact N(0,1) Lloyd-Max distortion drops (`LM_GAIN`) scaled by
    /// `sigma^2`: the optimal allocation when every coordinate is Gaussian.
    Normal,
}

/// Per-coordinate scalar rounder: `bits` average bits per input dim, spent as integer
/// widths in `0..=max_bits` per coordinate, each coded coordinate with its own codebook.
pub struct CastAlloc {
    bits: f32,
    max_bits: u8,
    codebook: AllocCodebook,
    rule: AllocRule,
}

/// Cap on Lloyd-Max iterations per 1-D codebook (each is one pass over sorted data).
const ITERS: usize = 200;

/// Distortion drop of the N(0,1) Lloyd-Max quantizer from `b` to `b + 1` bits, from the
/// `codebooks` tables. The high-rate model `4^-b` overstates the first bits (the 1-bit
/// quantizer leaves 0.363, not 0.25) and understates later ones (`D(b) 4^b` rises to 2.70).
const LM_GAIN: [f32; 8] = [
    6.3662e-1, 2.4590e-1, 8.2934e-2, 2.5047e-2, 6.9963e-3, 1.8604e-3, 4.8076e-4, 1.2229e-4,
];

/// Greedy integer allocation of `budget` bits over `variances`: each bit goes to the
/// coordinate with the largest marginal gain under `rule`, capped at `max_bits`.
/// `Brandt`: gain `s_j^2 4^-b_j` (its argmax is Brandt's argmax of `log2 s_j - b_j`).
/// `Normal`: gain `s_j^2 LM_GAIN[b_j]`; these fall with `b`, so the greedy is the exact
/// minimum of `sum_j s_j^2 D_LM(b_j)`.
/// Stops early only when no coordinate can still gain (all capped or zero-variance).
fn allocate(variances: &[f32], budget: usize, max_bits: u8, rule: AllocRule) -> Vec<u8> {
    let gain = |s2: f32, b: u8| match rule {
        AllocRule::Brandt => s2 * 0.25f32.powi(b as i32),
        AllocRule::Normal => s2 * LM_GAIN[b as usize],
    };
    let mut bits = vec![0u8; variances.len()];
    for _ in 0..budget {
        let best = variances
            .iter()
            .zip(&bits)
            .enumerate()
            .filter(|(_, (&s2, &b))| b < max_bits && s2 > 0.0)
            .map(|(j, (&s2, &b))| (j, gain(s2, b)))
            .fold(None, |acc: Option<(usize, f32)>, (j, g)| match acc {
                Some((_, best)) if best >= g => acc,
                _ => Some((j, g)),
            });
        match best {
            Some((j, _)) => bits[j] += 1,
            None => break,
        }
    }
    bits
}

impl CastAlloc {
    /// `bits` average bits per dim, spent as integer widths in `0..=max_bits`
    /// (`max_bits` in `1..=CodeLayout::MAX_BITS`, enforced by the quantizer builder).
    pub fn new(bits: f32, codebook: AllocCodebook, max_bits: u8) -> Self {
        Self {
            bits,
            max_bits,
            codebook,
            rule: AllocRule::Brandt,
        }
    }

    /// The same rounder with allocation rule `rule` (default `Brandt`).
    pub fn with_rule(self, rule: AllocRule) -> Self {
        Self { rule, ..self }
    }

    /// The model: input dim, per-coordinate widths, and the level table (kmeans: the
    /// coded coordinates' sorted levels concatenated; normal: one sigma per coded coordinate).
    fn model(model: &[u8]) -> (usize, Vec<u8>, Array1<f32>) {
        coding::unpack_model(model)
    }

    /// The per-coordinate bit widths of a fitted model (0 = dropped).
    pub fn widths(model: &[u8]) -> Vec<u8> {
        Self::model(model).1
    }

    /// The code layout: one level per coded coordinate, at that coordinate's width.
    fn layout(widths: &[u8]) -> MixedLayout {
        MixedLayout::new(widths.iter().copied().filter(|&b| b > 0).collect())
    }

    /// Each coordinate's sorted codebook (empty for a dropped coordinate).
    fn codebooks(&self, widths: &[u8], table: &Array1<f32>) -> Vec<Vec<f32>> {
        let mut at = 0; // cursor into the table
        widths
            .iter()
            .map(|&b| {
                if b == 0 {
                    return Vec::new();
                }
                let levels = 1usize << b;
                match self.codebook {
                    AllocCodebook::Kmeans => {
                        at += levels;
                        table.slice(ndarray::s![at - levels..at]).to_vec()
                    }
                    AllocCodebook::Normal => {
                        at += 1;
                        let sigma = table[at - 1];
                        codebooks::lloyd_max_normal(levels)
                            .iter()
                            .map(|c| c * sigma)
                            .collect()
                    }
                }
            })
            .collect()
    }

    /// Look each code up to its codeword (the reconstruction this stage owns).
    fn dequant(&self, model: &[u8], codes: &[&[u8]]) -> Array2<f32> {
        let (d, widths, table) = Self::model(model);
        let cbs = self.codebooks(&widths, &table);
        let levels = Self::layout(&widths).unpack(codes); // (n x coded)
        let coded: Vec<usize> = (0..d).filter(|&j| widths[j] > 0).collect();
        let mut out = Array2::zeros((codes.len(), d));
        for (i, row) in levels.rows().into_iter().enumerate() {
            for (&j, &l) in coded.iter().zip(row) {
                out[[i, j]] = cbs[j][l as usize];
            }
        }
        out
    }
}

impl Primitive for CastAlloc {
    fn describe() -> &'static str {
        "round each coordinate with its own 1-D codebook, integer bits allocated by variance"
    }

    fn fit(&self, vectors: ArrayView2<f32>, _queries: Option<ArrayView2<f32>>) -> Vec<u8> {
        let (n, d) = vectors.dim();
        // Second moment per coordinate: the input is centered, and a dropped coordinate
        // reconstructs as 0, so this is exactly its distortion at zero bits.
        let variances: Vec<f32> = vectors
            .columns()
            .into_iter()
            .map(|c| c.dot(&c) / n as f32)
            .collect();
        let widths = allocate(
            &variances,
            (self.bits * d as f32).round() as usize,
            self.max_bits,
            self.rule,
        );
        let mut table = Vec::new();
        for (j, &b) in widths.iter().enumerate().filter(|(_, &b)| b > 0) {
            match self.codebook {
                AllocCodebook::Kmeans => {
                    let col: Vec<f32> = vectors.column(j).iter().copied().collect();
                    table.extend(math::lloyd_1d(&col, 1usize << b, ITERS));
                }
                AllocCodebook::Normal => table.push(variances[j].sqrt()),
            }
        }
        coding::pack_model((d, widths, Array1::from(table)))
    }

    fn encode(&self, model: &[u8], vectors: ArrayView2<f32>) -> Vec<Vec<u8>> {
        let (d, widths, table) = Self::model(model);
        let cbs = self.codebooks(&widths, &table);
        let coded: Vec<usize> = (0..d).filter(|&j| widths[j] > 0).collect();
        let mut levels = Array2::<u32>::zeros((vectors.nrows(), coded.len()));
        for (i, row) in vectors.rows().into_iter().enumerate() {
            for (c, &j) in coded.iter().enumerate() {
                levels[[i, c]] = codebooks::nearest(&cbs[j], row[j]) as u32;
            }
        }
        Self::layout(&widths).pack(levels.view())
    }

    fn apply(&self, model: &[u8], vectors: &mut Array2<f32>, codes: &[&[u8]]) {
        *vectors -= &self.dequant(model, codes); // residual
    }

    fn reconstruct(
        &self,
        model: &[u8],
        codes: &[&[u8]],
        child_recons: Option<ArrayView2<f32>>,
    ) -> Array2<f32> {
        let mut out = self.dequant(model, codes); // (n x d), d read off the model
        if let Some(child) = child_recons {
            out += &child;
        }
        out
    }

    fn score(
        &self,
        model: &[u8],
        queries: ArrayView2<f32>,
        codes: &[&[u8]],
        child_scores: Option<ArrayView2<f32>>,
    ) -> Array2<f32> {
        // ADC over coordinates: per query, tabulate q_j * level for every coded
        // coordinate's levels, then each candidate is a sum of table lookups.
        let (d, widths, table) = Self::model(model);
        let cbs = self.codebooks(&widths, &table);
        let coded: Vec<usize> = (0..d).filter(|&j| widths[j] > 0).collect();
        let offsets: Vec<usize> = coded
            .iter()
            .scan(0, |at, &j| {
                let here = *at;
                *at += cbs[j].len();
                Some(here)
            })
            .collect();
        let levels = Self::layout(&widths).unpack(codes); // (n_c x coded)
        let mut lut = Vec::with_capacity(coded.iter().map(|&j| cbs[j].len()).sum());
        let mut out = Array2::zeros((queries.nrows(), codes.len()));
        for (qi, q) in queries.rows().into_iter().enumerate() {
            lut.clear();
            for &j in &coded {
                lut.extend(cbs[j].iter().map(|&c| q[j] * c));
            }
            for (ci, row) in levels.rows().into_iter().enumerate() {
                out[[qi, ci]] = row
                    .iter()
                    .zip(&offsets)
                    .map(|(&l, &o)| lut[o + l as usize])
                    .sum();
            }
        }
        if let Some(child) = child_scores {
            out += &child;
        }
        out
    }

    fn code_bytes(&self, model: &[u8], _in_dim: usize) -> Option<usize> {
        if model.is_empty() {
            return None; // widths are learned at fit
        }
        let (_, widths, _) = Self::model(model);
        Some(Self::layout(&widths).byte_len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::testing::{assert_pipeline_scores, refs, with_variances};
    use crate::{Center, PcaRotate};

    #[test]
    fn allocation_follows_the_spectrum() {
        let v = [100.0, 9.0, 1.0, 0.01];
        // Brandt picks in gain order: j0 (100), j0 (25), j1 (9), j0 (6.25), j1 (2.25).
        let bits = allocate(&v, 5, 8, AllocRule::Brandt);
        assert_eq!(bits, vec![3, 2, 0, 0]);
        assert_eq!(bits.iter().map(|&b| b as usize).sum::<usize>(), 5);
        // Normal: j0 (63.7), j0 (24.6), j0 (8.29), j1 (5.73), j0 (2.50).
        assert_eq!(allocate(&v, 5, 8, AllocRule::Normal), vec![4, 1, 0, 0]);
    }

    /// `Brandt` is Algorithm 1 of Brandt (CVPR 2010) run literally on `log2 sigma`.
    #[test]
    fn brandt_rule_is_algorithm_1() {
        let algorithm_1 = |v: &[f32], b: usize| {
            let mut h: Vec<f64> = v.iter().map(|&s2| 0.5 * (s2 as f64).log2()).collect();
            let mut bits = vec![0u8; v.len()];
            for _ in 0..b {
                let i = (0..h.len()).fold(0, |m, i| if h[i] > h[m] { i } else { m });
                bits[i] += 1;
                h[i] -= 1.0;
            }
            bits
        };
        let v = [7.3f32, 3.1, 2.2, 0.9, 0.41, 0.17, 0.05];
        for budget in 0..=24 {
            assert_eq!(allocate(&v, budget, 8, AllocRule::Brandt), algorithm_1(&v, budget), "budget {budget}");
        }
    }

    /// The greedy matches a brute-force minimum of the Lloyd-Max distortion over every
    /// allocation of the budget.
    #[test]
    fn allocation_is_the_exact_lloyd_max_optimum() {
        let d_lm = |b: u8| 1.0 - LM_GAIN[..b as usize].iter().sum::<f32>();
        let cost = |v: &[f32], bits: &[u8]| v.iter().zip(bits).map(|(&s2, &b)| s2 * d_lm(b)).sum::<f32>();
        let v = [5.0f32, 2.0, 0.9, 0.3];
        for budget in 0..=16usize {
            let mut best = f32::INFINITY;
            for code in 0..9usize.pow(4) {
                let bits: Vec<u8> = (0..4).map(|j| (code / 9usize.pow(j) % 9) as u8).collect();
                if bits.iter().map(|&b| b as usize).sum::<usize>() == budget {
                    best = best.min(cost(&v, &bits));
                }
            }
            let got = cost(&v, &allocate(&v, budget, 8, AllocRule::Normal));
            assert!(got <= best * (1.0 + 1e-6), "budget {budget}: greedy {got} vs optimum {best}");
        }
    }

    #[test]
    fn allocation_respects_the_cap() {
        for rule in [AllocRule::Brandt, AllocRule::Normal] {
            assert_eq!(allocate(&[100.0, 1.0], 4, 2, rule), vec![2, 2]); // both capped
            assert_eq!(allocate(&[100.0, 1.0], 3, 2, rule), vec![2, 1]);
            assert_eq!(allocate(&[100.0, 1.0], 8, 2, rule), vec![2, 2]); // budget beyond the cap is unspendable
            assert_eq!(allocate(&[100.0, 0.0], 4, 8, rule), vec![4, 0]); // zero variance never gains
        }
    }

    #[test]
    fn code_bytes_matches_emitted_for_both_codebooks() {
        let v = with_variances(300, &[16.0, 4.0, 1.0, 0.25, 0.1, 0.05], 1);
        let mut lens = Vec::new();
        for cb in [AllocCodebook::Kmeans, AllocCodebook::Normal] {
            let cast = CastAlloc::new(2.0, cb, 8); // budget 12 bits over 6 dims
            let model = cast.fit(v.view(), None);
            let codes = cast.encode(&model, v.view());
            assert_eq!(cast.code_bytes(&model, 6), Some(codes[0].len()));
            assert_eq!(codes[0].len(), 2); // 12 bits -> 2 bytes
            assert!(cast.code_bytes(&[], 6).is_none());
            lens.push(codes[0].len());
        }
        assert_eq!(lens[0], lens[1]);
    }

    #[test]
    fn dropped_coordinates_reconstruct_as_zero() {
        let v = with_variances(300, &[100.0, 1.0, 0.001], 2);
        let cast = CastAlloc::new(1.0, AllocCodebook::Kmeans, 8); // 3 bits: all to j0 (gains 100, 25, 6.25 > 1)
        let model = cast.fit(v.view(), None);
        let (_, widths, _) = CastAlloc::model(&model);
        assert_eq!(widths, vec![3, 0, 0]);
        let codes = cast.encode(&model, v.view());
        let recon = cast.reconstruct(&model, &refs(&codes), None);
        assert!(recon
            .column(1)
            .iter()
            .chain(recon.column(2))
            .all(|&x| x == 0.0));
    }

    #[test]
    fn score_matches_reconstruction_standalone_and_in_pipeline() {
        let v = with_variances(120, &[8.0, 4.0, 2.0, 1.0, 0.5, 0.25, 0.1, 0.05], 4);
        let q = math::gaussian(&mut math::seed(5), (5, 8));
        for cb in [AllocCodebook::Kmeans, AllocCodebook::Normal] {
            assert_pipeline_scores(
                vec![Box::new(CastAlloc::new(2.0, cb, 8)) as Box<dyn Primitive>],
                v.view(),
                q.view(),
                None,
                1e-3,
            );
            assert_pipeline_scores(
                vec![
                    Box::new(Center) as Box<dyn Primitive>,
                    Box::new(PcaRotate::default()),
                    Box::new(CastAlloc::new(2.0, cb, 8)),
                ],
                v.view(),
                q.view(),
                None,
                1e-3,
            );
        }
    }
}
