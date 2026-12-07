//! `ezpq`: EZPQ -- center, project onto the principal axes the equal-slope Extended Zador
//! allocation funds, LPT-pack their bits into variable-width segments of C = 8 bits, and
//! quantize each with its own 256-codeword k-means codebook. Algorithm 1 of Liberty, Padaki
//! and Ingber, "Provably Near-Optimal PQ in the Extended Zador Model" (the EZPQ paper).

use std::collections::BTreeMap;

use anyhow::{ensure, Result};

use super::catalog::{get, get_or};
use crate::math::EZ_CAPACITY;
use crate::{Center, EzSplit, Kmeans, Params, Pipeline, Quantizer, Split};

/// The `Split` stage's index in [`Ezpq::pipeline`], behind `Center`.
const SPLIT_STAGE: usize = 1;

/// Codewords per segment: `2^C` for the `C = 8` bits the EZ spline is fitted at.
const CENTROIDS: usize = 256;

/// The `ezpq` family. Where OPQ-P (Ge et al. 2014) deals every principal axis into
/// equal-width segments, EZPQ gives each axis the bits that minimize the summed EZ
/// distortion, drops the axes that earn none, and packs the rest into segments of equal
/// bit load. The model carries the certificate `(LB, ALG)` (`EzSplit::certificate`).
pub struct Ezpq(pub Pipeline);

impl Ezpq {
    /// Center, then split by the EZ layout at `bits` bits per dim into
    /// `round(bits * dim / 8)` segments (fewer if fewer axes have any variance), each
    /// rounded to its own k-means codebook (distinct seed per segment).
    pub fn pipeline(bits: f64, seed: u64, dim: usize, ls: bool) -> Result<Pipeline> {
        ensure!(bits > 0.0 && bits <= EZ_CAPACITY, "bits must be in (0, 8], got {bits}");
        ensure!(
            EzSplit::segment_count(dim, bits) >= 1,
            "bits * dim / 8 = {} rounds to no segment",
            bits * dim as f64 / EZ_CAPACITY
        );
        let ez = EzSplit::new(dim, bits).local_search(ls);
        let split = Split::from_factory(ez, move |branch, branch_dim| {
            let kmeans = Kmeans::new(CENTROIDS, seed.wrapping_add(branch as u64));
            Pipeline::new(branch_dim, vec![Box::new(kmeans)])
                .expect("a dim-generic stage cannot mismatch its input dim")
        });
        Pipeline::new(dim, vec![Box::new(Center), Box::new(split)])
    }
}

impl Quantizer for Ezpq {
    fn name() -> &'static str {
        "ezpq"
    }

    fn display_name() -> &'static str {
        "EZPQ"
    }

    fn params() -> &'static [&'static str] {
        &["bits", "ls"]
    }

    fn describe() -> &'static str {
        "Center -> EzSplit(bits; equal-slope EZ bits on the funded PCA axes, LPT-packed, then \
         move/swap local search unless `ls` is false) -> [Kmeans(256)]"
    }

    fn build(p: &Params, seed: u64, dim: usize) -> Result<Self> {
        Ok(Self(Self::pipeline(get::<f32>(p, "bits")? as f64, seed, dim, get_or(p, "ls", true)?)?))
    }

    crate::pipeline_quantizer!();

    /// `d'=419, widths 1×3 2×190 3×12, ALG/LB=1.0040`: the funded axes, how many segments
    /// have each width, and the certificate, all read off the `EzSplit` model.
    fn fit_note(&self, model: &[u8]) -> Option<String> {
        let ez = Split::<EzSplit>::splitter_model(self.0.stage_model(model, SPLIT_STAGE));
        let (widths, funded) = EzSplit::layout(ez);
        let (lb, alg) = EzSplit::certificate(ez);
        let mut counts = BTreeMap::new();
        for w in widths {
            *counts.entry(w).or_insert(0) += 1;
        }
        let hist: Vec<String> = counts.iter().map(|(w, n)| format!("{w}×{n}")).collect();
        Some(format!("d'={funded}, widths {}, ALG/LB={:.4}", hist.join(" "), alg / lb))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantizers::pq::Pq;
    use crate::util::testing::{assert_close, params, refs, with_variances};
    use crate::{byte_split, math, Splitter};
    use ndarray::Array2;
    use serde_json::json;

    /// The `ezpq` quantizer at `bits` bits per dim.
    fn ezpq(bits: f64, seed: u64, dim: usize) -> Result<Ezpq> {
        Ezpq::build(&params(&[("bits", json!(bits))]), seed, dim)
    }

    /// A steep spectrum, variance `2^(-j/4)`.
    fn steep(d: usize) -> Vec<f32> {
        (0..d).map(|j| 2f32.powf(-(j as f32) / 4.0)).collect()
    }

    /// Mean squared reconstruction error of a fitted quantizer over its own fit set.
    fn recon_error(codec: &impl Quantizer, v: &Array2<f32>) -> f32 {
        let model = codec.fit(v.view(), None);
        let codes = codec.encode(&model, v.view());
        let recon = codec.reconstruct(&model, &refs(&codes));
        (&recon - v).mapv(|e| e * e).sum() / v.len() as f32
    }

    #[test]
    fn rejects_bad_params() {
        assert!(ezpq(0.0, 1, 64).is_err()); // bits <= 0
        assert!(ezpq(-1.0, 1, 64).is_err());
        assert!(ezpq(8.5, 1, 64).is_err()); // more than C bits per dim
        assert!(ezpq(f64::NAN, 1, 64).is_err());
        assert!(ezpq(0.1, 1, 16).is_err()); // 0.2 segments rounds to none
        assert!(Ezpq::build(&params(&[]), 1, 64).is_err()); // no bits
        assert!(Ezpq::build(&params(&[("bits", json!("1"))]), 1, 64).is_err());
        assert!(ezpq(1.0, 1, 64).is_ok());
        assert!(ezpq(8.0, 1, 64).is_ok());
    }

    /// One byte per segment, `round(bits * d / 8)` segments: 4 bytes at d = 64, 0.5 bit/dim.
    /// The other rates check the segment count alone, which trains no codebooks.
    #[test]
    fn code_is_bits_times_dim_over_eight_bytes() {
        let v = with_variances(600, &steep(64), 1);
        for (bits, want) in [(1.0, 8), (1.5, 12)] {
            let split = EzSplit::new(64, bits);
            assert_eq!(split.n_branches(&split.fit(v.view(), None)), want, "bits {bits}");
        }
        let codec = ezpq(0.5, 1, 64).unwrap();
        let model = codec.fit(v.view(), None);
        let codes = codec.encode(&model, v.view());
        assert_eq!(codes[0].len(), 4);
        assert_eq!(byte_split(&model, &codes).1, 4 * v.nrows());
    }

    /// At 8 bits/dim with one dead coordinate, one segment per axis with variance: 7 bytes
    /// at d = 8, and a codec built from config alone decodes the capped model.
    #[test]
    fn caps_segments_at_axes_with_variance() {
        let mut var = vec![1.0; 8];
        var[3] = 0.0;
        let v = with_variances(400, &var, 4);
        let q: Array2<f32> = math::gaussian(&mut math::seed(5), (4, 8));
        let model = ezpq(8.0, 1, 8).unwrap().fit(v.view(), None);
        let fresh = ezpq(8.0, 1, 8).unwrap();
        let codes = fresh.encode(&model, v.view());
        assert_eq!(byte_split(&model, &codes).1, 7 * v.nrows());
        let r = refs(&codes);
        let recon = fresh.reconstruct(&model, &r);
        assert_close(&fresh.score(&model, q.view(), &r), &q.dot(&recon.t()), 1e-3);
    }

    /// On a steep spectrum, spending the bits where the EZ model says they pay beats
    /// equal-width PQ at the same code size.
    #[test]
    fn beats_pq_at_equal_rate() {
        let v = with_variances(1500, &steep(32), 2);
        let pq_params = params(&[("centroids", json!(256)), ("section_dim", json!(8))]);
        let ezpq = recon_error(&ezpq(1.0, 1, 32).unwrap(), &v);
        let pq = recon_error(&Pq::build(&pq_params, 1, 32).unwrap(), &v);
        assert!(ezpq < pq, "ezpq {ezpq} not below pq {pq}");
    }

    /// EZPQ scores exactly against its own (lossy) reconstruction: project, per-segment ADC
    /// summed over the funded axes, project back -- the query projection cancels.
    #[test]
    fn score_matches_reconstruction() {
        let v: Array2<f32> = math::gaussian(&mut math::seed(1), (1000, 32));
        let q: Array2<f32> = math::gaussian(&mut math::seed(2), (8, 32));
        let codec = ezpq(1.0, 1, 32).unwrap(); // 4 segments
        let model = codec.fit(v.view(), Some(q.view()));
        let codes = codec.encode(&model, v.view());
        let r = refs(&codes);
        let recon = codec.reconstruct(&model, &r);
        assert_close(&codec.score(&model, q.view(), &r), &q.dot(&recon.t()), 1e-3);
    }

    #[test]
    fn deterministic_model() {
        let v = with_variances(400, &steep(32), 3);
        let codec = ezpq(1.0, 7, 32).unwrap();
        let model = codec.fit(v.view(), None);
        assert_eq!(codec.fit(v.view(), None), model);
        assert_eq!(ezpq(1.0, 7, 32).unwrap().fit(v.view(), None), model);
    }

    /// The note reads back to the fitted layout: its histogram expands to the model's widths,
    /// `d'` is their sum, and the ratio is `EzSplit::certificate`'s to 4 decimals.
    #[test]
    fn fit_note_reports_the_layout_and_certificate() {
        let v = with_variances(800, &steep(32), 5);
        let codec = ezpq(2.0, 1, 32).unwrap();
        let model = codec.fit(v.view(), None);
        let note = codec.fit_note(&model).unwrap();
        let ez = Split::<EzSplit>::splitter_model(codec.0.stage_model(&model, SPLIT_STAGE));
        let (mut widths, funded) = EzSplit::layout(ez);
        let (lb, alg) = EzSplit::certificate(ez);

        let parts: Vec<&str> = note.split(", ").collect();
        assert_eq!(parts.len(), 3, "{note}");
        assert_eq!(parts[0], format!("d'={funded}"));
        let mut read: Vec<usize> = Vec::new();
        for bin in parts[1].strip_prefix("widths ").unwrap().split(' ') {
            let (w, n) = bin.split_once('×').unwrap();
            read.extend(std::iter::repeat_n(w.parse::<usize>().unwrap(), n.parse().unwrap()));
        }
        widths.sort_unstable();
        assert_eq!(read, widths);
        assert_eq!(widths.iter().sum::<usize>(), funded);
        let ratio: f32 = parts[2].strip_prefix("ALG/LB=").unwrap().parse().unwrap();
        assert!((ratio - alg / lb).abs() < 5e-5, "{ratio} vs {}", alg / lb);
        assert!(ratio >= 1.0);
    }
}
