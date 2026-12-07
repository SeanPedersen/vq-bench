//! `tieredq`: TieredQ (Pedersen 2026) as TC with Lloyd-Max allocation and codebooks plus four
//! switchable ideas: k-means centroids with the residual coded by TC, a correction of the
//! residual's error along its centroid, a random rotation inside each bit-width group, and a
//! per-vector gain search with a stored factor. Every switch on is the native codec's
//! inner-product model; turning them off one at a time is the ablation.

use anyhow::{ensure, Result};

use super::catalog::{get, get_or};
use super::tc::Tc;
use crate::coding::CodeLayout;
use crate::{
    AllocCodebook, AllocRule, Kmeans, KmeansCorrected, Params, Pipeline, Primitive, Quantizer,
};

/// The `tieredq` family. `power` defaults to TieredQ's rate-dependent weighting.
pub struct TieredQ(pub Pipeline);

/// TieredQ's ideas beyond TC with Lloyd-Max allocation and codebooks.
pub struct Ideas {
    /// Allocate on `variance^power`.
    pub power: f32,
    /// k-means centroids coded ahead of TC on the residual; 0 = none.
    pub centroids: usize,
    /// Store the residual's error along its centroid (needs centroids).
    pub correct: bool,
    /// Rotate each bit-width group by a random rotation.
    pub rotate: bool,
    /// Search a per-vector gain and store the unbiasing factor.
    pub rescale: bool,
}

/// The most centroids a one-byte index addresses (`Kmeans`' cap).
const MAX_CENTROIDS: usize = 256;
/// TieredQ's default power: `FLAT_POWER` at `FLAT_BELOW` bits per dim and below, rising
/// linearly to `FULL_POWER` half a bit later and staying there.
const FLAT_POWER: f32 = 1.0;
const FULL_POWER: f32 = 1.5;
const FLAT_BELOW: f32 = 0.5;

impl TieredQ {
    /// `[Kmeans(centroids) ->] Center -> PcaRotate -> CastAlloc(bits, normal, normal)` with
    /// `ideas` switched on, over input dim `dim`.
    pub fn pipeline(bits: f32, max_bits: u8, ideas: Ideas, seed: u64, dim: usize) -> Result<Pipeline> {
        ensure!(
            ideas.centroids == 0 || (2..=MAX_CENTROIDS).contains(&ideas.centroids),
            "centroids must be 0 or in 2..={MAX_CENTROIDS}, got {}",
            ideas.centroids
        );
        ensure!(!ideas.correct || ideas.centroids > 0, "correct needs centroids");
        let mut cast = Tc::cast(bits, AllocRule::Normal, AllocCodebook::Normal, max_bits, ideas.power)?;
        if ideas.rotate {
            cast = cast.with_rotation(seed);
        }
        if ideas.rescale {
            cast = cast.with_rescale();
        }
        let residual = Tc::pipeline(cast, dim)?;
        if ideas.centroids == 0 {
            return Ok(residual);
        }
        let kmeans = Kmeans::new(ideas.centroids, seed);
        let stages: Vec<Box<dyn Primitive>> = if ideas.correct {
            vec![Box::new(KmeansCorrected::new(kmeans, residual))]
        } else {
            vec![Box::new(kmeans), Box::new(residual)]
        };
        Pipeline::new(dim, stages)
    }

    /// TieredQ's default allocation power at `bits` per dim.
    pub fn default_power(bits: f32) -> f32 {
        FLAT_POWER + (bits - FLAT_BELOW).clamp(0.0, FULL_POWER - FLAT_POWER)
    }
}

impl Quantizer for TieredQ {
    fn name() -> &'static str {
        "tieredq"
    }

    fn display_name() -> &'static str {
        "TieredQ"
    }

    fn params() -> &'static [&'static str] {
        &["bits", "max_bits", "power", "centroids", "correct", "rotate", "rescale"]
    }

    fn describe() -> &'static str {
        "KmeansCorrected(Kmeans(256), Center -> PcaRotate -> CastAlloc(bits; normal, power, rotate, rescale))"
    }

    fn build(p: &Params, seed: u64, dim: usize) -> Result<Self> {
        let bits: f32 = get(p, "bits")?;
        let ideas = Ideas {
            power: get_or(p, "power", Self::default_power(bits))?,
            centroids: get_or(p, "centroids", MAX_CENTROIDS)?,
            correct: get_or(p, "correct", true)?,
            rotate: get_or(p, "rotate", true)?,
            rescale: get_or(p, "rescale", true)?,
        };
        let max_bits = get_or(p, "max_bits", CodeLayout::MAX_BITS)?;
        Ok(Self(Self::pipeline(bits, max_bits, ideas, seed, dim)?))
    }

    crate::pipeline_quantizer!();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math;
    use crate::util::testing::{assert_close, params, refs, with_variances};
    use ndarray::Array2;
    use serde_json::{json, Value};

    fn tieredq(pairs: &[(&str, Value)], dim: usize) -> Result<TieredQ> {
        TieredQ::build(&params(pairs), 1, dim)
    }

    /// Clustered data: eight offset blobs over a decaying spectrum.
    fn blobs(n: usize, seed: u64) -> Array2<f32> {
        let variances: Vec<f32> = (0..12).map(|j| 0.7f32.powi(j)).collect();
        let mut v = with_variances(n, &variances, seed);
        for (i, mut row) in v.rows_mut().into_iter().enumerate() {
            row[i % 8] += 4.0;
        }
        v
    }

    /// The ablation ladder, all ideas off to all on.
    const LADDER: [&[(&str, bool)]; 5] = [
        &[("correct", false), ("rotate", false), ("rescale", false)],
        &[("rotate", false), ("rescale", false)],
        &[("rescale", false)],
        &[("rotate", false)],
        &[],
    ];

    fn rung(bits: f32, switches: &[(&'static str, bool)], centroids: usize) -> Vec<(&'static str, Value)> {
        let mut out = vec![("bits", json!(bits)), ("centroids", json!(centroids))];
        out.extend(switches.iter().map(|&(k, on)| (k, json!(on))));
        out
    }

    #[test]
    fn rejects_bad_params() {
        assert!(tieredq(&[("bits", json!(0))], 8).is_err());
        assert!(tieredq(&[("bits", json!(2)), ("centroids", json!(1))], 8).is_err());
        assert!(tieredq(&[("bits", json!(2)), ("centroids", json!(257))], 8).is_err());
        assert!(tieredq(&[("bits", json!(2)), ("centroids", json!(0))], 8).is_err()); // correct needs them
        assert!(tieredq(&[("bits", json!(2)), ("centroids", json!(0)), ("correct", json!(false))], 8).is_ok());
        assert!(tieredq(&[("bits", json!(2)), ("power", json!(-1))], 8).is_err());
        assert!(tieredq(&[("bits", json!(2))], 8).is_ok());
    }

    #[test]
    fn default_power_follows_the_rate() {
        assert_eq!(TieredQ::default_power(0.25), 1.0);
        assert_eq!(TieredQ::default_power(0.75), 1.25);
        assert_eq!(TieredQ::default_power(4.0), 1.5);
    }

    /// Every rung of the ladder scores exactly against its own reconstruction.
    #[test]
    fn every_rung_scores_against_its_reconstruction() {
        let v = blobs(400, 2);
        let q: Array2<f32> = math::gaussian(&mut math::seed(3), (6, 12));
        for switches in LADDER {
            let codec = tieredq(&rung(2.0, switches, 8), 12).unwrap();
            let model = codec.fit(v.view(), None);
            let codes = codec.encode(&model, v.view());
            let r = refs(&codes);
            let recon = codec.reconstruct(&model, &r);
            assert_close(&codec.score(&model, q.view(), &r), &q.dot(&recon.t()), 1e-3);
        }
    }

    /// The code is the centroid byte, the correction, the 2-bit budget, and the factor.
    #[test]
    fn code_size_adds_the_per_vector_fields() {
        let v = blobs(400, 4);
        let codec = tieredq(&[("bits", json!(2)), ("centroids", json!(8))], 12).unwrap();
        let model = codec.fit(v.view(), None);
        assert_eq!(codec.encode(&model, v.view())[0].len(), 1 + 4 + 24 / 8 + 4);
    }

    /// On clustered data with queries that follow it, the centroid correction cuts the
    /// inner-product error.
    #[test]
    fn correction_cuts_score_error_on_clustered_data() {
        let v = blobs(2000, 5);
        let q = blobs(50, 6);
        let exact = q.dot(&v.t());
        let err = |correct: bool| {
            let pairs = rung(1.0, &[("correct", correct), ("rotate", false), ("rescale", false)], 8);
            let codec = tieredq(&pairs, 12).unwrap();
            let model = codec.fit(v.view(), None);
            let codes = codec.encode(&model, v.view());
            (&codec.score(&model, q.view(), &refs(&codes)) - &exact).mapv(|x| x * x).mean().unwrap()
        };
        let (plain, corrected) = (err(false), err(true));
        assert!(corrected < plain, "corrected {corrected} vs plain {plain}");
    }
}
