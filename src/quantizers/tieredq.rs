//! `tieredq`: TieredQ (Pedersen 2026) as TC with Lloyd-Max allocation and codebooks plus four
//! switchable ideas: k-means centroids with the residual coded by TC, a correction of the
//! residual's error along its centroid, a random rotation inside each bit-width group, and a
//! per-vector gain search with a stored factor. Every switch on is the native codec's
//! inner-product model; turning them off one at a time is the ablation. Without a `power`, `fit`
//! picks the codec's default from the rows' shape (TieredQ #76).

use anyhow::{ensure, Result};
use ndarray::{Array2, ArrayView2, Axis};

use super::catalog::{get, get_or};
use super::tc::Tc;
use crate::coding::CodeLayout;
use crate::{
    AllocCodebook, AllocRule, Kmeans, KmeansCorrected, Params, Pipeline, Primitive, Quantizer,
};

/// The `tieredq` family. `power` defaults to TieredQ's weighting for the rate and the rows' shape.
pub struct TieredQ {
    /// Serves encode, score and reconstruct: they read the fitted widths, whatever power chose them.
    serving: Pipeline,
    /// The configuration `fit` rebuilds at the power it picks; `None` when `power` is given.
    refit: Option<Refit>,
}

/// What `fit` needs to rebuild the pipeline at the power the rows call for.
struct Refit {
    bits: f32,
    max_bits: u8,
    ideas: Ideas,
    seed: u64,
    dim: usize,
}

/// TieredQ's ideas beyond TC with Lloyd-Max allocation and codebooks.
#[derive(Clone, Copy)]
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
/// On offset-dominated rows, from `OFFSET_RULE_FROM` bits per dim: `MSE_POWER` up to `FLATTEN_FROM`,
/// falling linearly to `FLATTEST_POWER` at `FLATTEN_TO` and staying there.
const OFFSET_RULE_FROM: f32 = 1.5;
const MSE_POWER: f32 = 1.0;
const FLATTEST_POWER: f32 = 0.5;
const FLATTEN_FROM: f32 = 2.0;
const FLATTEN_TO: f32 = 4.0;
/// Rows are offset-dominated above both bounds.
const MIN_NORM_CV: f64 = 0.01;
const MIN_SHARED_OFFSET: f64 = 0.7;

/// Whether rows vary in norm and sit on a large common offset (`|E[x]|^2 / E[|x|^2]`): raw
/// inner-product sets whose queries need not follow the data. Unit-norm rows never qualify.
fn offset_dominated(vectors: ArrayView2<f32>) -> bool {
    let rows = vectors.mapv(f64::from);
    let squares = rows.mapv(|v| v * v).sum_axis(Axis(1));
    let norms = squares.mapv(f64::sqrt);
    let (average_norm, energy) = (norms.mean().unwrap_or(0.0), squares.mean().unwrap_or(0.0));
    if average_norm <= 0.0 || energy <= 0.0 {
        return false;
    }
    let mean = rows.mean_axis(Axis(0)).expect("rows to measure");
    let norm_cv = (energy - average_norm * average_norm).max(0.0).sqrt() / average_norm;
    norm_cv > MIN_NORM_CV && mean.dot(&mean) / energy > MIN_SHARED_OFFSET
}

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

    /// TieredQ's default allocation power at `bits` per dim for rows that are, or are not,
    /// offset-dominated.
    pub fn default_power(bits: f32, offset_dominated: bool) -> f32 {
        if offset_dominated && bits >= OFFSET_RULE_FROM {
            let flatten = ((bits - FLATTEN_FROM) / (FLATTEN_TO - FLATTEN_FROM)).clamp(0.0, 1.0);
            return MSE_POWER - (MSE_POWER - FLATTEST_POWER) * flatten;
        }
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
        let given: Option<f32> = p.get("power").map(|_| get(p, "power")).transpose()?;
        let ideas = Ideas {
            power: given.unwrap_or(Self::default_power(bits, false)),
            centroids: get_or(p, "centroids", MAX_CENTROIDS)?,
            correct: get_or(p, "correct", true)?,
            rotate: get_or(p, "rotate", true)?,
            rescale: get_or(p, "rescale", true)?,
        };
        let max_bits = get_or(p, "max_bits", CodeLayout::MAX_BITS)?;
        let serving = Self::pipeline(bits, max_bits, ideas, seed, dim)?;
        let refit = given.is_none().then_some(Refit { bits, max_bits, ideas, seed, dim });
        Ok(Self { serving, refit })
    }

    fn fit(&self, vectors: ArrayView2<f32>, queries: Option<ArrayView2<f32>>) -> Vec<u8> {
        let Some(r) = &self.refit else {
            return self.serving.fit(vectors, queries);
        };
        let power = Self::default_power(r.bits, offset_dominated(vectors));
        let ideas = Ideas { power, ..r.ideas };
        Self::pipeline(r.bits, r.max_bits, ideas, r.seed, r.dim)
            .expect("checked at build")
            .fit(vectors, queries)
    }

    fn encode(&self, model: &[u8], vectors: ArrayView2<f32>) -> Vec<Vec<u8>> {
        self.serving.encode(model, vectors)
    }

    fn reconstruct(&self, model: &[u8], codes: &[&[u8]]) -> Array2<f32> {
        self.serving.reconstruct(model, codes, None)
    }

    fn score(&self, model: &[u8], queries: ArrayView2<f32>, codes: &[&[u8]]) -> Array2<f32> {
        self.serving.score(model, queries, codes, None)
    }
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
    fn default_power_follows_the_rate_and_the_rows() {
        assert_eq!(TieredQ::default_power(0.25, false), 1.0);
        assert_eq!(TieredQ::default_power(0.75, false), 1.25);
        assert_eq!(TieredQ::default_power(4.0, false), 1.5);
        assert_eq!(TieredQ::default_power(1.0, true), 1.5); // below the offset rule
        assert_eq!(TieredQ::default_power(1.5, true), 1.0);
        assert_eq!(TieredQ::default_power(3.0, true), 0.75);
        assert_eq!(TieredQ::default_power(6.0, true), 0.5);
    }

    /// Rows on a large common offset with varying norms are offset-dominated; the same rows
    /// centered, or scaled to unit norm, are not.
    #[test]
    fn offset_dominance_needs_both_an_offset_and_varying_norms() {
        let spread = blobs(500, 7);
        let mut offset = spread.clone();
        offset += 3.0;
        for (i, mut row) in offset.rows_mut().into_iter().enumerate() {
            row *= 0.5 + (i % 7) as f32 * 0.25;
        }
        assert!(offset_dominated(offset.view()));
        let centered = &offset - &offset.mean_axis(Axis(0)).unwrap();
        assert!(!offset_dominated(centered.view()));
        let mut unit = offset.clone();
        for mut row in unit.rows_mut() {
            let norm = row.dot(&row).sqrt();
            row /= norm;
        }
        assert!(!offset_dominated(unit.view()));
    }

    /// Without a `power`, fit picks the rows' power: the model is the one fitted at that power
    /// given explicitly, and the serving pipeline decodes it.
    #[test]
    fn automatic_power_fits_the_rows_power() {
        let mut v = blobs(600, 8);
        v += 3.0;
        for (i, mut row) in v.rows_mut().into_iter().enumerate() {
            row *= 0.5 + (i % 7) as f32 * 0.25;
        }
        assert!(offset_dominated(v.view()));
        let auto = tieredq(&[("bits", json!(4)), ("centroids", json!(8))], 12).unwrap();
        let given = tieredq(&[("bits", json!(4)), ("centroids", json!(8)), ("power", json!(0.5))], 12).unwrap();
        let default = tieredq(&[("bits", json!(4)), ("centroids", json!(8)), ("power", json!(1.5))], 12).unwrap();
        let model = auto.fit(v.view(), None);
        assert_eq!(model, given.fit(v.view(), None));
        assert_ne!(model, default.fit(v.view(), None));
        assert_eq!(auto.encode(&model, v.view()), given.encode(&model, v.view()));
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
