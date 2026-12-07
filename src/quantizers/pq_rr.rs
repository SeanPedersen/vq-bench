//! `pq_rr`: PQ behind a PCA reduction and a random rotation — keep the top `rank`
//! principal axes, spread their variance evenly with a Haar rotation, then PQ. Given
//! `bits` instead, `fit` picks the rank that reconstructs held-out fit rows best.

use std::sync::OnceLock;

use anyhow::{bail, ensure, Result};
use ndarray::{s, Array2, ArrayView2, Axis};
use rayon::prelude::*;

use super::catalog::{get, get_or};
use super::pq::Pq;
use crate::coding::{self, CodeLayout, ModelField};
use crate::{math, Center, Params, PcaRotate, Pipeline, Primitive, Quantizer, RandomRotate};

/// Independent seed offset for the balancing rotation.
const ROTATION_SEED: u64 = 0x5052;

/// Independent seed offset for the train/validation split of the rank search.
const HOLDOUT_SEED: u64 = 0x484f;

/// One fit row in this many is held out to score the candidate ranks.
const HOLDOUT_EVERY: usize = 5;

/// The `pq_rr` family (Jégou et al. 2010; the `PQ_RR` baseline of Ge et al. 2013). The
/// rotation after the reduction spreads the retained variance across the coordinates
/// so contiguous segments carry comparable energy; at full rank it is distributionally
/// just a random rotation, which is why the two steps go together.
pub enum PqRr {
    /// `rank` + `section_dim`: one fixed pipeline.
    Fixed(Pipeline),
    /// `bits`: the rank is chosen at fit time.
    Auto(AutoRank),
}

impl PqRr {
    /// `Center -> PcaRotate(rank) -> RandomRotate -> PQ` over the `rank` retained dims,
    /// composed via [`Pq::pipeline`], which also validates `centroids` and `section_dim`.
    pub fn pipeline(
        centroids: usize,
        section_dim: usize,
        rank: usize,
        seed: u64,
        dim: usize,
    ) -> Result<Pipeline> {
        ensure!((1..=dim).contains(&rank), "rank must be in 1..={dim}, got {rank}");
        let [rotate, pq] = reduced_stages(centroids, section_dim, rank, seed)?;
        Pipeline::new(dim, vec![Box::new(Center), Box::new(PcaRotate::truncated(rank)), rotate, pq])
    }
}

/// The stages behind the reduction: `RandomRotate -> PQ` over `rank` dims.
fn reduced_stages(
    centroids: usize,
    section_dim: usize,
    rank: usize,
    seed: u64,
) -> Result<[Box<dyn Primitive>; 2]> {
    let pq = Pq::pipeline(centroids, section_dim, seed, rank)?;
    Ok([Box::new(RandomRotate::new(seed ^ ROTATION_SEED)), Box::new(pq)])
}

/// PQ-RR at a fixed rate: `segments` codebooks of `centroids` codewords over the rank `fit`
/// picks from the multiples of `segments` up to `dim`, so every segment has the same width.
/// The model is the chosen rank, then the [`PqRr::pipeline`] model at that rank.
pub struct AutoRank {
    centroids: usize,
    segments: usize,
    seed: u64,
    dim: usize,
    /// The pipeline for the fitted rank, with that rank; built on first use.
    fitted: OnceLock<(usize, Pipeline)>,
}

impl AutoRank {
    /// `round(bits * dim / log2(centroids))` segments -- `pq`'s count at `bits` bits per
    /// dim, rounded as `ezpq` rounds it.
    pub fn new(centroids: usize, bits: f64, seed: u64, dim: usize) -> Result<Self> {
        ensure!(
            (2..=1 << CodeLayout::MAX_BITS).contains(&centroids),
            "centroids must be in 2..={}, got {centroids}",
            1u32 << CodeLayout::MAX_BITS
        );
        let max_bits = (centroids as f64).log2();
        ensure!(bits > 0.0 && bits <= max_bits, "bits must be in (0, {max_bits}], got {bits}");
        let segments = Self::segment_count(bits, centroids, dim);
        ensure!(
            segments >= 1,
            "bits * dim / log2(centroids) = {} rounds to no segment",
            bits * dim as f64 / max_bits
        );
        Ok(Self { centroids, segments, seed, dim, fitted: OnceLock::new() })
    }

    /// `round(bits * dim / log2(centroids))`.
    fn segment_count(bits: f64, centroids: usize, dim: usize) -> usize {
        (bits * dim as f64 / (centroids as f64).log2()).round() as usize
    }

    /// The ranks `fit` chooses among: the multiples of the segment count up to `dim`.
    fn candidates(&self) -> Vec<usize> {
        (1..=self.dim / self.segments).map(|k| k * self.segments).collect()
    }

    /// The `PqRr` pipeline at `rank`, one segment per `rank / segments` columns.
    fn pipeline(&self, rank: usize) -> Pipeline {
        PqRr::pipeline(self.centroids, rank / self.segments, rank, self.seed, self.dim)
            .expect("a candidate rank is a valid pq_rr shape")
    }

    /// Each candidate rank with its held-out reconstruction MSE. PCA runs once on all of
    /// `vectors`; each candidate truncates that basis, fits its rotation and codebooks on a
    /// seeded 80% of the rows, and is scored on the other 20% in the input space, so the
    /// error includes the dropped tail.
    fn holdout_errors(&self, vectors: ArrayView2<f32>) -> Vec<(usize, f64)> {
        let mut y = vectors.to_owned();
        for stage in [&Center as &dyn Primitive, &PcaRotate::default()] {
            let model = stage.fit(y.view(), None);
            stage.apply(&model, &mut y, &[]);
        }
        let order = math::permutation(&mut math::seed(self.seed ^ HOLDOUT_SEED), y.nrows());
        let (val, train) = order.split_at(y.nrows() / HOLDOUT_EVERY);
        let (train, val) = (y.select(Axis(0), train), y.select(Axis(0), val));
        // Candidates are independent and fully seeded, so fitting them in parallel gives the
        // same errors as fitting them in order.
        self.candidates()
            .into_par_iter()
            .map(|rank| (rank, self.holdout_error(train.view(), val.view(), rank)))
            .collect()
    }

    /// Mean squared error over `val` of the reduced stages at `rank`, fitted on `train`.
    /// Both are in the full PCA basis, so the input-space error is the error on the kept
    /// columns plus the energy of the dropped ones.
    fn holdout_error(&self, train: ArrayView2<f32>, val: ArrayView2<f32>, rank: usize) -> f64 {
        let stages = reduced_stages(self.centroids, rank / self.segments, rank, self.seed)
            .expect("a candidate rank is a valid pq_rr shape");
        let reduced = Pipeline::new(rank, stages.into()).expect("dim-generic stages");
        let kept = val.slice(s![.., ..rank]);
        let model = reduced.fit(train.slice(s![.., ..rank]), None);
        let codes = reduced.encode(&model, kept);
        let refs: Vec<&[u8]> = codes.iter().map(Vec::as_slice).collect();
        let recon = reduced.reconstruct(&model, &refs, None);
        let sq = |e: &f32| (*e as f64) * (*e as f64);
        let kept_err: f64 = (&kept - &recon).iter().map(sq).sum();
        let dropped: f64 = val.slice(s![.., rank..]).iter().map(sq).sum();
        (kept_err + dropped) / val.len() as f64
    }

    /// The candidate with the lowest held-out error, the smallest rank on a tie; full rank
    /// when there is nothing to choose or too few rows to hold any out.
    fn select_rank(&self, vectors: ArrayView2<f32>) -> usize {
        let candidates = self.candidates();
        if candidates.len() == 1 || vectors.nrows() < HOLDOUT_EVERY {
            return *candidates.last().expect("at least one segment fits in dim");
        }
        let errors = self.holdout_errors(vectors);
        let best = errors.iter().fold(&errors[0], |a, b| if b.1 < a.1 { b } else { a });
        best.0
    }

    /// The chosen rank and the pipeline model behind it.
    fn split_model(model: &[u8]) -> (usize, &[u8]) {
        let mut cur = model;
        let rank = usize::read(&mut cur);
        (rank, cur)
    }

    /// The pipeline for a fitted model, and that model's pipeline bytes. A quantizer sees
    /// one model for its lifetime, so one build suffices -- but the cache is checked, so a
    /// model of another rank fails rather than decoding through the wrong rotation.
    fn fitted<'a>(&self, model: &'a [u8]) -> (&Pipeline, &'a [u8]) {
        let (rank, inner) = Self::split_model(model);
        let (built_for, pipeline) = self.fitted.get_or_init(|| (rank, self.pipeline(rank)));
        assert_eq!(*built_for, rank, "PQ-RR pipeline built for another rank");
        (pipeline, inner)
    }

    fn fit(&self, vectors: ArrayView2<f32>, queries: Option<ArrayView2<f32>>) -> Vec<u8> {
        let rank = self.select_rank(vectors);
        let mut model = coding::pack_model(rank);
        model.extend(self.pipeline(rank).fit(vectors, queries));
        model
    }
}

impl Quantizer for PqRr {
    fn name() -> &'static str {
        "pq_rr"
    }

    fn display_name() -> &'static str {
        "PQ-RR"
    }

    fn params() -> &'static [&'static str] {
        &["centroids", "section_dim", "rank", "bits"]
    }

    fn describe() -> &'static str {
        "Center -> PcaRotate(rank) -> RandomRotate -> SegmentSplit(section_dim) -> \
         [Kmeans(centroids)]; given `bits` instead, M = bits*dim/log2(centroids) segments \
         over the rank in M, 2M, ..., dim with the least held-out reconstruction MSE"
    }

    fn build(p: &Params, seed: u64, dim: usize) -> Result<Self> {
        let centroids = get(p, "centroids")?;
        if p.contains_key("bits") {
            if p.contains_key("rank") || p.contains_key("section_dim") {
                bail!("give either `bits` or `section_dim` (with an optional `rank`), not both");
            }
            let bits = get::<f32>(p, "bits")? as f64;
            return Ok(Self::Auto(AutoRank::new(centroids, bits, seed, dim)?));
        }
        ensure!(
            p.contains_key("section_dim"),
            "needs `bits`, or `section_dim` and an optional `rank`"
        );
        Ok(Self::Fixed(Self::pipeline(
            centroids,
            get(p, "section_dim")?,
            get_or(p, "rank", dim)?,
            seed,
            dim,
        )?))
    }

    fn fit(&self, vectors: ArrayView2<f32>, queries: Option<ArrayView2<f32>>) -> Vec<u8> {
        match self {
            Self::Fixed(pipeline) => pipeline.fit(vectors, queries),
            Self::Auto(auto) => auto.fit(vectors, queries),
        }
    }

    fn encode(&self, model: &[u8], vectors: ArrayView2<f32>) -> Vec<Vec<u8>> {
        match self {
            Self::Fixed(pipeline) => pipeline.encode(model, vectors),
            Self::Auto(auto) => {
                let (pipeline, inner) = auto.fitted(model);
                pipeline.encode(inner, vectors)
            }
        }
    }

    fn reconstruct(&self, model: &[u8], codes: &[&[u8]]) -> Array2<f32> {
        match self {
            Self::Fixed(pipeline) => pipeline.reconstruct(model, codes, None),
            Self::Auto(auto) => {
                let (pipeline, inner) = auto.fitted(model);
                pipeline.reconstruct(inner, codes, None)
            }
        }
    }

    fn score(&self, model: &[u8], queries: ArrayView2<f32>, codes: &[&[u8]]) -> Array2<f32> {
        match self {
            Self::Fixed(pipeline) => pipeline.score(model, queries, codes, None),
            Self::Auto(auto) => {
                let (pipeline, inner) = auto.fitted(model);
                pipeline.score(inner, queries, codes, None)
            }
        }
    }

    fn fit_note(&self, model: &[u8]) -> Option<String> {
        match self {
            Self::Fixed(_) => None,
            Self::Auto(auto) => {
                let (rank, _) = AutoRank::split_model(model);
                Some(format!("rank={rank}, section_dim={}", rank / auto.segments))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math;
    use crate::util::testing::{assert_close, params, refs, with_variances};
    use crate::{byte_split, AsQuantizer, Primitive, Resize};
    use ndarray::{Array2, Axis};
    use serde_json::json;

    /// The `pq_rr` quantizer over input dim `dim`; `rank = None` leaves the default.
    fn pq_rr(
        centroids: usize,
        section_dim: usize,
        rank: Option<usize>,
        dim: usize,
    ) -> Result<PqRr> {
        let mut p =
            params(&[("centroids", json!(centroids)), ("section_dim", json!(section_dim))]);
        if let Some(rank) = rank {
            p.insert("rank".into(), json!(rank));
        }
        PqRr::build(&p, 1, dim)
    }

    /// A steep geometric spectrum, halving per axis.
    fn spectrum(d: usize) -> Vec<f32> {
        (0..d).map(|j| 2f32.powi(-(j as i32))).collect()
    }

    #[test]
    fn rejects_bad_params() {
        assert!(pq_rr(1, 8, None, 64).is_err()); // < 2 centroids
        assert!(pq_rr(16, 0, None, 64).is_err()); // section_dim < 1
        assert!(pq_rr(16, 8, Some(0), 64).is_err()); // rank < 1
        assert!(pq_rr(16, 8, Some(65), 64).is_err()); // rank > dim
        assert!(pq_rr(16, 8, Some(4), 64).is_err()); // section_dim > rank
        assert!(pq_rr(16, 65, None, 64).is_err()); // section_dim > rank = dim
        assert!(pq_rr(16, 8, None, 64).is_ok());
        assert!(pq_rr(16, 8, Some(32), 64).is_ok());
        assert!(pq_rr(16, 8, Some(36), 64).is_ok()); // ragged rank, as pq allows
    }

    /// The point of the RR step: PCA alone leaves the coordinate variances ordered along
    /// the spectrum, the random rotation after it spreads them roughly evenly -- and the
    /// `section_dim`-wide segments PQ sees more evenly still.
    #[test]
    fn random_rotation_balances_the_variances() {
        let (d, section_dim) = (64, 8);
        let variances: Vec<f32> = (0..d).map(|j| 2f32.powf(-0.125 * j as f32)).collect();
        let v = with_variances(4000, &variances, 3);
        let (center, pca, rotate) = (Center, PcaRotate::truncated(d), RandomRotate::new(5));
        let mut x = v.clone();
        center.apply(&center.fit(x.view(), None), &mut x, &[]);
        pca.apply(&pca.fit(x.view(), None), &mut x, &[]);
        let spread = |x: &Array2<f32>, width: usize| {
            let var = x.var_axis(Axis(0), 0.0);
            let parts: Vec<f32> =
                var.as_slice().unwrap().chunks(width).map(|c| c.iter().sum()).collect();
            let (max, min) = parts.iter().fold((0f32, f32::INFINITY), |(hi, lo), &p| {
                (hi.max(p), lo.min(p))
            });
            max / min
        };
        assert!(spread(&x, 1) > 100.0, "PCA alone keeps the spectrum's spread: {}", spread(&x, 1));
        rotate.apply(&rotate.fit(x.view(), None), &mut x, &[]);
        assert!(spread(&x, 1) < 4.0, "coordinate variances should balance: {}", spread(&x, 1));
        let segments = spread(&x, section_dim);
        assert!(segments < 1.5, "segment variances should balance: {segments}");
    }

    /// PQ-RR scores exactly against its own (lossy) reconstruction, with and without a
    /// reduction: the child's ADC scores pass through the projection unchanged.
    #[test]
    fn score_matches_reconstruction() {
        let v: Array2<f32> = math::gaussian(&mut math::seed(1), (60, 32));
        let q: Array2<f32> = math::gaussian(&mut math::seed(2), (8, 32));
        for rank in [None, Some(24)] {
            let codec = pq_rr(16, 8, rank, 32).unwrap();
            let model = codec.fit(v.view(), None);
            let codes = codec.encode(&model, v.view());
            let r = refs(&codes);
            let recon = codec.reconstruct(&model, &r);
            assert_eq!(recon.dim(), v.dim());
            assert_close(&codec.score(&model, q.view(), &r), &q.dot(&recon.t()), 1e-3);
        }
    }

    /// Halving the rank halves the code: the segments cover `rank` dims, not `dim`. The
    /// error then sits above the tail the projection drops -- the retained subspace is
    /// quantized, not discarded -- and below plain PQ of the same leading coordinates,
    /// which here are already principal, so the difference is the balancing rotation.
    #[test]
    fn reduction_shrinks_the_code_and_bounds_the_error() {
        let (d, k, section_dim) = (32, 16, 4);
        let v = with_variances(1500, &spectrum(d), 4);
        let full = pq_rr(16, section_dim, None, d).unwrap();
        let reduced = pq_rr(16, section_dim, Some(k), d).unwrap();
        let mse = |codec: &dyn Quantizer| {
            let model = codec.fit(v.view(), None);
            let codes = codec.encode(&model, v.view());
            let recon = codec.reconstruct(&model, &refs(&codes));
            ((&v - &recon).mapv(|e| e * e).mean().unwrap(), codes[0].len())
        };
        let (err, bytes) = mse(&reduced);
        assert_eq!(bytes * 2, mse(&full).1);

        // The empirical tail: what the top-k projection alone cannot keep.
        let head = [Box::new(Center) as Box<dyn Primitive>, Box::new(PcaRotate::truncated(k))];
        let mut y = v.clone();
        let models: Vec<Vec<u8>> = head
            .iter()
            .map(|s| {
                let m = s.fit(y.view(), None);
                s.apply(&m, &mut y, &[]);
                m
            })
            .collect();
        let mut projected = y;
        for (s, m) in head.iter().zip(&models).rev() {
            projected = s.reconstruct(m, &[], Some(projected.view()));
        }
        let floor = (&v - &projected).mapv(|e| e * e).mean().unwrap();
        assert!(err >= floor, "error {err} below the projection floor {floor}");

        let truncated = AsQuantizer(
            Pipeline::new(
                d,
                vec![
                    Box::new(Center) as Box<dyn Primitive>,
                    Box::new(Resize::to(k)),
                    Box::new(Pq::pipeline(16, section_dim, 1, k).unwrap()),
                ],
            )
            .unwrap(),
        );
        let (dropped, _) = mse(&truncated);
        assert!(err <= dropped, "pq_rr {err} should not lose to truncate-then-PQ {dropped}");
    }

    /// The `pq_rr` quantizer at `bits` bits per dim, the rank left to `fit`.
    fn auto(centroids: usize, bits: f64, seed: u64, dim: usize) -> Result<PqRr> {
        PqRr::build(&params(&[("centroids", json!(centroids)), ("bits", json!(bits))]), seed, dim)
    }

    fn auto_rank(codec: &PqRr) -> &AutoRank {
        match codec {
            PqRr::Auto(auto) => auto,
            PqRr::Fixed(_) => panic!("expected the `bits` form"),
        }
    }

    /// The rank a fresh fixed-rate codec picks on `v`.
    fn chosen_rank(centroids: usize, bits: f64, v: &Array2<f32>) -> usize {
        let model = auto(centroids, bits, 1, v.ncols()).unwrap().fit(v.view(), None);
        AutoRank::split_model(&model).0
    }

    #[test]
    fn rejects_bad_rate_params() {
        let build = |pairs: &[(&str, serde_json::Value)]| PqRr::build(&params(pairs), 1, 64);
        let rate = [("centroids", json!(16)), ("bits", json!(1))];
        for extra in [("section_dim", json!(4)), ("rank", json!(32))] {
            match build(&[rate[0].clone(), rate[1].clone(), extra.clone()]) {
                Err(e) => assert!(e.to_string().contains("not both"), "{e}"),
                Ok(_) => panic!("`bits` mixed with `{}` was accepted", extra.0),
            }
        }
        assert!(build(&[("centroids", json!(16))]).is_err()); // neither form
        assert!(build(&[("bits", json!(1))]).is_err()); // no centroids
        assert!(build(&[rate[0].clone(), ("bits", json!("1"))]).is_err());
        assert!(auto(16, 0.0, 1, 64).is_err());
        assert!(auto(16, -1.0, 1, 64).is_err());
        assert!(auto(16, f64::NAN, 1, 64).is_err());
        assert!(auto(16, 4.5, 1, 64).is_err()); // more than log2(centroids) bits per dim
        assert!(auto(16, 0.02, 1, 64).is_err()); // 0.32 segments rounds to none
        assert!(auto(1, 1.0, 1, 64).is_err());
        assert!(auto(512, 1.0, 1, 64).is_err());
        assert!(build(&rate).is_ok());
        assert!(auto(16, 4.0, 1, 64).is_ok());
    }

    /// The issue's table at d = 768 with 256 centroids: M = bits * 768 / 8 segments over
    /// the ranks M, 2M, ..., 768. Where M doesn't divide the dim (128 / 3 rounds to 43) the
    /// ranks stop short of it.
    #[test]
    fn candidates_are_the_multiples_of_the_segment_count() {
        for (bits, m, n) in [(1.0, 96, 8), (2.0, 192, 4), (2.666667, 256, 3), (4.0, 384, 2)] {
            let codec = auto(256, bits, 1, 768).unwrap();
            assert_eq!(auto_rank(&codec).segments, m, "bits {bits}");
            let want: Vec<usize> = (1..=n).map(|k| k * m).collect();
            assert_eq!(auto_rank(&codec).candidates(), want, "bits {bits}");
        }
        assert_eq!(auto_rank(&auto(256, 2.666667, 1, 128).unwrap()).candidates(), [43, 86]);
    }

    /// A steep spectrum keeps nearly all its energy in a few axes, so at 1 bit per dim the
    /// fewest axes with the narrowest segments win. On a flat one, truncating discards energy
    /// no codebook can return, so full rank wins.
    #[test]
    fn truncates_a_steep_spectrum_and_keeps_a_flat_one() {
        let d = 32;
        assert_eq!(chosen_rank(16, 1.0, &with_variances(2000, &spectrum(d), 1)), 8);
        assert_eq!(chosen_rank(16, 1.0, &with_variances(2000, &[1.0; 32], 2)), d);
    }

    /// The candidates are fitted in parallel; the model must depend on the seed alone.
    #[test]
    fn model_is_deterministic_and_independent_of_thread_count() {
        let v = with_variances(600, &spectrum(32), 3);
        let fit_in = |n: usize| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap();
            pool.install(|| auto(16, 1.0, 7, 32).unwrap().fit(v.view(), None))
        };
        let model = fit_in(1);
        assert_eq!(fit_in(4), model);
        assert_eq!(auto(16, 1.0, 7, 32).unwrap().fit(v.view(), None), model);
    }

    /// The model leads with the chosen rank and `fit_note` reports it; behind the rank it is
    /// the explicit form's model at that rank, and a codec built from config alone decodes
    /// it and scores exactly against its own reconstruction.
    #[test]
    fn stores_and_reports_the_chosen_rank() {
        let d = 32;
        let v = with_variances(1000, &spectrum(d), 4);
        let q: Array2<f32> = math::gaussian(&mut math::seed(5), (4, d));
        let model = auto(16, 1.0, 1, d).unwrap().fit(v.view(), None);
        let fresh = auto(16, 1.0, 1, d).unwrap();
        assert_eq!(fresh.fit_note(&model).as_deref(), Some("rank=8, section_dim=1"));

        let (rank, inner) = AutoRank::split_model(&model);
        let explicit = pq_rr(16, 1, Some(rank), d).unwrap();
        assert_eq!(explicit.fit(v.view(), None), inner);
        assert_eq!(explicit.fit_note(inner), None);
        let codes = fresh.encode(&model, v.view());
        assert_eq!(codes, explicit.encode(inner, v.view()));

        let r = refs(&codes);
        let recon = fresh.reconstruct(&model, &r);
        assert_eq!(recon.dim(), v.dim());
        assert_close(&fresh.score(&model, q.view(), &r), &q.dot(&recon.t()), 1e-3);
    }

    /// With 256 centroids each segment is one byte, so the code is exactly `bits` per dim
    /// whatever rank `fit` picks: 2 bits over 32 dims is 8 bytes.
    #[test]
    fn code_is_bits_per_dim() {
        let v = with_variances(800, &[1.0; 32], 6);
        let codec = auto(256, 2.0, 1, 32).unwrap();
        let model = codec.fit(v.view(), None);
        let codes = codec.encode(&model, v.view());
        assert_eq!(byte_split(&model, &codes).1 * 8, 2 * 32 * v.nrows());
    }
}
