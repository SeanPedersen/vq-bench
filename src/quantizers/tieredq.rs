//! `tieredq`: TieredQ (Pedersen 2026) as TC with Lloyd-Max allocation and codebooks plus four
//! switchable ideas: k-means centroids with the residual coded by TC, a correction of the
//! residual's error along its centroid, a random rotation inside each bit-width group, and a
//! per-vector gain search with a stored factor. Every switch on is the native codec's
//! inner-product model. `manifolds` selects local PCA models (0 = automatic, 1 = global),
//! with `expected_rows` for model-size amortization (0 = fit rows). Metadata defaults to
//! FP16; `compact=true` calibrates byte fields with full-precision escapes for outliers.
//! `fused` stores a truncated binary16 PCA and width-group projection (default true).
//! Without a `power`, `fit` picks the codec's default from the spread of the rows' norms.

use anyhow::{bail, ensure, Result};
use ndarray::{Array2, ArrayView2, Axis};
use rayon::prelude::*;

use super::catalog::{get, get_or, FromParam};
use super::tc::Tc;
use crate::coding::{self, CodeLayout, TieredFormat, TieredLocalModel, TieredMetadata};
use crate::{codebooks, math, pipeline};
use crate::{
    AllocCodebook, AllocRule, CastAlloc, Center, Kmeans, KmeansCorrected, Params, PcaCastAlloc,
    PcaRotate, Pipeline, Primitive, Quantizer,
};

/// The `tieredq` family. `power` defaults to TieredQ's weighting for the rate and the rows' norms.
pub struct TieredQ {
    /// Serves encode, score and reconstruct: they read the fitted widths, whatever power chose them.
    serving: Pipeline,
    refit: Refit,
    automatic_power: bool,
    manifolds: usize,
    expected_rows: usize,
    format: TieredFormat,
    fused: bool,
}

/// What `fit` needs to rebuild the pipeline at the power the rows call for.
#[derive(Clone, Copy)]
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

/// Per-manifold context shared by the direct scoring and encoding paths.
#[derive(Clone, Copy)]
struct LocalSpec {
    manifold: usize,
    manifolds: usize,
    fused: bool,
    format: TieredFormat,
}

impl LocalSpec {
    fn centroid_offset(self) -> usize {
        if self.manifolds > 1 { self.manifold * (256 / self.manifolds) } else { 0 }
    }
}

/// The most centroids a one-byte index addresses (`Kmeans`' cap).
const MAX_CENTROIDS: usize = 256;
/// TieredQ's default power: `FLAT_POWER` at `FLAT_BELOW` bits per dim and below, rising
/// linearly to `FULL_POWER` half a bit later and staying there.
const FLAT_POWER: f32 = 1.0;
const FULL_POWER: f32 = 1.5;
const FLAT_BELOW: f32 = 0.5;
/// The power on rows of varying norm, whose queries TieredQ assumes do not follow the data.
const VARYING_NORM_POWER: f32 = 0.5;
/// Rows vary in norm above this spread (standard deviation over mean); unit-norm rows sit at 0.
const MIN_NORM_CV: f64 = 0.01;

/// Whether the rows' norms vary: raw inner-product sets, as opposed to normalized embeddings.
fn varying_norms(vectors: ArrayView2<f32>) -> bool {
    let squares = vectors.mapv(|v| f64::from(v) * f64::from(v)).sum_axis(Axis(1));
    let average_norm = squares.mapv(f64::sqrt).mean().unwrap_or(0.0);
    let energy = squares.mean().unwrap_or(0.0);
    average_norm > 0.0 && (energy - average_norm * average_norm).max(0.0).sqrt() / average_norm > MIN_NORM_CV
}

fn members(assignments: impl IntoIterator<Item = u32>, n: usize) -> Vec<Vec<usize>> {
    let mut groups = vec![Vec::new(); n];
    for (i, m) in assignments.into_iter().enumerate() {
        groups[m as usize].push(i);
    }
    groups
}

/// Brandt's spectral distortion estimate, used solely for selecting local PCA models.
fn spectral_distortion(v: ArrayView2<f32>, budget: usize, max_bits: u8) -> f64 {
    let centered = &v - &v.mean_axis(Axis(0)).unwrap();
    let (eigenvalues, _) = math::symmetric_eigen(math::second_moment(centered.view()).view());
    let mut errors: Vec<f64> = eigenvalues.iter().map(|&x| f64::from(x.max(0.0))).collect();
    let mut widths = vec![0; errors.len()];
    for _ in 0..budget {
        let best = (0..errors.len()).filter(|&j| widths[j] < max_bits)
            .max_by(|&a, &b| errors[a].total_cmp(&errors[b]));
        let Some(j) = best else { break };
        errors[j] *= 0.25;
        widths[j] += 1;
    }
    errors.iter().sum()
}

fn sample(v: ArrayView2<f32>, n: usize, seed: u64) -> Array2<f32> {
    let ids = math::permutation(&mut math::seed(seed), v.nrows());
    v.select(Axis(0), &ids[..n.min(ids.len())])
}

impl TieredQ {
    /// `[Kmeans(centroids) ->] Center -> PcaRotate -> CastAlloc(bits, normal, normal)` with
    /// `ideas` switched on, over input dim `dim`.
    pub fn pipeline(bits: f32, max_bits: u8, ideas: Ideas, seed: u64, dim: usize) -> Result<Pipeline> {
        Self::build_pipeline(bits, max_bits, ideas, seed, dim, false)
    }

    fn build_pipeline(
        bits: f32, max_bits: u8, ideas: Ideas, seed: u64, dim: usize, fused: bool,
    ) -> Result<Pipeline> {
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
        let residual = if fused {
            Pipeline::new(dim, vec![Box::new(Center), Box::new(PcaCastAlloc::new(cast))])?
        } else {
            Tc::pipeline(cast, dim)?
        };
        if ideas.centroids == 0 {
            return Ok(residual);
        }
        let kmeans = Kmeans::new(ideas.centroids, seed).with_blocked_training();
        let stages: Vec<Box<dyn Primitive>> = if ideas.correct {
            vec![Box::new(KmeansCorrected::new(kmeans, residual))]
        } else {
            vec![Box::new(kmeans), Box::new(residual)]
        };
        Pipeline::new(dim, stages)
    }

    fn local_pipeline(&self, centroids: usize, m: usize, power: f32, fused: bool) -> Pipeline {
        let r = self.refit;
        let ideas = Ideas { centroids, power, ..r.ideas };
        Self::build_pipeline(r.bits, r.max_bits, ideas, r.seed ^ m as u64, r.dim, fused)
            .expect("checked at build")
    }

    fn power(&self, v: ArrayView2<f32>) -> f32 {
        if self.automatic_power {
            Self::default_power(self.refit.bits, varying_norms(v))
        } else {
            self.refit.ideas.power
        }
    }

    fn choose_manifolds(&self, v: ArrayView2<f32>) -> usize {
        if self.manifolds != 0 {
            return self.manifolds;
        }
        let n = if self.expected_rows == 0 { v.nrows() } else { self.expected_rows };
        if n < 32768 || self.refit.ideas.centroids == 0 {
            return 1;
        }
        let d = v.ncols();
        // Estimate the retained basis, or both matrices on the reference path.
        let matrices = 1 + usize::from(self.refit.ideas.rotate);
        let model_bytes = if self.fused {
            2.0 * d as f64 * (d as f64).min((self.refit.bits * d as f32).ceil() as f64)
        } else {
            (4 * matrices) as f64 * d as f64 * d as f64
        };
        let Some(m) = [8, 4, 2].into_iter().find(|&m| {
            v.nrows() >= m * 1024 && (m - 1) as f64 * model_bytes <= 2.5 * n as f64
        }) else {
            return 1;
        };
        let sub = sample(v, 2048, self.refit.seed ^ 0x9e3779b97f4a7c15);
        let fine = math::lloyd_kmeans_blocked(sub.view(), 32, 10, self.refit.seed);
        let labels = math::nearest_centroid(sub.view(), fine.view());
        let coarse = math::lloyd_kmeans_blocked(fine.view(), m, 15, self.refit.seed);
        let routes = math::nearest_centroid(fine.view(), coarse.view());
        let groups = members(labels.iter().map(|&c| routes[c as usize]), m);
        let labels: Vec<usize> = labels.iter().map(|&c| c as usize).collect();
        let residual = sub - fine.select(Axis(0), &labels);
        let budget = (self.refit.bits * d as f32).round() as usize;
        let distortion = |x: ArrayView2<f32>| spectral_distortion(x, budget, self.refit.max_bits);
        let global = distortion(residual.view());
        let groups: Vec<_> = groups.iter().filter(|g| g.len() >= 2).collect();
        let counted: usize = groups.iter().map(|g| g.len()).sum();
        let local: f64 = groups.iter()
            .map(|g| distortion(residual.select(Axis(0), g).view()) * g.len() as f64)
            .sum();
        if counted > 0 && global > 0.0 && local <= 0.88 * global * counted as f64 {
            m
        } else {
            1
        }
    }

    fn fit_local(
        &self, v: ArrayView2<f32>, q: Option<ArrayView2<f32>>, k: usize, m: usize,
    ) -> TieredLocalModel<Vec<u8>> {
        let pipe = self.local_pipeline(k, m, self.power(v), self.fused);
        let model = pipe.fit(v, q);
        let calibration = if self.format == TieredFormat::Compact && (self.refit.ideas.correct || self.refit.ideas.rescale) {
            let empty = Array2::zeros((0, 0));
            let spec = LocalSpec { manifold: m, manifolds: 1, fused: self.fused, format: TieredFormat::Raw };
            let starts: Vec<usize> = (0..v.nrows()).step_by(2048).collect();
            let raw_codes: Vec<Vec<u8>> = starts.par_iter().flat_map(|&start| {
                let slice = v.slice(ndarray::s![start..(start + 2048).min(v.nrows()), ..]);
                if self.fused {
                    self.encode_local_fused((k, model.as_slice(), &empty), spec, slice)
                } else {
                    pipe.encode(&model, slice)
                }
            }).collect();
            self.metadata(k, self.format).calibrate(&raw_codes)
        } else {
            Array2::zeros((0, 0))
        };
        (k, model, calibration)
    }

    /// Encode one manifold's rows directly on the fused path: projects centroids once (`k x kept`)
    /// so `<r - r_hat, c>` is evaluated in projected space without reconstructing `n x d`.
    fn encode_local_fused(
        &self, local: (usize, &[u8], &Array2<f32>), spec: LocalSpec, vectors: ArrayView2<f32>,
    ) -> Vec<Vec<u8>> {
        let (k, local_model, calibration) = local;
        let (kmeans_model, residual_model) = self.local_stage_models(local_model, k);
        let parts = pipeline::unpack_model(residual_model, 2);
        let mean: ndarray::Array1<f32> = coding::unpack_model(parts[0]);
        let (basis, cast_model) = coding::unpack_half_projection(parts[1]);
        let kept = basis.ncols();
        let n = vectors.nrows();
        let mut proj = if kept == 0 {
            Array2::zeros((n, 0))
        } else {
            math::matmul(vectors, basis.view())
        };
        let mu_proj: Vec<f32> = if kept == 0 {
            Vec::new()
        } else {
            mean.dot(&basis).to_vec()
        };
        let (cids, x_dot_c, c_norms, c_dot_mu, c_proj) = if let Some(km) = kmeans_model {
            let (_dim, centroids): (usize, Array2<f32>) = coding::unpack_model(km);
            let (cids, x_dot_c) = math::nearest_centroid_and_dots(vectors, centroids.view());
            let c_norms: Vec<f32> = centroids.rows().into_iter().map(|c| c.dot(&c)).collect();
            let c_dot_mu: Vec<f32> = centroids.dot(&mean).to_vec();
            let c_proj = if kept == 0 {
                Array2::zeros((centroids.nrows(), 0))
            } else {
                math::matmul(centroids.view(), basis.view())
            };
            for (i, mut row) in proj.rows_mut().into_iter().enumerate() {
                let c_row = c_proj.row(cids[i] as usize);
                for j in 0..kept {
                    row[j] -= c_row[j] + mu_proj[j];
                }
            }
            (Some(cids), Some(x_dot_c), c_norms, c_dot_mu, c_proj)
        } else {
            for mut row in proj.rows_mut() {
                for j in 0..kept {
                    row[j] -= mu_proj[j];
                }
            }
            (None, None, Vec::new(), Vec::new(), Array2::zeros((0, 0)))
        };
        let cast = self.cast_stage(spec.manifold, true);
        let (levels, factors, widths, sigmas) = cast.encode_levels_and_factors(cast_model, proj.view());
        let has_correct = self.refit.ideas.correct && k > 0;
        let normal_books: Vec<Vec<f32>> = if has_correct {
            (0..=self.refit.max_bits)
                .map(|b| if b > 0 { codebooks::lloyd_max_normal(1usize << b) } else { Vec::new() })
                .collect()
        } else {
            Vec::new()
        };
        let sigma_slice = sigmas.as_slice().unwrap();
        let metadata = self.metadata(k, spec.format);
        let offset = spec.centroid_offset();
        (0..n).map(|i| {
            let cid = cids.as_ref().map_or(0, |ids| ids[i] as usize);
            let factor = factors.as_ref().map_or(1.0, |f| f[i]);
            let lv_row = levels.row(i);
            let lv_slice = lv_row.as_slice().unwrap();
            let corr = if has_correct {
                let c_row = c_proj.row(cid);
                let c_slice = c_row.as_slice().unwrap();
                let mut y_dot_c = 0.0f64;
                for j in 0..kept {
                    let lv = normal_books[widths[j] as usize][lv_slice[j] as usize];
                    y_dot_c += f64::from(lv) * f64::from(sigma_slice[j]) * f64::from(c_slice[j]);
                }
                let r_dot_c = f64::from(x_dot_c.as_ref().unwrap()[i]) - f64::from(c_norms[cid]);
                let r_hat_dot_c = f64::from(c_dot_mu[cid]) + f64::from(factor) * y_dot_c;
                (r_dot_c - r_hat_dot_c) as f32
            } else {
                0.0
            };
            metadata.write_row(cid, offset, corr, factor, lv_slice, &widths, calibration)
        }).collect()
    }

    fn metadata(&self, k: usize, format: TieredFormat) -> TieredMetadata {
        TieredMetadata::new(k, self.refit.ideas.correct, self.refit.ideas.rescale, format)
    }

    fn route_codes(&self, locals: &[TieredLocalModel<&[u8]>], codes: &[&[u8]]) -> Vec<Vec<usize>> {
        let stride = 256 / locals.len();
        let assignments = codes.iter().map(|c| {
            if locals.len() == 1 { 0 } else { (coding::centroid_index(c) / stride) as u32 }
        });
        members(assignments, locals.len())
    }

    fn local_codes(
        &self, local: &TieredLocalModel<&[u8]>, m: usize, n: usize,
        codes: &[&[u8]], ids: &[usize], format: TieredFormat,
    ) -> Vec<Vec<u8>> {
        let (k, _, calibration) = local;
        let metadata = self.metadata(*k, format);
        ids.iter().map(|&i| {
            let mut code = codes[i].to_vec();
            if n > 1 {
                coding::shift_centroid(&mut code, -((m * (256 / n)) as i32));
            }
            metadata.expand(code, calibration)
        }).collect()
    }

    fn cast_stage(&self, m: usize, fused: bool) -> CastAlloc {
        let r = self.refit;
        let mut cast = Tc::cast(
            r.bits, AllocRule::Normal, AllocCodebook::Normal, r.max_bits, r.ideas.power,
        ).expect("checked at build");
        if r.ideas.rotate && !fused {
            cast = cast.with_rotation(r.seed ^ m as u64);
        }
        if r.ideas.rescale {
            cast = cast.with_rescale();
        }
        cast
    }

    /// Borrow the stage models of one local pipeline (`kmeans`, `center`, residual payload).
    fn local_stage_models<'m>(&self, local_model: &'m [u8], k: usize) -> (Option<&'m [u8]>, &'m [u8]) {
        if k == 0 {
            (None, local_model)
        } else if self.refit.ideas.correct {
            let kc = pipeline::unpack_model(local_model, 1)[0];
            let (km, res) = KmeansCorrected::models(kc);
            (Some(km), res)
        } else {
            let parts = pipeline::unpack_model(local_model, 2);
            (Some(parts[0]), parts[1])
        }
    }

    fn score_local(
        &self, local: &TieredLocalModel<&[u8]>, spec: LocalSpec,
        queries: ArrayView2<f32>, codes: &[&[u8]], ids: Option<&[usize]>, out: &mut Array2<f32>,
    ) {
        let &(k, local_model, ref calibration) = local;
        let (kmeans_model, residual_model) = self.local_stage_models(local_model, k);
        let (center_model, luts) = if spec.fused {
            let parts = pipeline::unpack_model(residual_model, 2);
            let (q_proj, cast_model) = coding::project_half_projection(parts[1], queries);
            let cast = self.cast_stage(spec.manifold, true);
            (parts[0], cast.packed_luts(cast_model, q_proj.view()))
        } else {
            let parts = pipeline::unpack_model(residual_model, 3);
            let mut q_proj = queries.to_owned();
            PcaRotate::default().apply_queries(parts[1], &mut q_proj);
            let cast = self.cast_stage(spec.manifold, false);
            (parts[0], cast.packed_luts(parts[2], q_proj.view()))
        };
        let metadata = self.metadata(k, spec.format);
        let offset = spec.centroid_offset();
        let has_correct = self.refit.ideas.correct && k > 0;
        let has_rescale = self.refit.ideas.rescale;
        for (qi, lut) in luts.iter().enumerate() {
            let q = queries.row(qi);
            let q_std = q.as_standard_layout();
            let q_slice = q_std.as_slice().unwrap();
            let q_mean = coding::vec_dot(center_model, q_slice);
            let out_row = out.row_mut(qi).into_slice().expect("row-major scores");
            if let Some(km) = kmeans_model {
                let (mut q_cen, norms) = Kmeans::centroid_dots_and_norms(km, q_slice);
                let q_cw: Vec<f32> = if has_correct {
                    q_cen.iter().zip(&norms)
                        .map(|(&d, &norm)| if norm > 0.0 { d / norm } else { 0.0 })
                        .collect()
                } else {
                    Vec::new()
                };
                for d in &mut q_cen { *d += q_mean; }
                let eval = |code: &[u8]| {
                    let (cid, corr, factor, payload) = metadata.parse_row(code, calibration, offset);
                    let base = q_cen[cid] + if has_correct { q_cw[cid] * corr } else { 0.0 };
                    let s = lut.score_payload(payload);
                    base + if has_rescale { factor * s } else { s }
                };
                match ids {
                    Some(ids) => for &i in ids { out_row[i] = eval(codes[i]); },
                    None => for (dst, &code) in out_row.iter_mut().zip(codes) { *dst = eval(code); },
                }
            } else {
                let eval = |code: &[u8]| {
                    let (_, _, factor, payload) = metadata.parse_row(code, calibration, 0);
                    let s = lut.score_payload(payload);
                    q_mean + if has_rescale { factor * s } else { s }
                };
                match ids {
                    Some(ids) => for &i in ids { out_row[i] = eval(codes[i]); },
                    None => for (dst, &code) in out_row.iter_mut().zip(codes) { *dst = eval(code); },
                }
            }
        }
    }

    /// TieredQ's default allocation power at `bits` per dim for rows whose norms do, or do not, vary.
    pub fn default_power(bits: f32, varying_norms: bool) -> f32 {
        if varying_norms {
            return VARYING_NORM_POWER;
        }
        FLAT_POWER + (bits - FLAT_BELOW).clamp(0.0, FULL_POWER - FLAT_POWER)
    }
}

impl FromParam for TieredFormat {
    fn from_value(v: &serde_json::Value) -> Result<Self> {
        match v.as_str() {
            Some("f32") => Ok(Self::Raw),
            Some("f16") => Ok(Self::Half),
            Some("compact") => Ok(Self::Compact),
            _ => bail!("metadata must be f32, f16 or compact"),
        }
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
        &["bits", "max_bits", "power", "centroids", "correct", "rotate", "rescale",
            "manifolds", "expected_rows", "compact", "metadata", "fused"]
    }

    fn describe() -> &'static str {
        "local KmeansCorrected(Kmeans, Center -> PcaCastAlloc(bits; normal, power, rotate, rescale)), byte or half metadata"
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
        let manifolds = get_or(p, "manifolds", 0usize)?;
        ensure!(manifolds <= 16, "manifolds must be in 0..=16");
        ensure!(manifolds <= 1 || ideas.centroids > 0, "local manifolds need centroids");
        ensure!(!(p.contains_key("compact") && p.contains_key("metadata")),
            "choose compact or metadata, not both");
        let format = if p.contains_key("compact") {
            if get(p, "compact")? { TieredFormat::Compact } else { TieredFormat::Raw }
        } else {
            get_or(p, "metadata", TieredFormat::Half)?
        };
        Ok(Self {
            serving,
            refit: Refit { bits, max_bits, ideas, seed, dim },
            automatic_power: given.is_none(),
            manifolds,
            expected_rows: get_or(p, "expected_rows", 0)?,
            format,
            fused: get_or(p, "fused", true)?,
        })
    }

    fn fit(&self, vectors: ArrayView2<f32>, queries: Option<ArrayView2<f32>>) -> Vec<u8> {
        let k = self.refit.ideas.centroids;
        let m = self.choose_manifolds(vectors).min(vectors.nrows() / 4);
        if m > 1 {
            let sub = sample(vectors, 32768, self.refit.seed);
            let coarse = math::lloyd_kmeans_blocked(sub.view(), m, 20, self.refit.seed);
            let groups = members(math::nearest_centroid(vectors, coarse.view()), m);
            let active: Vec<usize> = (0..m).filter(|&i| groups[i].len() >= 4).collect();
            if active.len() > 1 {
                let coarse = coarse.select(Axis(0), &active);
                let groups = members(math::nearest_centroid(vectors, coarse.view()), active.len());
                let locals = groups.par_iter().enumerate()
                    .map(|(i, ids)| {
                        let k = k.min(256 / active.len()).min(ids.len() / 2).max(2);
                        self.fit_local(vectors.select(Axis(0), ids).view(), queries, k, i)
                    }).collect();
                return coding::pack_tiered_model(self.format, self.fused, coarse, locals);
            }
        }
        if self.format != TieredFormat::Raw || self.fused {
            let local = self.fit_local(vectors, queries, k, 0);
            coding::pack_tiered_model(self.format, self.fused, Array2::zeros((0, 0)), vec![local])
        } else {
            self.local_pipeline(k, 0, self.power(vectors), false).fit(vectors, queries)
        }
    }

    fn encode(&self, model: &[u8], vectors: ArrayView2<f32>) -> Vec<Vec<u8>> {
        if !coding::is_tiered_model(model) {
            return self.serving.encode(model, vectors);
        }
        let (format, fused, coarse, locals) = coding::unpack_tiered_model(model);
        if locals.len() == 1 && fused {
            let (k, local_model, ref calibration) = locals[0];
            let spec = LocalSpec { manifold: 0, manifolds: 1, fused: true, format };
            return self.encode_local_fused((k, local_model, calibration), spec, vectors);
        }
        let groups = if locals.len() == 1 {
            vec![(0..vectors.nrows()).collect()]
        } else {
            members(math::nearest_centroid(vectors, coarse.view()), locals.len())
        };
        let mut out = vec![Vec::new(); vectors.nrows()];
        for (m, (ids, (k, model, calibration))) in groups.iter().zip(&locals).enumerate() {
            if ids.is_empty() {
                continue;
            }
            if fused {
                let spec = LocalSpec { manifold: m, manifolds: locals.len(), fused: true, format };
                let sub = vectors.select(Axis(0), ids);
                let codes = self.encode_local_fused((*k, model, calibration), spec, sub.view());
                for (&i, code) in ids.iter().zip(codes) {
                    out[i] = code;
                }
            } else {
                let pipe = self.local_pipeline(*k, m, self.refit.ideas.power, false);
                let codes = pipe.encode(model, vectors.select(Axis(0), ids).view());
                let metadata = self.metadata(*k, format);
                for (&i, code) in ids.iter().zip(codes) {
                    let mut code = metadata.compress(code, calibration);
                    if locals.len() > 1 {
                        coding::shift_centroid(&mut code, (m * (256 / locals.len())) as i32);
                    }
                    out[i] = code;
                }
            }
        }
        out
    }

    fn reconstruct(&self, model: &[u8], codes: &[&[u8]]) -> Array2<f32> {
        if !coding::is_tiered_model(model) {
            return self.serving.reconstruct(model, codes, None);
        }
        let (format, fused, _, locals) = coding::unpack_tiered_model(model);
        let groups = self.route_codes(&locals, codes);
        let mut out = Array2::zeros((codes.len(), self.refit.dim));
        for (m, (ids, local)) in groups.iter().zip(&locals).enumerate() {
            if ids.is_empty() {
                continue;
            }
            let pipe = self.local_pipeline(local.0, m, self.refit.ideas.power, fused);
            let codes = self.local_codes(local, m, locals.len(), codes, ids, format);
            let refs: Vec<&[u8]> = codes.iter().map(Vec::as_slice).collect();
            let recon = pipe.reconstruct(local.1, &refs, None);
            for (&i, row) in ids.iter().zip(recon.rows()) {
                out.row_mut(i).assign(&row);
            }
        }
        out
    }

    fn score(&self, model: &[u8], queries: ArrayView2<f32>, codes: &[&[u8]]) -> Array2<f32> {
        if !coding::is_tiered_model(model) {
            return self.serving.score(model, queries, codes, None);
        }
        let (format, fused, _, locals) = coding::unpack_tiered_model(model);
        let mut out = Array2::zeros((queries.nrows(), codes.len()));
        if locals.len() == 1 {
            let spec = LocalSpec { manifold: 0, manifolds: 1, fused, format };
            self.score_local(&locals[0], spec, queries, codes, None, &mut out);
            return out;
        }
        let groups = self.route_codes(&locals, codes);
        for (m, (ids, local)) in groups.iter().zip(&locals).enumerate() {
            if !ids.is_empty() {
                let spec = LocalSpec { manifold: m, manifolds: locals.len(), fused, format };
                self.score_local(local, spec, queries, codes, Some(ids), &mut out);
            }
        }
        out
    }

    fn fit_note(&self, model: &[u8]) -> Option<String> {
        let n = if coding::is_tiered_model(model) {
            let (_, _, _, locals) = coding::unpack_tiered_model(model);
            locals.len()
        } else {
            1
        };
        Some(format!("manifolds {n}"))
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
        assert!(tieredq(&[("bits", json!(2)), ("manifolds", json!(17))], 8).is_err());
        assert!(tieredq(&[("bits", json!(2))], 8).is_ok());
    }

    #[test]
    fn default_power_follows_the_rate_and_the_rows() {
        assert_eq!(TieredQ::default_power(0.25, false), 1.0);
        assert_eq!(TieredQ::default_power(0.75, false), 1.25);
        assert_eq!(TieredQ::default_power(4.0, false), 1.5);
        for bits in [0.5, 1.0, 4.0] {
            assert_eq!(TieredQ::default_power(bits, true), 0.5);
        }
    }

    /// Rows scaled by varying factors vary in norm; the same rows at unit norm do not.
    #[test]
    fn varying_norms_are_detected() {
        let mut v = blobs(500, 7);
        for (i, mut row) in v.rows_mut().into_iter().enumerate() {
            row *= 0.5 + (i % 7) as f32 * 0.25;
        }
        assert!(varying_norms(v.view()));
        for mut row in v.rows_mut() {
            let norm = row.dot(&row).sqrt();
            row /= norm;
        }
        assert!(!varying_norms(v.view()));
    }

    /// Without a `power`, fit picks the rows' power: the model is the one fitted at that power
    /// given explicitly, and the serving pipeline decodes it.
    #[test]
    fn automatic_power_fits_the_rows_power() {
        let mut v = blobs(600, 8);
        for (i, mut row) in v.rows_mut().into_iter().enumerate() {
            row *= 0.5 + (i % 7) as f32 * 0.25;
        }
        assert!(varying_norms(v.view()));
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
            for fused in [false, true] {
                for meta in ["f32", "f16", "compact"] {
                    let mut pairs = rung(2.0, switches, 8);
                    pairs.push(("fused", json!(fused)));
                    pairs.push(("metadata", json!(meta)));
                    pairs.push(("manifolds", json!(1)));
                    let codec = tieredq(&pairs, 12).unwrap();
                    let model = codec.fit(v.view(), None);
                    let codes = codec.encode(&model, v.view());
                    let r = refs(&codes);
                    let recon = codec.reconstruct(&model, &r);
                    let want = q.dot(&recon.t());
                    assert_close(&codec.score(&model, q.view(), &r), &want, 1e-3);
                    // Single-query path matches batched scoring and reconstruction.
                    assert_close(
                        &codec.score(&model, q.slice(ndarray::s![0..1, ..]), &r),
                        &want.slice(ndarray::s![0..1, ..]).to_owned(),
                        1e-3,
                    );
                }
            }
        }
    }

    /// The code is the centroid byte, the correction, the 2-bit budget, and the factor.
    #[test]
    fn code_size_adds_the_per_vector_fields() {
        let v = blobs(400, 4);
        let codec = tieredq(&[("bits", json!(2)), ("centroids", json!(8))], 12).unwrap();
        let model = codec.fit(v.view(), None);
        assert_eq!(codec.encode(&model, v.view())[0].len(), 1 + 2 + 24 / 8 + 2);
    }

    #[test]
    fn manifold_codes_share_the_centroid_byte_and_preserve_order() {
        let v = blobs(600, 11);
        let q = math::gaussian(&mut math::seed(12), (5, 12));
        for compact in [false, true] {
            let codec = tieredq(&[("bits", json!(2)), ("centroids", json!(8)),
                ("manifolds", json!(4)), ("compact", json!(compact))], 12).unwrap();
            let model = codec.fit(v.view(), None);
            assert_eq!(codec.fit_note(&model).unwrap(), "manifolds 4");
            let codes = codec.encode(&model, v.view());
            let split: Vec<_> = (0..v.nrows()).step_by(37).flat_map(|i| {
                codec.encode(&model, v.slice(ndarray::s![i..(i + 37).min(v.nrows()), ..]))
            }).collect();
            assert_eq!(codes, split);
            assert!(codes.iter().all(|c| if compact { [6, 10, 14].contains(&c.len()) } else { c.len() == 12 }));
            let r = refs(&codes);
            let recon = codec.reconstruct(&model, &r);
            assert_close(&codec.score(&model, q.view(), &r), &q.dot(&recon.t()), 1e-3);
        }
    }

    #[test]
    fn compact_metadata_preserves_scores_on_held_out_rows() {
        let train = blobs(2000, 20);
        let v = blobs(250, 21);
        let q = blobs(20, 22);
        let scores = |compact| {
            let codec = tieredq(&[("bits", json!(2)), ("centroids", json!(8)),
                ("manifolds", json!(1)), ("compact", json!(compact))], 12).unwrap();
            let model = codec.fit(train.view(), None);
            let codes = codec.encode(&model, v.view());
            codec.score(&model, q.view(), &refs(&codes))
        };
        let exact = q.dot(&v.t());
        let plain = scores(false);
        let compact = scores(true);
        let mse = |values: &Array2<f32>| (values - &exact).mapv(|x| x * x).mean().unwrap();
        assert!(mse(&compact) < 1.1 * mse(&plain));
    }

    #[test]
    fn automatic_manifolds_gate_on_model_size_and_local_spectra() {
        let mut v = math::gaussian(&mut math::seed(15), (2048, 8));
        for (i, mut row) in v.rows_mut().into_iter().enumerate() {
            let group = i % 2;
            row *= 0.02;
            row[0] += if group == 0 { -20.0 } else { 20.0 };
            row[1 + 2 * group] *= 100.0;
            row[2 + 2 * group] *= 100.0;
        }
        let small = tieredq(&[("bits", json!(1))], 8).unwrap();
        assert_eq!(small.choose_manifolds(v.view()), 1);
        let auto = tieredq(&[("bits", json!(1)), ("expected_rows", json!(32768))], 8).unwrap();
        assert_eq!(auto.choose_manifolds(v.view()), 2);
        let isotropic = math::gaussian(&mut math::seed(16), (2048, 8));
        assert_eq!(auto.choose_manifolds(isotropic.view()), 1);
    }

    #[test]
    fn legacy_pipeline_models_still_serve() {
        let v = blobs(400, 18);
        let codec = tieredq(&[("bits", json!(2)), ("centroids", json!(8)),
            ("compact", json!(false)), ("manifolds", json!(1)), ("fused", json!(false))], 12).unwrap();
        let model = codec.fit(v.view(), None);
        let codes = codec.encode(&model, v.view());
        let upgraded = tieredq(&[("bits", json!(2)), ("centroids", json!(8))], 12).unwrap();
        assert_eq!(codes, upgraded.encode(&model, v.view()));
        assert_eq!(codec.reconstruct(&model, &refs(&codes)), upgraded.reconstruct(&model, &refs(&codes)));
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
