//! PCA_CAST_ALLOC: fuse PCA and equal-width rotations before allocated scalar rounding
//! -
//! Model: retained fused basis R (binary16), CastAlloc model in the projected coordinates
//! Code for vector x: CastAlloc code of x R
//! Apply: x --> x - c R^T
//! Reconstruct: y --> c R^T + y
//! Score: s --> <q R, c> + s
//!
//! The input is centered by the preceding stage. Zero-width axes are dropped, and the
//! scalar codebooks fit projections through the same rounded basis used when serving.

use ndarray::{Array2, ArrayView2};

use crate::{coding, math, CastAlloc, Primitive};

/// Allocated scalar rounding with a fitted fused PCA projection.
pub struct PcaCastAlloc {
    cast: CastAlloc,
    projected: CastAlloc,
}

impl PcaCastAlloc {
    /// Use the allocation and codebook configuration of `cast`.
    pub fn new(cast: CastAlloc) -> Self {
        let projected = cast.without_rotation();
        Self { cast, projected }
    }

    fn project(x: ArrayView2<f32>, basis: ArrayView2<f32>) -> Array2<f32> {
        if basis.ncols() == 0 {
            Array2::zeros((x.nrows(), 0))
        } else {
            math::matmul(x, basis)
        }
    }
}

impl Primitive for PcaCastAlloc {
    fn describe() -> &'static str {
        "fused binary16 PCA and bit-width rotations with allocated scalar codes"
    }

    fn fit(&self, vectors: ArrayView2<f32>, _queries: Option<ArrayView2<f32>>) -> Vec<u8> {
        self.cast.fit_fused_pca(vectors)
    }

    fn encode(&self, model: &[u8], vectors: ArrayView2<f32>) -> Vec<Vec<u8>> {
        let (basis, child) = coding::unpack_half_projection(model);
        self.projected.encode(child, Self::project(vectors, basis.view()).view())
    }

    fn apply(&self, model: &[u8], vectors: &mut Array2<f32>, codes: &[&[u8]]) {
        *vectors -= &self.reconstruct(model, codes, None);
    }

    fn reconstruct(
        &self, model: &[u8], codes: &[&[u8]], child_recons: Option<ArrayView2<f32>>,
    ) -> Array2<f32> {
        let (basis, child) = coding::unpack_half_projection(model);
        let decoded = self.projected.reconstruct(child, codes, None);
        let mut out = if basis.ncols() == 0 {
            Array2::zeros((codes.len(), basis.nrows()))
        } else {
            math::matmul(decoded.view(), basis.t())
        };
        if let Some(y) = child_recons { out += &y; }
        out
    }

    fn score(
        &self, model: &[u8], queries: ArrayView2<f32>, codes: &[&[u8]],
        child_scores: Option<ArrayView2<f32>>,
    ) -> Array2<f32> {
        let (basis, child) = coding::unpack_half_projection(model);
        self.projected.score(child, Self::project(queries, basis.view()).view(), codes, child_scores)
    }

    fn code_bytes(&self, model: &[u8], _in_dim: usize) -> Option<usize> {
        if model.is_empty() { return None; }
        let (dim, child) = coding::half_projection_child(model);
        self.projected.code_bytes(child, dim)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AllocCodebook, AllocRule, Center};
    use crate::util::testing::{assert_pipeline_scores, with_variances};

    #[test]
    fn fused_scores_match_reconstruction() {
        let v = with_variances(500, &[8.0, 4.0, 1.0, 0.1, 0.01, 0.0], 24);
        let q = crate::math::gaussian(&mut crate::math::seed(25), (5, 6));
        let cast = CastAlloc::new(1.0, AllocCodebook::Normal, 8)
            .with_rule(AllocRule::Normal).with_rotation(15).with_rescale();
        assert_pipeline_scores(vec![Box::new(Center), Box::new(PcaCastAlloc::new(cast))],
            v.view(), q.view(), None, 1e-3);
    }
}
