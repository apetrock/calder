//! Barill et al. (2018) Fast Winding Number (`fast_winding`) and signed distance (`fast_sdf`).

use std::f64::consts::PI;

use arp::{BvhTree, Morton64, MortonEncode, MortonKey, Scalar, Vec3};

use crate::pyramid::{ComMoment, ComOp, Pyramid, SumVec3};
use crate::treecode::{eval_batch, eval_batch_exact, eval_query, BhOpening};
use crate::views::SourceView;

/// Exact Van Oosterom–Strackee solid angle (normalized by $4\pi$, so $+1$ inside an outward
/// CCW closed surface and $0$ outside) for triangle `(a, b, c)` as seen from `query`.
#[inline]
pub fn solid_angle_triangle<S: Scalar>(query: Vec3<S>, a: Vec3<S>, b: Vec3<S>, c: Vec3<S>) -> S {
    let pax = a[0].to_f64() - query[0].to_f64();
    let pay = a[1].to_f64() - query[1].to_f64();
    let paz = a[2].to_f64() - query[2].to_f64();

    let pbx = b[0].to_f64() - query[0].to_f64();
    let pby = b[1].to_f64() - query[1].to_f64();
    let pbz = b[2].to_f64() - query[2].to_f64();

    let pcx = c[0].to_f64() - query[0].to_f64();
    let pcy = c[1].to_f64() - query[1].to_f64();
    let pcz = c[2].to_f64() - query[2].to_f64();

    let la = (pax * pax + pay * pay + paz * paz).sqrt();
    let lb = (pbx * pbx + pby * pby + pbz * pbz).sqrt();
    let lc = (pcx * pcx + pcy * pcy + pcz * pcz).sqrt();
    if la <= 1e-30 || lb <= 1e-30 || lc <= 1e-30 {
        return S::ZERO;
    }

    // det([pa, pb, pc]) = pa . (pb x pc)
    let cx = pby * pcz - pbz * pcy;
    let cy = pbz * pcx - pbx * pcz;
    let cz = pbx * pcy - pby * pcx;
    let det = pax * cx + pay * cy + paz * cz;

    let dot_ab = pax * pbx + pay * pby + paz * pbz;
    let dot_bc = pbx * pcx + pby * pcy + pbz * pcz;
    let dot_ca = pcx * pax + pcy * pay + pcz * paz;
    let denom = la * lb * lc + dot_ab * lc + dot_bc * la + dot_ca * lb;

    let omega = 2.0 * det.atan2(denom);
    S::from_f64(omega / (4.0 * PI))
}

/// Prebuilt BVH + area-normal dipole hierarchy for Barill et al. 2018 fast winding queries
/// and fast signed distance queries (`fast_sdf`).
#[derive(Clone, Debug)]
pub struct FastWindingField<S: Scalar = f64, M: MortonKey = Morton64> {
    pub tree: BvhTree<3, S, M>,
    pub normal_pyramid: Pyramid<Vec3<S>, Vec3<S>>,
    pub com_pyramid: Pyramid<(S, Vec3<S>), ComMoment<S>>,
}

impl<S: Scalar, M: MortonEncode<S>> FastWindingField<S, M> {
    pub fn from_triangles(vertices: Vec<Vec3<S>>, adjacency: Vec<usize>) -> Self {
        let view = SourceView::<3, S>::from_triangles(vertices, adjacency);
        Self::from_view(&view)
    }

    pub fn from_view(view: &SourceView<3, S>) -> Self {
        let tree = BvhTree::<3, S, M>::from_mesh(&view.vertices, &view.adjacency);
        let normal_pyramid = Pyramid::<Vec3<S>, Vec3<S>>::build_from_orig::<S, _, SumVec3<S>>(
            &tree,
            &view.frames,
        );
        let com_inputs: Vec<(S, Vec3<S>)> = view
            .measures
            .iter()
            .zip(view.centroids.iter())
            .map(|(&a, &c)| (a, c))
            .collect();
        let com_pyramid = Pyramid::<(S, Vec3<S>), ComMoment<S>>::build_from_orig::<S, _, ComOp<S>>(
            &tree,
            &com_inputs,
        );
        Self {
            tree,
            normal_pyramid,
            com_pyramid,
        }
    }

    #[cfg(feature = "asawa")]
    pub fn from_asawa_shell(shell: &asawa::Shell) -> Self {
        let view = SourceView::<3, S>::from_asawa_shell(shell);
        Self::from_view(&view)
    }

    #[inline]
    fn eval_far(&self, node_id: usize, query: &Vec3<S>) -> S {
        let nj = self.normal_pyramid.node_val(node_id);
        let pj = self.com_pyramid.node_val(node_id).com();
        let dp = pj - *query;
        let r2 = dp.norm_sq().to_f64();
        if r2 <= 1e-36 {
            return S::ZERO;
        }
        let inv_4pi_r3 = 1.0 / (4.0 * PI * r2 * r2.sqrt());
        S::from_f64(inv_4pi_r3 * nj.dot(dp).to_f64())
    }

    #[inline]
    fn eval_leaf(&self, orig_id: usize, query: &Vec3<S>) -> S {
        let base = orig_id * 3;
        let a = self.tree.vertices[self.tree.adjacency[base]];
        let b = self.tree.vertices[self.tree.adjacency[base + 1]];
        let c = self.tree.vertices[self.tree.adjacency[base + 2]];
        solid_angle_triangle(*query, a, b, c)
    }

    /// Evaluate winding number at a single query point (`bh_eps <= 0` for exact evaluation).
    pub fn eval_one(&self, query: Vec3<S>, bh_eps: S) -> S {
        let opening = BhOpening { eps: bh_eps };
        let (w, _) = eval_query(
            &self.tree,
            &query,
            &opening,
            S::ZERO,
            |a, b| a + b,
            |nid, q| self.eval_far(nid, q),
            |_, orig, q| self.eval_leaf(orig, q),
        );
        w
    }

    /// Evaluate winding numbers for a batch of query points.
    pub fn eval_batch(&self, queries: &[Vec3<S>], bh_eps: S) -> Vec<S> {
        let opening = BhOpening { eps: bh_eps };
        let (vals, _) = eval_batch(
            &self.tree,
            queries,
            &opening,
            || S::ZERO,
            |a, b| a + b,
            |_, nid, q| self.eval_far(nid, q),
            |_, _, orig, q| self.eval_leaf(orig, q),
        );
        vals
    }

    /// Exact $\varepsilon = 0$ winding number evaluation (brute-force leaf sum).
    pub fn eval_exact(&self, queries: &[Vec3<S>]) -> Vec<S> {
        eval_batch_exact(
            &self.tree,
            queries,
            || S::ZERO,
            |a, b| a + b,
            |_, _, orig, q| self.eval_leaf(orig, q),
        )
    }

    /// Signed distance (`-` inside `w > 0.5`, `+` outside) using exact BVH nearest triangle
    /// distance combined with Barill et al. fast winding number sign.
    pub fn eval_sdf_one(&self, query: Vec3<S>, bh_eps: S) -> S {
        let Some((_, dist)) = self.tree.find_nearest_best::<1>(&[query]) else {
            return S::ZERO;
        };
        let w = self.eval_one(query, bh_eps);
        if w > S::HALF {
            -dist
        } else {
            dist
        }
    }

    /// Batch signed distance evaluation for `queries`.
    pub fn eval_sdf_batch(&self, queries: &[Vec3<S>], bh_eps: S) -> Vec<S> {
        queries
            .iter()
            .map(|&q| self.eval_sdf_one(q, bh_eps))
            .collect()
    }
}

/// Convenience helper computing `fast_winding` using a temporary `FastWindingField`.
pub fn fast_winding<S: Scalar>(
    vertices: Vec<Vec3<S>>,
    adjacency: Vec<usize>,
    queries: &[Vec3<S>],
    bh_eps: S,
) -> Vec<S>
where
    Morton64: MortonEncode<S>,
{
    let field = FastWindingField::<S, Morton64>::from_triangles(vertices, adjacency);
    field.eval_batch(queries, bh_eps)
}

/// Convenience helper computing `fast_sdf` using a temporary `FastWindingField`.
pub fn fast_sdf<S: Scalar>(
    vertices: Vec<Vec3<S>>,
    adjacency: Vec<usize>,
    queries: &[Vec3<S>],
    bh_eps: S,
) -> Vec<S>
where
    Morton64: MortonEncode<S>,
{
    let field = FastWindingField::<S, Morton64>::from_triangles(vertices, adjacency);
    field.eval_sdf_batch(queries, bh_eps)
}
