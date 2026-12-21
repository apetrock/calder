//! Composable, WGSL-ready treecode kernel trait, reusable [`SourceHierarchy`], and swappable
//! opening policies (`Exact` ↔ `Bh` ↔ `DiagBh` ↔ `CovDir`).

use arp::{BvhTree, CovDirTree, MortonKey, Scalar, Vec3};

use crate::pyramid::{Pyramid, PyramidOp};
use crate::topology::RadixTopology;
use crate::treecode::{
    eval_batch, eval_batch_exact, eval_query, BhOpening, BvhDiagOpening, CovDirOpening,
    OpeningRule, TraverseStats,
};

/// Pure, stateless pair/multipole interaction kernel decoupled from tree traversal.
///
/// Implementing `TreecodeKernel` lets any field switch between exact brute-force evaluation and
/// hierarchical Barnes–Hut trees (`BvhTree`, `CovDirTree`, `Cov6Tree`, `ExcludeBoxOpening`)
/// simply by swapping the [`OpeningRule`].
pub trait TreecodeKernel<Leaf, Moment> {
    type Query;
    type Acc;

    fn zero(&self) -> Self::Acc;
    fn combine(&self, a: Self::Acc, b: Self::Acc) -> Self::Acc;
    fn eval_leaf(&self, leaf: &Leaf, orig_idx: usize, query: &Self::Query) -> Self::Acc;
    fn eval_far(&self, moment: &Moment, query: &Self::Query) -> Self::Acc;
}

/// Reusable `arp` spatial tree paired with its bottom-up `calder::Pyramid` moments.
///
/// Multiple [`TreecodeKernel`] implementations sharing the same `PyramidOp` can evaluate over a
/// single `SourceHierarchy` without rebuilding the tree or moments.
#[derive(Clone, Debug)]
pub struct SourceHierarchy<T, Op: PyramidOp> {
    pub tree: T,
    pub pyramid: Pyramid<Op::Leaf, Op::Node>,
}

impl<T, Op: PyramidOp> SourceHierarchy<T, Op> {
    /// Build a [`SourceHierarchy`] by permuting `orig_leaves` into sorted tree order and running
    /// a single bottom-up monoid reduction.
    pub fn from_orig<S: Scalar>(tree: T, orig_leaves: &[Op::Leaf]) -> Self
    where
        T: RadixTopology<S>,
        Op::Leaf: Clone,
    {
        let pyramid = Pyramid::<Op::Leaf, Op::Node>::build_from_orig::<S, T, Op>(&tree, orig_leaves);
        Self { tree, pyramid }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.pyramid.leaf.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.pyramid.leaf.is_empty()
    }

    /// Evaluate a single query with any pluggable [`OpeningRule`].
    #[inline]
    pub fn eval<S, K, O>(
        &self,
        kernel: &K,
        opening: &O,
        query: &K::Query,
    ) -> (K::Acc, TraverseStats)
    where
        S: Scalar,
        T: RadixTopology<S>,
        K: TreecodeKernel<Op::Leaf, Op::Node>,
        O: OpeningRule<T, K::Query>,
    {
        eval_query(
            &self.tree,
            query,
            opening,
            kernel.zero(),
            |a, b| kernel.combine(a, b),
            |nid, q| kernel.eval_far(&self.pyramid.node_val(nid), q),
            |lid, orig, q| kernel.eval_leaf(self.pyramid.leaf_val(lid), orig, q),
        )
    }

    /// Evaluate a single query exactly over every leaf in sorted tree order (no tree walk).
    #[inline]
    pub fn eval_exact<S, K>(&self, kernel: &K, query: &K::Query) -> K::Acc
    where
        S: Scalar,
        T: RadixTopology<S>,
        K: TreecodeKernel<Op::Leaf, Op::Node>,
    {
        let indices = self.tree.indices();
        let mut acc = kernel.zero();
        for (lid, &orig) in indices.iter().enumerate() {
            let v = kernel.eval_leaf(self.pyramid.leaf_val(lid), orig, query);
            acc = kernel.combine(acc, v);
        }
        acc
    }

    /// Evaluate a batch of queries with any pluggable [`OpeningRule`].
    pub fn eval_batch<S, K, O>(
        &self,
        kernel: &K,
        opening: &O,
        queries: &[K::Query],
    ) -> (Vec<K::Acc>, TraverseStats)
    where
        S: Scalar,
        T: RadixTopology<S>,
        K: TreecodeKernel<Op::Leaf, Op::Node>,
        O: OpeningRule<T, K::Query>,
    {
        eval_batch(
            &self.tree,
            queries,
            opening,
            || kernel.zero(),
            |a, b| kernel.combine(a, b),
            |_qi, nid, q| kernel.eval_far(&self.pyramid.node_val(nid), q),
            |_qi, lid, orig, q| kernel.eval_leaf(self.pyramid.leaf_val(lid), orig, q),
        )
    }

    /// Evaluate a batch of queries exactly over every leaf (no multipole approximation).
    pub fn eval_batch_exact<S, K>(&self, kernel: &K, queries: &[K::Query]) -> Vec<K::Acc>
    where
        S: Scalar,
        T: RadixTopology<S>,
        K: TreecodeKernel<Op::Leaf, Op::Node>,
    {
        eval_batch_exact(
            &self.tree,
            queries,
            || kernel.zero(),
            |a, b| kernel.combine(a, b),
            |_qi, lid, orig, q| kernel.eval_leaf(self.pyramid.leaf_val(lid), orig, q),
        )
    }
}

/// Swappable opening policy for `arp::BvhTree` evaluations.
#[derive(Clone, Copy, Debug)]
pub enum BvhPolicy<S: Scalar = f64> {
    /// Exact leaf-only evaluation.
    Exact,
    /// Standard spatial BH (`half_diag < dc * eps`, skips leaf parents).
    Bh { eps: S },
    /// Full-diagonal squared BH (`diag² < eps² * d²` against box center, descends only when needed).
    DiagBh { eps: S },
}

impl<S: Scalar> BvhPolicy<S> {
    #[inline]
    pub fn from_bh_eps(eps: S) -> Self {
        if eps > S::ZERO {
            Self::Bh { eps }
        } else {
            Self::Exact
        }
    }

    #[inline]
    pub fn from_diag_eps(eps: S) -> Self {
        if eps > S::ZERO {
            Self::DiagBh { eps }
        } else {
            Self::Exact
        }
    }
}

impl<const N: usize, S: Scalar, M: MortonKey> OpeningRule<BvhTree<N, S, M>, Vec3<S>>
    for BvhPolicy<S>
{
    #[inline]
    fn skip_if_child_leaf(&self) -> bool {
        matches!(self, Self::Bh { .. })
    }

    #[inline]
    fn accept_far(&self, tree: &BvhTree<N, S, M>, node_id: usize, query: &Vec3<S>) -> bool {
        match *self {
            Self::Exact => false,
            Self::Bh { eps } => BhOpening { eps }.accept_far(tree, node_id, query),
            Self::DiagBh { eps } => BvhDiagOpening { eps }.accept_far(tree, node_id, query),
        }
    }
}

/// Swappable opening policy for `arp::CovDirTree` evaluations.
#[derive(Clone, Copy, Debug)]
pub enum CovDirPolicy<S: Scalar = f64> {
    /// Exact leaf-only evaluation.
    Exact,
    /// Joint position + directional cone BH criterion.
    Bh { box_eps: S, cone_eps: S },
}

impl<S: Scalar> CovDirPolicy<S> {
    #[inline]
    pub fn from_eps(box_eps: S, cone_eps: S) -> Self {
        if box_eps > S::ZERO && cone_eps > S::ZERO {
            Self::Bh { box_eps, cone_eps }
        } else {
            Self::Exact
        }
    }
}

impl<const N: usize, S: Scalar> OpeningRule<CovDirTree<N, S>, Vec3<S>> for CovDirPolicy<S> {
    #[inline]
    fn accept_far(&self, tree: &CovDirTree<N, S>, node_id: usize, query: &Vec3<S>) -> bool {
        match *self {
            Self::Exact => false,
            Self::Bh { box_eps, cone_eps } => {
                CovDirOpening { box_eps, cone_eps }.accept_far(tree, node_id, query)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pyramid::{ComMoment, ComOp};
    use crate::treecode::ExcludeBoxOpening;

    struct HarmonicPotentialKernel {
        a2: f64,
    }

    impl TreecodeKernel<(f64, Vec3<f64>), ComMoment<f64>> for HarmonicPotentialKernel {
        type Query = Vec3<f64>;
        type Acc = f64;

        fn zero(&self) -> f64 {
            0.0
        }
        fn combine(&self, a: f64, b: f64) -> f64 {
            a + b
        }
        fn eval_leaf(&self, leaf: &(f64, Vec3<f64>), _orig_idx: usize, query: &Vec3<f64>) -> f64 {
            let r2 = (*query - leaf.1).norm_sq() + self.a2;
            leaf.0 / r2.sqrt()
        }
        fn eval_far(&self, moment: &ComMoment<f64>, query: &Vec3<f64>) -> f64 {
            if moment.mass <= 1e-30 {
                return 0.0;
            }
            let r2 = (*query - moment.com()).norm_sq() + self.a2;
            moment.mass / r2.sqrt()
        }
    }

    fn make_ring_points(n: usize) -> Vec<Vec3<f64>> {
        (0..n)
            .map(|i| {
                let th = std::f64::consts::TAU * (i as f64) / (n as f64);
                Vec3::new(th.cos(), th.sin(), 0.25 * (3.0 * th).sin())
            })
            .collect()
    }

    #[test]
    fn bvh_policy_exact_vs_bh_and_diag_bh() {
        let pts = make_ring_points(128);
        let adj: Vec<usize> = (0..pts.len()).collect();
        let tree = BvhTree::<1>::from_mesh_with_hasher(&pts, &adj, &arp::UnitCubeHasher);
        let leaves: Vec<(f64, Vec3<f64>)> = pts.iter().map(|&p| (1.0, p)).collect();
        let hier = SourceHierarchy::<BvhTree<1>, ComOp<f64>>::from_orig(tree, &leaves);
        let kernel = HarmonicPotentialKernel { a2: 0.02 };
        let q = Vec3::new(0.4, -0.3, 0.9);

        let exact_direct = hier.eval_exact(&kernel, &q);
        let (exact_pol, st_ex) = hier.eval(&kernel, &BvhPolicy::Exact, &q);
        assert!((exact_direct - exact_pol).abs() < 1e-12);
        assert_eq!(st_ex.far_evals, 0);
        assert_eq!(st_ex.leaf_evals, pts.len());

        let (bh_val, st_bh) = hier.eval(&kernel, &BvhPolicy::from_bh_eps(0.25), &q);
        assert!(st_bh.far_evals > 0);
        let rel_bh = (bh_val - exact_direct).abs() / exact_direct.abs();
        assert!(rel_bh < 0.02, "Bh rel err = {rel_bh}");

        let (diag_val, st_diag) = hier.eval(&kernel, &BvhPolicy::from_diag_eps(0.25), &q);
        assert!(st_diag.far_evals > 0);
        let rel_diag = (diag_val - exact_direct).abs() / exact_direct.abs();
        assert!(rel_diag < 0.02, "DiagBh rel err = {rel_diag}");
    }

    #[test]
    fn exclude_box_opening_never_lumps_overlapping_cluster() {
        let pts = make_ring_points(128);
        let adj: Vec<usize> = (0..pts.len()).collect();
        let tree = BvhTree::<1>::from_mesh_with_hasher(&pts, &adj, &arp::UnitCubeHasher);
        let leaves: Vec<(f64, Vec3<f64>)> = pts.iter().map(|&p| (1.0, p)).collect();
        let hier = SourceHierarchy::<BvhTree<1>, ComOp<f64>>::from_orig(tree, &leaves);
        let kernel = HarmonicPotentialKernel { a2: 0.02 };

        let q = pts[0];
        let opening = ExcludeBoxOpening {
            eps: 0.25,
            skip_min: q - Vec3::new(0.2, 0.2, 0.2),
            skip_max: q + Vec3::new(0.2, 0.2, 0.2),
        };
        let (val, st) = hier.eval(&kernel, &opening, &q);
        assert!(val.is_finite() && val > 0.0);
        assert!(st.far_evals > 0 && st.leaf_evals > 0);
        let exact = hier.eval_exact(&kernel, &q);
        let rel = (val - exact).abs() / exact.abs();
        assert!(rel < 0.03, "ExcludeBoxOpening rel err = {rel}");
    }

    #[test]
    fn covdir_policy_exact_vs_bh() {
        let pts = make_ring_points(128);
        let adj: Vec<usize> = (0..pts.len()).collect();
        let tree = CovDirTree::<1, f64>::from_simplices_with_dir(pts.clone(), adj, |i, _| {
            let th = std::f64::consts::TAU * (i as f64) / (pts.len() as f64);
            Vec3::new(-th.sin(), th.cos(), 0.0)
        });
        let leaves: Vec<(f64, Vec3<f64>)> = pts.iter().map(|&p| (1.0, p)).collect();
        let hier = SourceHierarchy::<CovDirTree<1, f64>, ComOp<f64>>::from_orig(tree, &leaves);
        let kernel = HarmonicPotentialKernel { a2: 0.02 };
        let q = Vec3::new(0.1, 0.2, 1.8);

        let (ex, st_ex) = hier.eval(&kernel, &CovDirPolicy::Exact, &q);
        let (bh, st_bh) = hier.eval(&kernel, &CovDirPolicy::from_eps(0.30, 0.55), &q);
        assert_eq!(st_ex.far_evals, 0);
        assert!(st_bh.far_evals > 0);
        let rel = (bh - ex).abs() / ex.abs();
        assert!(rel < 0.03, "CovDirPolicy rel err = {rel}");
    }
}
