//! Composable fixed-stack Barnes-Hut treecode evaluator and opening criteria.
//!
//! Traversal state is decoupled into `(OpeningRule, on_far, on_leaf)` pure callbacks
//! over a flat explicit stack so kernels map cleanly between CPU and future WGSL shaders.

use std::marker::PhantomData;

use arp::{
    bilinear_contact_mac, unit_vec6, BvhTree, Cov6Tree, CovDirTree, MortonKey, Scalar, Vec3, UNULL,
};

use crate::topology::RadixTopology;

/// Cumulative traversal interaction counters across one or more queries.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TraverseStats {
    pub far_evals: usize,
    pub leaf_evals: usize,
}

/// Pluggable multipole-acceptance criterion for a tree type `T` and query type `Q`.
pub trait OpeningRule<T, Q> {
    /// Return `true` when internal node `node_id` can be lumped into a single far-field evaluation.
    fn accept_far(&self, tree: &T, node_id: usize, query: &Q) -> bool;

    /// If `true`, internal nodes whose immediate child is a leaf always descend to evaluate
    /// exact leaves (matches standard spatial BH behavior in `tree_code.hpp`).
    #[inline]
    fn skip_if_child_leaf(&self) -> bool {
        false
    }
}

/// Exact $\varepsilon = 0$ opening rule: never accepts a far cluster, visiting every leaf directly.
#[derive(Clone, Copy, Debug, Default)]
pub struct ExactOpening;

impl<T, Q> OpeningRule<T, Q> for ExactOpening {
    #[inline]
    fn accept_far(&self, _tree: &T, _node_id: usize, _query: &Q) -> bool {
        false
    }
}

/// Standard spatial Barnes-Hut criterion `r_bbox < dc * eps` over `arp::BvhTree`.
#[derive(Clone, Copy, Debug)]
pub struct BhOpening<S: Scalar = f64> {
    pub eps: S,
}

impl<S: Scalar> Default for BhOpening<S> {
    fn default() -> Self {
        Self {
            eps: S::from_f64(0.25),
        }
    }
}

impl<const N: usize, S: Scalar, M: MortonKey> OpeningRule<BvhTree<N, S, M>, Vec3<S>>
    for BhOpening<S>
{
    #[inline]
    fn skip_if_child_leaf(&self) -> bool {
        true
    }

    #[inline]
    fn accept_far(&self, tree: &BvhTree<N, S, M>, node_id: usize, query: &Vec3<S>) -> bool {
        if self.eps <= S::ZERO {
            return false;
        }
        let ext = tree.bvh.internal[node_id];
        let half_diag = S::HALF * (ext.max - ext.min).norm();
        let center = ext.center();
        let dc = (*query - center).norm();
        dc > half_diag && half_diag < dc * self.eps
    }
}

/// Spatial Barnes-Hut criterion testing full box diagonal squared `diag² < eps² * d²`
/// against the box center without skipping leaf parents (matches `dupin_field.hpp` BH walks).
#[derive(Clone, Copy, Debug)]
pub struct BvhDiagOpening<S: Scalar = f64> {
    pub eps: S,
}

impl<S: Scalar> Default for BvhDiagOpening<S> {
    fn default() -> Self {
        Self {
            eps: S::from_f64(0.25),
        }
    }
}

impl<const N: usize, S: Scalar, M: MortonKey> OpeningRule<BvhTree<N, S, M>, Vec3<S>>
    for BvhDiagOpening<S>
{
    #[inline]
    fn accept_far(&self, tree: &BvhTree<N, S, M>, node_id: usize, query: &Vec3<S>) -> bool {
        if self.eps <= S::ZERO {
            return false;
        }
        let ext = tree.bvh.internal[node_id];
        let diag2 = (ext.max - ext.min).norm_sq();
        let center = (ext.min + ext.max) * S::HALF;
        let d2 = (*query - center).norm_sq();
        d2 > S::from_f64(1e-18) && diag2 < self.eps * self.eps * d2
    }
}

/// Spatial Barnes-Hut criterion that rejects any internal node overlapping an excluded AABB
/// (used for Lie-dipole same-strand hop exclusion, matching `dupin_field.hpp:2263-2278`).
#[derive(Clone, Copy, Debug)]
pub struct ExcludeBoxOpening<S: Scalar = f64> {
    pub eps: S,
    pub skip_min: Vec3<S>,
    pub skip_max: Vec3<S>,
}

impl<const N: usize, S: Scalar, M: MortonKey> OpeningRule<BvhTree<N, S, M>, Vec3<S>>
    for ExcludeBoxOpening<S>
{
    #[inline]
    fn skip_if_child_leaf(&self) -> bool {
        true
    }

    #[inline]
    fn accept_far(&self, tree: &BvhTree<N, S, M>, node_id: usize, query: &Vec3<S>) -> bool {
        if self.eps <= S::ZERO {
            return false;
        }
        let ext = tree.bvh.internal[node_id];
        let mut gap2 = S::ZERO;
        for k in 0..3 {
            let g1 = ext.min[k] - self.skip_max[k];
            let g2 = self.skip_min[k] - ext.max[k];
            let g = if g1 > g2 { g1 } else { g2 };
            if g > S::ZERO {
                gap2 += g * g;
            }
        }
        if gap2 <= S::ZERO {
            return false;
        }
        let half_diag = S::HALF * (ext.max - ext.min).norm();
        let center = ext.center();
        let dc = (*query - center).norm();
        dc > half_diag && half_diag < dc * self.eps
    }
}

/// Joint position + direction cone Barnes-Hut criterion over `arp::CovDirTree`.
#[derive(Clone, Copy, Debug)]
pub struct CovDirOpening<S: Scalar = f64> {
    pub box_eps: S,
    pub cone_eps: S,
}

impl<S: Scalar> Default for CovDirOpening<S> {
    fn default() -> Self {
        Self {
            box_eps: S::from_f64(0.35),
            cone_eps: S::from_f64(0.6),
        }
    }
}

impl<const N: usize, S: Scalar> OpeningRule<CovDirTree<N, S>, Vec3<S>> for CovDirOpening<S> {
    #[inline]
    fn accept_far(&self, tree: &CovDirTree<N, S>, node_id: usize, query: &Vec3<S>) -> bool {
        if self.box_eps <= S::ZERO || self.cone_eps <= S::ZERO {
            return false;
        }
        let dc = (*query - tree.mu_c[node_id]).norm();
        let rx = tree.r_x(node_id);
        let rt = tree.cone_radius(node_id);
        dc > rx && rx < self.box_eps * dc && rt < self.cone_eps
    }
}

/// Signed bilinear-form Barnes-Hut contact MAC over `arp::Cov6Tree` (for Lie / Euclidean 6D trees).
#[derive(Clone, Copy, Debug)]
pub struct BilinearContactOpening<S: Scalar = f64> {
    pub eta: [i8; 6],
    pub bh_eps: S,
    pub contact_floor: S,
}

impl<S: Scalar> OpeningRule<Cov6Tree<S>, [S; 6]> for BilinearContactOpening<S> {
    #[inline]
    fn accept_far(&self, tree: &Cov6Tree<S>, node_id: usize, query: &[S; 6]) -> bool {
        let qhat = unit_vec6(*query);
        bilinear_contact_mac(
            qhat,
            self.eta,
            tree.mu[node_id],
            tree.hat_min[node_id],
            tree.hat_max[node_id],
            self.bh_eps,
            self.contact_floor,
        )
    }
}

/// Evaluate a single query `query` against `tree` using explicit-stack Barnes-Hut traversal.
#[allow(clippy::too_many_arguments)]
pub fn eval_query<S, T, Q, Acc, O, FCombine, FFar, FLeaf>(
    tree: &T,
    query: &Q,
    opening: &O,
    zero: Acc,
    mut combine: FCombine,
    mut on_far: FFar,
    mut on_leaf: FLeaf,
) -> (Acc, TraverseStats)
where
    S: Scalar,
    T: RadixTopology<S>,
    O: OpeningRule<T, Q>,
    FCombine: FnMut(Acc, Acc) -> Acc,
    FFar: FnMut(usize, &Q) -> Acc,
    FLeaf: FnMut(usize, usize, &Q) -> Acc,
{
    let mut stats = TraverseStats::default();
    if tree.is_empty() {
        return (zero, stats);
    }

    let indices = tree.indices();
    let internal = tree.internal_nodes();
    if internal.is_empty() {
        let val = on_leaf(0, indices[0], query);
        stats.leaf_evals = 1;
        return (val, stats);
    }

    let skip_leaf_parents = opening.skip_if_child_leaf();
    let mut acc = zero;
    let mut stack = [0usize; 128];
    let mut sp = 1usize;
    stack[0] = 0;

    while sp > 0 {
        sp -= 1;
        let node_id = stack[sp];
        let node = internal[node_id];
        if node.split == UNULL {
            continue;
        }

        let has_leaf = node.left_leaf() || node.right_leaf();
        if !(skip_leaf_parents && has_leaf) && opening.accept_far(tree, node_id, query) {
            let v = on_far(node_id, query);
            acc = combine(acc, v);
            stats.far_evals += 1;
            continue;
        }

        if node.left_leaf() {
            let lid = node.start;
            let v = on_leaf(lid, indices[lid], query);
            acc = combine(acc, v);
            stats.leaf_evals += 1;
        } else if sp < stack.len() {
            stack[sp] = node.split;
            sp += 1;
        }

        if node.right_leaf() {
            let lid = node.end;
            let v = on_leaf(lid, indices[lid], query);
            acc = combine(acc, v);
            stats.leaf_evals += 1;
        } else if sp < stack.len() {
            stack[sp] = node.split + 1;
            sp += 1;
        }
    }

    (acc, stats)
}

/// Evaluate a slice of queries against `tree`, returning accumulated values and total stats.
#[allow(clippy::too_many_arguments)]
pub fn eval_batch<S, T, Q, Acc, O, FZero, FCombine, FFar, FLeaf>(
    tree: &T,
    queries: &[Q],
    opening: &O,
    mut zero_fn: FZero,
    mut combine: FCombine,
    mut on_far: FFar,
    mut on_leaf: FLeaf,
) -> (Vec<Acc>, TraverseStats)
where
    S: Scalar,
    T: RadixTopology<S>,
    O: OpeningRule<T, Q>,
    FZero: FnMut() -> Acc,
    FCombine: FnMut(Acc, Acc) -> Acc,
    FFar: FnMut(usize, usize, &Q) -> Acc,
    FLeaf: FnMut(usize, usize, usize, &Q) -> Acc,
{
    let mut out = Vec::with_capacity(queries.len());
    let mut totals = TraverseStats::default();
    for (qi, q) in queries.iter().enumerate() {
        let (acc, st) = eval_query(
            tree,
            q,
            opening,
            zero_fn(),
            &mut combine,
            |nid, qref| on_far(qi, nid, qref),
            |lid, orig, qref| on_leaf(qi, lid, orig, qref),
        );
        out.push(acc);
        totals.far_evals += st.far_evals;
        totals.leaf_evals += st.leaf_evals;
    }
    (out, totals)
}

/// Exact $\varepsilon = 0$ brute-force oracle evaluating every sorted leaf in `tree` directly.
pub fn eval_batch_exact<S, T, Q, Acc, FZero, FCombine, FLeaf>(
    tree: &T,
    queries: &[Q],
    mut zero_fn: FZero,
    mut combine: FCombine,
    mut on_leaf: FLeaf,
) -> Vec<Acc>
where
    S: Scalar,
    T: RadixTopology<S>,
    FZero: FnMut() -> Acc,
    FCombine: FnMut(Acc, Acc) -> Acc,
    FLeaf: FnMut(usize, usize, usize, &Q) -> Acc,
{
    let indices = tree.indices();
    let mut out = Vec::with_capacity(queries.len());
    for (qi, q) in queries.iter().enumerate() {
        let mut acc = zero_fn();
        for (lid, &orig) in indices.iter().enumerate() {
            let v = on_leaf(qi, lid, orig, q);
            acc = combine(acc, v);
        }
        out.push(acc);
    }
    out
}

/// Small marker helper for attaching `S` to generic opening policies.
#[derive(Clone, Copy, Debug, Default)]
pub struct ScalarHint<S: Scalar>(PhantomData<S>);
