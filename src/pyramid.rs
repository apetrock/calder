//! Bottom-up monoid pyramids computed in a single $O(N)$ reverse-BFS sweep.
//!
//! Every `PyramidOp` is a pure associative monoid `(zero, from_leaf, combine)` over flat `Copy`
//! node values, matching Karras/WGSL bottom-up reduction passes directly.

use std::marker::PhantomData;

use arp::{Scalar, Vec3, UNULL};

use crate::topology::RadixTopology;

/// Pure associative monoid mapping per-leaf values into hierarchical internal node moments.
pub trait PyramidOp {
    type Leaf;
    type Node: Copy;

    fn zero() -> Self::Node;
    fn from_leaf(leaf: &Self::Leaf) -> Self::Node;
    fn combine(a: Self::Node, b: Self::Node) -> Self::Node;
}

/// Contiguous leaf and internal-node arrays for one monoid reduction over a [`RadixTopology`].
#[derive(Clone, Debug, Default)]
pub struct Pyramid<Leaf, Node> {
    pub leaf: Vec<Leaf>,
    pub node: Vec<Node>,
}

impl<Leaf, Node: Copy> Pyramid<Leaf, Node> {
    /// Permute `orig_data` into sorted tree leaf order (`topo.indices()`) and reduce bottom-up.
    pub fn build_from_orig<S: Scalar, T: RadixTopology<S>, Op: PyramidOp<Leaf = Leaf, Node = Node>>(
        topo: &T,
        orig_data: &[Leaf],
    ) -> Self
    where
        Leaf: Clone,
    {
        let idx = topo.indices();
        assert_eq!(
            orig_data.len(),
            idx.len(),
            "Pyramid orig_data len ({}) must match leaf_count ({})",
            orig_data.len(),
            idx.len()
        );
        let sorted: Vec<Leaf> = idx.iter().map(|&orig| orig_data[orig].clone()).collect();
        Self::build_permuted::<S, T, Op>(topo, sorted)
    }

    /// Reduce already tree-ordered `sorted_leaf_data` bottom-up in a single $O(N)$ reverse-BFS sweep.
    pub fn build_permuted<S: Scalar, T: RadixTopology<S>, Op: PyramidOp<Leaf = Leaf, Node = Node>>(
        topo: &T,
        sorted_leaf_data: Vec<Leaf>,
    ) -> Self {
        let n = topo.leaf_count();
        assert_eq!(
            sorted_leaf_data.len(),
            n,
            "sorted_leaf_data len ({}) must match leaf_count ({n})",
            sorted_leaf_data.len()
        );
        let internal = topo.internal_nodes();
        if n <= 1 || internal.is_empty() {
            return Self {
                leaf: sorted_leaf_data,
                node: Vec::new(),
            };
        }

        let bfs = topo.bfs_order();
        let mut nodes = vec![Op::zero(); internal.len()];
        for &uid in bfs.iter().rev() {
            let rn = internal[uid];
            if rn.split == UNULL {
                continue;
            }
            let left = if rn.left_leaf() {
                Op::from_leaf(&sorted_leaf_data[rn.start])
            } else {
                nodes[rn.split]
            };
            let right = if rn.right_leaf() {
                Op::from_leaf(&sorted_leaf_data[rn.end])
            } else {
                nodes[rn.split + 1]
            };
            nodes[uid] = Op::combine(left, right);
        }

        Self {
            leaf: sorted_leaf_data,
            node: nodes,
        }
    }

    #[inline]
    pub fn leaf_val(&self, leaf_id: usize) -> &Leaf {
        &self.leaf[leaf_id]
    }

    #[inline]
    pub fn node_val(&self, internal_id: usize) -> Node {
        self.node[internal_id]
    }
}

/// Scalar sum monoid (`S`).
#[derive(Clone, Copy, Debug, Default)]
pub struct SumScalar<S: Scalar>(PhantomData<S>);

impl<S: Scalar> PyramidOp for SumScalar<S> {
    type Leaf = S;
    type Node = S;

    #[inline]
    fn zero() -> S {
        S::ZERO
    }
    #[inline]
    fn from_leaf(leaf: &S) -> S {
        *leaf
    }
    #[inline]
    fn combine(a: S, b: S) -> S {
        a + b
    }
}

/// Vector sum monoid (`Vec3<S>`).
#[derive(Clone, Copy, Debug, Default)]
pub struct SumVec3<S: Scalar>(PhantomData<S>);

impl<S: Scalar> PyramidOp for SumVec3<S> {
    type Leaf = Vec3<S>;
    type Node = Vec3<S>;

    #[inline]
    fn zero() -> Vec3<S> {
        Vec3::ZERO
    }
    #[inline]
    fn from_leaf(leaf: &Vec3<S>) -> Vec3<S> {
        *leaf
    }
    #[inline]
    fn combine(a: Vec3<S>, b: Vec3<S>) -> Vec3<S> {
        a + b
    }
}

/// 3x3 matrix sum monoid (`[[S; 3]; 3]`).
#[derive(Clone, Copy, Debug, Default)]
pub struct SumMat3<S: Scalar>(PhantomData<S>);

impl<S: Scalar> PyramidOp for SumMat3<S> {
    type Leaf = [[S; 3]; 3];
    type Node = [[S; 3]; 3];

    #[inline]
    fn zero() -> Self::Node {
        [[S::ZERO; 3]; 3]
    }
    #[inline]
    fn from_leaf(leaf: &Self::Leaf) -> Self::Node {
        *leaf
    }
    #[inline]
    fn combine(a: Self::Node, b: Self::Node) -> Self::Node {
        let mut out = [[S::ZERO; 3]; 3];
        for r in 0..3 {
            for c in 0..3 {
                out[r][c] = a[r][c] + b[r][c];
            }
        }
        out
    }
}

/// Monopole `(mass, mass * pos)` moment for mass-weighted center-of-mass evaluation.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ComMoment<S: Scalar = f64> {
    pub mass: S,
    pub weighted_pos: Vec3<S>,
}

impl<S: Scalar> ComMoment<S> {
    #[inline]
    pub fn com(self) -> Vec3<S> {
        if self.mass > S::EPS * S::TINY {
            self.weighted_pos / self.mass
        } else {
            Vec3::ZERO
        }
    }
}

/// Mass-weighted center-of-mass monoid from `(mass_i, pos_i)` leaves.
#[derive(Clone, Copy, Debug, Default)]
pub struct ComOp<S: Scalar>(PhantomData<S>);

impl<S: Scalar> PyramidOp for ComOp<S> {
    type Leaf = (S, Vec3<S>);
    type Node = ComMoment<S>;

    #[inline]
    fn zero() -> ComMoment<S> {
        ComMoment {
            mass: S::ZERO,
            weighted_pos: Vec3::ZERO,
        }
    }
    #[inline]
    fn from_leaf(leaf: &(S, Vec3<S>)) -> ComMoment<S> {
        ComMoment {
            mass: leaf.0,
            weighted_pos: leaf.1 * leaf.0,
        }
    }
    #[inline]
    fn combine(a: ComMoment<S>, b: ComMoment<S>) -> ComMoment<S> {
        ComMoment {
            mass: a.mass + b.mass,
            weighted_pos: a.weighted_pos + b.weighted_pos,
        }
    }
}

/// Second-moment outer-product monoid `sum_i v_i * v_i^T` for direction/frame tensors.
#[derive(Clone, Copy, Debug, Default)]
pub struct OuterFrameOp<S: Scalar>(PhantomData<S>);

impl<S: Scalar> PyramidOp for OuterFrameOp<S> {
    type Leaf = Vec3<S>;
    type Node = [[S; 3]; 3];

    #[inline]
    fn zero() -> [[S; 3]; 3] {
        [[S::ZERO; 3]; 3]
    }
    #[inline]
    fn from_leaf(v: &Vec3<S>) -> [[S; 3]; 3] {
        [
            [v[0] * v[0], v[0] * v[1], v[0] * v[2]],
            [v[1] * v[0], v[1] * v[1], v[1] * v[2]],
            [v[2] * v[0], v[2] * v[1], v[2] * v[2]],
        ]
    }
    #[inline]
    fn combine(a: [[S; 3]; 3], b: [[S; 3]; 3]) -> [[S; 3]; 3] {
        SumMat3::<S>::combine(a, b)
    }
}
