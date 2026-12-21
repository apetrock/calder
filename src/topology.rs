//! Unified flat radix-tree topology trait bridging all `arp` trees (`BvhTree`, `CovDirTree`, `Cov6Tree`).

use std::borrow::Cow;
use std::marker::PhantomData;

use arp::{BvhTree, Cov6Tree, CovDirTree, MortonKey, RadixTreeNode, Scalar, UNULL};

/// Compute root-to-leaf BFS order of internal node IDs in $O(N)$ time.
///
/// Reversing this slice yields a topological bottom-up (children-before-parent) schedule
/// with zero `depth < 64` cap, matching GPU reverse-level reductions.
pub fn compute_bfs_order(internal: &[RadixTreeNode]) -> Vec<usize> {
    if internal.is_empty() {
        return Vec::new();
    }
    let mut order = Vec::with_capacity(internal.len());
    let mut cursor = 0usize;
    order.push(0usize);
    while cursor < order.len() {
        let uid = order[cursor];
        cursor += 1;
        let node = internal[uid];
        if node.split == UNULL {
            continue;
        }
        if !node.left_leaf() {
            order.push(node.split);
        }
        if !node.right_leaf() {
            order.push(node.split + 1);
        }
    }
    order
}

/// Read-only flat POD topology interface over any binary radix tree in `arp`.
pub trait RadixTopology<S: Scalar> {
    fn indices(&self) -> &[usize];
    fn internal_nodes(&self) -> &[RadixTreeNode];
    fn leaf_nodes(&self) -> &[RadixTreeNode];
    fn bfs_order(&self) -> Cow<'_, [usize]>;

    #[inline]
    fn leaf_count(&self) -> usize {
        self.indices().len()
    }

    #[inline]
    fn internal_count(&self) -> usize {
        self.internal_nodes().len()
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.indices().is_empty()
    }
}

impl<const N: usize, S: Scalar, M: MortonKey> RadixTopology<S> for BvhTree<N, S, M> {
    #[inline]
    fn indices(&self) -> &[usize] {
        &self.indices
    }

    #[inline]
    fn internal_nodes(&self) -> &[RadixTreeNode] {
        &self.internal_nodes
    }

    #[inline]
    fn leaf_nodes(&self) -> &[RadixTreeNode] {
        &self.leaf_nodes
    }

    fn bfs_order(&self) -> Cow<'_, [usize]> {
        Cow::Owned(compute_bfs_order(&self.internal_nodes))
    }
}

impl<const N: usize, S: Scalar> RadixTopology<S> for CovDirTree<N, S> {
    #[inline]
    fn indices(&self) -> &[usize] {
        &self.indices
    }

    #[inline]
    fn internal_nodes(&self) -> &[RadixTreeNode] {
        &self.internal_nodes
    }

    #[inline]
    fn leaf_nodes(&self) -> &[RadixTreeNode] {
        &self.leaf_nodes
    }

    #[inline]
    fn bfs_order(&self) -> Cow<'_, [usize]> {
        Cow::Borrowed(&self.bfs_order)
    }
}

impl<S: Scalar> RadixTopology<S> for Cov6Tree<S> {
    #[inline]
    fn indices(&self) -> &[usize] {
        &self.indices
    }

    #[inline]
    fn internal_nodes(&self) -> &[RadixTreeNode] {
        &self.internal_nodes
    }

    #[inline]
    fn leaf_nodes(&self) -> &[RadixTreeNode] {
        &self.leaf_nodes
    }

    #[inline]
    fn bfs_order(&self) -> Cow<'_, [usize]> {
        Cow::Borrowed(&self.bfs_order)
    }
}

/// Zero-copy wrapper binding a scalar marker `S` when generic inference needs a hint.
#[derive(Clone, Copy, Debug)]
pub struct TopologyRef<'a, T, S: Scalar> {
    pub inner: &'a T,
    _marker: PhantomData<S>,
}

impl<'a, T, S: Scalar> TopologyRef<'a, T, S> {
    pub fn new(inner: &'a T) -> Self {
        Self {
            inner,
            _marker: PhantomData,
        }
    }
}
