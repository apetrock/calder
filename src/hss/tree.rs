//! Coarsened binary cluster tree (`HssTree`) derived from any `calder::RadixTopology`.

use std::ops::Range;

use arp::{RadixTreeNode, Scalar, UNULL};

use crate::topology::RadixTopology;

/// Single cluster node in an [`HssTree`] (covering contiguous permuted range `range`).
#[derive(Clone, Debug)]
pub struct HssNode {
    pub range: Range<usize>,
    pub left: Option<usize>,
    pub right: Option<usize>,
    pub parent: Option<usize>,
}

impl HssNode {
    #[inline]
    pub fn is_leaf(&self) -> bool {
        self.left.is_none() && self.right.is_none()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.range.end - self.range.start
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.range.is_empty()
    }
}

/// Postorder binary cluster tree bridging `arp` Morton radix topologies and HSS matrices.
#[derive(Clone, Debug, Default)]
pub struct HssTree {
    /// Postorder node list (`root == nodes.len() - 1` when non-empty).
    pub nodes: Vec<HssNode>,
    /// Permutation from tree order to original user index (`orig = perm[tree_idx]`).
    pub perm: Vec<usize>,
    /// Inverse permutation (`tree_idx = inv_perm[orig]`).
    pub inv_perm: Vec<usize>,
    /// Root node index in `nodes` (`nodes.len().saturating_sub(1)`).
    pub root: usize,
}

impl HssTree {
    /// Coarsen a `calder::RadixTopology` into an HSS cluster tree where every leaf
    /// contains at most `leaf_size` items (preserving exact Karras Morton ordering).
    pub fn from_topology<S: Scalar, T: RadixTopology<S>>(topo: &T, leaf_size: usize) -> Self {
        let perm = topo.indices().to_vec();
        let n = perm.len();
        let mut inv_perm = vec![0usize; n];
        for (tree_i, &orig_i) in perm.iter().enumerate() {
            inv_perm[orig_i] = tree_i;
        }
        if n == 0 {
            return Self {
                nodes: Vec::new(),
                perm,
                inv_perm,
                root: 0,
            };
        }

        let max_leaf = leaf_size.max(1);
        let internal = topo.internal_nodes();
        let mut nodes = Vec::new();

        if n <= max_leaf || internal.is_empty() || internal[0].split == UNULL {
            nodes.push(HssNode {
                range: 0..n,
                left: None,
                right: None,
                parent: None,
            });
            return Self {
                nodes,
                perm,
                inv_perm,
                root: 0,
            };
        }

        fn emit_subtree(
            internal: &[RadixTreeNode],
            nid: usize,
            max_leaf: usize,
            nodes: &mut Vec<HssNode>,
        ) -> usize {
            let rn = internal[nid];
            let range = rn.start..(rn.end + 1);
            let count = range.end - range.start;
            if count <= max_leaf || rn.split == UNULL {
                let id = nodes.len();
                nodes.push(HssNode {
                    range,
                    left: None,
                    right: None,
                    parent: None,
                });
                return id;
            }

            let left_id = if rn.left_leaf() {
                let id = nodes.len();
                nodes.push(HssNode {
                    range: rn.start..(rn.start + 1),
                    left: None,
                    right: None,
                    parent: None,
                });
                id
            } else {
                emit_subtree(internal, rn.split, max_leaf, nodes)
            };

            let right_id = if rn.right_leaf() {
                let id = nodes.len();
                nodes.push(HssNode {
                    range: rn.end..(rn.end + 1),
                    left: None,
                    right: None,
                    parent: None,
                });
                id
            } else {
                emit_subtree(internal, rn.split + 1, max_leaf, nodes)
            };

            let parent_id = nodes.len();
            nodes.push(HssNode {
                range,
                left: Some(left_id),
                right: Some(right_id),
                parent: None,
            });
            nodes[left_id].parent = Some(parent_id);
            nodes[right_id].parent = Some(parent_id);
            parent_id
        }

        let root = emit_subtree(internal, 0, max_leaf, &mut nodes);
        Self {
            nodes,
            perm,
            inv_perm,
            root,
        }
    }

    /// Balanced binary cluster tree over identity permutation `0..n` with leaf cap `leaf_size`.
    pub fn balanced(n: usize, leaf_size: usize) -> Self {
        Self::balanced_with_perm((0..n).collect(), leaf_size)
    }

    /// Balanced binary cluster tree (depth O(log N)) preserving the supplied permutation `perm`
    /// (e.g. a Morton/BVH ordering) with leaf sizes bounded by `leaf_size`.
    pub fn balanced_with_perm(perm: Vec<usize>, leaf_size: usize) -> Self {
        let n = perm.len();
        let mut inv_perm = vec![0usize; n];
        for (tree_i, &orig_i) in perm.iter().enumerate() {
            inv_perm[orig_i] = tree_i;
        }
        if n == 0 {
            return Self {
                nodes: Vec::new(),
                perm,
                inv_perm,
                root: 0,
            };
        }
        let max_leaf = leaf_size.max(1);
        let mut nodes = Vec::new();

        fn build_range(
            range: Range<usize>,
            max_leaf: usize,
            nodes: &mut Vec<HssNode>,
        ) -> usize {
            let count = range.end - range.start;
            if count <= max_leaf || count <= 1 {
                let id = nodes.len();
                nodes.push(HssNode {
                    range,
                    left: None,
                    right: None,
                    parent: None,
                });
                return id;
            }
            let mid = range.start + count / 2;
            let left_id = build_range(range.start..mid, max_leaf, nodes);
            let right_id = build_range(mid..range.end, max_leaf, nodes);
            let parent_id = nodes.len();
            nodes.push(HssNode {
                range,
                left: Some(left_id),
                right: Some(right_id),
                parent: None,
            });
            nodes[left_id].parent = Some(parent_id);
            nodes[right_id].parent = Some(parent_id);
            parent_id
        }

        let root = build_range(0..n, max_leaf, &mut nodes);
        Self {
            nodes,
            perm,
            inv_perm,
            root,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.perm.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.perm.is_empty()
    }

    #[inline]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    pub fn is_leaf(&self, nid: usize) -> bool {
        self.nodes[nid].is_leaf()
    }

    /// Root-to-leaf (parents-before-children) traversal order.
    pub fn preorder(&self) -> Vec<usize> {
        if self.nodes.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(self.nodes.len());
        let mut stack = vec![self.root];
        while let Some(nid) = stack.pop() {
            out.push(nid);
            let node = &self.nodes[nid];
            if let Some(r) = node.right {
                stack.push(r);
            }
            if let Some(l) = node.left {
                stack.push(l);
            }
        }
        out
    }

    /// Reorder a vector from user order into tree leaf order.
    pub fn permute_in(&self, x_orig: &[f64]) -> Vec<f64> {
        assert_eq!(x_orig.len(), self.len(), "permute_in length mismatch");
        self.perm.iter().map(|&orig| x_orig[orig]).collect()
    }

    /// Scatter a vector from tree leaf order back into user order.
    pub fn unpermute_out(&self, y_perm: &[f64]) -> Vec<f64> {
        assert_eq!(y_perm.len(), self.len(), "unpermute_out length mismatch");
        let mut y_orig = vec![0.0; self.len()];
        for (tree_i, &orig) in self.perm.iter().enumerate() {
            y_orig[orig] = y_perm[tree_i];
        }
        y_orig
    }
}
