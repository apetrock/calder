//! Chandrasekaran–Gu–Pals $O(N r^2)$ ULV direct solver for [`HssMatrix`].

use crate::hss::dense::{lq_factor, ql_factor, solve_lower_tri, DenseMat, LuFactor};
use crate::hss::matrix::HssMatrix;
use crate::hss::tree::HssTree;

#[derive(Clone, Debug, Default)]
struct HssUlvNode {
    m: usize,
    p: usize,
    r: usize,
    rr: usize,
    q_mat: DenseMat,
    p_mat: DenseMat,
    l11: DenseMat,
    d21: DenseMat,
    v1: DenseMat,
    u1_b12: DenseMat,
    u2_b21: DenseMat,
    w1: DenseMat,
    w2: DenseMat,
    k1: usize,
    k2: usize,
}

/// Precomputed $O(N r^2)$ ULV factorization of an [`HssMatrix`] supporting $O(N r)$ direct solves.
#[derive(Clone, Debug, Default)]
pub struct HssUlvFactor {
    tree: HssTree,
    nodes: Vec<HssUlvNode>,
    root_lu: LuFactor,
}

impl HssUlvFactor {
    /// Factor an [`HssMatrix`] bottom-up in $O(N r^2)$ operations.
    pub fn factor(hss: &HssMatrix) -> Self {
        let tree = hss.tree.clone();
        let num_nodes = tree.node_count();
        let mut ulv_nodes = vec![HssUlvNode::default(); num_nodes];

        if tree.is_empty() || num_nodes == 0 {
            return Self {
                tree,
                nodes: ulv_nodes,
                root_lu: LuFactor::default(),
            };
        }

        let mut d_rem: Vec<DenseMat> = vec![DenseMat::default(); num_nodes];
        let mut u_rem: Vec<DenseMat> = vec![DenseMat::default(); num_nodes];
        let mut v_rem: Vec<DenseMat> = vec![DenseMat::default(); num_nodes];

        for nid in 0..num_nodes {
            let hd = &hss.data[nid];
            let (d_loc, u_loc, v_loc) = if tree.is_leaf(nid) {
                (hd.d.clone(), hd.u.clone(), hd.v.clone())
            } else {
                let c1 = tree.nodes[nid].left.unwrap();
                let c2 = tree.nodes[nid].right.unwrap();
                let k1 = d_rem[c1].rows;
                let k2 = d_rem[c2].rows;

                let u1_b12 = u_rem[c1].gemm(&hd.b12);
                let u2_b21 = u_rem[c2].gemm(&hd.b21);
                let off12 = u1_b12.gemm_a_bt(&v_rem[c2]);
                let off21 = u2_b21.gemm_a_bt(&v_rem[c1]);
                let d_merged = DenseMat::block_2x2(&d_rem[c1], &off12, &off21, &d_rem[c2]);

                ulv_nodes[nid].u1_b12 = u1_b12;
                ulv_nodes[nid].u2_b21 = u2_b21;
                ulv_nodes[nid].w1 = hd.w1.clone();
                ulv_nodes[nid].w2 = hd.w2.clone();
                ulv_nodes[nid].k1 = k1;
                ulv_nodes[nid].k2 = k2;

                if nid == tree.root {
                    let root_lu = LuFactor::factor(&d_merged);
                    ulv_nodes[nid].m = d_merged.rows;
                    ulv_nodes[nid].r = d_merged.rows;
                    return Self {
                        tree,
                        nodes: ulv_nodes,
                        root_lu,
                    };
                }

                let u_top = u_rem[c1].gemm(&hd.r1);
                let u_bot = u_rem[c2].gemm(&hd.r2);
                let u_merged = DenseMat::vstack(&[&u_top, &u_bot]);

                let v_top = v_rem[c1].gemm(&hd.w1);
                let v_bot = v_rem[c2].gemm(&hd.w2);
                let v_merged = DenseMat::vstack(&[&v_top, &v_bot]);

                d_rem[c1] = DenseMat::default();
                d_rem[c2] = DenseMat::default();
                u_rem[c1] = DenseMat::default();
                u_rem[c2] = DenseMat::default();
                v_rem[c1] = DenseMat::default();
                v_rem[c2] = DenseMat::default();

                (d_merged, u_merged, v_merged)
            };

            if nid == tree.root {
                let root_lu = LuFactor::factor(&d_loc);
                ulv_nodes[nid].m = d_loc.rows;
                ulv_nodes[nid].r = d_loc.rows;
                return Self {
                    tree,
                    nodes: ulv_nodes,
                    root_lu,
                };
            }

            let m = d_loc.rows;
            let rc = u_loc.cols;
            if m > rc {
                let p = m - rc;
                let (q_mat, u_tilde) = ql_factor(&u_loc);
                let d_hat = q_mat.gemm_at_b(&d_loc);
                let d_hat1 = d_hat.row_slice(0, p);
                let d_hat2 = d_hat.row_slice(p, m);
                let (p_mat, l11) = lq_factor(&d_hat1);

                let d_hat2_p = d_hat2.gemm(&p_mat);
                let d21 = d_hat2_p.col_slice(0, p);
                let d22 = d_hat2_p.col_slice(p, m);

                let p_t_v = p_mat.gemm_at_b(&v_loc);
                let v1 = p_t_v.row_slice(0, p);
                let v2 = p_t_v.row_slice(p, m);

                ulv_nodes[nid].m = m;
                ulv_nodes[nid].p = p;
                ulv_nodes[nid].r = rc;
                ulv_nodes[nid].rr = v_loc.cols;
                ulv_nodes[nid].q_mat = q_mat;
                ulv_nodes[nid].p_mat = p_mat;
                ulv_nodes[nid].l11 = l11;
                ulv_nodes[nid].d21 = d21;
                ulv_nodes[nid].v1 = v1;

                d_rem[nid] = d22;
                u_rem[nid] = u_tilde;
                v_rem[nid] = v2;
            } else {
                ulv_nodes[nid].m = m;
                ulv_nodes[nid].p = 0;
                ulv_nodes[nid].r = m;
                ulv_nodes[nid].rr = v_loc.cols;

                d_rem[nid] = d_loc;
                u_rem[nid] = u_loc;
                v_rem[nid] = v_loc;
            }
        }

        unreachable!("root node must exist in non-empty HssTree");
    }

    /// Solve `A_hss * x = b` in $O(N r)$ operations for a vector `b` in user index order.
    pub fn solve(&self, b_orig: &[f64]) -> Vec<f64> {
        let n = self.tree.len();
        assert_eq!(b_orig.len(), n, "HssUlvFactor::solve length mismatch");
        if n == 0 {
            return Vec::new();
        }
        let num_nodes = self.tree.node_count();
        let b_perm = self.tree.permute_in(b_orig);

        let mut b_tilde: Vec<Vec<f64>> = vec![Vec::new(); num_nodes];
        let mut g_elim: Vec<Vec<f64>> = vec![Vec::new(); num_nodes];
        let mut z1: Vec<Vec<f64>> = vec![Vec::new(); num_nodes];
        let mut b_root = Vec::new();

        // Upward elimination sweep (postorder)
        for nid in 0..num_nodes {
            let un = &self.nodes[nid];
            let (b_loc, g_child) = if self.tree.is_leaf(nid) {
                let r = &self.tree.nodes[nid].range;
                (b_perm[r.clone()].to_vec(), vec![0.0; un.rr])
            } else {
                let c1 = self.tree.nodes[nid].left.unwrap();
                let c2 = self.tree.nodes[nid].right.unwrap();
                let corr1 = un.u1_b12.matvec(&g_elim[c2]);
                let corr2 = un.u2_b21.matvec(&g_elim[c1]);

                let mut b_loc = Vec::with_capacity(un.k1 + un.k2);
                for (a, c) in b_tilde[c1].iter().zip(corr1.iter()) {
                    b_loc.push(a - c);
                }
                for (a, c) in b_tilde[c2].iter().zip(corr2.iter()) {
                    b_loc.push(a - c);
                }

                let g_child = if nid != self.tree.root {
                    let p1 = un.w1.matvec_t(&g_elim[c1]);
                    let p2 = un.w2.matvec_t(&g_elim[c2]);
                    p1.iter().zip(p2.iter()).map(|(&a, &b)| a + b).collect()
                } else {
                    Vec::new()
                };
                (b_loc, g_child)
            };

            if nid == self.tree.root {
                b_root = b_loc;
                break;
            }

            if un.p > 0 {
                let b_hat = un.q_mat.matvec_t(&b_loc);
                let b_hat1 = &b_hat[..un.p];
                let b_hat2 = &b_hat[un.p..];
                let z1_loc = solve_lower_tri(&un.l11, b_hat1);
                let d21_z1 = un.d21.matvec(&z1_loc);
                b_tilde[nid] = b_hat2
                    .iter()
                    .zip(d21_z1.iter())
                    .map(|(&bh, &dz)| bh - dz)
                    .collect();

                let v1_z1 = un.v1.matvec_t(&z1_loc);
                g_elim[nid] = g_child.iter().zip(v1_z1.iter()).map(|(&a, &b)| a + b).collect();
                z1[nid] = z1_loc;
            } else {
                b_tilde[nid] = b_loc;
                g_elim[nid] = g_child;
            }
        }

        // Root solve + downward back-substitution sweep (preorder)
        let x_root = self.root_lu.solve(&b_root);
        let mut z2: Vec<Vec<f64>> = vec![Vec::new(); num_nodes];
        let mut x_perm = vec![0.0; n];

        for nid in self.tree.preorder() {
            let un = &self.nodes[nid];
            let x_loc = if nid == self.tree.root {
                x_root.clone()
            } else if un.p > 0 {
                let mut z = Vec::with_capacity(un.p + un.r);
                z.extend_from_slice(&z1[nid]);
                z.extend_from_slice(&z2[nid]);
                un.p_mat.matvec(&z)
            } else {
                z2[nid].clone()
            };

            if self.tree.is_leaf(nid) {
                let r = &self.tree.nodes[nid].range;
                x_perm[r.clone()].copy_from_slice(&x_loc);
            } else {
                let c1 = self.tree.nodes[nid].left.unwrap();
                let c2 = self.tree.nodes[nid].right.unwrap();
                z2[c1] = x_loc[..un.k1].to_vec();
                z2[c2] = x_loc[un.k1..un.k1 + un.k2].to_vec();
            }
        }

        self.tree.unpermute_out(&x_perm)
    }

    /// Solve multiple right-hand sides reusing a single ULV factorization.
    pub fn solve_multi(&self, rhs_cols: &[Vec<f64>]) -> Vec<Vec<f64>> {
        rhs_cols.iter().map(|b| self.solve(b)).collect()
    }
}
