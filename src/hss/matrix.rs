//! Hierarchically Semi-Separable (`HssMatrix`) representation:
//! - Exact bottom-up off-diagonal compression (`from_dense`, `from_kernel`)
//! - Matrix-free $O(N r^2)$ randomized Interpolative Decomposition (`from_matvec_randomized`)
//! - Two-pass $O(N r)$ `matvec` and `matvec_transpose`.

use crate::hss::dense::{compress_col_space, id_rows, DenseMat};
use crate::hss::tree::HssTree;

/// Configuration parameters for constructing an [`HssMatrix`].
#[derive(Clone, Copy, Debug)]
pub struct HssConfig {
    pub tol: f64,
    pub max_rank: usize,
    pub leaf_size: usize,
}

impl Default for HssConfig {
    fn default() -> Self {
        Self {
            tol: 1e-6,
            max_rank: 32,
            leaf_size: 24,
        }
    }
}

/// Per-node HSS generator matrices (`D, U, V` at leaves; `B12, B21, R1, R2, W1, W2` at internal nodes).
#[derive(Clone, Debug, Default)]
pub struct HssNodeData {
    // Leaf matrices
    pub d: DenseMat,
    pub u: DenseMat,
    pub v: DenseMat,
    // Internal node matrices
    pub b12: DenseMat,
    pub b21: DenseMat,
    pub r1: DenseMat,
    pub r2: DenseMat,
    pub w1: DenseMat,
    pub w2: DenseMat,
}

/// Hierarchically Semi-Separable matrix over an [`HssTree`].
#[derive(Clone, Debug, Default)]
pub struct HssMatrix {
    pub tree: HssTree,
    pub data: Vec<HssNodeData>,
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64_unit(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) / ((1u64 << 53) as f64)
    }

    fn next_normal(&mut self) -> f64 {
        let u1 = self.next_f64_unit().max(1e-12);
        let u2 = self.next_f64_unit();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

fn extract_rows(m: &DenseMat, rows: &[usize]) -> DenseMat {
    let mut out = DenseMat::zeros(rows.len(), m.cols);
    for (dst_r, &src_r) in rows.iter().enumerate() {
        let src = &m.data[src_r * m.cols..(src_r + 1) * m.cols];
        out.data[dst_r * m.cols..(dst_r + 1) * m.cols].copy_from_slice(src);
    }
    out
}

impl HssMatrix {
    /// Compress a dense `N × N` matrix (given in user index order) into HSS form.
    pub fn from_dense(tree: HssTree, a_orig: &DenseMat, tol: f64, max_rank: usize) -> Self {
        let n = tree.len();
        assert_eq!(a_orig.rows, n, "HssMatrix::from_dense row mismatch");
        assert_eq!(a_orig.cols, n, "HssMatrix::from_dense col mismatch");
        let num_nodes = tree.node_count();
        let mut data = vec![HssNodeData::default(); num_nodes];

        if n == 0 || num_nodes == 0 {
            return Self { tree, data };
        }

        // Permute A into S = P^T A P in contiguous tree leaf order.
        let mut s = DenseMat::zeros(n, n);
        for ti in 0..n {
            let oi = tree.perm[ti];
            for tj in 0..n {
                s.set(ti, tj, a_orig.get(oi, tree.perm[tj]));
            }
        }

        if num_nodes == 1 {
            data[0].d = s;
            data[0].u = DenseMat::zeros(n, 0);
            data[0].v = DenseMat::zeros(n, 0);
            return Self { tree, data };
        }

        let leaves: Vec<usize> = (0..num_nodes).filter(|&nid| tree.is_leaf(nid)).collect();
        let mut active: Vec<usize> = leaves.clone();
        let mut blocks: Vec<Vec<Option<DenseMat>>> = vec![vec![None; num_nodes]; num_nodes];

        for &i in &leaves {
            let ri = &tree.nodes[i].range;
            data[i].d = s.submatrix(ri.start, ri.end, ri.start, ri.end);
            for &j in &leaves {
                if i == j {
                    continue;
                }
                let rj = &tree.nodes[j].range;
                blocks[i][j] = Some(s.submatrix(ri.start, ri.end, rj.start, rj.end));
            }
        }

        // Pass 1: compress leaf row and column bases U_i and V_i.
        for &i in &leaves {
            let row_refs: Vec<&DenseMat> = leaves
                .iter()
                .filter(|&&j| j != i)
                .map(|&j| blocks[i][j].as_ref().unwrap())
                .collect();
            let h_row = DenseMat::hstack(&row_refs);
            let (u_i, _) = compress_col_space(&h_row, tol, max_rank);
            for &j in &leaves {
                if j == i {
                    continue;
                }
                let blk = blocks[i][j].take().unwrap();
                blocks[i][j] = Some(u_i.gemm_at_b(&blk));
            }
            data[i].u = u_i;

            let col_t_mats: Vec<DenseMat> = leaves
                .iter()
                .filter(|&&j| j != i)
                .map(|&j| blocks[j][i].as_ref().unwrap().transpose())
                .collect();
            let col_refs: Vec<&DenseMat> = col_t_mats.iter().collect();
            let h_col = DenseMat::hstack(&col_refs);
            let (v_i, _) = compress_col_space(&h_col, tol, max_rank);
            for &j in &leaves {
                if j == i {
                    continue;
                }
                let blk = blocks[j][i].take().unwrap();
                blocks[j][i] = Some(blk.gemm(&v_i));
            }
            data[i].v = v_i;
        }

        // Pass 2: bottom-up postorder merge of internal nodes.
        for nid in 0..num_nodes {
            if tree.is_leaf(nid) {
                continue;
            }
            let c1 = tree.nodes[nid].left.unwrap();
            let c2 = tree.nodes[nid].right.unwrap();

            data[nid].b12 = blocks[c1][c2].take().unwrap();
            data[nid].b21 = blocks[c2][c1].take().unwrap();

            if nid != tree.root {
                let others: Vec<usize> = active
                    .iter()
                    .copied()
                    .filter(|&o| o != c1 && o != c2)
                    .collect();

                let rc1 = data[c1].u_or_r_cols(tree.is_leaf(c1));
                let rc2 = data[c2].u_or_r_cols(tree.is_leaf(c2));
                let rr1 = data[c1].v_or_w_cols(tree.is_leaf(c1));
                let rr2 = data[c2].v_or_w_cols(tree.is_leaf(c2));

                let row_cats: Vec<DenseMat> = others
                    .iter()
                    .map(|&o| {
                        DenseMat::vstack(&[
                            blocks[c1][o].as_ref().unwrap(),
                            blocks[c2][o].as_ref().unwrap(),
                        ])
                    })
                    .collect();
                let row_cat_refs: Vec<&DenseMat> = row_cats.iter().collect();
                let h_row = DenseMat::hstack(&row_cat_refs);
                let (r_cat, _) = compress_col_space(&h_row, tol, max_rank);
                data[nid].r1 = r_cat.row_slice(0, rc1);
                data[nid].r2 = r_cat.row_slice(rc1, rc1 + rc2);

                for (&o, rc_mat) in others.iter().zip(row_cats.iter()) {
                    blocks[c1][o] = None;
                    blocks[c2][o] = None;
                    blocks[nid][o] = Some(r_cat.gemm_at_b(rc_mat));
                }

                let col_cat_ts: Vec<DenseMat> = others
                    .iter()
                    .map(|&o| {
                        let a_t = blocks[o][c1].as_ref().unwrap().transpose();
                        let b_t = blocks[o][c2].as_ref().unwrap().transpose();
                        DenseMat::vstack(&[&a_t, &b_t])
                    })
                    .collect();
                let col_cat_t_refs: Vec<&DenseMat> = col_cat_ts.iter().collect();
                let h_col = DenseMat::hstack(&col_cat_t_refs);
                let (w_cat, _) = compress_col_space(&h_col, tol, max_rank);
                data[nid].w1 = w_cat.row_slice(0, rr1);
                data[nid].w2 = w_cat.row_slice(rr1, rr1 + rr2);

                for &o in &others {
                    let b1 = blocks[o][c1].take().unwrap();
                    let b2 = blocks[o][c2].take().unwrap();
                    let hblk = DenseMat::hstack(&[&b1, &b2]);
                    blocks[o][nid] = Some(hblk.gemm(&w_cat));
                }
            }

            active.retain(|&id| id != c1 && id != c2);
            active.push(nid);
        }

        Self { tree, data }
    }

    /// Compress an `N × N` kernel operator `kernel(orig_i, orig_j)` using exact dense compression.
    pub fn from_kernel(
        tree: HssTree,
        kernel: impl Fn(usize, usize) -> f64,
        tol: f64,
        max_rank: usize,
    ) -> Self {
        let n = tree.len();
        let mut a = DenseMat::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                a.set(i, j, kernel(i, j));
            }
        }
        Self::from_dense(tree, &a, tol, max_rank)
    }

    /// Matrix-free $O(N r^2)$ randomized Interpolative Decomposition HSS constructor
    /// (Martinsson 2011) requiring only `matvec`, `matvec_t`, and sparse leaf/skeleton
    /// `kernel(orig_i, orig_j)` calls.
    #[allow(clippy::too_many_arguments)]
    pub fn from_matvec_randomized(
        tree: HssTree,
        kernel: impl Fn(usize, usize) -> f64,
        matvec: impl Fn(&[f64]) -> Vec<f64>,
        matvec_t: impl Fn(&[f64]) -> Vec<f64>,
        sample_rank: usize,
        tol: f64,
        max_rank: usize,
    ) -> Self {
        let n = tree.len();
        let num_nodes = tree.node_count();
        let mut data = vec![HssNodeData::default(); num_nodes];
        if n == 0 || num_nodes == 0 {
            return Self { tree, data };
        }

        if num_nodes == 1 {
            let mut d = DenseMat::zeros(n, n);
            for ti in 0..n {
                let oi = tree.perm[ti];
                for tj in 0..n {
                    d.set(ti, tj, kernel(oi, tree.perm[tj]));
                }
            }
            data[0].d = d;
            data[0].u = DenseMat::zeros(n, 0);
            data[0].v = DenseMat::zeros(n, 0);
            return Self { tree, data };
        }

        let s_cols = sample_rank.max(max_rank + 8).max(8);
        let mut rng_o = SplitMix64(0x243F_6A88_85A3_08D3);
        let mut rng_p = SplitMix64(0x1319_8A2E_0370_7344);

        let mut omega = DenseMat::zeros(n, s_cols);
        let mut psi = DenseMat::zeros(n, s_cols);
        for i in 0..n {
            for c in 0..s_cols {
                omega.set(i, c, rng_o.next_normal());
                psi.set(i, c, rng_p.next_normal());
            }
        }

        let mut y_perm = DenseMat::zeros(n, s_cols);
        let mut z_perm = DenseMat::zeros(n, s_cols);
        let mut om_col = vec![0.0; n];
        let mut ps_col = vec![0.0; n];

        for c in 0..s_cols {
            for i in 0..n {
                om_col[i] = omega.get(i, c);
                ps_col[i] = psi.get(i, c);
            }
            let mv = tree.permute_in(&matvec(&tree.unpermute_out(&om_col)));
            let mvt = tree.permute_in(&matvec_t(&tree.unpermute_out(&ps_col)));
            for i in 0..n {
                y_perm.set(i, c, mv[i]);
                z_perm.set(i, c, mvt[i]);
            }
        }

        let mut row_skel: Vec<Vec<usize>> = vec![Vec::new(); num_nodes];
        let mut col_skel: Vec<Vec<usize>> = vec![Vec::new(); num_nodes];
        let mut y_skel: Vec<DenseMat> = vec![DenseMat::default(); num_nodes];
        let mut z_skel: Vec<DenseMat> = vec![DenseMat::default(); num_nodes];
        let mut omega_hat: Vec<DenseMat> = vec![DenseMat::default(); num_nodes];
        let mut psi_hat: Vec<DenseMat> = vec![DenseMat::default(); num_nodes];

        for nid in 0..num_nodes {
            if tree.is_leaf(nid) {
                let r = &tree.nodes[nid].range;
                let m = r.end - r.start;
                let mut d_loc = DenseMat::zeros(m, m);
                for a in 0..m {
                    let oa = tree.perm[r.start + a];
                    for b in 0..m {
                        d_loc.set(a, b, kernel(oa, tree.perm[r.start + b]));
                    }
                }
                let om_loc = omega.row_slice(r.start, r.end);
                let ps_loc = psi.row_slice(r.start, r.end);
                let y_off = y_perm.row_slice(r.start, r.end).sub(&d_loc.gemm(&om_loc));
                let z_off = z_perm
                    .row_slice(r.start, r.end)
                    .sub(&d_loc.gemm_at_b(&ps_loc));

                let (r_loc, u_i) = id_rows(&y_off, tol, max_rank);
                let (c_loc, v_i) = id_rows(&z_off, tol, max_rank);

                row_skel[nid] = r_loc.iter().map(|&idx| r.start + idx).collect();
                col_skel[nid] = c_loc.iter().map(|&idx| r.start + idx).collect();
                y_skel[nid] = extract_rows(&y_off, &r_loc);
                z_skel[nid] = extract_rows(&z_off, &c_loc);
                psi_hat[nid] = u_i.gemm_at_b(&ps_loc);
                omega_hat[nid] = v_i.gemm_at_b(&om_loc);

                data[nid].d = d_loc;
                data[nid].u = u_i;
                data[nid].v = v_i;
            } else {
                let c1 = tree.nodes[nid].left.unwrap();
                let c2 = tree.nodes[nid].right.unwrap();

                let rs1 = &row_skel[c1];
                let cs2 = &col_skel[c2];
                let mut b12 = DenseMat::zeros(rs1.len(), cs2.len());
                for (a, &ti) in rs1.iter().enumerate() {
                    let oi = tree.perm[ti];
                    for (b, &tj) in cs2.iter().enumerate() {
                        b12.set(a, b, kernel(oi, tree.perm[tj]));
                    }
                }

                let rs2 = &row_skel[c2];
                let cs1 = &col_skel[c1];
                let mut b21 = DenseMat::zeros(rs2.len(), cs1.len());
                for (a, &ti) in rs2.iter().enumerate() {
                    let oi = tree.perm[ti];
                    for (b, &tj) in cs1.iter().enumerate() {
                        b21.set(a, b, kernel(oi, tree.perm[tj]));
                    }
                }

                if nid != tree.root {
                    let y1 = y_skel[c1].sub(&b12.gemm(&omega_hat[c2]));
                    let y2 = y_skel[c2].sub(&b21.gemm(&omega_hat[c1]));
                    let y_cat = DenseMat::vstack(&[&y1, &y2]);
                    let (r_loc, r_mat) = id_rows(&y_cat, tol, max_rank);
                    let rc1 = rs1.len();
                    data[nid].r1 = r_mat.row_slice(0, rc1);
                    data[nid].r2 = r_mat.row_slice(rc1, rc1 + rs2.len());

                    let mut cand_r = Vec::with_capacity(rc1 + rs2.len());
                    cand_r.extend_from_slice(rs1);
                    cand_r.extend_from_slice(rs2);
                    row_skel[nid] = r_loc.iter().map(|&idx| cand_r[idx]).collect();
                    y_skel[nid] = extract_rows(&y_cat, &r_loc);
                    psi_hat[nid] = data[nid]
                        .r1
                        .gemm_at_b(&psi_hat[c1])
                        .add(&data[nid].r2.gemm_at_b(&psi_hat[c2]));

                    let z1 = z_skel[c1].sub(&b21.gemm_at_b(&psi_hat[c2]));
                    let z2 = z_skel[c2].sub(&b12.gemm_at_b(&psi_hat[c1]));
                    let z_cat = DenseMat::vstack(&[&z1, &z2]);
                    let (c_loc, w_mat) = id_rows(&z_cat, tol, max_rank);
                    let rr1 = cs1.len();
                    data[nid].w1 = w_mat.row_slice(0, rr1);
                    data[nid].w2 = w_mat.row_slice(rr1, rr1 + cs2.len());

                    let mut cand_c = Vec::with_capacity(rr1 + cs2.len());
                    cand_c.extend_from_slice(cs1);
                    cand_c.extend_from_slice(cs2);
                    col_skel[nid] = c_loc.iter().map(|&idx| cand_c[idx]).collect();
                    z_skel[nid] = extract_rows(&z_cat, &c_loc);
                    omega_hat[nid] = data[nid]
                        .w1
                        .gemm_at_b(&omega_hat[c1])
                        .add(&data[nid].w2.gemm_at_b(&omega_hat[c2]));
                }

                data[nid].b12 = b12;
                data[nid].b21 = b21;
            }
        }

        Self { tree, data }
    }

    /// Symmetric matrix-free $O(N r^2)$ randomized Interpolative Decomposition HSS constructor.
    ///
    /// Exploits exact symmetry $K = K^T$ to halve both random probes and matrix-vector products
    /// (`s_cols` calls to `matvec`), mirroring row skeletons/bases into column generators and
    /// setting `B21 = B12^T`.
    pub fn from_sym_matvec_randomized(
        tree: HssTree,
        kernel: impl Fn(usize, usize) -> f64,
        matvec: impl Fn(&[f64]) -> Vec<f64>,
        sample_rank: usize,
        tol: f64,
        max_rank: usize,
    ) -> Self {
        let n = tree.len();
        let num_nodes = tree.node_count();
        let mut data = vec![HssNodeData::default(); num_nodes];
        if n == 0 || num_nodes == 0 {
            return Self { tree, data };
        }

        if num_nodes == 1 {
            let mut d = DenseMat::zeros(n, n);
            for ti in 0..n {
                let oi = tree.perm[ti];
                for tj in ti..n {
                    let v = kernel(oi, tree.perm[tj]);
                    d.set(ti, tj, v);
                    d.set(tj, ti, v);
                }
            }
            data[0].d = d;
            data[0].u = DenseMat::zeros(n, 0);
            data[0].v = DenseMat::zeros(n, 0);
            return Self { tree, data };
        }

        let s_cols = sample_rank.max(max_rank + 8).max(8);
        let mut rng_o = SplitMix64(0x243F_6A88_85A3_08D3);
        let mut omega = DenseMat::zeros(n, s_cols);
        for i in 0..n {
            for c in 0..s_cols {
                omega.set(i, c, rng_o.next_normal());
            }
        }

        let mut y_perm = DenseMat::zeros(n, s_cols);
        let mut om_col = vec![0.0; n];
        for c in 0..s_cols {
            for (i, slot) in om_col.iter_mut().enumerate().take(n) {
                *slot = omega.get(i, c);
            }
            let mv = tree.permute_in(&matvec(&tree.unpermute_out(&om_col)));
            for (i, &val) in mv.iter().enumerate().take(n) {
                y_perm.set(i, c, val);
            }
        }

        let mut skel: Vec<Vec<usize>> = vec![Vec::new(); num_nodes];
        let mut y_skel: Vec<DenseMat> = vec![DenseMat::default(); num_nodes];
        let mut omega_hat: Vec<DenseMat> = vec![DenseMat::default(); num_nodes];

        for nid in 0..num_nodes {
            if tree.is_leaf(nid) {
                let r = &tree.nodes[nid].range;
                let m = r.end - r.start;
                let mut d_loc = DenseMat::zeros(m, m);
                for a in 0..m {
                    let oa = tree.perm[r.start + a];
                    for b in a..m {
                        let v = kernel(oa, tree.perm[r.start + b]);
                        d_loc.set(a, b, v);
                        d_loc.set(b, a, v);
                    }
                }
                let om_loc = omega.row_slice(r.start, r.end);
                let y_off = y_perm.row_slice(r.start, r.end).sub(&d_loc.gemm(&om_loc));

                let (r_loc, u_i) = id_rows(&y_off, tol, max_rank);
                skel[nid] = r_loc.iter().map(|&idx| r.start + idx).collect();
                y_skel[nid] = extract_rows(&y_off, &r_loc);
                omega_hat[nid] = u_i.gemm_at_b(&om_loc);

                data[nid].d = d_loc;
                data[nid].v = u_i.clone();
                data[nid].u = u_i;
            } else {
                let c1 = tree.nodes[nid].left.unwrap();
                let c2 = tree.nodes[nid].right.unwrap();

                let s1 = &skel[c1];
                let s2 = &skel[c2];
                let mut b12 = DenseMat::zeros(s1.len(), s2.len());
                for (a, &ti) in s1.iter().enumerate() {
                    let oi = tree.perm[ti];
                    for (b, &tj) in s2.iter().enumerate() {
                        b12.set(a, b, kernel(oi, tree.perm[tj]));
                    }
                }
                let b21 = b12.transpose();

                if nid != tree.root {
                    let y1 = y_skel[c1].sub(&b12.gemm(&omega_hat[c2]));
                    let y2 = y_skel[c2].sub(&b21.gemm(&omega_hat[c1]));
                    let y_cat = DenseMat::vstack(&[&y1, &y2]);
                    let (r_loc, r_mat) = id_rows(&y_cat, tol, max_rank);
                    let rc1 = s1.len();
                    let r1 = r_mat.row_slice(0, rc1);
                    let r2 = r_mat.row_slice(rc1, rc1 + s2.len());

                    let mut cand = Vec::with_capacity(rc1 + s2.len());
                    cand.extend_from_slice(s1);
                    cand.extend_from_slice(s2);
                    skel[nid] = r_loc.iter().map(|&idx| cand[idx]).collect();
                    y_skel[nid] = extract_rows(&y_cat, &r_loc);
                    omega_hat[nid] = r1
                        .gemm_at_b(&omega_hat[c1])
                        .add(&r2.gemm_at_b(&omega_hat[c2]));

                    data[nid].w1 = r1.clone();
                    data[nid].w2 = r2.clone();
                    data[nid].r1 = r1;
                    data[nid].r2 = r2;
                }

                data[nid].b12 = b12;
                data[nid].b21 = b21;
            }
        }

        Self { tree, data }
    }

    /// Two-pass $O(N r)$ HSS matrix-vector product `y = A * x` in user index order.
    pub fn matvec(&self, x_orig: &[f64]) -> Vec<f64> {
        let n = self.tree.len();
        assert_eq!(x_orig.len(), n, "HssMatrix::matvec length mismatch");
        if n == 0 {
            return Vec::new();
        }
        let num_nodes = self.tree.node_count();
        let x_perm = self.tree.permute_in(x_orig);
        let mut w_hat: Vec<Vec<f64>> = vec![Vec::new(); num_nodes];

        // Upward pass (postorder)
        for nid in 0..num_nodes {
            if self.tree.is_leaf(nid) {
                let r = &self.tree.nodes[nid].range;
                w_hat[nid] = self.data[nid].v.matvec_t(&x_perm[r.clone()]);
            } else if nid != self.tree.root {
                let c1 = self.tree.nodes[nid].left.unwrap();
                let c2 = self.tree.nodes[nid].right.unwrap();
                let p1 = self.data[nid].w1.matvec_t(&w_hat[c1]);
                let p2 = self.data[nid].w2.matvec_t(&w_hat[c2]);
                w_hat[nid] = p1.iter().zip(p2.iter()).map(|(&a, &b)| a + b).collect();
            }
        }

        // Downward pass (preorder)
        let mut z_hat: Vec<Vec<f64>> = vec![Vec::new(); num_nodes];
        let mut y_perm = vec![0.0; n];
        for nid in self.tree.preorder() {
            if self.tree.is_leaf(nid) {
                let r = &self.tree.nodes[nid].range;
                let loc = self.data[nid].d.matvec(&x_perm[r.clone()]);
                if z_hat[nid].is_empty() {
                    y_perm[r.clone()].copy_from_slice(&loc);
                } else {
                    let off = self.data[nid].u.matvec(&z_hat[nid]);
                    for (k, &lv) in loc.iter().enumerate() {
                        y_perm[r.start + k] = lv + off[k];
                    }
                }
            } else {
                let c1 = self.tree.nodes[nid].left.unwrap();
                let c2 = self.tree.nodes[nid].right.unwrap();
                let f1 = self.data[nid].b12.matvec(&w_hat[c2]);
                let f2 = self.data[nid].b21.matvec(&w_hat[c1]);
                if nid == self.tree.root || z_hat[nid].is_empty() {
                    z_hat[c1] = f1;
                    z_hat[c2] = f2;
                } else {
                    let p1 = self.data[nid].r1.matvec(&z_hat[nid]);
                    let p2 = self.data[nid].r2.matvec(&z_hat[nid]);
                    z_hat[c1] = p1.iter().zip(f1.iter()).map(|(&a, &b)| a + b).collect();
                    z_hat[c2] = p2.iter().zip(f2.iter()).map(|(&a, &b)| a + b).collect();
                }
            }
        }

        self.tree.unpermute_out(&y_perm)
    }

    /// Two-pass $O(N r)$ transposed HSS matrix-vector product `y = A^T * x`.
    pub fn matvec_transpose(&self, x_orig: &[f64]) -> Vec<f64> {
        let n = self.tree.len();
        assert_eq!(x_orig.len(), n, "HssMatrix::matvec_transpose length mismatch");
        if n == 0 {
            return Vec::new();
        }
        let num_nodes = self.tree.node_count();
        let x_perm = self.tree.permute_in(x_orig);
        let mut w_hat: Vec<Vec<f64>> = vec![Vec::new(); num_nodes];

        for nid in 0..num_nodes {
            if self.tree.is_leaf(nid) {
                let r = &self.tree.nodes[nid].range;
                w_hat[nid] = self.data[nid].u.matvec_t(&x_perm[r.clone()]);
            } else if nid != self.tree.root {
                let c1 = self.tree.nodes[nid].left.unwrap();
                let c2 = self.tree.nodes[nid].right.unwrap();
                let p1 = self.data[nid].r1.matvec_t(&w_hat[c1]);
                let p2 = self.data[nid].r2.matvec_t(&w_hat[c2]);
                w_hat[nid] = p1.iter().zip(p2.iter()).map(|(&a, &b)| a + b).collect();
            }
        }

        let mut z_hat: Vec<Vec<f64>> = vec![Vec::new(); num_nodes];
        let mut y_perm = vec![0.0; n];
        for nid in self.tree.preorder() {
            if self.tree.is_leaf(nid) {
                let r = &self.tree.nodes[nid].range;
                let loc = self.data[nid].d.matvec_t(&x_perm[r.clone()]);
                if z_hat[nid].is_empty() {
                    y_perm[r.clone()].copy_from_slice(&loc);
                } else {
                    let off = self.data[nid].v.matvec(&z_hat[nid]);
                    for (k, &lv) in loc.iter().enumerate() {
                        y_perm[r.start + k] = lv + off[k];
                    }
                }
            } else {
                let c1 = self.tree.nodes[nid].left.unwrap();
                let c2 = self.tree.nodes[nid].right.unwrap();
                let f1 = self.data[nid].b21.matvec_t(&w_hat[c2]);
                let f2 = self.data[nid].b12.matvec_t(&w_hat[c1]);
                if nid == self.tree.root || z_hat[nid].is_empty() {
                    z_hat[c1] = f1;
                    z_hat[c2] = f2;
                } else {
                    let p1 = self.data[nid].w1.matvec(&z_hat[nid]);
                    let p2 = self.data[nid].w2.matvec(&z_hat[nid]);
                    z_hat[c1] = p1.iter().zip(f1.iter()).map(|(&a, &b)| a + b).collect();
                    z_hat[c2] = p2.iter().zip(f2.iter()).map(|(&a, &b)| a + b).collect();
                }
            }
        }

        self.tree.unpermute_out(&y_perm)
    }

    /// Expand the compressed HSS representation into an `N × N` dense matrix (diagnostic helper).
    pub fn to_dense(&self) -> DenseMat {
        let n = self.tree.len();
        let mut out = DenseMat::zeros(n, n);
        let mut e = vec![0.0; n];
        for col in 0..n {
            e[col] = 1.0;
            let y = self.matvec(&e);
            e[col] = 0.0;
            for (row, &val) in y.iter().enumerate() {
                out.set(row, col, val);
            }
        }
        out
    }

    /// Maximum off-diagonal rank across all leaf and internal generators.
    pub fn max_rank(&self) -> usize {
        self.data
            .iter()
            .enumerate()
            .map(|(nid, nd)| {
                if self.tree.is_leaf(nid) {
                    nd.u.cols.max(nd.v.cols)
                } else {
                    nd.r1.cols.max(nd.w1.cols).max(nd.b12.rows).max(nd.b21.rows)
                }
            })
            .max()
            .unwrap_or(0)
    }

    /// Ratio of stored HSS scalar entries to dense `N × N` storage (`< 1.0` means compressed).
    pub fn compression_ratio(&self) -> f64 {
        let n = self.tree.len();
        if n == 0 {
            return 1.0;
        }
        let stored: usize = self
            .data
            .iter()
            .map(|nd| {
                nd.d.data.len()
                    + nd.u.data.len()
                    + nd.v.data.len()
                    + nd.b12.data.len()
                    + nd.b21.data.len()
                    + nd.r1.data.len()
                    + nd.r2.data.len()
                    + nd.w1.data.len()
                    + nd.w2.data.len()
            })
            .sum();
        (stored as f64) / ((n * n) as f64)
    }
}

impl HssNodeData {
    #[inline]
    fn u_or_r_cols(&self, is_leaf: bool) -> usize {
        if is_leaf {
            self.u.cols
        } else {
            self.r1.cols
        }
    }

    #[inline]
    fn v_or_w_cols(&self, is_leaf: bool) -> usize {
        if is_leaf {
            self.v.cols
        } else {
            self.w1.cols
        }
    }
}
