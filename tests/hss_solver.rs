use std::f64::consts::TAU;

use arp::{BvhTree, Cov6Tree, Vec3};
use calder::hss::dense::{
    compress_col_space, id_rows, lq_factor, lu_solve, ql_factor, DenseMat,
};
use calder::{HssMatrix, HssTree, HssUlvFactor, RadixTopology};

fn rel_l2(a: &[f64], b: &[f64]) -> f64 {
    let num: f64 = a.iter().zip(b.iter()).map(|(&x, &y)| (x - y) * (x - y)).sum();
    let den: f64 = b.iter().map(|&y| y * y).sum();
    (num / den.max(1e-30)).sqrt()
}

#[test]
fn dense_rrqr_id_ql_lq_and_lu() {
    // Low-rank 12x9 matrix
    let mut h = DenseMat::zeros(12, 9);
    for i in 0..12 {
        for j in 0..9 {
            let x = (i as f64) * 0.2;
            let y = (j as f64) * 0.3 + 1.0;
            h.set(i, j, 1.0 / (x + y) + 0.25 * (x * 0.7).sin() * (y * 0.5).cos());
        }
    }

    let (q, c) = compress_col_space(&h, 1e-10, 12);
    let q_t_q = q.gemm_at_b(&q);
    for i in 0..q.cols {
        for j in 0..q.cols {
            let target = if i == j { 1.0 } else { 0.0 };
            assert!((q_t_q.get(i, j) - target).abs() < 1e-12);
        }
    }
    let recon = q.gemm(&c);
    assert!(recon.sub(&h).frobenius_norm() / h.frobenius_norm() < 1e-9);

    let (skel, u) = id_rows(&h, 1e-10, 12);
    let mut h_skel = DenseMat::zeros(skel.len(), h.cols);
    for (r, &src) in skel.iter().enumerate() {
        for col in 0..h.cols {
            h_skel.set(r, col, h.get(src, col));
        }
    }
    let id_recon = u.gemm(&h_skel);
    assert!(id_recon.sub(&h).frobenius_norm() / h.frobenius_norm() < 1e-9);

    // QL on u (12 x r)
    if u.rows > u.cols && u.cols > 0 {
        let p = u.rows - u.cols;
        let (q_ql, u_tilde) = ql_factor(&u);
        let qtu = q_ql.gemm_at_b(&u);
        for i in 0..p {
            for j in 0..u.cols {
                assert!(qtu.get(i, j).abs() < 1e-11);
            }
        }
        let bot = qtu.row_slice(p, u.rows);
        assert!(bot.sub(&u_tilde).frobenius_norm() < 1e-11);
    }

    // LQ on 4x10
    let mut a_lq = DenseMat::zeros(4, 10);
    for i in 0..4 {
        for j in 0..10 {
            a_lq.set(i, j, (((i * 7 + j * 3) as f64) + 0.5).sin());
        }
    }
    let (p_lq, l_lq) = lq_factor(&a_lq);
    let ap = a_lq.gemm(&p_lq);
    for i in 0..4 {
        for j in (i + 1)..4 {
            assert!(l_lq.get(i, j).abs() < 1e-12);
        }
        for j in 4..10 {
            assert!(ap.get(i, j).abs() < 1e-12);
        }
    }
    assert!(ap.col_slice(0, 4).sub(&l_lq).frobenius_norm() < 1e-12);

    // LU solve
    let mut sq = DenseMat::zeros(6, 6);
    for i in 0..6 {
        for j in 0..6 {
            sq.set(i, j, 0.3 / (1.0 + ((i as f64) - (j as f64)).abs()));
        }
        sq.set(i, i, 3.0);
    }
    let x_true = [1.0, -2.0, 0.5, 3.5, -1.25, 0.75];
    let b = sq.matvec(&x_true);
    let sol = lu_solve(&sq, &b);
    assert!(rel_l2(&sol, &x_true) < 1e-13);
}

#[test]
fn hss_tree_from_bvh_and_cov6() {
    let n = 100usize;
    let pts: Vec<Vec3<f64>> = (0..n)
        .map(|i| {
            let t = TAU * (i as f64) / (n as f64);
            Vec3::new((2.0 * t).cos(), (3.0 * t).sin(), (5.0 * t).cos())
        })
        .collect();
    let adj: Vec<usize> = (0..n).collect();
    let bvh = BvhTree::<1, f64>::from_mesh(&pts, &adj);
    let ht_bvh = HssTree::from_topology(&bvh, 12);
    assert_eq!(ht_bvh.len(), n);
    let mut seen = vec![false; n];
    for &p in &ht_bvh.perm {
        assert!(!seen[p]);
        seen[p] = true;
    }
    assert!(seen.into_iter().all(|x| x));
    for (nid, node) in ht_bvh.nodes.iter().enumerate() {
        if node.is_leaf() {
            assert!(node.len() <= 12);
            assert!(!node.is_empty());
        } else {
            assert!(node.left.unwrap() < nid);
            assert!(node.right.unwrap() < nid);
        }
    }

    // Cov6Tree over point spheres
    let vecs: Vec<[f64; 6]> = (0..n)
        .map(|i| {
            let t = TAU * (i as f64) / (n as f64);
            let c = Vec3::new(t.cos(), t.sin(), 0.3 * (3.0 * t).sin());
            let c2 = c.norm_sq();
            [0.5 * (1.0 + c2), 0.5 * (1.0 - c2), c[0], c[1], c[2], 0.0]
        })
        .collect();
    let masses = vec![1.0; n];
    let cov6 = Cov6Tree::build(&vecs, &[], &masses, false);
    let ht_cov6 = HssTree::from_topology(&cov6, 16);
    assert_eq!(ht_cov6.len(), cov6.leaf_count());
    for node in &ht_cov6.nodes {
        if node.is_leaf() {
            assert!(node.len() <= 16);
        }
    }
}

#[test]
fn hss_nonsymmetric_cauchy_matvec_and_ulv_solve() {
    let n = 128usize;
    let xs: Vec<f64> = (0..n).map(|i| (i as f64) / (n as f64)).collect();
    let ys: Vec<f64> = (0..n).map(|j| -1.5 - (j as f64) / (n as f64)).collect();
    let mut a = DenseMat::zeros(n, n);
    for (i, &xi) in xs.iter().enumerate() {
        for (j, &yj) in ys.iter().enumerate() {
            a.set(i, j, 1.0 / (xi - yj));
        }
        a.add_at(i, i, 3.0);
    }

    let tree = HssTree::balanced(n, 16);
    let hss = HssMatrix::from_dense(tree, &a, 1e-8, 24);
    assert!(hss.max_rank() <= 16);
    assert!(hss.compression_ratio() < 0.5);

    let x_vec: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.37).sin()).collect();
    let y_vec: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.19).cos()).collect();

    let hss_mv = hss.matvec(&x_vec);
    let dense_hss = hss.to_dense();
    let dense_hss_mv = dense_hss.matvec(&x_vec);
    assert!(rel_l2(&hss_mv, &dense_hss_mv) < 1e-12);
    assert!(rel_l2(&hss_mv, &a.matvec(&x_vec)) < 1e-7);

    // Adjoint identity: <A x, y> == <x, A^T y>
    let at_y = hss.matvec_transpose(&y_vec);
    let lhs: f64 = hss_mv.iter().zip(y_vec.iter()).map(|(&a, &b)| a * b).sum();
    let rhs_dot: f64 = x_vec.iter().zip(at_y.iter()).map(|(&a, &b)| a * b).sum();
    assert!((lhs - rhs_dot).abs() < 1e-11);

    // Direct ULV solve
    let b = a.matvec(&x_vec);
    let ulv = HssUlvFactor::factor(&hss);
    let sol = ulv.solve(&b);
    let hss_res = rel_l2(&hss.matvec(&sol), &b);
    let true_err = rel_l2(&sol, &x_vec);
    assert!(hss_res < 1e-11, "HSS ULV residual: {hss_res}");
    assert!(true_err < 1e-6, "Cauchy ULV solution err: {true_err}");
}

#[test]
fn hss_douglas_knot_laplacian_on_cov6tree() {
    let n = 128usize;
    let pts: Vec<Vec3<f64>> = (0..n)
        .map(|i| {
            let t = TAU * (i as f64) / (n as f64);
            Vec3::new(
                0.45 * (t.sin() + 2.0 * (2.0 * t).sin()),
                0.45 * (t.cos() - 2.0 * (2.0 * t).cos()),
                -0.45 * (3.0 * t).sin(),
            )
        })
        .collect();

    let mut w = vec![0.0; n];
    for i in 0..n {
        let im = (i + n - 1) % n;
        let ip = (i + 1) % n;
        w[i] = 0.5 * ((pts[i] - pts[im]).norm() + (pts[ip] - pts[i]).norm());
    }

    let spheres: Vec<[f64; 6]> = pts
        .iter()
        .map(|&c| {
            let c2 = c.norm_sq();
            [0.5 * (1.0 + c2), 0.5 * (1.0 - c2), c[0], c[1], c[2], 0.0]
        })
        .collect();
    let cov6 = Cov6Tree::build(&spheres, &[], &w, false);

    // Douglas H^{1/2} regularized fractional Laplacian
    let mut a = DenseMat::zeros(n, n);
    for i in 0..n {
        for j in (i + 1)..n {
            let d = i.abs_diff(j);
            if d.min(n - d) <= 1 {
                continue;
            }
            let r2 = (pts[i] - pts[j]).norm_sq();
            let gij = 0.5 * r2;
            let mij = (w[i] * w[j]) / gij.max(1e-24);
            a.set(i, j, -mij);
            a.set(j, i, -mij);
            a.add_at(i, i, mij);
            a.add_at(j, j, mij);
        }
        a.add_at(i, i, 1e-2);
    }

    let tree = HssTree::from_topology(&cov6, 16);
    let hss = HssMatrix::from_dense(tree, &a, 1e-6, 32);
    let ulv = HssUlvFactor::factor(&hss);

    let rhs_cols: Vec<Vec<f64>> = (0..3)
        .map(|coord| pts.iter().map(|p| p[coord]).collect())
        .collect();
    let sols_hss = ulv.solve_multi(&rhs_cols);

    for (coord, b) in rhs_cols.iter().enumerate() {
        let sol_lu = lu_solve(&a, b);
        let hss_res = rel_l2(&hss.matvec(&sols_hss[coord]), b);
        let diff = rel_l2(&sols_hss[coord], &sol_lu);
        assert!(hss_res < 1e-10, "Douglas HSS residual ({coord}): {hss_res}");
        assert!(diff < 2e-5, "Douglas HSS vs LU diff ({coord}): {diff}");
    }
}

#[test]
fn hss_matrix_free_randomized_id_and_msn_rbf_interpolation() {
    let n = 160usize;
    let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    let pts: Vec<Vec3<f64>> = (0..n)
        .map(|i| {
            let y = 1.0 - 2.0 * ((i as f64) + 0.5) / (n as f64);
            let r = (1.0 - y * y).max(0.0).sqrt();
            let phi = golden * (i as f64);
            let rad = 0.8 + 0.35 * ((i as f64) * 0.7).sin();
            Vec3::new(rad * r * phi.cos(), rad * y, rad * r * phi.sin())
        })
        .collect();

    let adj: Vec<usize> = (0..n).collect();
    let bvh = BvhTree::<1, f64>::from_mesh(&pts, &adj);
    let tree = HssTree::from_topology(&bvh, 20);

    let kappa = 1.4_f64;
    let ridge = 1e-4_f64;
    let kernel = |i: usize, j: usize| -> f64 {
        let d = (pts[i] - pts[j]).norm();
        let val = (1.0 + kappa * d) * (-kappa * d).exp();
        if i == j {
            val + ridge
        } else {
            val
        }
    };

    let matvec = |x: &[f64]| -> Vec<f64> {
        let mut y = vec![0.0; n];
        for (i, yi) in y.iter_mut().enumerate() {
            let mut s = 0.0;
            for (j, &xj) in x.iter().enumerate() {
                s += kernel(i, j) * xj;
            }
            *yi = s;
        }
        y
    };

    let hss_rand = HssMatrix::from_matvec_randomized(tree, kernel, matvec, matvec, 56, 1e-7, 44);
    let target_fn = |p: Vec3<f64>| -> f64 { p[0].sin() * p[1].cos() + 0.5 * p[2] * p[2] };
    let rhs: Vec<f64> = pts.iter().map(|&p| target_fn(p)).collect();

    let ulv = HssUlvFactor::factor(&hss_rand);
    let alpha = ulv.solve(&rhs);

    let hss_res = rel_l2(&hss_rand.matvec(&alpha), &rhs);
    let true_res = rel_l2(&matvec(&alpha), &rhs);
    assert!(hss_res < 1e-10, "Randomized HSS ULV residual: {hss_res}");
    assert!(true_res < 1e-3, "Randomized HSS kernel residual: {true_res}");

    // Held-out MSN evaluation error at nearby scattered points
    let test_pts = [
        Vec3::new(0.25, -0.30, 0.40),
        Vec3::new(-0.45, 0.20, 0.15),
        Vec3::new(0.10, 0.50, -0.35),
    ];
    for q in test_pts {
        let pred: f64 = (0..n)
            .map(|j| {
                let d = (q - pts[j]).norm();
                alpha[j] * (1.0 + kappa * d) * (-kappa * d).exp()
            })
            .sum();
        let exact = target_fn(q);
        assert!(
            (pred - exact).abs() < 0.03,
            "MSN prediction error too large at {q:?}: pred={pred} exact={exact}"
        );
    }
}

#[test]
fn hss_sym_randomized_matches_dense_and_ulv_solves() {
    let n = 160usize;
    let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    let pts: Vec<Vec3<f64>> = (0..n)
        .map(|i| {
            let y = 1.0 - 2.0 * ((i as f64) + 0.5) / (n as f64);
            let r = (1.0 - y * y).max(0.0).sqrt();
            let phi = golden * (i as f64);
            Vec3::new(r * phi.cos(), y, r * phi.sin())
        })
        .collect();

    let adj: Vec<usize> = (0..n).collect();
    let bvh = BvhTree::<1, f64>::from_mesh(&pts, &adj);
    let perm = bvh.indices().to_vec();
    let tree = HssTree::balanced_with_perm(perm.clone(), 24);
    let tree_ref = HssTree::balanced_with_perm(perm, 24);

    let kappa = 1.6_f64;
    let ridge = 1e-3_f64;
    let kernel = |i: usize, j: usize| -> f64 {
        let d = (pts[i] - pts[j]).norm();
        let val = (1.0 + kappa * d) * (-kappa * d).exp();
        if i == j {
            val + ridge
        } else {
            val
        }
    };
    let mut a = DenseMat::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            a.set(i, j, kernel(i, j));
        }
    }
    let hss_dense = HssMatrix::from_dense(tree_ref, &a, 1e-7, 48);
    let mv_calls = std::cell::Cell::new(0usize);
    let matvec_counted = |x: &[f64]| -> Vec<f64> {
        mv_calls.set(mv_calls.get() + 1);
        a.matvec(x)
    };
    let hss_sym =
        HssMatrix::from_sym_matvec_randomized(tree, kernel, matvec_counted, 60, 1e-7, 48);
    assert_eq!(mv_calls.get(), 60, "symmetric randomized HSS must use s_cols matvecs");

    let x_vec: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.29).sin()).collect();
    let mv_ref = hss_dense.matvec(&x_vec);
    let mv_sym = hss_sym.matvec(&x_vec);
    assert!(
        rel_l2(&mv_sym, &mv_ref) < 1e-5,
        "sym randomized HSS matvec mismatch vs dense: {}",
        rel_l2(&mv_sym, &mv_ref)
    );

    let rhs: Vec<f64> = pts
        .iter()
        .map(|&p| p[0].sin() * p[1].cos() + 0.5 * p[2] * p[2])
        .collect();
    let ulv = HssUlvFactor::factor(&hss_sym);
    let sol = ulv.solve(&rhs);
    let res = rel_l2(&a.matvec(&sol), &rhs);
    assert!(res < 1e-5, "sym randomized HSS ULV true residual too high: {res}");
}
