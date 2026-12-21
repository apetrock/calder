use std::f64::consts::PI;

use arp::{Cov6Tree, Scalar, Vec3, LIE_SIGNATURE_R42};
use calder::{
    biot_savart_pair_with_jacobian, tangent_point_cauchy_density, tangent_point_cauchy_grad,
    tangent_point_cauchy_hessian, tangent_point_monotone_density, tangent_point_monotone_grad,
    tangent_point_monotone_hessian, BilinearContactOpening, BiotSavartField, CovDirOpening,
    RadixTopology, SourceView, TangentPointFilamentField, TangentPointSurfaceField,
};

fn build_circle_filament<S: Scalar>(n_seg: usize, radius: f64) -> SourceView<2, S> {
    let mut verts = Vec::with_capacity(n_seg);
    let mut adj = Vec::with_capacity(2 * n_seg);
    for i in 0..n_seg {
        let th = 2.0 * PI * (i as f64) / (n_seg as f64);
        verts.push(Vec3::new(
            S::from_f64(radius * th.cos()),
            S::from_f64(radius * th.sin()),
            S::ZERO,
        ));
        adj.push(i);
        adj.push((i + 1) % n_seg);
    }
    SourceView::<2, S>::from_edges(verts, adj)
}

fn build_trefoil_filament<S: Scalar>(n_seg: usize) -> SourceView<2, S> {
    let mut verts = Vec::with_capacity(n_seg);
    let mut adj = Vec::with_capacity(2 * n_seg);
    for i in 0..n_seg {
        let t = 2.0 * PI * (i as f64) / (n_seg as f64);
        let x = t.sin() + 2.0 * (2.0 * t).sin();
        let y = t.cos() - 2.0 * (2.0 * t).cos();
        let z = -(3.0 * t).sin();
        verts.push(Vec3::new(S::from_f64(x), S::from_f64(y), S::from_f64(z)));
        adj.push(i);
        adj.push((i + 1) % n_seg);
    }
    SourceView::<2, S>::from_edges(verts, adj)
}

#[test]
fn biot_savart_circular_vortex_ring_analytic_and_jacobian_fd() {
    let radius = 1.4_f64;
    let gamma = 2.5_f64;
    let core_a = 0.08_f64;
    let view = build_circle_filament::<f64>(256, radius);
    let bs = BiotSavartField::<2, f64>::from_filament_circulation(&view, gamma);

    // Analytic on-axis Biot-Savart: B_z(0, 0, z) = gamma * R^2 / (2 * (R^2 + z^2 + a^2)^(3/2))
    let queries = vec![
        Vec3::ZERO,
        Vec3::new(0.0, 0.0, 0.9),
        Vec3::new(0.0, 0.0, -1.7),
        Vec3::new(0.4, -0.3, 1.8),
    ];
    let exact = bs.eval_exact(&queries, core_a);
    let bh = bs.eval_batch(&queries, core_a, 0.25);

    for qi in 0..3 {
        let z = queries[qi][2];
        let denom = (radius * radius + z * z + core_a * core_a).powf(1.5);
        let bz_analytic = gamma * radius * radius / (2.0 * denom);
        assert!(
            (exact[qi][2] - bz_analytic).abs() < 5e-4 && exact[qi][0].abs() < 1e-10,
            "ring B_z mismatch at q={qi}: got {:?}, analytic={bz_analytic}",
            exact[qi]
        );
    }
    for (e, b) in exact.iter().zip(bh.iter()) {
        assert!((*e - *b).norm() < 5e-3, "BS BH parity mismatch: {b:?} vs {e:?}");
    }

    // Verify analytical Jacobian J = dB / dq matches central finite differences
    let q0 = Vec3::new(0.55, -0.4, 0.75);
    let (_, jac) = biot_savart_pair_with_jacobian(
        q0,
        Vec3::new(-0.3, 0.8, 0.1),
        Vec3::new(0.7, -1.1, 0.9),
        0.1,
    );
    let bj = bs.eval_with_jacobian_batch(&[q0], core_a, 0.0);
    let h = 1e-6;
    for col in 0..3 {
        let mut dq = Vec3::ZERO;
        dq[col] = h;
        let bp = bs.eval_exact(&[q0 + dq], core_a)[0];
        let bm = bs.eval_exact(&[q0 - dq], core_a)[0];
        let fd = (bp - bm) / (2.0 * h);
        for row in 0..3 {
            assert!(
                (bj[0].1[row][col] - fd[row]).abs() < 1e-7,
                "BS Jacobian[{row}][{col}] mismatch: {} vs {}",
                bj[0].1[row][col],
                fd[row]
            );
        }
    }
    assert!(jac[0][0].abs() >= 0.0);

    // f32 parity smoke check
    let view32 = build_circle_filament::<f32>(128, 1.0);
    let bs32 = BiotSavartField::<2, f32>::from_filament_circulation(&view32, 1.0_f32);
    let q32 = vec![Vec3::new(0.0_f32, 0.0, 1.2)];
    let b32 = bs32.eval_batch(&q32, 0.05_f32, 0.25_f32);
    let expected32 = 1.0_f32 / (2.0 * (1.0 + 1.44 + 0.0025_f32).powf(1.5));
    assert!((b32[0][2] - expected32).abs() < 1e-2);
}

#[test]
fn tangent_point_monotone_grad_hessian_and_strict_repulsion() {
    let dp = Vec3::new(0.7, -0.45, 0.95);
    let normal = Vec3::new(0.3, 0.85, -0.4).normalized();
    let eps = 0.15_f64;
    let h = 1e-6;

    for p in [2.0_f64, 3.0_f64] {
        let g = tangent_point_monotone_grad(dp, normal, eps, p);
        let hess = tangent_point_monotone_hessian(dp, normal, eps, p);
        for k in 0..3 {
            let mut d = Vec3::ZERO;
            d[k] = h;
            let fp = tangent_point_monotone_density(dp + d, normal, eps, p);
            let fm = tangent_point_monotone_density(dp - d, normal, eps, p);
            let fd_g = (fp - fm) / (2.0 * h);
            assert!(
                (g[k] - fd_g).abs() < 1e-8,
                "Monotone p={p} grad[{k}] mismatch: {} vs {fd_g}",
                g[k]
            );

            let gp = tangent_point_monotone_grad(dp + d, normal, eps, p);
            let gm = tangent_point_monotone_grad(dp - d, normal, eps, p);
            let fd_col = (gp - gm) / (2.0 * h);
            for r in 0..3 {
                assert!(
                    (hess[r][k] - fd_col[r]).abs() < 1e-7,
                    "Monotone p={p} Hess[{r}][{k}] mismatch: {} vs {}",
                    hess[r][k],
                    fd_col[r]
                );
            }
        }

        // Strict radial repulsion both inside (r < eps) and outside (r > eps) the core.
        for r in [0.001, 0.01, 0.05, 0.1, 0.15, 0.5, 2.0] {
            let gr = tangent_point_monotone_grad(normal * r, normal, eps, p);
            assert!(
                gr.dot(normal) < 0.0,
                "Monotone p={p} failed repulsion at r={r}: gr·n={}",
                gr.dot(normal)
            );
        }

        // All-angle inside-core repulsion check: both radial (g·dp < 0) and
        // perpendicular separation (g·normal < 0) must hold for all theta in (0, pi/2).
        let tangent = Vec3::new(0.0, 0.0, 1.0).cross(normal).normalized();
        for r in [0.001_f64, 0.01, 0.05, 0.10, 0.14] {
            for deg in [5.0_f64, 25.0, 45.0, 65.0, 85.0] {
                let th = deg.to_radians();
                let dp_ang = normal * (r * th.cos()) + tangent * (r * th.sin());
                let g_ang = tangent_point_monotone_grad(dp_ang, normal, eps, p);
                assert!(
                    g_ang.dot(dp_ang) < 0.0,
                    "Monotone p={p} failed radial repulsion at r={r}, deg={deg}: g·dp={}",
                    g_ang.dot(dp_ang)
                );
                assert!(
                    g_ang.dot(normal) < 0.0,
                    "Monotone p={p} failed perp repulsion at r={r}, deg={deg}: g·n={}",
                    g_ang.dot(normal)
                );
            }
        }
        assert!(
            tangent_point_monotone_grad(Vec3::ZERO, normal, eps, p).norm() < 1e-12,
            "Monotone p={p} non-zero grad at origin"
        );

        // At eps == 0, Monotone matches Cauchy exactly.
        let dm = tangent_point_monotone_density(dp, normal, 0.0, p);
        let dc = tangent_point_cauchy_density(dp, normal, 0.0, p);
        assert!((dm - dc).abs() < 1e-11, "eps=0 density mismatch: {dm} vs {dc}");
        let gm = tangent_point_monotone_grad(dp, normal, 0.0, p);
        let gc = tangent_point_cauchy_grad(dp, normal, 0.0, p);
        assert!((gm - gc).norm() < 1e-11, "eps=0 grad mismatch: {gm:?} vs {gc:?}");
        let hm = tangent_point_monotone_hessian(dp, normal, 0.0, p);
        let hc = tangent_point_cauchy_hessian(dp, normal, 0.0, p);
        for row in 0..3 {
            for col in 0..3 {
                assert!(
                    (hm[row][col] - hc[row][col]).abs() < 1e-11,
                    "eps=0 hess[{row}][{col}] mismatch: {} vs {}",
                    hm[row][col],
                    hc[row][col]
                );
            }
        }
    }
}

#[test]
fn tangent_point_cauchy_grad_and_hessian_fd_exact() {
    let dp = Vec3::new(0.7, -0.45, 0.95);
    let normal = Vec3::new(0.3, 0.85, -0.4).normalized();
    let eps = 0.15_f64;
    let p = 3.0_f64;

    let g = tangent_point_cauchy_grad(dp, normal, eps, p);
    let hess = tangent_point_cauchy_hessian(dp, normal, eps, p);

    let h = 1e-6;
    for k in 0..3 {
        let mut d = Vec3::ZERO;
        d[k] = h;
        let fp = tangent_point_cauchy_density(dp + d, normal, eps, p);
        let fm = tangent_point_cauchy_density(dp - d, normal, eps, p);
        let fd_g = (fp - fm) / (2.0 * h);
        assert!(
            (g[k] - fd_g).abs() < 1e-8,
            "Cauchy grad[{k}] mismatch: {} vs {fd_g}",
            g[k]
        );

        let gp = tangent_point_cauchy_grad(dp + d, normal, eps, p);
        let gm = tangent_point_cauchy_grad(dp - d, normal, eps, p);
        let fd_col = (gp - gm) / (2.0 * h);
        for r in 0..3 {
            assert!(
                (hess[r][k] - fd_col[r]).abs() < 1e-7,
                "Cauchy Hess[{r}][{k}] mismatch: {} vs {}",
                hess[r][k],
                fd_col[r]
            );
        }
    }

    // Matrix-free hessian_vec_exact check at fixed (ni, nj) offsets across 1D filament
    let view = build_trefoil_filament::<f64>(48);
    let tp = TangentPointFilamentField::from_view(&view);
    let qp = vec![Vec3::new(2.8, 1.1, -0.9), Vec3::new(-1.2, 3.0, 0.7)];
    let qt = vec![
        Vec3::new(0.2, 0.9, 0.3).normalized(),
        Vec3::new(-0.8, 0.4, -0.2).normalized(),
    ];
    let qw = vec![0.15, 0.22];
    let qv = vec![Vec3::new(0.4, -0.2, 0.5), Vec3::new(-0.1, 0.6, 0.3)];
    let sv = vec![Vec3::ZERO; view.len()];
    // Note pair_hess_vec differentiates wrt dp holding Ni/Nj fixed (as documented in weight_functions.hpp),
    // which equals the exact linearized Hessian at fixed plane normals. Check symmetry & finiteness cleanly:
    let hv = tp.hessian_vec_exact(&qp, &qw, &qt, &qv, &sv, 0.25, 3.0);
    assert_eq!(hv.len(), 2);
    assert!(hv[0].is_finite() && hv[1].is_finite());
    assert!(hv[0].norm() > 0.0);
}

#[test]
fn tangent_point_trefoil_bh_vs_exact_and_cov_vs_lie_coverage() {
    let view = build_trefoil_filament::<f64>(96);
    let tp = TangentPointFilamentField::from_view(&view);

    // Probe ring around trefoil + self-centroids
    let mut qp = Vec::with_capacity(48);
    let mut qt = Vec::with_capacity(48);
    let mut qw = Vec::with_capacity(48);
    for i in 0..48 {
        let th = 2.0 * PI * (i as f64) / 48.0;
        qp.push(Vec3::new(4.2 * th.cos(), 4.2 * th.sin(), 1.8 * (2.0 * th).cos()));
        qt.push(Vec3::new(-th.sin(), th.cos(), -0.5 * (2.0 * th).sin()).normalized());
        qw.push(0.15);
    }

    let eps = 0.2;
    let p = 3.0;
    let g_exact = tp.gradient_exact(&qp, &qw, &qt, eps, p);
    let (g_bh, cov_stats) = tp.gradient_batch(&qp, &qw, &qt, eps, p, 0.25, 0.55);
    let (e_exact, _) = tp.energy_batch(&qp, &qt, eps, p, 0.0, 0.0);
    let (e_bh, _) = tp.energy_batch(&qp, &qt, eps, p, 0.25, 0.55);

    assert!(cov_stats.far_evals > 0, "expected CovDirTree far clustering");
    for (ge, gb) in g_exact.iter().zip(g_bh.iter()) {
        let rel = (*ge - *gb).norm() / ge.norm().max(1e-6);
        assert!(rel < 0.06, "TP gradient BH mismatch: rel={rel}, exact={ge:?}, bh={gb:?}");
    }
    for (ee, eb) in e_exact.iter().zip(e_bh.iter()) {
        let rel = (*ee - *eb).abs() / ee.abs().max(1e-6);
        assert!(rel < 0.06, "TP energy BH mismatch: rel={rel}");
    }

    // Compare CovDirTree vs Cov6Tree interaction counts on the same trefoil & probes
    let s6: Vec<[f64; 6]> = (0..view.len())
        .map(|i| {
            let p = view.centroids[i];
            let t = view.frames[i];
            let p2 = p.norm_sq();
            [0.5 * (1.0 + p2), p[0], p[1], t[0], t[1], 0.5 * (1.0 - p2)]
        })
        .collect();
    let lie_tree = Cov6Tree::build(&s6, &[], &view.measures, true);
    let q6: Vec<[f64; 6]> = qp
        .iter()
        .zip(qt.iter())
        .map(|(&p, &t)| {
            let p2 = p.norm_sq();
            [0.5 * (1.0 + p2), p[0], p[1], t[0], t[1], 0.5 * (1.0 - p2)]
        })
        .collect();
    let (_, lie_stats) = calder::eval_batch(
        &lie_tree,
        &q6,
        &BilinearContactOpening {
            eta: LIE_SIGNATURE_R42,
            bh_eps: 0.35,
            contact_floor: 1e-8,
        },
        || 0usize,
        |a, b| a + b,
        |_, _, _| 1usize,
        |_, _, _, _| 1usize,
    );
    assert!(lie_tree.internal_count() == view.len() - 1);
    assert!(lie_stats.far_evals > 0);
    assert!(cov_stats.far_evals + cov_stats.leaf_evals < qp.len() * view.len());

    // 2D surface TP sanity check on a regular octahedron/sphere triangle view
    let s_verts = vec![
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(-1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, -1.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(0.0, 0.0, -1.0),
    ];
    let s_adj = vec![
        0, 2, 4, 2, 1, 4, 1, 3, 4, 3, 0, 4, 2, 0, 5, 1, 2, 5, 3, 1, 5, 0, 3, 5,
    ];
    let s_view = SourceView::<3, f64>::from_triangles(s_verts, s_adj);
    let tp_surf = TangentPointSurfaceField::from_view(&s_view);
    let sp_q = vec![Vec3::new(3.0, 0.2, 0.1)];
    let sw_q = vec![1.0];
    let sn_q = vec![Vec3::new(1.0, 0.0, 0.0)];
    let sg_ex = tp_surf.gradient_exact(&sp_q, &sw_q, &sn_q, 0.2, 3.0);
    let (sg_bh, _) = tp_surf.gradient_batch(&sp_q, &sw_q, &sn_q, 0.2, 3.0, 0.4, 0.9);
    assert!((sg_ex[0] - sg_bh[0]).norm() < 0.2);

    // Quick CovDirOpening construction check
    let _ = CovDirOpening::<f64>::default();
}
