use std::f64::consts::PI;

use arp::{BvhTree, Cov6Tree, CovEdgeTree, Morton64, Scalar, Vec3, LIE_SIGNATURE_R42};
use calder::{
    eval_batch, fast_sdf, fast_winding, solid_angle_triangle, BhOpening, BilinearContactOpening,
    ComMoment, ComOp, CovDirOpening, FastWindingField, Pyramid, SourceView, SumScalar,
};

fn build_subdivided_icosphere<S: Scalar>(radius: f64, divs: usize) -> (Vec<Vec3<S>>, Vec<usize>) {
    let t = (1.0 + 5.0_f64.sqrt()) / 2.0;
    let raw = [
        [-1.0, t, 0.0],
        [1.0, t, 0.0],
        [-1.0, -t, 0.0],
        [1.0, -t, 0.0],
        [0.0, -1.0, t],
        [0.0, 1.0, t],
        [0.0, -1.0, -t],
        [0.0, 1.0, -t],
        [t, 0.0, -1.0],
        [t, 0.0, 1.0],
        [-t, 0.0, -1.0],
        [-t, 0.0, 1.0],
    ];
    let mut verts: Vec<[f64; 3]> = raw
        .iter()
        .map(|&p| {
            let l = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
            [p[0] / l, p[1] / l, p[2] / l]
        })
        .collect();
    let mut tris: Vec<[usize; 3]> = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];

    use std::collections::HashMap;
    for _ in 0..divs {
        let mut mid_cache: HashMap<(usize, usize), usize> = HashMap::new();
        let mut get_mid = |a: usize, b: usize, vs: &mut Vec<[f64; 3]>| {
            let key = if a < b { (a, b) } else { (b, a) };
            if let Some(&idx) = mid_cache.get(&key) {
                return idx;
            }
            let pa = vs[a];
            let pb = vs[b];
            let m = [0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1]), 0.5 * (pa[2] + pb[2])];
            let l = (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).sqrt();
            let idx = vs.len();
            vs.push([m[0] / l, m[1] / l, m[2] / l]);
            mid_cache.insert(key, idx);
            idx
        };
        let mut next_tris = Vec::with_capacity(tris.len() * 4);
        for [a, b, c] in tris {
            let ab = get_mid(a, b, &mut verts);
            let bc = get_mid(b, c, &mut verts);
            let ca = get_mid(c, a, &mut verts);
            next_tris.push([a, ab, ca]);
            next_tris.push([ab, b, bc]);
            next_tris.push([ca, bc, c]);
            next_tris.push([ab, bc, ca]);
        }
        tris = next_tris;
    }

    let v_s = verts
        .into_iter()
        .map(|p| {
            Vec3::new(
                S::from_f64(p[0] * radius),
                S::from_f64(p[1] * radius),
                S::from_f64(p[2] * radius),
            )
        })
        .collect();
    let mut adj = Vec::with_capacity(tris.len() * 3);
    for t_idx in tris {
        adj.extend_from_slice(&t_idx);
    }
    (v_s, adj)
}

fn build_circle_loop<S: Scalar>(n_seg: usize, radius: f64) -> (Vec<Vec3<S>>, Vec<usize>) {
    let mut verts = Vec::with_capacity(n_seg);
    let mut adj = Vec::with_capacity(2 * n_seg);
    for i in 0..n_seg {
        let th = 2.0 * PI * (i as f64) / (n_seg as f64);
        let z = 0.002 * (2.0 * th).sin();
        verts.push(Vec3::new(
            S::from_f64(radius * th.cos()),
            S::from_f64(radius * th.sin()),
            S::from_f64(z),
        ));
        adj.push(i);
        adj.push((i + 1) % n_seg);
    }
    (verts, adj)
}

#[test]
fn shell_area_and_filament_length_conservation_across_eps() {
    // 1. Triangle surface area conservation over BvhTree across eps values
    let (verts, tri_adj) = build_subdivided_icosphere::<f64>(1.5, 2);
    let tri_view = SourceView::<3, f64>::from_triangles(verts, tri_adj);
    let total_area: f64 = tri_view.measures.iter().sum();

    let bvh = BvhTree::<3, f64, Morton64>::from_mesh(&tri_view.vertices, &tri_view.adjacency);
    let area_pyr = Pyramid::<f64, f64>::build_from_orig::<f64, _, SumScalar<f64>>(
        &bvh,
        &tri_view.measures,
    );
    let query = vec![Vec3::new(8.0, -5.0, 4.0)];
    for &eps in &[0.0, 0.25, 0.5, 1.0] {
        let (vals, _) = eval_batch(
            &bvh,
            &query,
            &BhOpening { eps },
            || 0.0_f64,
            |a, b| a + b,
            |_, nid, _| area_pyr.node_val(nid),
            |_, lid, _, _| *area_pyr.leaf_val(lid),
        );
        assert!(
            (vals[0] - total_area).abs() < 1e-10,
            "area not conserved at eps={eps}: {} vs {total_area}",
            vals[0]
        );
    }

    // 2. Filament length conservation over BvhTree, CovEdgeTree, and Cov6Tree
    let (fverts, fadj) = build_circle_loop::<f64>(64, 2.0);
    let fview = SourceView::<2, f64>::from_edges(fverts, fadj);
    let total_len: f64 = fview.measures.iter().sum();

    let f_bvh = BvhTree::<2, f64, Morton64>::from_mesh(&fview.vertices, &fview.adjacency);
    let len_bvh =
        Pyramid::<f64, f64>::build_from_orig::<f64, _, SumScalar<f64>>(&f_bvh, &fview.measures);
    let (bv_val, _) = eval_batch(
        &f_bvh,
        &query,
        &BhOpening { eps: 0.45 },
        || 0.0_f64,
        |a, b| a + b,
        |_, nid, _| len_bvh.node_val(nid),
        |_, lid, _, _| *len_bvh.leaf_val(lid),
    );
    assert!((bv_val[0] - total_len).abs() < 1e-10);

    let cov = CovEdgeTree::from_simplices(fview.vertices.clone(), fview.adjacency.clone());
    let len_cov =
        Pyramid::<f64, f64>::build_from_orig::<f64, _, SumScalar<f64>>(&cov, &fview.measures);
    let (cov_val, _) = eval_batch(
        &cov,
        &query,
        &CovDirOpening {
            box_eps: 0.45,
            cone_eps: 0.75,
        },
        || 0.0_f64,
        |a, b| a + b,
        |_, nid, _| len_cov.node_val(nid),
        |_, lid, _, _| *len_cov.leaf_val(lid),
    );
    assert!((cov_val[0] - total_len).abs() < 1e-10);

    let s6: Vec<[f64; 6]> = (0..fview.len())
        .map(|i| {
            let p = fview.centroids[i];
            let p2 = p.norm_sq();
            [0.5 * (1.0 + p2), p[0], p[1], p[2], 0.0, 0.5 * (1.0 - p2)]
        })
        .collect();
    let cov6 = Cov6Tree::build(&s6, &[], &fview.measures, false);
    let len_6 =
        Pyramid::<f64, f64>::build_from_orig::<f64, _, SumScalar<f64>>(&cov6, &fview.measures);
    let q6 = vec![[1.5, 8.0, -5.0, 4.0, 0.0, -1.0]];
    let (c6_val, _) = eval_batch(
        &cov6,
        &q6,
        &BilinearContactOpening {
            eta: LIE_SIGNATURE_R42,
            bh_eps: 0.35,
            contact_floor: 1e-8,
        },
        || 0.0_f64,
        |a, b| a + b,
        |_, nid, _| len_6.node_val(nid),
        |_, lid, _, _| *len_6.leaf_val(lid),
    );
    assert!((c6_val[0] - total_len).abs() < 1e-10);
}

#[test]
fn fast_winding_and_sdf_sphere_f64_and_f32() {
    let r = 1.25_f64;
    let (v64, a64) = build_subdivided_icosphere::<f64>(r, 2);
    let fw64 = FastWindingField::<f64>::from_triangles(v64.clone(), a64.clone());

    let queries64 = vec![
        Vec3::ZERO,               // deep inside -> w = 1, sdf = -1.25
        Vec3::new(0.4, -0.3, 0.2), // inside -> w = 1
        Vec3::new(0.0, 0.0, 2.5),  // outside -> w = 0, sdf = +1.25
        Vec3::new(3.0, -1.0, 2.0), // outside -> w = 0
    ];
    let w_exact = fw64.eval_exact(&queries64);
    let w_bh = fw64.eval_batch(&queries64, 0.25);
    assert!((w_exact[0] - 1.0).abs() < 1e-10);
    assert!((w_exact[1] - 1.0).abs() < 1e-10);
    assert!(w_exact[2].abs() < 1e-10);
    assert!(w_exact[3].abs() < 1e-10);
    for (we, wb) in w_exact.iter().zip(w_bh.iter()) {
        assert!((we - wb).abs() < 1e-2, "BH winding drift: {wb} vs {we}");
    }

    let sdf64 = fw64.eval_sdf_batch(&queries64, 0.25);
    for (q, d) in queries64.iter().zip(sdf64.iter()) {
        let analytic = q.norm() - r;
        assert!(
            (*d - analytic).abs() < 0.05,
            "sphere SDF error at {q:?}: got {d}, expected {analytic}"
        );
    }

    // Convenience functions parity in f32
    let (v32, a32) = build_subdivided_icosphere::<f32>(1.0, 1);
    let q32 = vec![Vec3::new(0.1_f32, -0.1, 0.0), Vec3::new(2.0, 0.0, 0.0)];
    let w32 = fast_winding(v32.clone(), a32.clone(), &q32, 0.2_f32);
    let s32 = fast_sdf(v32, a32, &q32, 0.2_f32);
    assert!((w32[0] - 1.0).abs() < 1e-3);
    assert!(w32[1].abs() < 1e-3);
    assert!(s32[0] < -0.75);
    assert!(s32[1] > 0.9);
}

#[test]
fn custom_shepard_treecode_reproduces_constant_field() {
    // Demonstrate composable custom treecode: constant field f_j = c must yield exactly c for any eps.
    let (verts, adj) = build_subdivided_icosphere::<f64>(1.0, 2);
    let view = SourceView::<3, f64>::from_triangles(verts, adj);
    let tree = BvhTree::<3, f64, Morton64>::from_mesh(&view.vertices, &view.adjacency);

    let const_val = Vec3::new(2.5, -1.75, 4.25);
    let weighted_f: Vec<(f64, Vec3<f64>)> =
        view.measures.iter().map(|&a| (a, const_val)).collect();
    let f_pyr =
        Pyramid::<(f64, Vec3<f64>), ComMoment<f64>>::build_from_orig::<f64, _, ComOp<f64>>(
            &tree,
            &weighted_f,
        );
    let com_inputs: Vec<(f64, Vec3<f64>)> = view
        .measures
        .iter()
        .zip(view.centroids.iter())
        .map(|(&a, &c)| (a, c))
        .collect();
    let com_pyr = Pyramid::<(f64, Vec3<f64>), ComMoment<f64>>::build_from_orig::<f64, _, ComOp<f64>>(
        &tree,
        &com_inputs,
    );

    let queries = vec![Vec3::new(2.2, 1.5, -0.8), Vec3::new(-4.0, 0.5, 1.2)];
    let (res, stats) = eval_batch(
        &tree,
        &queries,
        &BhOpening { eps: 0.5 },
        || (0.0_f64, Vec3::ZERO),
        |(wa, va), (wb, vb)| (wa + wb, va + vb),
        |_, nid, &q| {
            let pj = com_pyr.node_val(nid).com();
            let fm = f_pyr.node_val(nid);
            let r2 = (pj - q).norm_sq() + 0.05;
            let k = 1.0 / (r2 * r2.sqrt());
            (fm.mass * k, fm.weighted_pos * k)
        },
        |_, lid, _, &q| {
            let orig = tree.indices[lid];
            let pj = view.centroids[orig];
            let (wj, fj) = weighted_f[orig];
            let r2 = (pj - q).norm_sq() + 0.05;
            let k = 1.0 / (r2 * r2.sqrt());
            (wj * k, fj * (wj * k))
        },
    );
    assert!(stats.far_evals > 0);
    for (w_sum, wf_sum) in res {
        let interp = wf_sum / w_sum;
        assert!((interp - const_val).norm() < 1e-11);
    }

    // Check normalized solid angle helper on an orthogonal octant triangle: 1/8 of sphere.
    let oct = solid_angle_triangle(
        Vec3::ZERO,
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
    );
    assert!((oct - 0.125).abs() < 1e-12);
}

#[cfg(feature = "asawa")]
#[test]
fn asawa_surface_and_filament_views_integration() {
    use calder::{BiotSavartField, FilamentView, SurfaceView};

    let shell = asawa::Shell::icosphere(asawa::Vec3::ZERO, 1.5, 2);
    let s_view = SurfaceView::<f64>::from_asawa_shell(&shell);
    assert_eq!(s_view.len(), shell.live_face_count());
    let fw = FastWindingField::<f64>::from_asawa_shell(&shell);
    assert!((fw.eval_one(Vec3::ZERO, 0.25) - 1.0).abs() < 1e-2);
    assert!((fw.eval_sdf_one(Vec3::new(0.0, 0.0, 2.5), 0.25) - 1.0).abs() < 0.06);

    // 1.5D welded rings shell -> FilamentView + BiotSavartField
    let rings = asawa::welded_sphere_rings(1.0, 12);
    let f_view = FilamentView::<f64>::from_asawa_shell(&rings);
    assert_eq!(f_view.len(), rings.live_edge_count());
    let bs = BiotSavartField::<2, f64>::from_asawa_filament(&rings, 1.0);
    let probe = vec![Vec3::new(0.3, 0.4, 0.5), Vec3::new(2.5, 0.0, 0.0)];
    let exact = bs.eval_exact(&probe, 0.05);
    let bh = bs.eval_batch(&probe, 0.05, 0.25);
    for (e, b) in exact.iter().zip(bh.iter()) {
        assert!((*e - *b).norm() < 5e-3, "filament BS mismatch: {b:?} vs {e:?}");
    }
}
