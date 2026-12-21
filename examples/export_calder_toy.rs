use std::collections::HashMap;
use std::f64::consts::PI;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;

use arp::Vec3;
use calder::{BiotSavartField, FastWindingField, SourceView, TangentPointFilamentField};

const BUNNY_OBJ: &str = "/Users/johndelaney/Projects/libgaudi/assets/models/obj/bunny.obj";
const OUT_PATH: &str =
    "/Users/johndelaney/.gemini/antigravity/brain/2c8bbb7c-545e-47d6-bb80-452029fb34f4/scratch/calder_toy_data.json";

#[inline]
fn fmt4(v: f64) -> String {
    let r = (v * 10000.0).round() / 10000.0;
    if r == 0.0 {
        "0".to_string()
    } else {
        format!("{:.4}", r)
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_string()
    }
}

fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    let mut i = 0;
    while i < bytes.len() {
        let b0 = bytes[i] as u32;
        let b1 = if i + 1 < bytes.len() {
            bytes[i + 1] as u32
        } else {
            0
        };
        let b2 = if i + 2 < bytes.len() {
            bytes[i + 2] as u32
        } else {
            0
        };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        if i + 1 < bytes.len() {
            out.push(TABLE[((n >> 6) & 63) as usize] as char);
        } else {
            out.push('=');
        }
        if i + 2 < bytes.len() {
            out.push(TABLE[(n & 63) as usize] as char);
        } else {
            out.push('=');
        }
        i += 3;
    }
    out
}

fn load_bunny_upright() -> (Vec<Vec3<f64>>, Vec<usize>) {
    let file = File::open(BUNNY_OBJ).expect("open bunny.obj");
    let reader = BufReader::new(file);
    let mut verts = Vec::with_capacity(36000);
    let mut adj = Vec::with_capacity(70000 * 3);

    for line_res in reader.lines() {
        let line = line_res.expect("read bunny line");
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("v ") {
            let mut it = rest.split_whitespace();
            let x: f64 = it.next().unwrap().parse().unwrap();
            let y: f64 = it.next().unwrap().parse().unwrap();
            let z: f64 = it.next().unwrap().parse().unwrap();
            // Rotate +90 deg about X so Y-up OBJ sits upright in Z-up frame (det = +1).
            verts.push(Vec3::new(x, -z, y));
        } else if let Some(rest) = trimmed.strip_prefix("f ") {
            let idx: Vec<usize> = rest
                .split_whitespace()
                .map(|tok| tok.split('/').next().unwrap().parse::<usize>().unwrap() - 1)
                .collect();
            for k in 1..(idx.len().saturating_sub(1)) {
                adj.push(idx[0]);
                adj.push(idx[k]);
                adj.push(idx[k + 1]);
            }
        }
    }

    let mut bmin = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let mut bmax = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for &p in &verts {
        bmin = bmin.min(p);
        bmax = bmax.max(p);
    }
    let cen = (bmin + bmax) * 0.5;
    let span = bmax - bmin;
    let half_max = 0.5 * span[0].max(span[1]).max(span[2]).max(1e-12);
    for p in &mut verts {
        *p = (*p - cen) / half_max;
    }

    (verts, adj)
}

/// Decimate dense surface mesh onto a regular voxel grid purely for fast WebGL wireframe/ghost display
/// while the treecode field runs over the full 69k-triangle bunny.
fn voxel_cluster_mesh(verts: &[Vec3<f64>], adj: &[usize], grid_n: usize) -> (Vec<Vec3<f64>>, Vec<usize>) {
    let mut cell_map: HashMap<(i32, i32, i32), usize> = HashMap::new();
    let mut vert_map = vec![0usize; verts.len()];
    let mut accum_pos: Vec<Vec3<f64>> = Vec::new();
    let mut accum_cnt: Vec<usize> = Vec::new();

    let scale = (grid_n as f64) * 0.5;
    for (vi, &p) in verts.iter().enumerate() {
        let key = (
            ((p[0] + 1.1) * scale).floor() as i32,
            ((p[1] + 1.1) * scale).floor() as i32,
            ((p[2] + 1.1) * scale).floor() as i32,
        );
        let new_id = *cell_map.entry(key).or_insert_with(|| {
            let id = accum_pos.len();
            accum_pos.push(Vec3::ZERO);
            accum_cnt.push(0);
            id
        });
        accum_pos[new_id] += p;
        accum_cnt[new_id] += 1;
        vert_map[vi] = new_id;
    }

    let out_verts: Vec<Vec3<f64>> = accum_pos
        .into_iter()
        .zip(accum_cnt)
        .map(|(s, c)| s / (c.max(1) as f64))
        .collect();
    let mut out_adj = Vec::new();
    for tri in adj.as_chunks::<3>().0 {
        let a = vert_map[tri[0]];
        let b = vert_map[tri[1]];
        let c = vert_map[tri[2]];
        if a != b && b != c && a != c {
            out_adj.push(a);
            out_adj.push(b);
            out_adj.push(c);
        }
    }
    (out_verts, out_adj)
}

fn write_vec3_flat(w: &mut BufWriter<File>, pts: &[Vec3<f64>]) -> std::io::Result<()> {
    w.write_all(b"[")?;
    for (i, p) in pts.iter().enumerate() {
        if i > 0 {
            w.write_all(b",")?;
        }
        write!(w, "{},{},{}", fmt4(p[0]), fmt4(p[1]), fmt4(p[2]))?;
    }
    w.write_all(b"]")
}

fn main() -> std::io::Result<()> {
    // =========================================================================
    // 1. Bunny FWN + SDF slice sweep over full 69,451-triangle Stanford Bunny
    // =========================================================================
    let (b_verts, b_adj) = load_bunny_upright();
    let fw = FastWindingField::<f64>::from_triangles(b_verts.clone(), b_adj.clone());
    let (disp_verts, disp_adj) = voxel_cluster_mesh(&b_verts, &b_adj, 32);

    let b_slices = 41usize;
    let b_res = 64usize;
    let b_xy_extent = 1.18_f64;
    let b_y_min = -0.68_f64;
    let b_y_max = 0.68_f64;

    let mut b_y_vals = Vec::with_capacity(b_slices);
    let mut b_wn_b64 = Vec::with_capacity(b_slices);
    let mut b_sdf_b64 = Vec::with_capacity(b_slices);

    let mut grid = Vec::with_capacity(b_res * b_res);
    for si in 0..b_slices {
        let t = (si as f64) / ((b_slices - 1) as f64);
        let y = b_y_min + (b_y_max - b_y_min) * t;
        b_y_vals.push(y);
        grid.clear();
        for iz in 0..b_res {
            let z = -b_xy_extent + 2.0 * b_xy_extent * ((iz as f64) / ((b_res - 1) as f64));
            for ix in 0..b_res {
                let x = -b_xy_extent + 2.0 * b_xy_extent * ((ix as f64) / ((b_res - 1) as f64));
                grid.push(Vec3::new(x, y, z));
            }
        }
        let wn = fw.eval_batch(&grid, 0.25);
        let mut wn_u8 = Vec::with_capacity(grid.len());
        let mut sdf_u8 = Vec::with_capacity(grid.len());
        for (&q, &w) in grid.iter().zip(wn.iter()) {
            let wn_q = (w.clamp(-0.05, 1.15) + 0.05) / 1.20;
            wn_u8.push((wn_q * 255.0).round().clamp(0.0, 255.0) as u8);

            let dist = fw.tree.find_nearest_best::<1>(&[q]).map(|(_, d)| d).unwrap_or(0.0);
            let sd = if w > 0.5 { -dist } else { dist };
            let sd_q = (sd.clamp(-0.45, 0.45) + 0.45) / 0.90;
            sdf_u8.push((sd_q * 255.0).round().clamp(0.0, 255.0) as u8);
        }
        b_wn_b64.push(base64_encode(&wn_u8));
        b_sdf_b64.push(base64_encode(&sdf_u8));
    }

    // =========================================================================
    // 2. Vortex Ring Biot-Savart: sweeping |B| slices + RK4 tracer particles
    // =========================================================================
    let ring_n = 96usize;
    let ring_r = 1.0_f64;
    let tilt = 0.28_f64;
    let (st, ct) = tilt.sin_cos();
    let mut r_verts = Vec::with_capacity(ring_n);
    let mut r_adj = Vec::with_capacity(2 * ring_n);
    for i in 0..ring_n {
        let ph = 2.0 * PI * (i as f64) / (ring_n as f64);
        let (x, y0, z0) = (ring_r * ph.cos(), ring_r * ph.sin(), 0.0_f64);
        r_verts.push(Vec3::new(x, y0 * ct - z0 * st, y0 * st + z0 * ct));
        r_adj.push(i);
        r_adj.push((i + 1) % ring_n);
    }
    let ring_view = SourceView::<2, f64>::from_edges(r_verts.clone(), r_adj.clone());
    let bs_field = BiotSavartField::<2, f64>::from_filament_circulation(&ring_view, 1.4);
    let core_a = 0.10_f64;

    let v_slices = 33usize;
    let v_res = 56usize;
    let v_ext = 1.65_f64;
    let mut v_y_vals = Vec::with_capacity(v_slices);
    let mut v_mag_b64 = Vec::with_capacity(v_slices);
    let mut v_grid = Vec::with_capacity(v_res * v_res);
    for si in 0..v_slices {
        let t = (si as f64) / ((v_slices - 1) as f64);
        let y = -1.25 + 2.50 * t;
        v_y_vals.push(y);
        v_grid.clear();
        for iz in 0..v_res {
            let z = -v_ext + 2.0 * v_ext * ((iz as f64) / ((v_res - 1) as f64));
            for ix in 0..v_res {
                let x = -v_ext + 2.0 * v_ext * ((ix as f64) / ((v_res - 1) as f64));
                v_grid.push(Vec3::new(x, y, z));
            }
        }
        let b_vecs = bs_field.eval_batch(&v_grid, core_a, 0.25);
        let bytes: Vec<u8> = b_vecs
            .into_iter()
            .map(|b| {
                let logm = (1.0 + 3.0 * b.norm()).ln() / (1.0 + 3.0 * 3.5_f64).ln();
                (logm.clamp(0.0, 1.0) * 255.0).round() as u8
            })
            .collect();
        v_mag_b64.push(base64_encode(&bytes));
    }

    // Seed 140 tracer particles in rings inside/around the vortex ring and advect with RK4.
    let mut particles = Vec::new();
    for a_i in 0..14 {
        let ph = 2.0 * PI * (a_i as f64) / 14.0;
        for t_i in 0..10 {
            let psi = 2.0 * PI * (t_i as f64) / 10.0;
            let rad = ring_r + 0.36 * psi.cos();
            let z0 = 0.36 * psi.sin();
            let x = rad * ph.cos();
            let y0 = rad * ph.sin();
            particles.push(Vec3::new(x, y0 * ct - z0 * st, y0 * st + z0 * ct));
        }
    }
    let v_frames = 60usize;
    let dt = 0.085_f64;
    let mut particle_frames = Vec::with_capacity(v_frames);
    particle_frames.push(particles.clone());
    for _ in 1..v_frames {
        let k1 = bs_field.eval_batch(&particles, core_a, 0.25);
        let p2: Vec<Vec3<f64>> = particles.iter().zip(&k1).map(|(&p, &v)| p + v * (0.5 * dt)).collect();
        let k2 = bs_field.eval_batch(&p2, core_a, 0.25);
        let p3: Vec<Vec3<f64>> = particles.iter().zip(&k2).map(|(&p, &v)| p + v * (0.5 * dt)).collect();
        let k3 = bs_field.eval_batch(&p3, core_a, 0.25);
        let p4: Vec<Vec3<f64>> = particles.iter().zip(&k3).map(|(&p, &v)| p + v * dt).collect();
        let k4 = bs_field.eval_batch(&p4, core_a, 0.25);
        for i in 0..particles.len() {
            particles[i] += (k1[i] + k2[i] * 2.0 + k3[i] * 2.0 + k4[i]) * (dt / 6.0);
        }
        particle_frames.push(particles.clone());
    }

    // =========================================================================
    // 3. Trefoil Cauchy-Core L2 TP Relaxation (pinched initial knot -> smooth equilibrium)
    // =========================================================================
    let tp_n = 96usize;
    let mut k_verts = Vec::with_capacity(tp_n);
    let mut k_adj = Vec::with_capacity(2 * tp_n);
    for i in 0..tp_n {
        let t = 2.0 * PI * (i as f64) / (tp_n as f64);
        let x = 0.42 * (t.sin() + 2.0 * (2.0 * t).sin());
        let y = 0.42 * (t.cos() - 2.0 * (2.0 * t).cos());
        let z = -0.18 * (3.0 * t).sin(); // Pinched flat along Z so crossings start tight
        k_verts.push(Vec3::new(x, y, z));
        k_adj.push(i);
        k_adj.push((i + 1) % tp_n);
    }

    let init_view = SourceView::<2, f64>::from_edges(k_verts.clone(), k_adj.clone());
    let rest_lens = init_view.measures.clone();

    let tp_frames = 45usize;
    let mut tp_pos_frames = Vec::with_capacity(tp_frames);
    let mut tp_grad_frames = Vec::with_capacity(tp_frames);
    let mut tp_eng_frames = Vec::with_capacity(tp_frames);

    for _step in 0..tp_frames {
        let view = SourceView::<2, f64>::from_edges(k_verts.clone(), k_adj.clone());
        let tp = TangentPointFilamentField::from_view(&view);

        // Build per-vertex centroids, tangents, weights for vertex relaxation
        let mut vt = vec![Vec3::ZERO; tp_n];
        let mut vw = vec![0.0_f64; tp_n];
        for e in 0..tp_n {
            let a = k_adj[2 * e];
            let b = k_adj[2 * e + 1];
            let tangent = view.frames[e] * view.measures[e];
            vt[a] += tangent;
            vt[b] += tangent;
            vw[a] += 0.5 * view.measures[e];
            vw[b] += 0.5 * view.measures[e];
        }
        for t in &mut vt {
            *t = t.normalized();
        }

        let eps_tp = 0.14_f64;
        let p_tp = 3.0_f64;
        let (grads, _stats) = tp.gradient_batch(&k_verts, &vw, &vt, eps_tp, p_tp, 0.22, 0.5);
        let (energies, _) = tp.energy_batch(&k_verts, &vt, eps_tp, p_tp, 0.22, 0.5);

        tp_pos_frames.push(k_verts.clone());
        // Clamp visual arrows so they never blow past screen
        let vis_grads: Vec<Vec3<f64>> = grads
            .iter()
            .map(|&g| {
                let gn = g.norm();
                if gn > 1e-12 {
                    let s = (gn * 0.045).min(0.42);
                    g * (s / gn)
                } else {
                    Vec3::ZERO
                }
            })
            .collect();
        tp_grad_frames.push(vis_grads);
        let e_max = energies.iter().copied().fold(1e-6_f64, f64::max);
        let norm_eng: Vec<f64> = energies.iter().map(|&e| (e / e_max).clamp(0.0, 1.0)).collect();
        tp_eng_frames.push(norm_eng);

        // Compute spring + gentle bending step + TP gradient flow (E minimizes via -grads)
        let mut forces = vec![Vec3::ZERO; tp_n];
        for i in 0..tp_n {
            // Recall gradient wrt p_i minimizes energy via descent: -g * dt
            let g = grads[i];
            let gn = g.norm();
            let capped = if gn > 25.0 { g * (25.0 / gn) } else { g };
            forces[i] -= capped * 0.0022;
        }
        // Restoring edge springs so total knot length stays balanced
        for e in 0..tp_n {
            let a = k_adj[2 * e];
            let b = k_adj[2 * e + 1];
            let d = k_verts[b] - k_verts[a];
            let len = d.norm().max(1e-12);
            let f_spr = d * (0.28 * (len - rest_lens[e]) / len);
            forces[a] += f_spr;
            forces[b] -= f_spr;
        }
        for i in 0..tp_n {
            k_verts[i] += forces[i];
        }
        let mean_p = k_verts.iter().copied().fold(Vec3::ZERO, |a, b| a + b) / (tp_n as f64);
        for p in &mut k_verts {
            *p -= mean_p;
        }
    }

    // =========================================================================
    // Write single compact JSON bundle
    // =========================================================================
    let out = PathBuf::from(OUT_PATH);
    if let Some(parent) = out.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut w = BufWriter::new(File::create(&out)?);
    writeln!(w, "{{")?;

    // Bunny block
    write!(
        w,
        "  \"bunny\": {{\"axis\":\"y\",\"res\":{b_res},\"xy_extent\":{},\"y_vals\":[",
        fmt4(b_xy_extent)
    )?;
    for (i, &y) in b_y_vals.iter().enumerate() {
        if i > 0 {
            w.write_all(b",")?;
        }
        write!(w, "{}", fmt4(y))?;
    }
    write!(w, "],\"verts\":")?;
    write_vec3_flat(&mut w, &disp_verts)?;
    write!(w, ",\"tris\":[")?;
    for (i, &idx) in disp_adj.iter().enumerate() {
        if i > 0 {
            w.write_all(b",")?;
        }
        write!(w, "{idx}")?;
    }
    write!(w, "],\"wn_b64\":[")?;
    for (i, s) in b_wn_b64.iter().enumerate() {
        if i > 0 {
            w.write_all(b",")?;
        }
        write!(w, "\"{s}\"")?;
    }
    write!(w, "],\"sdf_b64\":[")?;
    for (i, s) in b_sdf_b64.iter().enumerate() {
        if i > 0 {
            w.write_all(b",")?;
        }
        write!(w, "\"{s}\"")?;
    }
    writeln!(w, "]}},")?;

    // Vortex ring block
    write!(
        w,
        "  \"vortex\": {{\"res\":{v_res},\"extent\":{},\"y_vals\":[",
        fmt4(v_ext)
    )?;
    for (i, &y) in v_y_vals.iter().enumerate() {
        if i > 0 {
            w.write_all(b",")?;
        }
        write!(w, "{}", fmt4(y))?;
    }
    write!(w, "],\"ring_verts\":")?;
    write_vec3_flat(&mut w, &r_verts)?;
    write!(w, ",\"mag_b64\":[")?;
    for (i, s) in v_mag_b64.iter().enumerate() {
        if i > 0 {
            w.write_all(b",")?;
        }
        write!(w, "\"{s}\"")?;
    }
    write!(w, "],\"particles\":[")?;
    for (fi, pts) in particle_frames.iter().enumerate() {
        if fi > 0 {
            w.write_all(b",")?;
        }
        write_vec3_flat(&mut w, pts)?;
    }
    writeln!(w, "]}},")?;

    // Trefoil TP block
    write!(w, "  \"trefoil\": {{\"n_verts\":{tp_n},\"frames\":[")?;
    for fi in 0..tp_frames {
        if fi > 0 {
            w.write_all(b",")?;
        }
        write!(w, "{{\"verts\":")?;
        write_vec3_flat(&mut w, &tp_pos_frames[fi])?;
        write!(w, ",\"grads\":")?;
        write_vec3_flat(&mut w, &tp_grad_frames[fi])?;
        write!(w, ",\"energy\":[")?;
        for (i, &e) in tp_eng_frames[fi].iter().enumerate() {
            if i > 0 {
                w.write_all(b",")?;
            }
            write!(w, "{}", fmt4(e))?;
        }
        write!(w, "]}}")?;
    }
    writeln!(w, "]}}")?;
    writeln!(w, "}}")?;
    w.flush()?;

    println!(
        "Exported calder toy data to {} (bunny display tris={}, slices={}/{}, trefoil frames={})",
        out.display(),
        disp_adj.len() / 3,
        b_slices,
        v_slices,
        tp_frames
    );
    Ok(())
}
