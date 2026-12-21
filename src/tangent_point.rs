//! L2 Cauchy-core tangent-point energy, exact gradient, and SymPy-verified Hessian-vec
//! treecodes over 1.5D filaments and 2D triangle surfaces (`arp::CovDirTree`).

use arp::{CovDirTree, Scalar, Vec3};

use crate::pyramid::{ComMoment, ComOp, Pyramid, SumScalar};
use crate::treecode::{eval_batch, eval_batch_exact, CovDirOpening, TraverseStats};
use crate::views::SourceView;

/// Tangent-point radial mollifier choice.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum TpKernelKind {
    /// Smooth $C^\infty$ monotonic repulsive core:
    /// $((\hat N \cdot dp)^2 + \varepsilon^2)^{p/2} / (\|dp\|^2 + \varepsilon^2)^p$.
    /// Smooth at $dp = 0$ with negative-definite Hessian, strictly repulsive in both radial
    /// and perpendicular directions inside the core ($r < \varepsilon$), and matches the
    /// singular kernel identically at $\varepsilon = 0$.
    #[default]
    Monotone,
    /// Legacy Cauchy-regularized core: $|\hat N \cdot dp|^p / (\|dp\|^2 + \varepsilon^2)^p$.
    /// Attractive inside $r < \varepsilon$.
    Cauchy,
}

/// Smooth $C^\infty$ monotonic repulsive tangent-point density:
///
/// $$K_{\mathrm{mono}}(dp, \hat{N}) = \frac{((\hat{N}\cdot dp)^2 + \varepsilon^2)^{p/2}}{(\|dp\|^2 + \varepsilon^2)^p}$$
#[inline]
pub fn tangent_point_monotone_density<S: Scalar>(
    dp: Vec3<S>,
    normal: Vec3<S>,
    eps: S,
    p: S,
) -> S {
    let n_len = (normal[0].to_f64().powi(2)
        + normal[1].to_f64().powi(2)
        + normal[2].to_f64().powi(2))
    .sqrt();
    if n_len <= 1e-18 {
        return S::ZERO;
    }
    let inv_n = 1.0 / n_len;
    let ndp = (normal[0].to_f64() * dp[0].to_f64()
        + normal[1].to_f64() * dp[1].to_f64()
        + normal[2].to_f64() * dp[2].to_f64())
        * inv_n;
    let e = eps.to_f64();
    let e2 = e * e;
    let u = ndp * ndp + e2;
    let v = dp.norm_sq().to_f64() + e2;
    if v <= 1e-32 || (e == 0.0 && u <= 1e-32) {
        return S::ZERO;
    }
    let pf = p.to_f64();
    S::from_f64(u.powf(0.5 * pf) / v.powf(pf))
}

/// Exact $\nabla_{dp}$ of $K_{\mathrm{mono}} = ((\hat{N}\cdot dp)^2 + \varepsilon^2)^{p/2} / (\|dp\|^2 + \varepsilon^2)^p$
/// with $\hat{N}$ held fixed.
#[inline]
pub fn tangent_point_monotone_grad<S: Scalar>(
    dp: Vec3<S>,
    normal: Vec3<S>,
    eps: S,
    p: S,
) -> Vec3<S> {
    let n_len = (normal[0].to_f64().powi(2)
        + normal[1].to_f64().powi(2)
        + normal[2].to_f64().powi(2))
    .sqrt();
    if n_len <= 1e-18 {
        return Vec3::ZERO;
    }
    let inv_n = 1.0 / n_len;
    let nx = normal[0].to_f64() * inv_n;
    let ny = normal[1].to_f64() * inv_n;
    let nz = normal[2].to_f64() * inv_n;

    let dx = dp[0].to_f64();
    let dy = dp[1].to_f64();
    let dz = dp[2].to_f64();

    let ndp = nx * dx + ny * dy + nz * dz;
    let e = eps.to_f64();
    let e2 = e * e;
    let u = ndp * ndp + e2;
    let v = dx * dx + dy * dy + dz * dz + e2;
    if u <= 1e-32 || v <= 1e-32 {
        return Vec3::ZERO;
    }

    let pf = p.to_f64();
    let k = u.powf(0.5 * pf) / v.powf(pf);
    let scale = pf * k;
    let c_n = ndp / u;
    let c_r = 2.0 / v;
    Vec3::new(
        S::from_f64(scale * (c_n * nx - c_r * dx)),
        S::from_f64(scale * (c_n * ny - c_r * dy)),
        S::from_f64(scale * (c_n * nz - c_r * dz)),
    )
}

/// Exact $\mathrm{Hess}_{dp}$ of $K_{\mathrm{mono}} = ((\hat{N}\cdot dp)^2 + \varepsilon^2)^{p/2} / (\|dp\|^2 + \varepsilon^2)^p$
/// with $\hat{N}$ held fixed.
#[inline]
pub fn tangent_point_monotone_hessian<S: Scalar>(
    dp: Vec3<S>,
    normal: Vec3<S>,
    eps: S,
    p: S,
) -> [[S; 3]; 3] {
    let n_len = (normal[0].to_f64().powi(2)
        + normal[1].to_f64().powi(2)
        + normal[2].to_f64().powi(2))
    .sqrt();
    if n_len <= 1e-18 {
        return [[S::ZERO; 3]; 3];
    }
    let d = [dp[0].to_f64(), dp[1].to_f64(), dp[2].to_f64()];
    let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    let e = eps.to_f64();
    let e2 = e * e;
    let inv_n = 1.0 / n_len;
    let n = [
        normal[0].to_f64() * inv_n,
        normal[1].to_f64() * inv_n,
        normal[2].to_f64() * inv_n,
    ];
    let ndp = n[0] * d[0] + n[1] * d[1] + n[2] * d[2];
    let f2 = ndp * ndp;
    let u = f2 + e2;
    let v = r2 + e2;
    if u <= 1e-32 || v <= 1e-32 {
        return [[S::ZERO; 3]; 3];
    }
    let pf = p.to_f64();
    let k = u.powf(0.5 * pf) / v.powf(pf);
    let inv_u = 1.0 / u;
    let inv_v = 1.0 / v;
    let a_n = (e2 - f2) * inv_u * inv_u;
    let c_r = 2.0 * inv_v;
    let b_r = 4.0 * inv_v * inv_v;
    let w = [
        pf * (ndp * inv_u * n[0] - c_r * d[0]),
        pf * (ndp * inv_u * n[1] - c_r * d[1]),
        pf * (ndp * inv_u * n[2] - c_r * d[2]),
    ];

    let mut h = [[S::ZERO; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let delta = if i == j { c_r } else { 0.0 };
            let val = k * (w[i] * w[j] + pf * (a_n * n[i] * n[j] - delta + b_r * d[i] * d[j]));
            if !val.is_finite() {
                return [[S::ZERO; 3]; 3];
            }
            h[i][j] = S::from_f64(val);
        }
    }
    h
}

/// Cauchy-regularized tangent-point density:
///
/// $$K(dp, \hat{N}) = \frac{|\hat{N}\cdot dp|^p}{(\|dp\|^2 + \varepsilon^2)^p}$$
#[inline]
pub fn tangent_point_cauchy_density<S: Scalar>(
    dp: Vec3<S>,
    normal: Vec3<S>,
    eps: S,
    p: S,
) -> S {
    let n_len = (normal[0].to_f64().powi(2)
        + normal[1].to_f64().powi(2)
        + normal[2].to_f64().powi(2))
    .sqrt();
    if n_len <= 1e-18 {
        return S::ZERO;
    }
    let inv_n = 1.0 / n_len;
    let ndp = (normal[0].to_f64() * dp[0].to_f64()
        + normal[1].to_f64() * dp[1].to_f64()
        + normal[2].to_f64() * dp[2].to_f64())
        * inv_n;
    let f = ndp.abs();
    let e = eps.to_f64();
    let r2_eps = dp.norm_sq().to_f64() + e * e;
    if r2_eps <= 1e-32 {
        return S::ZERO;
    }
    let pf = p.to_f64();
    S::from_f64(f.powf(pf) / r2_eps.powf(pf))
}

/// Exact $\nabla_{dp}$ of Cauchy $K = |\hat{N}\cdot dp|^p / (\|dp\|^2 + \varepsilon^2)^p$
/// with $\hat{N}$ held fixed.
#[inline]
pub fn tangent_point_cauchy_grad<S: Scalar>(dp: Vec3<S>, normal: Vec3<S>, eps: S, p: S) -> Vec3<S> {
    let n_len = (normal[0].to_f64().powi(2)
        + normal[1].to_f64().powi(2)
        + normal[2].to_f64().powi(2))
    .sqrt();
    if n_len <= 1e-18 {
        return Vec3::ZERO;
    }
    let inv_n = 1.0 / n_len;
    let nx = normal[0].to_f64() * inv_n;
    let ny = normal[1].to_f64() * inv_n;
    let nz = normal[2].to_f64() * inv_n;

    let dx = dp[0].to_f64();
    let dy = dp[1].to_f64();
    let dz = dp[2].to_f64();

    let ndp = nx * dx + ny * dy + nz * dz;
    let f2 = ndp * ndp;
    if f2 < 1e-32 {
        return Vec3::ZERO;
    }

    let e = eps.to_f64();
    let r2_eps = dx * dx + dy * dy + dz * dz + e * e;
    let pf = p.to_f64();
    let k = f2.powf(0.5 * pf) / r2_eps.powf(pf);
    let scale = pf * k;

    let inv_ndp = 1.0 / ndp;
    let inv_r2_2 = 2.0 / r2_eps;
    Vec3::new(
        S::from_f64(scale * (nx * inv_ndp - inv_r2_2 * dx)),
        S::from_f64(scale * (ny * inv_ndp - inv_r2_2 * dy)),
        S::from_f64(scale * (nz * inv_ndp - inv_r2_2 * dz)),
    )
}

/// Exact $\mathrm{Hess}_{dp}$ of Cauchy $K = |\hat{N}\cdot dp|^p / (\|dp\|^2 + \varepsilon^2)^p$
/// on the $\hat{N}\cdot dp \neq 0$ chart (`weight_functions.hpp:471-549`, SymPy verified).
#[inline]
pub fn tangent_point_cauchy_hessian<S: Scalar>(
    dp: Vec3<S>,
    normal: Vec3<S>,
    eps: S,
    p: S,
) -> [[S; 3]; 3] {
    let n_len = (normal[0].to_f64().powi(2)
        + normal[1].to_f64().powi(2)
        + normal[2].to_f64().powi(2))
    .sqrt();
    if n_len <= 1e-18 || dp.norm_sq().to_f64() <= 1e-32 {
        return [[S::ZERO; 3]; 3];
    }
    let x = dp[0].to_f64();
    let y = dp[1].to_f64();
    let z = dp[2].to_f64();
    let inv_n = 1.0 / n_len;
    let mut nx = normal[0].to_f64() * inv_n;
    let mut ny = normal[1].to_f64() * inv_n;
    let mut nz = normal[2].to_f64() * inv_n;

    let mut x3 = nx * x + ny * y + nz * z;
    if x3.abs() <= 1e-16 {
        return [[S::ZERO; 3]; 3];
    }
    if x3 < 0.0 {
        nx = -nx;
        ny = -ny;
        nz = -nz;
        x3 = -x3;
    }

    let x0 = nx * x;
    let x1 = ny * y;
    let x2 = nz * z;
    let x4 = x * x;
    let x5 = y * y;
    let x6 = z * z;
    let e = eps.to_f64();
    let x7 = e * e + x4 + x5 + x6;
    if x7 <= 1e-32 {
        return [[S::ZERO; 3]; 3];
    }
    let pf = p.to_f64();
    let x8 = x3.powf(pf) * x7.powf(-pf);
    let x9 = pf * x8;
    let x10 = 1.0 / x7;
    let x11 = 2.0 * x10;
    let x12 = -x11 * x9;
    let x13 = x3.powi(-2);
    let x14 = nx * nx * x13;
    let x15 = pf * pf * x8;
    let x16 = 4.0 / (x7 * x7);
    let x17 = x16 * x4;
    let x18 = 1.0 / x3;
    let x19 = x15 * x18;
    let x20 = 4.0 * x10 * x19;
    let x21 = nx * x13;
    let x22 = x21 * x9;
    let x23 = ny * x15;
    let x24 = x * x16;
    let x25 = x24 * y;
    let x26 = x11 * y;
    let x27 = nx * x19;
    let x28 = x * x11 * x18;
    let x29 = -ny * x22 + x15 * x25 + x21 * x23 - x23 * x28 + x25 * x9 - x26 * x27;
    let x30 = nz * x15;
    let x31 = x24 * z;
    let x32 = x11 * z;
    let x33 = -nz * x22 + x15 * x31 + x21 * x30 - x27 * x32 - x28 * x30 + x31 * x9;
    let x34 = ny * ny * x13;
    let x35 = x16 * x5;
    let x36 = nz * x13;
    let x37 = x16 * y * z;
    let x38 = -ny * x36 * x9 + x15 * x37 - x18 * x23 * x32 - x18 * x26 * x30 + x23 * x36 + x37 * x9;
    let x39 = nz * nz * x13;
    let x40 = x16 * x6;

    let h = [
        [-x0 * x20 + x12 + x14 * x15 - x14 * x9 + x15 * x17 + x17 * x9, x29, x33],
        [x29, -x1 * x20 + x12 + x15 * x34 + x15 * x35 - x34 * x9 + x35 * x9, x38],
        [x33, x38, x12 + x15 * x39 + x15 * x40 - x2 * x20 - x39 * x9 + x40 * x9],
    ];
    if !h[0][0].is_finite() || !h[1][1].is_finite() || !h[2][2].is_finite() {
        return [[S::ZERO; 3]; 3];
    }
    h.map(|row| row.map(S::from_f64))
}

#[inline]
fn mat3_mul_vec3<S: Scalar>(m: &[[S; 3]; 3], v: Vec3<S>) -> Vec3<S> {
    Vec3::new(
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )
}

/// Normal vector of tangent `t` pointing in the plane spanned by `(t, dp)`, matching
/// `tangent_point_integrators.hpp`: `(T x dp).normalized().cross(T).normalized()`.
#[inline]
fn curve_normal_toward<S: Scalar>(t_unit: Vec3<S>, dp: Vec3<S>) -> Option<Vec3<S>> {
    let dp2 = dp.norm_sq().to_f64();
    let c = t_unit.cross(dp);
    let c2 = c.norm_sq().to_f64();
    if dp2 <= 1e-32 || c2 <= 1e-18 * dp2 {
        return None;
    }
    let b = c / S::from_f64(c2.sqrt());
    let n = b.cross(t_unit);
    let n2 = n.norm_sq().to_f64();
    if n2 < 1e-32 {
        return None;
    }
    Some(n / S::from_f64(n2.sqrt()))
}

/// L2 tangent-point evaluator over 1D/1.5D filaments (`CovDirTree<2, S>`).
#[derive(Clone, Debug)]
pub struct TangentPointFilamentField<S: Scalar = f64> {
    pub tree: CovDirTree<2, S>,
    pub com_pyramid: Pyramid<(S, Vec3<S>), ComMoment<S>>,
    pub weight_pyramid: Pyramid<S, S>,
    pub centers_orig: Vec<Vec3<S>>,
    pub weights_orig: Vec<S>,
    pub tangents_orig: Vec<Vec3<S>>,
    pub kernel: TpKernelKind,
}

impl<S: Scalar> TangentPointFilamentField<S> {
    pub fn from_view(view: &SourceView<2, S>) -> Self {
        Self::from_view_with_weights(view, &view.measures)
    }

    pub fn from_view_with_weights(view: &SourceView<2, S>, weights: &[S]) -> Self {
        assert_eq!(weights.len(), view.len());
        let tree = CovDirTree::<2, S>::from_simplices(view.vertices.clone(), view.adjacency.clone());
        let com_inputs: Vec<(S, Vec3<S>)> = weights
            .iter()
            .zip(view.centroids.iter())
            .map(|(&w, &c)| (w, c))
            .collect();
        let com_pyramid =
            Pyramid::<(S, Vec3<S>), ComMoment<S>>::build_from_orig::<S, _, ComOp<S>>(
                &tree,
                &com_inputs,
            );
        let weight_pyramid =
            Pyramid::<S, S>::build_from_orig::<S, _, SumScalar<S>>(&tree, weights);
        Self {
            tree,
            com_pyramid,
            weight_pyramid,
            centers_orig: view.centroids.clone(),
            weights_orig: weights.to_vec(),
            tangents_orig: view.frames.clone(),
            kernel: TpKernelKind::default(),
        }
    }

    pub fn with_kernel(mut self, kernel: TpKernelKind) -> Self {
        self.kernel = kernel;
        self
    }

    #[cfg(feature = "asawa")]
    pub fn from_asawa_filament(shell: &asawa::Shell) -> Self {
        let view = SourceView::<2, S>::from_asawa_shell(shell);
        Self::from_view(&view)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn pair_energy(
        kernel: TpKernelKind,
        pi: Vec3<S>,
        ti: Vec3<S>,
        pj: Vec3<S>,
        wj: S,
        tj: Vec3<S>,
        eps: S,
        p: S,
    ) -> S {
        let dp = pj - pi;
        let (Some(ni), Some(nj)) = (curve_normal_toward(ti, dp), curve_normal_toward(tj, dp)) else {
            return S::ZERO;
        };
        let (ki, kj) = match kernel {
            TpKernelKind::Monotone => (
                tangent_point_monotone_density(-dp, ni, eps, p),
                tangent_point_monotone_density(dp, nj, eps, p),
            ),
            TpKernelKind::Cauchy => (
                tangent_point_cauchy_density(-dp, ni, eps, p),
                tangent_point_cauchy_density(dp, nj, eps, p),
            ),
        };
        S::HALF * wj * (ki + kj)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn pair_grad(
        kernel: TpKernelKind,
        pi: Vec3<S>,
        wi: S,
        ti: Vec3<S>,
        pj: Vec3<S>,
        wj: S,
        tj: Vec3<S>,
        eps: S,
        p: S,
    ) -> Vec3<S> {
        let dp = pj - pi;
        let (Some(ni), Some(nj)) = (curve_normal_toward(ti, dp), curve_normal_toward(tj, dp)) else {
            return Vec3::ZERO;
        };
        let (gi, gj) = match kernel {
            TpKernelKind::Monotone => (
                tangent_point_monotone_grad(-dp, ni, eps, p),
                tangent_point_monotone_grad(dp, nj, eps, p),
            ),
            TpKernelKind::Cauchy => (
                tangent_point_cauchy_grad(-dp, ni, eps, p),
                tangent_point_cauchy_grad(dp, nj, eps, p),
            ),
        };
        (gi - gj) * (S::HALF * wi * wj)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn pair_hess_vec(
        kernel: TpKernelKind,
        pi: Vec3<S>,
        wi: S,
        ti: Vec3<S>,
        vi: Vec3<S>,
        pj: Vec3<S>,
        wj: S,
        tj: Vec3<S>,
        vj: Vec3<S>,
        eps: S,
        p: S,
    ) -> Vec3<S> {
        let dp = pj - pi;
        let (Some(ni), Some(nj)) = (curve_normal_toward(ti, dp), curve_normal_toward(tj, dp)) else {
            return Vec3::ZERO;
        };
        let dv = vj - vi;
        let (hi, hj) = match kernel {
            TpKernelKind::Monotone => (
                tangent_point_monotone_hessian(-dp, ni, eps, p),
                tangent_point_monotone_hessian(dp, nj, eps, p),
            ),
            TpKernelKind::Cauchy => (
                tangent_point_cauchy_hessian(-dp, ni, eps, p),
                tangent_point_cauchy_hessian(dp, nj, eps, p),
            ),
        };
        let gj = mat3_mul_vec3(&hj, dv);
        let gi = mat3_mul_vec3(&hi, -dv);
        (gi - gj) * (S::HALF * wi * wj)
    }

    /// Evaluate Cauchy L2 tangent-point energy density at query positions `queries_p`.
    #[allow(clippy::too_many_arguments)]
    pub fn energy_batch(
        &self,
        queries_p: &[Vec3<S>],
        queries_t: &[Vec3<S>],
        eps: S,
        p: S,
        box_eps: S,
        cone_eps: S,
    ) -> (Vec<S>, TraverseStats) {
        assert_eq!(queries_p.len(), queries_t.len());
        let opening = CovDirOpening { box_eps, cone_eps };
        eval_batch(
            &self.tree,
            queries_p,
            &opening,
            || S::ZERO,
            |a, b| a + b,
            |qi, nid, q| {
                let pj = self.com_pyramid.node_val(nid).com();
                let wj = self.weight_pyramid.node_val(nid);
                let tj = self.tree.mu_dir[nid];
                Self::pair_energy(self.kernel, *q, queries_t[qi].normalized(), pj, wj, tj, eps, p)
            },
            |qi, _, orig, q| {
                Self::pair_energy(
                    self.kernel,
                    *q,
                    queries_t[qi].normalized(),
                    self.centers_orig[orig],
                    self.weights_orig[orig],
                    self.tangents_orig[orig],
                    eps,
                    p,
                )
            },
        )
    }

    /// Evaluate Cauchy L2 tangent-point gradient using `CovDirTree` Barnes-Hut (`box_eps <= 0` for exact).
    #[allow(clippy::too_many_arguments)]
    pub fn gradient_batch(
        &self,
        queries_p: &[Vec3<S>],
        queries_w: &[S],
        queries_t: &[Vec3<S>],
        eps: S,
        p: S,
        box_eps: S,
        cone_eps: S,
    ) -> (Vec<Vec3<S>>, TraverseStats) {
        assert_eq!(queries_p.len(), queries_w.len());
        assert_eq!(queries_p.len(), queries_t.len());
        let opening = CovDirOpening { box_eps, cone_eps };
        eval_batch(
            &self.tree,
            queries_p,
            &opening,
            || Vec3::ZERO,
            |a, b| a + b,
            |qi, nid, q| {
                let pj = self.com_pyramid.node_val(nid).com();
                let wj = self.weight_pyramid.node_val(nid);
                let tj = self.tree.mu_dir[nid];
                Self::pair_grad(
                    self.kernel,
                    *q,
                    queries_w[qi],
                    queries_t[qi].normalized(),
                    pj,
                    wj,
                    tj,
                    eps,
                    p,
                )
            },
            |qi, _, orig, q| {
                Self::pair_grad(
                    self.kernel,
                    *q,
                    queries_w[qi],
                    queries_t[qi].normalized(),
                    self.centers_orig[orig],
                    self.weights_orig[orig],
                    self.tangents_orig[orig],
                    eps,
                    p,
                )
            },
        )
    }

    /// Exact $\varepsilon = 0$ gradient oracle.
    pub fn gradient_exact(
        &self,
        queries_p: &[Vec3<S>],
        queries_w: &[S],
        queries_t: &[Vec3<S>],
        eps: S,
        p: S,
    ) -> Vec<Vec3<S>> {
        assert_eq!(queries_p.len(), queries_w.len());
        assert_eq!(queries_p.len(), queries_t.len());
        let indices: Vec<usize> = (0..queries_p.len()).collect();
        eval_batch_exact(
            &self.tree,
            &indices,
            || Vec3::ZERO,
            |a, b| a + b,
            |_, _, orig, &qi| {
                Self::pair_grad(
                    self.kernel,
                    queries_p[qi],
                    queries_w[qi],
                    queries_t[qi].normalized(),
                    self.centers_orig[orig],
                    self.weights_orig[orig],
                    self.tangents_orig[orig],
                    eps,
                    p,
                )
            },
        )
    }

    /// Matrix-free exact Hessian-vector product on Cauchy TP leaves (`tangent_point_integrators.hpp:122`).
    #[allow(clippy::too_many_arguments)]
    pub fn hessian_vec_exact(
        &self,
        queries_p: &[Vec3<S>],
        queries_w: &[S],
        queries_t: &[Vec3<S>],
        queries_v: &[Vec3<S>],
        src_v: &[Vec3<S>],
        eps: S,
        p: S,
    ) -> Vec<Vec3<S>> {
        assert_eq!(queries_p.len(), queries_w.len());
        assert_eq!(queries_p.len(), queries_t.len());
        assert_eq!(queries_p.len(), queries_v.len());
        assert_eq!(src_v.len(), self.centers_orig.len());
        let indices: Vec<usize> = (0..queries_p.len()).collect();
        eval_batch_exact(
            &self.tree,
            &indices,
            || Vec3::ZERO,
            |a, b| a + b,
            |_, _, orig, &qi| {
                Self::pair_hess_vec(
                    self.kernel,
                    queries_p[qi],
                    queries_w[qi],
                    queries_t[qi].normalized(),
                    queries_v[qi],
                    self.centers_orig[orig],
                    self.weights_orig[orig],
                    self.tangents_orig[orig],
                    src_v[orig],
                    eps,
                    p,
                )
            },
        )
    }
}

/// L2 tangent-point evaluator over 2D triangle surfaces (`CovDirTree<3, S>`).
#[derive(Clone, Debug)]
pub struct TangentPointSurfaceField<S: Scalar = f64> {
    pub tree: CovDirTree<3, S>,
    pub com_pyramid: Pyramid<(S, Vec3<S>), ComMoment<S>>,
    pub area_pyramid: Pyramid<S, S>,
    pub centers_orig: Vec<Vec3<S>>,
    pub areas_orig: Vec<S>,
    pub normals_orig: Vec<Vec3<S>>,
    pub kernel: TpKernelKind,
}

impl<S: Scalar> TangentPointSurfaceField<S> {
    pub fn from_view(view: &SourceView<3, S>) -> Self {
        let tree = CovDirTree::<3, S>::from_simplices(view.vertices.clone(), view.adjacency.clone());
        let com_inputs: Vec<(S, Vec3<S>)> = view
            .measures
            .iter()
            .zip(view.centroids.iter())
            .map(|(&a, &c)| (a, c))
            .collect();
        let com_pyramid =
            Pyramid::<(S, Vec3<S>), ComMoment<S>>::build_from_orig::<S, _, ComOp<S>>(
                &tree,
                &com_inputs,
            );
        let area_pyramid =
            Pyramid::<S, S>::build_from_orig::<S, _, SumScalar<S>>(&tree, &view.measures);
        let normals_orig: Vec<Vec3<S>> = view
            .frames
            .iter()
            .map(|&av| {
                let l = av.norm();
                if l > S::TINY {
                    av / l
                } else {
                    Vec3::UNIT_Z
                }
            })
            .collect();
        Self {
            tree,
            com_pyramid,
            area_pyramid,
            centers_orig: view.centroids.clone(),
            areas_orig: view.measures.clone(),
            normals_orig,
            kernel: TpKernelKind::default(),
        }
    }

    pub fn with_kernel(mut self, kernel: TpKernelKind) -> Self {
        self.kernel = kernel;
        self
    }

    #[cfg(feature = "asawa")]
    pub fn from_asawa_shell(shell: &asawa::Shell) -> Self {
        let view = SourceView::<3, S>::from_asawa_shell(shell);
        Self::from_view(&view)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gradient_batch(
        &self,
        queries_p: &[Vec3<S>],
        queries_w: &[S],
        queries_n: &[Vec3<S>],
        eps: S,
        p: S,
        box_eps: S,
        cone_eps: S,
    ) -> (Vec<Vec3<S>>, TraverseStats) {
        assert_eq!(queries_p.len(), queries_w.len());
        assert_eq!(queries_p.len(), queries_n.len());
        let opening = CovDirOpening { box_eps, cone_eps };
        eval_batch(
            &self.tree,
            queries_p,
            &opening,
            || Vec3::ZERO,
            |a, b| a + b,
            |qi, nid, q| {
                let dp = self.com_pyramid.node_val(nid).com() - *q;
                let wj = self.area_pyramid.node_val(nid);
                let nj = self.tree.mu_dir[nid];
                let (gi, gj) = match self.kernel {
                    TpKernelKind::Monotone => (
                        tangent_point_monotone_grad(-dp, queries_n[qi], eps, p),
                        tangent_point_monotone_grad(dp, nj, eps, p),
                    ),
                    TpKernelKind::Cauchy => (
                        tangent_point_cauchy_grad(-dp, queries_n[qi], eps, p),
                        tangent_point_cauchy_grad(dp, nj, eps, p),
                    ),
                };
                (gi - gj) * (S::HALF * queries_w[qi] * wj)
            },
            |qi, _, orig, q| {
                let dp = self.centers_orig[orig] - *q;
                let wj = self.areas_orig[orig];
                let nj = self.normals_orig[orig];
                let (gi, gj) = match self.kernel {
                    TpKernelKind::Monotone => (
                        tangent_point_monotone_grad(-dp, queries_n[qi], eps, p),
                        tangent_point_monotone_grad(dp, nj, eps, p),
                    ),
                    TpKernelKind::Cauchy => (
                        tangent_point_cauchy_grad(-dp, queries_n[qi], eps, p),
                        tangent_point_cauchy_grad(dp, nj, eps, p),
                    ),
                };
                (gi - gj) * (S::HALF * queries_w[qi] * wj)
            },
        )
    }

    pub fn gradient_exact(
        &self,
        queries_p: &[Vec3<S>],
        queries_w: &[S],
        queries_n: &[Vec3<S>],
        eps: S,
        p: S,
    ) -> Vec<Vec3<S>> {
        self.gradient_batch(queries_p, queries_w, queries_n, eps, p, S::ZERO, S::ZERO)
            .0
    }
}
