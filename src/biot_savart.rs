//! Regularized Biot-Savart velocity field and spatial Jacobian treecodes over
//! 2D vortex sheets and 1D/1.5D vortex filaments.

use std::f64::consts::PI;

use arp::{BvhTree, Morton64, MortonEncode, MortonKey, Scalar, Vec3};

use crate::pyramid::{ComMoment, ComOp, Pyramid, PyramidOp, SumMat3, SumVec3};
use crate::treecode::{eval_batch, eval_batch_exact, BhOpening};
use crate::views::SourceView;

/// Regularized Biot-Savart contribution from one lumped/leaf moment `(src, omega)`:
///
/// $$B(q) = \frac{1}{4\pi\,(\|q - p\|^2 + a^2)^{3/2}}\;\omega \times (q - p)$$
#[inline]
pub fn biot_savart_pair<S: Scalar>(query: Vec3<S>, src: Vec3<S>, omega: Vec3<S>, core_a: S) -> Vec3<S> {
    let rx = query[0].to_f64() - src[0].to_f64();
    let ry = query[1].to_f64() - src[1].to_f64();
    let rz = query[2].to_f64() - src[2].to_f64();
    let a = core_a.to_f64();
    let s = rx * rx + ry * ry + rz * rz + a * a;
    if s <= 1e-36 {
        return Vec3::ZERO;
    }
    let inv_4pi_s32 = 1.0 / (4.0 * PI * s * s.sqrt());

    let wx = omega[0].to_f64();
    let wy = omega[1].to_f64();
    let wz = omega[2].to_f64();
    let cx = wy * rz - wz * ry;
    let cy = wz * rx - wx * rz;
    let cz = wx * ry - wy * rx;

    Vec3::new(
        S::from_f64(inv_4pi_s32 * cx),
        S::from_f64(inv_4pi_s32 * cy),
        S::from_f64(inv_4pi_s32 * cz),
    )
}

/// Regularized Biot-Savart field and analytical spatial Jacobian $\nabla_q B(q)$
/// (row-major `J[row][col] = d B_row / d q_col`).
#[inline]
pub fn biot_savart_pair_with_jacobian<S: Scalar>(
    query: Vec3<S>,
    src: Vec3<S>,
    omega: Vec3<S>,
    core_a: S,
) -> (Vec3<S>, [[S; 3]; 3]) {
    let rx = query[0].to_f64() - src[0].to_f64();
    let ry = query[1].to_f64() - src[1].to_f64();
    let rz = query[2].to_f64() - src[2].to_f64();
    let a = core_a.to_f64();
    let s = rx * rx + ry * ry + rz * rz + a * a;
    if s <= 1e-36 {
        return (Vec3::ZERO, [[S::ZERO; 3]; 3]);
    }
    let inv_4pi_s32 = 1.0 / (4.0 * PI * s * s.sqrt());
    let inv_s52_3 = 3.0 * inv_4pi_s32 / s;

    let wx = omega[0].to_f64();
    let wy = omega[1].to_f64();
    let wz = omega[2].to_f64();
    let cx = wy * rz - wz * ry;
    let cy = wz * rx - wx * rz;
    let cz = wx * ry - wy * rx;

    let b = Vec3::new(
        S::from_f64(inv_4pi_s32 * cx),
        S::from_f64(inv_4pi_s32 * cy),
        S::from_f64(inv_4pi_s32 * cz),
    );

    // J = skew(inv_4pi_s32 * omega) - 3 * inv_4pi_s52 * (omega x r) * r^T
    let c = [cx, cy, cz];
    let r = [rx, ry, rz];
    let skew = [
        [0.0, -inv_4pi_s32 * wz, inv_4pi_s32 * wy],
        [inv_4pi_s32 * wz, 0.0, -inv_4pi_s32 * wx],
        [-inv_4pi_s32 * wy, inv_4pi_s32 * wx, 0.0],
    ];
    let mut jac = [[S::ZERO; 3]; 3];
    for row in 0..3 {
        for col in 0..3 {
            jac[row][col] = S::from_f64(skew[row][col] - inv_s52_3 * c[row] * r[col]);
        }
    }
    (b, jac)
}

/// Hierarchical Barnes-Hut Biot-Savart evaluator over `N`-simplex sources (`N=1, 2, 3`).
#[derive(Clone, Debug)]
pub struct BiotSavartField<const N: usize, S: Scalar = f64, M: MortonKey = Morton64> {
    pub tree: BvhTree<N, S, M>,
    pub omega_pyramid: Pyramid<Vec3<S>, Vec3<S>>,
    pub com_pyramid: Pyramid<(S, Vec3<S>), ComMoment<S>>,
    pub centroids_orig: Vec<Vec3<S>>,
    pub omega_orig: Vec<Vec3<S>>,
}

impl<const N: usize, S: Scalar, M: MortonEncode<S>> BiotSavartField<N, S, M> {
    /// Build from a [`SourceView`] and per-simplex weighted vorticity vector `omega[j]`.
    pub fn from_view_and_omega(view: &SourceView<N, S>, omega: &[Vec3<S>]) -> Self {
        assert_eq!(
            omega.len(),
            view.len(),
            "omega length ({}) must match SourceView len ({})",
            omega.len(),
            view.len()
        );
        let tree = BvhTree::<N, S, M>::from_mesh(&view.vertices, &view.adjacency);
        let omega_pyramid =
            Pyramid::<Vec3<S>, Vec3<S>>::build_from_orig::<S, _, SumVec3<S>>(&tree, omega);

        // Weight COM by |omega_j| when non-zero, falling back to simplex measure so
        // zero-vorticity clusters still maintain bounded geometric centers.
        let com_inputs: Vec<(S, Vec3<S>)> = omega
            .iter()
            .zip(view.measures.iter())
            .zip(view.centroids.iter())
            .map(|((&w, &m), &c)| {
                let w_mag = w.norm();
                let weight = if w_mag > S::TINY { w_mag } else { m.max(S::EPS) };
                (weight, c)
            })
            .collect();
        let com_pyramid = Pyramid::<(S, Vec3<S>), ComMoment<S>>::build_from_orig::<S, _, ComOp<S>>(
            &tree,
            &com_inputs,
        );

        Self {
            tree,
            omega_pyramid,
            com_pyramid,
            centroids_orig: view.centroids.clone(),
            omega_orig: omega.to_vec(),
        }
    }
}

impl<S: Scalar, M: MortonEncode<S>> BiotSavartField<2, S, M> {
    /// Build directly on a filament/edge view with uniform scalar circulation `gamma`
    /// ($\omega_j = \gamma\,\ell_j\,\hat{T}_j$).
    pub fn from_filament_circulation(view: &SourceView<2, S>, gamma: S) -> Self {
        let omega: Vec<Vec3<S>> = view
            .measures
            .iter()
            .zip(view.frames.iter())
            .map(|(&len, &t)| t * (gamma * len))
            .collect();
        Self::from_view_and_omega(view, &omega)
    }

    #[cfg(feature = "asawa")]
    pub fn from_asawa_filament(shell: &asawa::Shell, gamma: S) -> Self {
        let view = SourceView::<2, S>::from_asawa_shell(shell);
        Self::from_filament_circulation(&view, gamma)
    }
}

impl<const N: usize, S: Scalar, M: MortonEncode<S>> BiotSavartField<N, S, M> {
    pub fn eval_batch(&self, queries: &[Vec3<S>], core_a: S, bh_eps: S) -> Vec<Vec3<S>> {
        let opening = BhOpening { eps: bh_eps };
        let (vals, _) = eval_batch(
            &self.tree,
            queries,
            &opening,
            || Vec3::ZERO,
            |a, b| a + b,
            |_, nid, q| {
                let pj = self.com_pyramid.node_val(nid).com();
                let wj = self.omega_pyramid.node_val(nid);
                biot_savart_pair(*q, pj, wj, core_a)
            },
            |_, _, orig, q| {
                biot_savart_pair(*q, self.centroids_orig[orig], self.omega_orig[orig], core_a)
            },
        );
        vals
    }

    pub fn eval_with_jacobian_batch(
        &self,
        queries: &[Vec3<S>],
        core_a: S,
        bh_eps: S,
    ) -> Vec<(Vec3<S>, [[S; 3]; 3])> {
        let opening = BhOpening { eps: bh_eps };
        let (vals, _) = eval_batch(
            &self.tree,
            queries,
            &opening,
            || (Vec3::ZERO, [[S::ZERO; 3]; 3]),
            |(ba, ja), (bb, jb)| (ba + bb, SumMat3::<S>::combine(ja, jb)),
            |_, nid, q| {
                let pj = self.com_pyramid.node_val(nid).com();
                let wj = self.omega_pyramid.node_val(nid);
                biot_savart_pair_with_jacobian(*q, pj, wj, core_a)
            },
            |_, _, orig, q| {
                biot_savart_pair_with_jacobian(
                    *q,
                    self.centroids_orig[orig],
                    self.omega_orig[orig],
                    core_a,
                )
            },
        );
        vals
    }

    pub fn eval_exact(&self, queries: &[Vec3<S>], core_a: S) -> Vec<Vec3<S>> {
        eval_batch_exact(
            &self.tree,
            queries,
            || Vec3::ZERO,
            |a, b| a + b,
            |_, _, orig, q| {
                biot_savart_pair(*q, self.centroids_orig[orig], self.omega_orig[orig], core_a)
            },
        )
    }
}
