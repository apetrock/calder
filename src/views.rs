//! Domain geometry views projecting raw buffers or `asawa::Shell` into flat `arp`-ready simplices.

use arp::{Scalar, Vec3};

/// Flat geometric source view over `N`-simplices (`N=1` points, `N=2` edges, `N=3` triangles).
///
/// Decouples field integrators (`fast_winding`, `biot_savart`, `tangent_point`) from the
/// underlying mesh or graph representation, enabling zero-copy interop with `asawa::Shell`.
#[derive(Clone, Debug, Default)]
pub struct SourceView<const N: usize, S: Scalar = f64> {
    pub vertices: Vec<Vec3<S>>,
    pub adjacency: Vec<usize>,
    pub centroids: Vec<Vec3<S>>,
    /// Per-simplex scalar measure: `1` (`N=1`), edge length (`N=2`), or triangle area (`N=3`).
    pub measures: Vec<S>,
    /// Per-simplex directional vector: `UNIT_X` (`N=1`), unit tangent (`N=2`), or
    /// half cross-product area normal `0.5 * (x1 - x0) x (x2 - x0)` (`N=3`).
    pub frames: Vec<Vec3<S>>,
}

/// Type alias for a 2D triangle surface view (`N = 3`).
pub type SurfaceView<S = f64> = SourceView<3, S>;
/// Type alias for a 1.5D filament / graph edge view (`N = 2`).
pub type FilamentView<S = f64> = SourceView<2, S>;

impl<const N: usize, S: Scalar> SourceView<N, S> {
    #[inline]
    pub fn len(&self) -> usize {
        self.adjacency.len() / N
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.adjacency.len() < N
    }
}

impl<S: Scalar> SourceView<1, S> {
    /// Construct a point-cloud view with optional scalar weights (unit weights when empty).
    pub fn from_points(points: Vec<Vec3<S>>, weights: &[S]) -> Self {
        let n = points.len();
        assert!(
            weights.is_empty() || weights.len() == n,
            "weights length ({}) must be 0 or match points ({n})",
            weights.len()
        );
        let adjacency: Vec<usize> = (0..n).collect();
        let measures = if weights.is_empty() {
            vec![S::ONE; n]
        } else {
            weights.to_vec()
        };
        let frames = vec![Vec3::UNIT_X; n];
        Self {
            centroids: points.clone(),
            vertices: points,
            adjacency,
            measures,
            frames,
        }
    }
}

impl<S: Scalar> SourceView<2, S> {
    /// Construct a filament/edge view from vertex coordinates and flat `2 * M` edge pairs.
    pub fn from_edges(vertices: Vec<Vec3<S>>, adjacency: Vec<usize>) -> Self {
        assert_eq!(adjacency.len() % 2, 0, "edge adjacency must be even");
        let ne = adjacency.len() / 2;
        let mut centroids = Vec::with_capacity(ne);
        let mut measures = Vec::with_capacity(ne);
        let mut frames = Vec::with_capacity(ne);
        for e in 0..ne {
            let p0 = vertices[adjacency[2 * e]];
            let p1 = vertices[adjacency[2 * e + 1]];
            let d = p1 - p0;
            let len = d.norm();
            let dir = if len > S::TINY {
                d / len
            } else {
                Vec3::UNIT_X
            };
            centroids.push((p0 + p1) * S::HALF);
            measures.push(len);
            frames.push(dir);
        }
        Self {
            vertices,
            adjacency,
            centroids,
            measures,
            frames,
        }
    }
}

impl<S: Scalar> SourceView<3, S> {
    /// Construct a triangle surface view from vertex coordinates and flat `3 * F` indices.
    pub fn from_triangles(vertices: Vec<Vec3<S>>, adjacency: Vec<usize>) -> Self {
        assert_eq!(adjacency.len() % 3, 0, "triangle adjacency must be 3 * F");
        let nf = adjacency.len() / 3;
        let mut centroids = Vec::with_capacity(nf);
        let mut measures = Vec::with_capacity(nf);
        let mut frames = Vec::with_capacity(nf);
        for f in 0..nf {
            let x0 = vertices[adjacency[3 * f]];
            let x1 = vertices[adjacency[3 * f + 1]];
            let x2 = vertices[adjacency[3 * f + 2]];
            let area_vec = (x1 - x0).cross(x2 - x0) * S::HALF;
            centroids.push((x0 + x1 + x2) / S::THREE);
            measures.push(area_vec.norm());
            frames.push(area_vec);
        }
        Self {
            vertices,
            adjacency,
            centroids,
            measures,
            frames,
        }
    }
}

#[cfg(feature = "asawa")]
impl<S: Scalar> SourceView<3, S> {
    /// Project the live triangles of an [`asawa::Shell`] into a flat `SurfaceView<S>`.
    pub fn from_asawa_shell(shell: &asawa::Shell) -> Self {
        let vertices: Vec<Vec3<S>> = shell
            .positions
            .iter()
            .map(|p| Vec3::new(S::from_f64(p.x()), S::from_f64(p.y()), S::from_f64(p.z())))
            .collect();
        let mut adjacency = Vec::with_capacity(shell.live_face_count() * 3);
        for f in shell.live_face_ids() {
            let c0 = shell.face_begin[f] as usize;
            let corners = shell.face_corners_from(c0);
            if corners.len() == 3 {
                adjacency.push(shell.vert(corners[0]) as usize);
                adjacency.push(shell.vert(corners[1]) as usize);
                adjacency.push(shell.vert(corners[2]) as usize);
            }
        }
        Self::from_triangles(vertices, adjacency)
    }
}

#[cfg(feature = "asawa")]
impl<S: Scalar> SourceView<2, S> {
    /// Project all live undirected edges of an [`asawa::Shell`] (either a 2D surface wireframe
    /// or a 1.5D multi-strand graph shell) into a flat `FilamentView<S>`.
    pub fn from_asawa_shell(shell: &asawa::Shell) -> Self {
        let vertices: Vec<Vec3<S>> = shell
            .positions
            .iter()
            .map(|p| Vec3::new(S::from_f64(p.x()), S::from_f64(p.y()), S::from_f64(p.z())))
            .collect();
        let corners = shell.live_edge_corners();
        let mut adjacency = Vec::with_capacity(corners.len() * 2);
        for c in corners {
            let u = shell.vert(c) as usize;
            let v = shell.vert(asawa::Shell::other(c)) as usize;
            adjacency.push(u);
            adjacency.push(v);
        }
        Self::from_edges(vertices, adjacency)
    }
}
