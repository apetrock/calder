//! Composable, GPU/WGSL-ready Barnes-Hut treecode engine and field integrators.
//!
//! Named for **Alexander Calder** (1898–1976), American sculptor best known for originating the
//! kinetic mobile. Calder's mobiles used the wind to make invisible air currents and spatial forces
//! tangible through balanced hierarchical arms — directly mirroring how a Barnes-Hut treecode
//! aggregates bottom-up moments across nested tree nodes to evaluate invisible long-range fields
//! (`fast_winding`, `fast_sdf`, Biot-Savart / vorticity flows, and Cauchy-core tangent-point
//! repulsion) over 2D surfaces and 1.5D filament graphs.

pub mod biot_savart;
pub mod hss;
pub mod kernel;
pub mod pyramid;
pub mod tangent_point;
pub mod topology;
pub mod treecode;
pub mod views;
pub mod winding;

pub use biot_savart::{biot_savart_pair, biot_savart_pair_with_jacobian, BiotSavartField};
pub use hss::{DenseMat, HssConfig, HssMatrix, HssTree, HssUlvFactor};
pub use kernel::{BvhPolicy, CovDirPolicy, SourceHierarchy, TreecodeKernel};
pub use pyramid::{ComMoment, ComOp, OuterFrameOp, Pyramid, PyramidOp, SumMat3, SumScalar, SumVec3};
pub use tangent_point::{
    tangent_point_cauchy_density, tangent_point_cauchy_grad, tangent_point_cauchy_hessian,
    tangent_point_monotone_density, tangent_point_monotone_grad, tangent_point_monotone_hessian,
    TangentPointFilamentField, TangentPointSurfaceField, TpKernelKind,
};
pub use topology::{compute_bfs_order, RadixTopology, TopologyRef};
pub use treecode::{
    eval_batch, eval_batch_exact, eval_query, BhOpening, BilinearContactOpening, BvhDiagOpening,
    CovDirOpening, ExactOpening, ExcludeBoxOpening, OpeningRule, ScalarHint, TraverseStats,
};
pub use views::{FilamentView, SourceView, SurfaceView};
pub use winding::{fast_sdf, fast_winding, solid_angle_triangle, FastWindingField};
