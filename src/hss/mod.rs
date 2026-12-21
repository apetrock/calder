//! Tree-HSS (Hierarchically Semi-Separable) matrix compression and $O(N r^2)$ ULV direct solver
//! over `calder::RadixTopology`.

pub mod dense;
pub mod matrix;
pub mod tree;
pub mod ulv;

pub use dense::DenseMat;
pub use matrix::{HssConfig, HssMatrix, HssNodeData};
pub use tree::{HssNode, HssTree};
pub use ulv::HssUlvFactor;
