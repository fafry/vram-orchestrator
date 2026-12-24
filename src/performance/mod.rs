//! Pure-Rust Performance Model for predicting TPS, VRAM corrections, OOM risk, and confidence.
//!
//! Uses only standard-library `f64` math (weighted similarity kNN + 11×11 Ridge regression)
//! with zero C/BLAS/ONNX dependencies.

pub mod features;
pub mod model;
pub mod regression;
pub mod similarity;

pub use features::PerfFeatures;
pub use model::{
    confidence_level_for, ConfidenceLevel, PerformanceModel, PerformancePrediction,
    PredictionMethod,
};
pub use regression::{solve_linear_system, WeightedRidgeModel, AUG_DIM, RIDGE_DIM};
pub use similarity::{
    compute_oom_risk, config_similarity, hardware_similarity, model_similarity, sample_similarity,
    QueryContext,
};
