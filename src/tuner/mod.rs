//! Coordinate Auto-Tuner for Dense and MoE models built on top of `solver.rs` and `benchmark/`.

pub mod engine;
pub mod search_space;
pub mod types;

pub use engine::{AutoTuner, OptimizeRequest};
pub use search_space::{
    generate_phase1_candidates, generate_phase2_candidates, phase1_trial_cap,
    plan_dry_candidates, BackendCapabilities,
};
pub use types::{
    CandidatePhase, CandidatePlan, KvQuant, OptimizationResult, TrialRecord, TrialStatus,
    TuningBudget, TuningConfig, TuningGoal,
};
