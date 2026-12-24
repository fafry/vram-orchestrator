//! Coordinate Auto-Tuner for Dense and MoE models built on top of `solver.rs` and `benchmark/`.

pub mod engine;
pub mod search_space;
pub mod tier_policy;
pub mod types;

pub use engine::{AutoTuner, OptimizeRequest};
pub use search_space::{
    generate_phase1_candidates, generate_phase2_candidates, phase1_trial_cap, plan_dry_candidates,
    BackendCapabilities,
};
pub use tier_policy::{detect_windows_wddm, TierTuningPolicy};
pub use types::{
    detect_extra_args_conflicts, strip_conflicting_extra_args, CandidatePhase, CandidatePlan,
    KvQuant, OptimizationResult, OptimizeProgressEvent, PredictionAccuracySummary, TrialRecord,
    TrialStatus, TuningBudget, TuningConfig, TuningGoal, TuningPhase,
};
