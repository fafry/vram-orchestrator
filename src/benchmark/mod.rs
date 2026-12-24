//! Empirical Benchmark Engine for `vram-orchestrator`.
//!
//! Measures real startup time, prefill/decode throughput, TTFT, and peak VRAM/RAM usage
//! for a given launch plan against either a real `llama-server` process or any
//! [`crate::supervisor::BackendRunner`] implementation.

pub mod engine;
pub mod metrics;
pub mod runner;

pub use engine::{
    aggregate_samples, aggregate_samples_with_debounce, BenchmarkEngine, BenchmarkRequest,
    ResourceBaseline, ResourcePeak,
};
pub use metrics::{
    build_deterministic_prompt, classify_failure_from_stderr, median, min_max, tps_spread_ratio,
    BenchProgressStage, BenchmarkEnvironment, BenchmarkFailure, BenchmarkResult, BenchmarkSpec,
    SingleRunSample, TPS_SPREAD_WARNING_THRESHOLD, WARMUP_MAX_GEN_TOKENS,
};
pub use runner::{
    classify_supervisor_error, extract_first_delta_text_present, run_sse_request,
    run_sse_request_with_auth, spawn_resource_monitor_guarded, ResourceMonitorGuard, SseRunOutput,
};
