//! Configuration, raw sample, environment snapshot, and aggregated result types
//! for the empirical Benchmark Engine.

use serde::{Deserialize, Serialize};

use crate::hardware::HardwareFingerprint;

pub const WARMUP_MAX_GEN_TOKENS: u32 = 48;
/// Minimum prompt token count used for warmup so CPU-offloaded MoE experts warm mmap pages.
pub const WARMUP_MIN_PROMPT_TOKENS: u32 = 128;
/// Relative TPS spread `(max - min) / median` above which `background_load_warning` is raised.
pub const TPS_SPREAD_WARNING_THRESHOLD: f64 = 0.20;

/// Specification for a reproducible benchmark series.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkSpec {
    /// Approximate target prompt size in tokens (deterministic structured prompt).
    pub prompt_tokens_target: u32,
    /// Maximum tokens generated per measured run.
    pub max_gen_tokens: u32,
    /// Number of warmup runs excluded from statistics (each uses prompt >= 128 tokens and 48 gen tokens).
    pub warmup_runs: u32,
    /// Number of measured runs aggregated via median/min/max.
    pub measured_runs: u32,
    pub temperature: f32,
    pub seed: i64,
    /// Background VRAM/RAM polling interval in milliseconds.
    pub poll_interval_ms: u64,
}

impl Default for BenchmarkSpec {
    fn default() -> Self {
        Self {
            prompt_tokens_target: 512,
            max_gen_tokens: 128,
            warmup_runs: 1,
            measured_runs: 3,
            temperature: 0.0,
            seed: 42,
            poll_interval_ms: 250,
        }
    }
}

/// Real-time execution stage reported by [`crate::benchmark::BenchmarkEngine::run_with_progress`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "stage", rename_all = "snake_case")]
pub enum BenchProgressStage {
    StartingBackend,
    Warmup,
    MeasuringRun { run: u32, total: u32 },
    StoppingBackend,
}

impl BenchProgressStage {
    /// Human-readable label suitable for Web UI and status summaries.
    pub fn display_label(&self) -> String {
        match self {
            Self::StartingBackend => "Starting backend".to_string(),
            Self::Warmup => "Warmup".to_string(),
            Self::MeasuringRun { run, total } => format!("Run {run}/{total}"),
            Self::StoppingBackend => "Stopping backend".to_string(),
        }
    }
}

/// Failure category recorded when a benchmark does not complete cleanly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BenchmarkFailure {
    Oom,
    StartupTimeout,
    BackendCrash,
    Cancelled,
    WddmSpillover,
    HttpError,
}

impl std::fmt::Display for BenchmarkFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            Self::Oom => "OOM",
            Self::StartupTimeout => "StartupTimeout",
            Self::BackendCrash => "BackendCrash",
            Self::Cancelled => "Cancelled",
            Self::WddmSpillover => "WddmSpillover",
            Self::HttpError => "HttpError",
        };
        f.write_str(s)
    }
}

/// Immutable snapshot of the hardware/software/model environment for a benchmark run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkEnvironment {
    pub fingerprint: HardwareFingerprint,
    pub gpu_name: Option<String>,
    pub driver_version: Option<String>,
    pub backend_version: Option<String>,
    pub model_id: String,
    pub model_file_size_bytes: u64,
    pub launch_args: Vec<String>,
    pub predicted_vram_mb: f64,
    pub timestamp_utc: String,
}

/// Metrics collected from a single measured SSE request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SingleRunSample {
    pub decode_tps: f64,
    pub prefill_tps: f64,
    pub ttft_ms: f64,
    pub prompt_tokens: u32,
    pub gen_tokens: u32,
    pub wall_ms: f64,
}

/// Aggregated empirical benchmark result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkResult {
    pub successful: bool,
    pub failure_reason: Option<BenchmarkFailure>,
    pub failure_detail: Option<String>,
    pub decode_tps_median: Option<f64>,
    pub decode_tps_min: Option<f64>,
    pub decode_tps_max: Option<f64>,
    pub prefill_tps_median: Option<f64>,
    pub prefill_tps_min: Option<f64>,
    pub prefill_tps_max: Option<f64>,
    pub ttft_ms_median: Option<f64>,
    pub ttft_ms_min: Option<f64>,
    pub ttft_ms_max: Option<f64>,
    pub startup_time_ms: Option<f64>,
    pub predicted_vram_mb: f64,
    #[serde(default)]
    pub baseline_vram_mb: Option<f64>,
    pub peak_vram_mb: Option<f64>,
    pub vram_delta_mb: Option<f64>,
    #[serde(default)]
    pub min_free_vram_mb: Option<f64>,
    pub peak_ram_mb: Option<f64>,
    pub ram_delta_mb: Option<f64>,
    #[serde(default)]
    pub min_free_ram_mb: Option<f64>,
    #[serde(default)]
    pub ram_thrashing_warning: bool,
    pub background_load_warning: bool,
    /// True when a 2-run benchmark with no foreign GPU processes showed a strict cold->warm mmap speedup.
    #[serde(default)]
    pub cold_mmap_warmup_detected: bool,
    pub warning_reasons: Vec<String>,
    pub samples: Vec<SingleRunSample>,
    pub environment: BenchmarkEnvironment,
}

impl BenchmarkResult {
    pub fn failed(
        reason: BenchmarkFailure,
        detail: impl Into<String>,
        startup_time_ms: Option<f64>,
        environment: BenchmarkEnvironment,
    ) -> Self {
        let predicted_vram_mb = environment.predicted_vram_mb;
        Self {
            successful: false,
            failure_reason: Some(reason),
            failure_detail: Some(detail.into()),
            decode_tps_median: None,
            decode_tps_min: None,
            decode_tps_max: None,
            prefill_tps_median: None,
            prefill_tps_min: None,
            prefill_tps_max: None,
            ttft_ms_median: None,
            ttft_ms_min: None,
            ttft_ms_max: None,
            startup_time_ms,
            predicted_vram_mb,
            baseline_vram_mb: None,
            peak_vram_mb: None,
            vram_delta_mb: None,
            min_free_vram_mb: None,
            peak_ram_mb: None,
            ram_delta_mb: None,
            min_free_ram_mb: None,
            ram_thrashing_warning: false,
            background_load_warning: false,
            cold_mmap_warmup_detected: false,
            warning_reasons: Vec::new(),
            samples: Vec::new(),
            environment,
        }
    }
}

/// Computes the exact median of finite values (average of middle two for even lengths).
pub fn median(values: &[f64]) -> Option<f64> {
    let mut finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.is_empty() {
        return None;
    }
    finite.sort_by(|a, b| a.total_cmp(b));
    let mid = finite.len() / 2;
    if finite.len() % 2 == 1 {
        Some(finite[mid])
    } else {
        Some((finite[mid - 1] + finite[mid]) / 2.0)
    }
}

/// Returns `(min, max)` over finite values.
pub fn min_max(values: &[f64]) -> (Option<f64>, Option<f64>) {
    let mut min_v: Option<f64> = None;
    let mut max_v: Option<f64> = None;
    for &v in values {
        if !v.is_finite() {
            continue;
        }
        min_v = Some(min_v.map_or(v, |m| m.min(v)));
        max_v = Some(max_v.map_or(v, |m| m.max(v)));
    }
    (min_v, max_v)
}

/// Computes relative spread `(max - min) / median` when median > 0 and at least 2 finite values exist.
pub fn tps_spread_ratio(values: &[f64]) -> Option<f64> {
    let finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.len() < 2 {
        return None;
    }
    let med = median(&finite)?;
    if med <= 0.0 {
        return None;
    }
    let (Some(min_v), Some(max_v)) = min_max(&finite) else {
        return None;
    };
    Some((max_v - min_v) / med)
}

/// Classifies backend stderr output for OOM / fatal allocation failures.
pub fn classify_failure_from_stderr(stderr_tail: &str) -> Option<BenchmarkFailure> {
    let lower = stderr_tail.to_ascii_lowercase();
    const OOM_PATTERNS: &[&str] = &[
        "cudamalloc failed",
        "out of memory",
        "failed to allocate",
        "ggml_assert",
    ];
    if OOM_PATTERNS.iter().any(|pat| lower.contains(pat)) {
        Some(BenchmarkFailure::Oom)
    } else {
        None
    }
}

/// Generates a deterministic, reproducible benchmark prompt approximating `target_tokens` tokens.
///
/// An optional short `nonce` prefix (2–3 tokens) can be passed per run to defeat prefix caching
/// even on backends that ignore `"cache_prompt": false`.
pub fn build_deterministic_prompt(target_tokens: u32, nonce: Option<&str>) -> String {
    const SEGMENTS: &[&str] = &[
        "Analyze memory bandwidth tradeoffs for quantized transformer inference across GPU VRAM and host RAM.",
        "Describe how paged attention blocks reduce fragmentation during long-context autoregressive decoding.",
        "Compare key-value cache layouts under eight-bit and four-bit quantization with flash attention enabled.",
        "Explain how expert routing skew affects cache hit rates in sparse mixture-of-experts architectures.",
    ];
    let target = target_tokens.max(16) as usize;
    let mut out = String::with_capacity(target * 6);
    if let Some(tag) = nonce.map(str::trim).filter(|s| !s.is_empty()) {
        out.push('[');
        out.push_str(tag);
        out.push_str("] ");
    }
    out.push_str("Provide a concise technical summary covering the following numbered notes:\n");
    let mut approx_tokens = out.split_whitespace().count();
    let mut idx = 0usize;
    while approx_tokens < target {
        let seg = SEGMENTS[idx % SEGMENTS.len()];
        let line = format!("{}. {seg}\n", idx + 1);
        approx_tokens += line.split_whitespace().count();
        out.push_str(&line);
        idx += 1;
    }
    out
}
