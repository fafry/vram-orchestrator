//! BenchmarkEngine orchestrator: warmup, measured runs, cancellation, resource monitoring,
//! guaranteed child cleanup, and median/spread aggregation.

use std::sync::atomic::AtomicU32;
use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::sync::watch;

use crate::benchmark::metrics::{
    build_deterministic_prompt, median, min_max, tps_spread_ratio, BenchProgressStage,
    BenchmarkEnvironment, BenchmarkFailure, BenchmarkResult, BenchmarkSpec, SingleRunSample,
    TPS_SPREAD_WARNING_THRESHOLD, WARMUP_MAX_GEN_TOKENS, WARMUP_MIN_PROMPT_TOKENS,
};
use crate::benchmark::runner::{
    classify_supervisor_error, run_sse_request_with_auth, spawn_resource_monitor_guarded,
};
use crate::config::AutoYieldConfig;
use crate::host::{HostTelemetry, MIB};
use crate::supervisor::{BackendLaunchSpec, BackendRunner, ProcessInspector};
use crate::vram::{select_gpu_index, VramProvider};

pub const DEFAULT_DANGER_FREE_FLOOR_MB: f64 = 256.0;
pub const CRITICAL_FREE_VRAM_FLOOR_MB: f64 = 160.0;
pub const RAM_THRASHING_RATIO_THRESHOLD: f64 = 0.97;
pub const RAM_THRASHING_MIN_FREE_MB: f64 = 256.0;

/// Baseline VRAM/RAM reading captured immediately before launching the backend.
#[derive(Debug, Clone, Copy, Default)]
pub struct ResourceBaseline {
    pub used_vram_mb: Option<f64>,
    pub free_vram_mb: Option<f64>,
    pub used_ram_mb: f64,
    pub free_ram_mb: f64,
}

/// Peak VRAM/RAM usage and observed foreign GPU conflicts captured during a benchmark.
#[derive(Debug, Clone, Default)]
pub struct ResourcePeak {
    pub peak_vram_mb: Option<f64>,
    pub min_free_vram_mb: Option<f64>,
    pub peak_ram_mb: Option<f64>,
    pub min_free_ram_mb: Option<f64>,
    pub total_ram_mb: f64,
    pub max_danger_floor_streak: u32,
    pub foreign_processes: Vec<String>,
}

/// Inputs for a single [`BenchmarkEngine::run`] execution.
pub struct BenchmarkRequest {
    pub spec: BenchmarkSpec,
    pub launch_spec: BackendLaunchSpec,
    pub environment: BenchmarkEnvironment,
    pub gpu_index: Option<u32>,
    /// When `true`, foreign non-ignored GPU conflicts detected by the monitor cancel the run.
    pub check_auto_yield: bool,
    pub cancel_rx: watch::Receiver<bool>,
}

pub struct BenchmarkEngine {
    runner: Arc<dyn BackendRunner>,
    vram: Arc<dyn VramProvider>,
    host: Arc<dyn HostTelemetry>,
    inspector: Arc<dyn ProcessInspector>,
    auto_yield_cfg: AutoYieldConfig,
    http: reqwest::Client,
}

impl BenchmarkEngine {
    pub fn new(
        runner: Arc<dyn BackendRunner>,
        vram: Arc<dyn VramProvider>,
        host: Arc<dyn HostTelemetry>,
        inspector: Arc<dyn ProcessInspector>,
        auto_yield_cfg: AutoYieldConfig,
    ) -> anyhow::Result<Self> {
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .build()?;
        Ok(Self {
            runner,
            vram,
            host,
            inspector,
            auto_yield_cfg,
            http,
        })
    }

    /// Executes warmup + measured benchmark series with guaranteed backend cleanup.
    pub async fn run(&self, req: BenchmarkRequest) -> BenchmarkResult {
        self.run_with_progress(req, None).await
    }

    /// Executes warmup + measured benchmark series while optionally emitting [`BenchProgressStage`]
    /// updates at each lifecycle step.
    pub async fn run_with_progress(
        &self,
        req: BenchmarkRequest,
        progress: Option<Arc<dyn Fn(BenchProgressStage) + Send + Sync>>,
    ) -> BenchmarkResult {
        let emit = |stage: BenchProgressStage| {
            if let Some(cb) = progress.as_ref() {
                cb(stage);
            }
        };
        let BenchmarkRequest {
            spec,
            launch_spec,
            environment,
            gpu_index,
            check_auto_yield,
            cancel_rx,
        } = req;

        // 1. Capture baseline free/used VRAM and RAM on a blocking worker.
        let baseline = self.capture_baseline(gpu_index).await;

        // Combine external cancel_rx with optional Auto-Yield conflict trigger.
        let (eff_cancel_tx, eff_cancel_rx) = watch::channel(*cancel_rx.borrow());
        let forward_handle = {
            let mut ext = cancel_rx.clone();
            let tx = eff_cancel_tx.clone();
            tokio::spawn(async move {
                loop {
                    if *ext.borrow() {
                        let _ = tx.send(true);
                        break;
                    }
                    if ext.changed().await.is_err() {
                        break;
                    }
                }
            })
        };

        // 2. Start guarded background VRAM/RAM & conflict monitor (auto-stops on drop).
        let backend_pid = Arc::new(AtomicU32::new(0));
        let auto_yield_tx = if check_auto_yield && self.auto_yield_cfg.enabled {
            Some(eff_cancel_tx.clone())
        } else {
            None
        };
        let mon_guard = spawn_resource_monitor_guarded(
            Arc::clone(&self.vram),
            Arc::clone(&self.host),
            Arc::clone(&self.inspector),
            self.auto_yield_cfg.clone(),
            gpu_index,
            Duration::from_millis(spec.poll_interval_ms.max(25)),
            Arc::clone(&backend_pid),
            DEFAULT_DANGER_FREE_FLOOR_MB,
            auto_yield_tx,
        );

        // 3. Spawn backend with cancellable startup and measure startup time.
        emit(BenchProgressStage::StartingBackend);
        let start_t0 = Instant::now();
        let mut backend = match self
            .runner
            .start_cancellable_with_pid(
                &launch_spec,
                eff_cancel_rx.clone(),
                Arc::clone(&backend_pid),
            )
            .await
        {
            Ok(b) => b,
            Err(err) => {
                let startup_ms = start_t0.elapsed().as_secs_f64() * 1000.0;
                let (mut kind, detail) = classify_supervisor_error(&err);
                let peak = mon_guard.stop_and_join().await;
                forward_handle.abort();
                if kind == BenchmarkFailure::Cancelled
                    && !peak.foreign_processes.is_empty()
                    && !*cancel_rx.borrow()
                {
                    kind = BenchmarkFailure::Cancelled;
                }
                let mut res = BenchmarkResult::failed(kind, detail, Some(startup_ms), environment);
                apply_memory_stats(&mut res, baseline, &peak);
                if !peak.foreign_processes.is_empty() {
                    res.background_load_warning = true;
                    res.warning_reasons.push(format!(
                        "foreign GPU processes detected: {}",
                        peak.foreign_processes.join(", ")
                    ));
                }
                return res;
            }
        };
        let startup_time_ms = start_t0.elapsed().as_secs_f64() * 1000.0;
        let backend_api_key = backend.api_key().map(String::from);

        let base_url = backend.base_url().to_string();
        let model_id = launch_spec.model_id.clone();

        // 4. Execute warmup + measured runs; always stop backend afterward.
        let mut failure: Option<(BenchmarkFailure, String)> = None;
        let mut samples = Vec::with_capacity(spec.measured_runs as usize);

        let warmup_prompt_tokens = spec.prompt_tokens_target.max(WARMUP_MIN_PROMPT_TOKENS);
        if spec.warmup_runs > 0 {
            emit(BenchProgressStage::Warmup);
        }
        for w in 0..spec.warmup_runs {
            let prompt =
                build_deterministic_prompt(warmup_prompt_tokens, Some(&format!("warmup-{w}")));
            if let Err(err) = run_sse_request_with_auth(
                &self.http,
                &base_url,
                &model_id,
                &prompt,
                &spec,
                WARMUP_MAX_GEN_TOKENS,
                backend_api_key.as_deref(),
                eff_cancel_rx.clone(),
            )
            .await
            {
                failure = Some(err);
                break;
            }
        }

        if failure.is_none() {
            for r in 0..spec.measured_runs {
                emit(BenchProgressStage::MeasuringRun {
                    run: r + 1,
                    total: spec.measured_runs,
                });
                let prompt = build_deterministic_prompt(
                    spec.prompt_tokens_target,
                    Some(&format!("run-{r}")),
                );
                match run_sse_request_with_auth(
                    &self.http,
                    &base_url,
                    &model_id,
                    &prompt,
                    &spec,
                    spec.max_gen_tokens,
                    backend_api_key.as_deref(),
                    eff_cancel_rx.clone(),
                )
                .await
                {
                    Ok(out) => samples.push(out.sample),
                    Err(err) => {
                        failure = Some(err);
                        break;
                    }
                }
            }
        }

        // 5. Guaranteed backend termination and monitor shutdown (no zombie processes).
        emit(BenchProgressStage::StoppingBackend);
        let _ = backend.stop().await;
        let peak = mon_guard.stop_and_join().await;
        forward_handle.abort();

        if let Some((kind, detail)) = failure {
            let mut res = BenchmarkResult::failed(kind, detail, Some(startup_time_ms), environment);
            res.samples = samples;
            apply_memory_stats(&mut res, baseline, &peak);
            if !peak.foreign_processes.is_empty() {
                res.background_load_warning = true;
                res.warning_reasons.push(format!(
                    "foreign GPU processes detected: {}",
                    peak.foreign_processes.join(", ")
                ));
            }
            return res;
        }

        aggregate_samples_with_debounce(
            samples,
            Some(startup_time_ms),
            baseline,
            peak,
            environment,
            self.auto_yield_cfg.debounce_ticks.max(1),
        )
    }

    async fn capture_baseline(&self, gpu_index: Option<u32>) -> ResourceBaseline {
        let vram = Arc::clone(&self.vram);
        let host = Arc::clone(&self.host);
        tokio::task::spawn_blocking(move || {
            let h = host.query_host();
            let used_ram_mb =
                h.total_ram_bytes.saturating_sub(h.available_ram_bytes) as f64 / MIB as f64;
            let free_ram_mb = h.available_ram_bytes as f64 / MIB as f64;
            let (used_vram_mb, free_vram_mb) = match vram.list_gpus() {
                Ok(gpus) if !gpus.is_empty() => {
                    let idx = select_gpu_index(gpu_index, &gpus);
                    match gpus.into_iter().find(|g| g.index == idx) {
                        Some(g) => (
                            Some(g.used_bytes as f64 / MIB as f64),
                            Some(g.free_bytes as f64 / MIB as f64),
                        ),
                        None => (None, None),
                    }
                }
                _ => (None, None),
            };
            ResourceBaseline {
                used_vram_mb,
                free_vram_mb,
                used_ram_mb,
                free_ram_mb,
            }
        })
        .await
        .unwrap_or_default()
    }
}

fn apply_memory_stats(res: &mut BenchmarkResult, baseline: ResourceBaseline, peak: &ResourcePeak) {
    res.baseline_vram_mb = baseline.used_vram_mb;
    res.peak_vram_mb = peak.peak_vram_mb.or(baseline.used_vram_mb);
    res.vram_delta_mb = match (res.peak_vram_mb, baseline.used_vram_mb) {
        (Some(p), Some(b)) => Some((p - b).max(0.0)),
        _ => None,
    };
    res.min_free_vram_mb = peak.min_free_vram_mb.or(baseline.free_vram_mb);
    res.peak_ram_mb = peak.peak_ram_mb.or(Some(baseline.used_ram_mb));
    res.ram_delta_mb = res.peak_ram_mb.map(|p| (p - baseline.used_ram_mb).max(0.0));
    res.min_free_ram_mb = peak.min_free_ram_mb.or(Some(baseline.free_ram_mb));

    let total_ram_mb = if peak.total_ram_mb > 0.0 {
        peak.total_ram_mb
    } else {
        baseline.used_ram_mb + baseline.free_ram_mb
    };
    let ratio_thrash = total_ram_mb > 0.0
        && res
            .peak_ram_mb
            .is_some_and(|p| p >= total_ram_mb * RAM_THRASHING_RATIO_THRESHOLD);
    let floor_thrash = res
        .min_free_ram_mb
        .is_some_and(|f| f < RAM_THRASHING_MIN_FREE_MB);
    if ratio_thrash || floor_thrash {
        res.ram_thrashing_warning = true;
        let msg = format!(
            "RAM thrashing / swap risk detected (peak={:.0} MiB / total={:.0} MiB, min_free={:.0} MiB)",
            res.peak_ram_mb.unwrap_or(0.0),
            total_ram_mb,
            res.min_free_ram_mb.unwrap_or(0.0)
        );
        if !res.warning_reasons.contains(&msg) {
            res.warning_reasons.push(msg);
        }
    }
}

/// Aggregates measured [`SingleRunSample`] values into median/min/max statistics and
/// raises `background_load_warning` when foreign GPU processes were seen or TPS spread > 20%.
pub fn aggregate_samples(
    samples: Vec<SingleRunSample>,
    startup_time_ms: Option<f64>,
    baseline: ResourceBaseline,
    peak: ResourcePeak,
    environment: BenchmarkEnvironment,
) -> BenchmarkResult {
    aggregate_samples_with_debounce(samples, startup_time_ms, baseline, peak, environment, 1)
}

/// Same as [`aggregate_samples`], also enforcing WDDM spillover detection using `debounce_ticks`.
pub fn aggregate_samples_with_debounce(
    samples: Vec<SingleRunSample>,
    startup_time_ms: Option<f64>,
    baseline: ResourceBaseline,
    peak: ResourcePeak,
    environment: BenchmarkEnvironment,
    debounce_ticks: u32,
) -> BenchmarkResult {
    let decode_vals: Vec<f64> = samples.iter().map(|s| s.decode_tps).collect();
    let prefill_vals: Vec<f64> = samples.iter().map(|s| s.prefill_tps).collect();
    let ttft_vals: Vec<f64> = samples.iter().map(|s| s.ttft_ms).collect();

    let (decode_min, decode_max) = min_max(&decode_vals);
    let (prefill_min, prefill_max) = min_max(&prefill_vals);
    let (ttft_min, ttft_max) = min_max(&ttft_vals);

    let mut warning_reasons = Vec::new();
    let has_foreign = !peak.foreign_processes.is_empty();
    if has_foreign {
        warning_reasons.push(format!(
            "foreign GPU processes detected: {}",
            peak.foreign_processes.join(", ")
        ));
    }

    // Distinguish a strict cold->warm mmap speedup on 2 runs (no foreign GPU procs)
    // from genuine background interference or downward speed drops.
    let two_run_clean = samples.len() == 2 && !has_foreign;
    let is_decode_cold_ramp = two_run_clean
        && samples[0].decode_tps > 0.0
        && samples[1].decode_tps > samples[0].decode_tps;
    let is_prefill_cold_ramp = two_run_clean
        && samples[0].prefill_tps > 0.0
        && samples[1].prefill_tps > samples[0].prefill_tps;

    let mut cold_mmap_warmup_detected = false;
    let mut background_load_warning = has_foreign;

    if let Some(spread) = tps_spread_ratio(&decode_vals) {
        if spread > TPS_SPREAD_WARNING_THRESHOLD {
            if is_decode_cold_ramp {
                cold_mmap_warmup_detected = true;
                warning_reasons.push(format!(
                    "cold mmap cache ramp on decode: {:.1}% spread (run 1→2 faster, no penalty)",
                    spread * 100.0
                ));
            } else {
                background_load_warning = true;
                warning_reasons.push(format!(
                    "high decode TPS variance: {:.1}% (> {:.0}%)",
                    spread * 100.0,
                    TPS_SPREAD_WARNING_THRESHOLD * 100.0
                ));
            }
        }
    }
    if let Some(spread) = tps_spread_ratio(&prefill_vals) {
        if spread > TPS_SPREAD_WARNING_THRESHOLD {
            if is_prefill_cold_ramp {
                cold_mmap_warmup_detected = true;
                warning_reasons.push(format!(
                    "cold mmap cache ramp on prefill: {:.1}% spread (run 1→2 faster, no penalty)",
                    spread * 100.0
                ));
            } else {
                background_load_warning = true;
                warning_reasons.push(format!(
                    "high prefill TPS variance: {:.1}% (> {:.0}%)",
                    spread * 100.0,
                    TPS_SPREAD_WARNING_THRESHOLD * 100.0
                ));
            }
        }
    }

    let predicted_vram_mb = environment.predicted_vram_mb;

    let mut res = BenchmarkResult {
        successful: true,
        failure_reason: None,
        failure_detail: None,
        decode_tps_median: median(&decode_vals),
        decode_tps_min: decode_min,
        decode_tps_max: decode_max,
        prefill_tps_median: median(&prefill_vals),
        prefill_tps_min: prefill_min,
        prefill_tps_max: prefill_max,
        ttft_ms_median: median(&ttft_vals),
        ttft_ms_min: ttft_min,
        ttft_ms_max: ttft_max,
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
        background_load_warning,
        cold_mmap_warmup_detected,
        warning_reasons,
        samples,
        environment,
    };
    apply_memory_stats(&mut res, baseline, &peak);

    // Detect silent WDDM spillover or critically exhausted VRAM during the benchmark run.
    let min_free = res.min_free_vram_mb;
    let critical_vram = min_free.is_some_and(|f| f < CRITICAL_FREE_VRAM_FLOOR_MB);
    let sustained_danger = peak.max_danger_floor_streak >= debounce_ticks.max(1);
    let spillover_symptom = res
        .vram_delta_mb
        .is_some_and(|d| res.predicted_vram_mb > 0.0 && d + 192.0 < res.predicted_vram_mb);
    if min_free.is_some_and(|f| f < DEFAULT_DANGER_FREE_FLOOR_MB)
        && ((sustained_danger && spillover_symptom) || critical_vram)
    {
        res.successful = false;
        res.failure_reason = Some(BenchmarkFailure::WddmSpillover);
        let detail = format!(
            "WDDM spillover detected: min_free_vram={:.1} MiB (floor={DEFAULT_DANGER_FREE_FLOOR_MB:.0} MiB, danger_streak={}, vram_delta={:.1} MiB vs predicted={:.1} MiB)",
            min_free.unwrap_or(0.0),
            peak.max_danger_floor_streak,
            res.vram_delta_mb.unwrap_or(0.0),
            res.predicted_vram_mb,
        );
        res.warning_reasons.push(detail.clone());
        res.failure_detail = Some(detail);
    }

    res
}
