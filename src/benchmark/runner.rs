//! SSE benchmark request runner, background resource poller, and error classifier.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures_util::StreamExt;
use reqwest::header::{HeaderValue, AUTHORIZATION};
use serde_json::json;
use tokio::sync::watch;
use tokio::task::JoinHandle;

use crate::benchmark::engine::ResourcePeak;
use crate::benchmark::metrics::{
    classify_failure_from_stderr, BenchmarkFailure, BenchmarkSpec, SingleRunSample,
};
use crate::config::AutoYieldConfig;
use crate::host::{HostTelemetry, MIB};
use crate::proxy::routes::SseTimingsInspector;
use crate::supervisor::{AutoYieldEvaluator, ProcessInspector, SupervisorError};
use crate::vram::{select_gpu_index, VramProvider};

/// Output returned by [`run_sse_request`].
#[derive(Debug, Clone)]
pub struct SseRunOutput {
    pub sample: SingleRunSample,
}

/// Maps a [`SupervisorError`] into a [`BenchmarkFailure`] and human-readable detail.
pub fn classify_supervisor_error(err: &SupervisorError) -> (BenchmarkFailure, String) {
    match err {
        SupervisorError::Cancelled { reason, .. } => (BenchmarkFailure::Cancelled, reason.clone()),
        SupervisorError::BackendTimeout {
            timeout_sec,
            reason,
            ..
        } => {
            let reason_cls =
                classify_failure_from_stderr(reason).unwrap_or(BenchmarkFailure::StartupTimeout);
            (
                reason_cls,
                format!("startup timed out after {timeout_sec}s: {reason}"),
            )
        }
        SupervisorError::InsufficientVram { reason, .. } => (BenchmarkFailure::Oom, reason.clone()),
        SupervisorError::BackendStartFailed { reason, .. } => {
            let kind =
                classify_failure_from_stderr(reason).unwrap_or(BenchmarkFailure::BackendCrash);
            (kind, reason.clone())
        }
        other => (BenchmarkFailure::BackendCrash, other.to_string()),
    }
}

/// Returns `true` when an SSE JSON payload contains a non-empty `choices[0].delta.content`
/// or `choices[0].delta.reasoning_content`.
pub fn extract_first_delta_text_present(payload: &[u8]) -> bool {
    let Ok(val) = serde_json::from_slice::<serde_json::Value>(payload) else {
        return false;
    };
    let Some(delta) = val
        .get("choices")
        .and_then(|c| c.as_array())
        .and_then(|arr| arr.first())
        .and_then(|choice| choice.get("delta"))
    else {
        return false;
    };
    let has_content = delta
        .get("content")
        .and_then(|v| v.as_str())
        .is_some_and(|s| !s.is_empty());
    let has_reasoning = delta
        .get("reasoning_content")
        .and_then(|v| v.as_str())
        .is_some_and(|s| !s.is_empty());
    has_content || has_reasoning
}

const MAX_SSE_LINE_BUF: usize = 64 * 1024;

/// Streaming SSE delta detector for exact TTFT tracking without buffering the whole response.
#[derive(Debug, Default)]
struct SseDeltaDetector {
    line_buf: Vec<u8>,
    overflowed: bool,
    first_token_at: Option<Instant>,
    delta_chunks: u32,
}

impl SseDeltaDetector {
    fn feed(&mut self, chunk: &[u8], now: Instant) {
        let mut start = 0usize;
        for (i, &b) in chunk.iter().enumerate() {
            if b == b'\n' {
                let seg = &chunk[start..i];
                if self.line_buf.is_empty() && !self.overflowed {
                    self.inspect_line(seg, now);
                } else {
                    if !self.overflowed && self.line_buf.len() + seg.len() <= MAX_SSE_LINE_BUF {
                        self.line_buf.extend_from_slice(seg);
                        let line = std::mem::take(&mut self.line_buf);
                        self.inspect_line(&line, now);
                        self.line_buf = line;
                    }
                    self.line_buf.clear();
                    self.overflowed = false;
                }
                start = i + 1;
            }
        }
        let tail = &chunk[start..];
        if !tail.is_empty() && !self.overflowed {
            if self.line_buf.len() + tail.len() <= MAX_SSE_LINE_BUF {
                self.line_buf.extend_from_slice(tail);
            } else {
                self.line_buf.clear();
                self.overflowed = true;
            }
        }
    }

    fn finish(&mut self, now: Instant) {
        if !self.line_buf.is_empty() && !self.overflowed {
            let line = std::mem::take(&mut self.line_buf);
            self.inspect_line(&line, now);
        }
        self.line_buf.clear();
        self.overflowed = false;
    }

    fn inspect_line(&mut self, raw: &[u8], now: Instant) {
        let line = raw.strip_suffix(b"\r").unwrap_or(raw);
        let Some(rest) = line.strip_prefix(b"data:") else {
            return;
        };
        let payload = rest.trim_ascii();
        if payload.is_empty() || payload == b"[DONE]" {
            return;
        }
        if extract_first_delta_text_present(payload) {
            if self.first_token_at.is_none() {
                self.first_token_at = Some(now);
            }
            self.delta_chunks = self.delta_chunks.saturating_add(1);
        }
    }
}

async fn wait_for_cancel(rx: &mut watch::Receiver<bool>) {
    if *rx.borrow() {
        return;
    }
    loop {
        if rx.changed().await.is_err() {
            std::future::pending::<()>().await;
        }
        if *rx.borrow() {
            return;
        }
    }
}

/// Sends a streaming `POST /v1/chat/completions` request with `cache_prompt: false`,
/// measures exact TTFT until first non-empty delta, and extracts `timings` via
/// [`SseTimingsInspector`] (with wall-clock fallback).
pub async fn run_sse_request(
    client: &reqwest::Client,
    base_url: &str,
    model_id: &str,
    prompt: &str,
    spec: &BenchmarkSpec,
    max_tokens: u32,
    cancel_rx: watch::Receiver<bool>,
) -> Result<SseRunOutput, (BenchmarkFailure, String)> {
    run_sse_request_with_auth(
        client, base_url, model_id, prompt, spec, max_tokens, None, cancel_rx,
    )
    .await
}

/// Same as [`run_sse_request`], attaching an optional ephemeral bearer API key.
#[allow(clippy::too_many_arguments)]
pub async fn run_sse_request_with_auth(
    client: &reqwest::Client,
    base_url: &str,
    model_id: &str,
    prompt: &str,
    spec: &BenchmarkSpec,
    max_tokens: u32,
    api_key: Option<&str>,
    mut cancel_rx: watch::Receiver<bool>,
) -> Result<SseRunOutput, (BenchmarkFailure, String)> {
    if *cancel_rx.borrow() {
        return Err((
            BenchmarkFailure::Cancelled,
            "cancelled before request start".to_string(),
        ));
    }

    let url = format!("{}/v1/chat/completions", base_url.trim_end_matches('/'));
    let body = json!({
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "stream": true,
        "temperature": spec.temperature,
        "seed": spec.seed,
        "max_tokens": max_tokens,
        "cache_prompt": false,
    });

    let mut req = client.post(&url).json(&body);
    if let Some(key) = api_key.filter(|k| !k.is_empty()) {
        if let Ok(mut hv) = HeaderValue::from_str(&format!("Bearer {key}")) {
            hv.set_sensitive(true);
            req = req.header(AUTHORIZATION, hv);
        }
    }

    let req_start = Instant::now();
    let resp = tokio::select! {
        biased;
        _ = wait_for_cancel(&mut cancel_rx) => {
            return Err((BenchmarkFailure::Cancelled, "cancelled during HTTP connect".to_string()));
        }
        res = req.send() => res,
    }
    .map_err(|e| {
        (
            BenchmarkFailure::HttpError,
            format!("HTTP request to {url} failed: {e}"),
        )
    })?;

    let status = resp.status();
    if !status.is_success() {
        let err_body = resp.text().await.unwrap_or_default();
        let kind = classify_failure_from_stderr(&err_body).unwrap_or(BenchmarkFailure::HttpError);
        return Err((kind, format!("HTTP {status} from backend: {err_body}")));
    }

    let mut timings_inspector = SseTimingsInspector::new();
    let mut delta_detector = SseDeltaDetector::default();
    let mut stream = resp.bytes_stream();

    loop {
        let next_chunk = tokio::select! {
            biased;
            _ = wait_for_cancel(&mut cancel_rx) => {
                return Err((BenchmarkFailure::Cancelled, "cancelled mid-stream".to_string()));
            }
            item = stream.next() => item,
        };
        match next_chunk {
            Some(Ok(bytes)) => {
                let now = Instant::now();
                timings_inspector.feed(&bytes);
                delta_detector.feed(&bytes, now);
            }
            Some(Err(e)) => {
                let msg = format!("SSE stream read error: {e}");
                let kind =
                    classify_failure_from_stderr(&msg).unwrap_or(BenchmarkFailure::HttpError);
                return Err((kind, msg));
            }
            None => break,
        }
    }

    let finished_at = Instant::now();
    delta_detector.finish(finished_at);
    let wall_ms = finished_at.duration_since(req_start).as_secs_f64() * 1000.0;
    let ttft_ms = delta_detector
        .first_token_at
        .map(|t| t.duration_since(req_start).as_secs_f64() * 1000.0)
        .unwrap_or(wall_ms);

    let timings = timings_inspector.finish();
    let prompt_tokens = timings
        .and_then(|t| t.prompt_n)
        .unwrap_or(spec.prompt_tokens_target);
    let gen_tokens = timings
        .and_then(|t| t.predicted_n)
        .unwrap_or(delta_detector.delta_chunks);

    let prefill_tps = timings
        .and_then(|t| t.prompt_per_second)
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or_else(|| {
            let prefill_s = (ttft_ms / 1000.0).max(1e-6);
            prompt_tokens as f64 / prefill_s
        });

    let decode_tps = timings
        .and_then(|t| t.predicted_per_second)
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or_else(|| {
            let decode_s = ((wall_ms - ttft_ms).max(0.0) / 1000.0).max(1e-6);
            gen_tokens as f64 / decode_s
        });

    Ok(SseRunOutput {
        sample: SingleRunSample {
            decode_tps,
            prefill_tps,
            ttft_ms,
            prompt_tokens,
            gen_tokens,
            wall_ms,
        },
    })
}

/// RAII guard stopping a background resource monitor task on drop (cancel/timeout/error).
pub struct ResourceMonitorGuard {
    stop_flag: Arc<AtomicBool>,
    stop_tx: watch::Sender<bool>,
    handle: Option<JoinHandle<ResourcePeak>>,
}

impl ResourceMonitorGuard {
    /// Signals the monitor to stop and awaits its final [`ResourcePeak`] snapshot.
    pub async fn stop_and_join(mut self) -> ResourcePeak {
        self.stop_flag.store(true, Ordering::Release);
        let _ = self.stop_tx.send(true);
        match self.handle.take() {
            Some(jh) => jh.await.unwrap_or_default(),
            None => ResourcePeak::default(),
        }
    }

    /// Returns `true` if the monitor task has finished.
    pub fn is_finished(&self) -> bool {
        self.handle.as_ref().is_none_or(|h| h.is_finished())
    }
}

impl Drop for ResourceMonitorGuard {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        let _ = self.stop_tx.send(true);
        if let Some(jh) = self.handle.take() {
            jh.abort();
        }
    }
}

/// Spawns a guarded background resource monitor that guarantees shutdown on drop.
#[allow(clippy::too_many_arguments)]
pub fn spawn_resource_monitor_guarded(
    vram: Arc<dyn VramProvider>,
    host_tel: Arc<dyn HostTelemetry>,
    inspector: Arc<dyn ProcessInspector>,
    auto_yield_cfg: AutoYieldConfig,
    configured_gpu_index: Option<u32>,
    poll_interval: Duration,
    backend_pid: Arc<AtomicU32>,
    danger_free_floor_mb: f64,
    auto_yield_cancel_tx: Option<watch::Sender<bool>>,
) -> ResourceMonitorGuard {
    let stop_flag = Arc::new(AtomicBool::new(false));
    let (stop_tx, stop_rx) = watch::channel(false);
    let handle = spawn_resource_monitor_inner(
        vram,
        host_tel,
        inspector,
        auto_yield_cfg,
        configured_gpu_index,
        poll_interval,
        backend_pid,
        danger_free_floor_mb,
        Arc::clone(&stop_flag),
        stop_rx,
        auto_yield_cancel_tx,
    );
    ResourceMonitorGuard {
        stop_flag,
        stop_tx,
        handle: Some(handle),
    }
}

/// Spawns a background resource poller that queries NVML/WinAPI inside `tokio::task::spawn_blocking`.
///
/// Tracks peak VRAM/RAM usage, minimum free VRAM/RAM, WDDM danger-floor breaches,
/// and detects non-ignored foreign GPU processes honoring `debounce_ticks`.
#[allow(clippy::too_many_arguments)]
pub fn spawn_resource_monitor(
    vram: Arc<dyn VramProvider>,
    host_tel: Arc<dyn HostTelemetry>,
    inspector: Arc<dyn ProcessInspector>,
    auto_yield_cfg: AutoYieldConfig,
    configured_gpu_index: Option<u32>,
    poll_interval: Duration,
    backend_pid: Arc<AtomicU32>,
    stop_rx: watch::Receiver<bool>,
    auto_yield_cancel_tx: Option<watch::Sender<bool>>,
) -> JoinHandle<ResourcePeak> {
    spawn_resource_monitor_inner(
        vram,
        host_tel,
        inspector,
        auto_yield_cfg,
        configured_gpu_index,
        poll_interval,
        backend_pid,
        256.0,
        Arc::new(AtomicBool::new(false)),
        stop_rx,
        auto_yield_cancel_tx,
    )
}

#[allow(clippy::too_many_arguments)]
fn spawn_resource_monitor_inner(
    vram: Arc<dyn VramProvider>,
    host_tel: Arc<dyn HostTelemetry>,
    inspector: Arc<dyn ProcessInspector>,
    auto_yield_cfg: AutoYieldConfig,
    configured_gpu_index: Option<u32>,
    poll_interval: Duration,
    backend_pid: Arc<AtomicU32>,
    danger_free_floor_mb: f64,
    stop_flag: Arc<AtomicBool>,
    mut stop_rx: watch::Receiver<bool>,
    auto_yield_cancel_tx: Option<watch::Sender<bool>>,
) -> JoinHandle<ResourcePeak> {
    tokio::spawn(async move {
        let mut peak_vram_mb: Option<f64> = None;
        let mut min_free_vram_mb: Option<f64> = None;
        let mut peak_ram_mb: Option<f64> = None;
        let mut min_free_ram_mb: Option<f64> = None;
        let mut total_ram_mb: f64 = 0.0;
        let mut foreign_processes: Vec<String> = Vec::new();
        let mut danger_floor_streak: u32 = 0;
        let mut max_danger_floor_streak: u32 = 0;
        let mut eval = AutoYieldEvaluator::new(&auto_yield_cfg);
        let interval = poll_interval.max(Duration::from_millis(25));

        loop {
            if stop_flag.load(Ordering::Acquire) || *stop_rx.borrow() {
                break;
            }
            let vram_c = Arc::clone(&vram);
            let host_c = Arc::clone(&host_tel);
            let insp_c = Arc::clone(&inspector);
            let active_pid_raw = backend_pid.load(Ordering::Acquire);
            let active_pid = (active_pid_raw != 0).then_some(active_pid_raw);

            let snap = tokio::task::spawn_blocking(move || {
                let host = host_c.query_host();
                let t_ram = host.total_ram_bytes as f64 / MIB as f64;
                let free_ram_mb = host.available_ram_bytes as f64 / MIB as f64;
                let used_ram_mb =
                    host.total_ram_bytes
                        .saturating_sub(host.available_ram_bytes) as f64
                        / MIB as f64;
                let gpu_snap = vram_c.list_gpus().ok().and_then(|gpus| {
                    if gpus.is_empty() {
                        return None;
                    }
                    let idx = select_gpu_index(configured_gpu_index, &gpus);
                    let info = gpus.into_iter().find(|g| g.index == idx)?;
                    let procs = vram_c.query_graphics_processes(idx).unwrap_or_default();
                    Some((info, procs))
                });
                (
                    t_ram,
                    used_ram_mb,
                    free_ram_mb,
                    gpu_snap,
                    insp_c,
                    active_pid,
                )
            })
            .await;

            if let Ok((t_ram, used_ram_mb, free_ram_mb, gpu_snap, insp_c, active_pid)) = snap {
                if t_ram > 0.0 {
                    total_ram_mb = t_ram;
                }
                peak_ram_mb = Some(peak_ram_mb.map_or(used_ram_mb, |p| p.max(used_ram_mb)));
                min_free_ram_mb = Some(min_free_ram_mb.map_or(free_ram_mb, |m| m.min(free_ram_mb)));
                if let Some((gpu_info, procs)) = gpu_snap {
                    let used_mb = gpu_info.used_bytes as f64 / MIB as f64;
                    let free_mb = gpu_info.free_bytes as f64 / MIB as f64;
                    peak_vram_mb = Some(peak_vram_mb.map_or(used_mb, |p| p.max(used_mb)));
                    min_free_vram_mb = Some(min_free_vram_mb.map_or(free_mb, |m| m.min(free_mb)));

                    if free_mb < danger_free_floor_mb {
                        danger_floor_streak = danger_floor_streak.saturating_add(1);
                        max_danger_floor_streak = max_danger_floor_streak.max(danger_floor_streak);
                    } else {
                        danger_floor_streak = 0;
                    }

                    // Never trigger low-VRAM floor check on our own loading/active model.
                    let report = eval.detect_conflicts_with_options(
                        active_pid,
                        &gpu_info,
                        &procs,
                        insp_c.as_ref(),
                        false,
                    );
                    if let Some(decision) = eval.evaluate_report(report) {
                        for trig in &decision.triggers {
                            if !foreign_processes.contains(trig) {
                                foreign_processes.push(trig.clone());
                            }
                        }
                        if let Some(tx) = &auto_yield_cancel_tx {
                            let _ = tx.send(true);
                        }
                    }
                }
            }

            if stop_flag.load(Ordering::Acquire) || *stop_rx.borrow() {
                break;
            }
            tokio::select! {
                biased;
                _ = wait_for_cancel(&mut stop_rx) => break,
                _ = tokio::time::sleep(interval) => {}
            }
        }

        ResourcePeak {
            peak_vram_mb,
            min_free_vram_mb,
            peak_ram_mb,
            min_free_ram_mb,
            total_ram_mb,
            max_danger_floor_streak,
            foreign_processes,
        }
    })
}
