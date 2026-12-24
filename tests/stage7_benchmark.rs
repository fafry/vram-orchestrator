//! Integration tests for Iteration 1 (v0.6.0-alpha):
//! - HardwareProfile soft fallback without NVML / NVIDIA GPU
//! - Median / min / max / warmup exclusion / TPS spread warning
//! - OOM classification from stderr tails
//! - End-to-end BenchmarkEngine against a mock Axum HTTP SSE server
//!   (TTFT, timings, cache_prompt=false, nonce uniqueness, mid-bench cancellation + guaranteed stop)

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use axum::body::Body;
use axum::extract::State;
use axum::http::header::CONTENT_TYPE;
use axum::response::Response;
use axum::routing::post;
use axum::{Json, Router};
use futures_util::stream;
use serde_json::Value;
use tokio::net::TcpListener;
use tokio::sync::watch;

use vram_orchestrator::benchmark::{
    aggregate_samples, classify_failure_from_stderr, classify_supervisor_error, median,
    BenchmarkEngine, BenchmarkEnvironment, BenchmarkFailure, BenchmarkRequest, BenchmarkSpec,
    ResourceBaseline, ResourcePeak, SingleRunSample, WARMUP_MAX_GEN_TOKENS,
};
use vram_orchestrator::config::AutoYieldConfig;
use vram_orchestrator::hardware::{BackendKind, HardwareFingerprint, HardwareProfile};
use vram_orchestrator::host::MockHostTelemetry;
use vram_orchestrator::supervisor::{
    BackendLaunchSpec, BackendRunner, ProcessInspector, RunningBackend, SupervisorError,
};
use vram_orchestrator::vram::{MockVramProvider, UnavailableVramProvider};

struct DummyInspector(HashMap<u32, String>);

impl ProcessInspector for DummyInspector {
    fn process_name(&self, pid: u32) -> Option<String> {
        self.0.get(&pid).cloned()
    }
}

fn dummy_env(predicted_vram_mb: f64) -> BenchmarkEnvironment {
    BenchmarkEnvironment {
        fingerprint: HardwareFingerprint::from_components(
            Some("Mock GPU"),
            Some(12288),
            Some("560.00"),
            Some("Mock CPU"),
            6,
            12,
            16384,
        ),
        gpu_name: Some("Mock GPU".into()),
        driver_version: Some("560.00".into()),
        backend_version: Some("mock-1.0".into()),
        model_id: "test-model".into(),
        model_file_size_bytes: 1024,
        launch_args: vec!["--ctx-size".into(), "4096".into()],
        predicted_vram_mb,
        timestamp_utc: "2026-12-24T00:00:00Z".into(),
    }
}

fn dummy_launch_spec(port: u16) -> BackendLaunchSpec {
    BackendLaunchSpec {
        model_id: "test-model".into(),
        backend_name: "mock".into(),
        executable: PathBuf::from("mock-llama-server"),
        port,
        args: vec!["--port".into(), port.to_string()],
        startup_timeout: Duration::from_secs(5),
        visible_gpu_index: None,
        api_key: None,
    }
}

#[derive(Clone)]
struct MockServerState {
    requests: Arc<Mutex<Vec<Value>>>,
    first_chunk_delay: Duration,
    include_timings: bool,
    use_reasoning_content: bool,
    cancel_on_req_idx: Option<(usize, watch::Sender<bool>)>,
    hit_count: Arc<AtomicUsize>,
}

async fn mock_chat_completions(
    State(state): State<MockServerState>,
    Json(body): Json<Value>,
) -> Response {
    let idx = state.hit_count.fetch_add(1, Ordering::SeqCst);
    state.requests.lock().unwrap().push(body);

    if let Some((target, ref tx)) = state.cancel_on_req_idx {
        if idx == target {
            let _ = tx.send(true);
        }
    }

    let delay = state.first_chunk_delay;
    let include_timings = state.include_timings;
    let use_reasoning = state.use_reasoning_content;

    let s = stream::unfold(0u8, move |step| async move {
        match step {
            0 => {
                // Empty delta first — must NOT trigger TTFT.
                let chunk = b"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\n".to_vec();
                Some((
                    Ok::<_, std::convert::Infallible>(axum::body::Bytes::from(chunk)),
                    1,
                ))
            }
            1 => {
                tokio::time::sleep(delay).await;
                let payload = if use_reasoning {
                    "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"think\"}}]}\n\n"
                } else {
                    "data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"}}]}\n\n"
                };
                Some((Ok(axum::body::Bytes::from_static(payload.as_bytes())), 2))
            }
            2 => {
                tokio::time::sleep(Duration::from_millis(10)).await;
                let payload = if include_timings {
                    "data: {\"choices\":[{\"delta\":{\"content\":\" world\"}}],\"timings\":{\"prompt_n\":256,\"prompt_per_second\":420.5,\"predicted_n\":64,\"predicted_per_second\":55.25}}\n\n"
                } else {
                    "data: {\"choices\":[{\"delta\":{\"content\":\" world\"}}]}\n\n"
                };
                Some((Ok(axum::body::Bytes::from_static(payload.as_bytes())), 3))
            }
            3 => Some((Ok(axum::body::Bytes::from_static(b"data: [DONE]\n\n")), 4)),
            _ => None,
        }
    });

    Response::builder()
        .status(200)
        .header(CONTENT_TYPE, "text/event-stream")
        .body(Body::from_stream(s))
        .unwrap()
}

struct MockRunningBackend {
    base_url: String,
    port: u16,
    stopped: Arc<AtomicBool>,
}

#[async_trait]
impl RunningBackend for MockRunningBackend {
    fn base_url(&self) -> &str {
        &self.base_url
    }

    fn port(&self) -> u16 {
        self.port
    }

    fn pid(&self) -> Option<u32> {
        Some(42424)
    }

    async fn stop(&mut self) -> anyhow::Result<()> {
        self.stopped.store(true, Ordering::SeqCst);
        Ok(())
    }
}

struct MockRunner {
    base_url: String,
    port: u16,
    stopped: Arc<AtomicBool>,
}

#[async_trait]
impl BackendRunner for MockRunner {
    async fn start(
        &self,
        _spec: &BackendLaunchSpec,
    ) -> Result<Box<dyn RunningBackend>, SupervisorError> {
        Ok(Box::new(MockRunningBackend {
            base_url: self.base_url.clone(),
            port: self.port,
            stopped: Arc::clone(&self.stopped),
        }))
    }
}

async fn spawn_mock_sse_server(
    state: MockServerState,
) -> (u16, String, tokio::task::JoinHandle<()>) {
    let app = Router::new()
        .route("/v1/chat/completions", post(mock_chat_completions))
        .with_state(state);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let url = format!("http://127.0.0.1:{port}");
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (port, url, handle)
}

#[test]
fn hardware_profile_without_nvidia_gpu_falls_back_to_cpu() {
    let vram = UnavailableVramProvider::new("nvml.dll missing");
    let host = MockHostTelemetry::from_mb(16384, 12000, 6, 12).with_cpu_details(
        Some("Intel Core i5-12400F".into()),
        Some(2500),
        vec!["AVX2".into(), "FMA".into()],
    );
    let profile = HardwareProfile::collect(&vram, &host, None);

    assert!(!profile.nvml_available);
    assert!(profile.gpus.is_empty());
    assert_eq!(profile.selected_gpu_index, None);
    assert!(!profile.has_backend(BackendKind::Cuda));
    assert!(profile.has_backend(BackendKind::Cpu));
    assert_eq!(profile.cpu.model.as_deref(), Some("Intel Core i5-12400F"));
    assert_eq!(profile.cpu.isa_features, vec!["AVX2", "FMA"]);
}

#[test]
fn median_min_max_and_spread_warning_behave_correctly() {
    // Odd count
    assert_eq!(median(&[30.0, 10.0, 20.0]), Some(20.0));
    // Even count
    assert_eq!(median(&[10.0, 40.0, 20.0, 30.0]), Some(25.0));
    assert_eq!(median(&[]), None);

    // Stable samples -> no warning
    let stable = vec![
        SingleRunSample {
            decode_tps: 50.0,
            prefill_tps: 300.0,
            ttft_ms: 100.0,
            prompt_tokens: 256,
            gen_tokens: 64,
            wall_ms: 1380.0,
        },
        SingleRunSample {
            decode_tps: 52.0,
            prefill_tps: 310.0,
            ttft_ms: 95.0,
            prompt_tokens: 256,
            gen_tokens: 64,
            wall_ms: 1320.0,
        },
        SingleRunSample {
            decode_tps: 51.0,
            prefill_tps: 305.0,
            ttft_ms: 98.0,
            prompt_tokens: 256,
            gen_tokens: 64,
            wall_ms: 1350.0,
        },
    ];
    let baseline = ResourceBaseline {
        used_vram_mb: Some(1000.0),
        free_vram_mb: Some(11288.0),
        used_ram_mb: 4000.0,
        free_ram_mb: 12384.0,
    };
    let peak = ResourcePeak {
        peak_vram_mb: Some(9500.0),
        min_free_vram_mb: Some(2788.0),
        peak_ram_mb: Some(11500.0),
        min_free_ram_mb: Some(4884.0),
        total_ram_mb: 16384.0,
        max_danger_floor_streak: 0,
        foreign_processes: Vec::new(),
    };
    let res = aggregate_samples(
        stable,
        Some(1500.0),
        baseline,
        peak.clone(),
        dummy_env(8400.0),
    );
    assert!(res.successful);
    assert!(!res.background_load_warning);
    assert_eq!(res.decode_tps_median, Some(51.0));
    assert_eq!(res.decode_tps_min, Some(50.0));
    assert_eq!(res.decode_tps_max, Some(52.0));
    assert_eq!(res.vram_delta_mb, Some(8500.0));
    assert_eq!(res.ram_delta_mb, Some(7500.0));

    // High downward variance (> 20%, run 2 slower) -> background_load_warning
    let noisy = vec![
        SingleRunSample {
            decode_tps: 50.0,
            prefill_tps: 300.0,
            ttft_ms: 100.0,
            prompt_tokens: 256,
            gen_tokens: 64,
            wall_ms: 1380.0,
        },
        SingleRunSample {
            decode_tps: 30.0,
            prefill_tps: 300.0,
            ttft_ms: 100.0,
            prompt_tokens: 256,
            gen_tokens: 64,
            wall_ms: 2200.0,
        },
    ];
    let res_noisy = aggregate_samples(
        noisy,
        Some(1500.0),
        baseline,
        peak.clone(),
        dummy_env(8400.0),
    );
    assert!(res_noisy.background_load_warning);
    assert!(!res_noisy.cold_mmap_warmup_detected);
    assert!(res_noisy
        .warning_reasons
        .iter()
        .any(|w| w.contains("variance")));

    // Cold->warm mmap ramp on 2 runs with no foreign GPU procs -> no penalty / warning
    let cold_ramp = vec![
        SingleRunSample {
            decode_tps: 15.0,
            prefill_tps: 25.0,
            ttft_ms: 16000.0,
            prompt_tokens: 256,
            gen_tokens: 64,
            wall_ms: 20000.0,
        },
        SingleRunSample {
            decode_tps: 30.0,
            prefill_tps: 120.0,
            ttft_ms: 3300.0,
            prompt_tokens: 256,
            gen_tokens: 64,
            wall_ms: 5400.0,
        },
    ];
    let res_ramp = aggregate_samples(cold_ramp, Some(1500.0), baseline, peak, dummy_env(8400.0));
    assert!(!res_ramp.background_load_warning);
    assert!(res_ramp.cold_mmap_warmup_detected);
}

#[test]
fn oom_classification_matches_stderr_patterns() {
    assert_eq!(
        classify_failure_from_stderr("ggml_cuda_init: cudaMalloc failed: out of memory"),
        Some(BenchmarkFailure::Oom)
    );
    assert_eq!(
        classify_failure_from_stderr("CUDA error: out of memory while loading weights"),
        Some(BenchmarkFailure::Oom)
    );
    assert_eq!(
        classify_failure_from_stderr("failed to allocate CUDA0 buffer"),
        Some(BenchmarkFailure::Oom)
    );
    assert_eq!(
        classify_failure_from_stderr("GGML_ASSERT(buffer != nullptr) failed"),
        Some(BenchmarkFailure::Oom)
    );
    assert_eq!(
        classify_failure_from_stderr("invalid command line flag --unknown"),
        None
    );

    let (kind, _) = classify_supervisor_error(&SupervisorError::BackendStartFailed {
        model_id: "m".into(),
        reason: "exit 1: cudaMalloc failed".into(),
    });
    assert_eq!(kind, BenchmarkFailure::Oom);

    let (kind2, _) = classify_supervisor_error(&SupervisorError::BackendStartFailed {
        model_id: "m".into(),
        reason: "exit 1: unknown argument".into(),
    });
    assert_eq!(kind2, BenchmarkFailure::BackendCrash);
}

#[tokio::test]
async fn benchmark_engine_end_to_end_sse_timings_ttft_warmup_and_cache_busting() {
    let requests = Arc::new(Mutex::new(Vec::new()));
    let state = MockServerState {
        requests: Arc::clone(&requests),
        first_chunk_delay: Duration::from_millis(60),
        include_timings: true,
        use_reasoning_content: true,
        cancel_on_req_idx: None,
        hit_count: Arc::new(AtomicUsize::new(0)),
    };
    let (port, url, srv) = spawn_mock_sse_server(state).await;
    let stopped = Arc::new(AtomicBool::new(false));
    let runner = Arc::new(MockRunner {
        base_url: url,
        port,
        stopped: Arc::clone(&stopped),
    });
    let vram = Arc::new(MockVramProvider::from_mb("Mock RTX 3080 Ti", 12288, 9000));
    let host = Arc::new(MockHostTelemetry::from_mb(16384, 12000, 6, 12));
    let inspector = Arc::new(DummyInspector(HashMap::new()));

    let engine =
        BenchmarkEngine::new(runner, vram, host, inspector, AutoYieldConfig::default()).unwrap();

    let (_tx, rx) = watch::channel(false);
    let res = engine
        .run(BenchmarkRequest {
            spec: BenchmarkSpec {
                prompt_tokens_target: 128,
                max_gen_tokens: 64,
                warmup_runs: 1,
                measured_runs: 2,
                temperature: 0.0,
                seed: 42,
                poll_interval_ms: 50,
            },
            launch_spec: dummy_launch_spec(port),
            environment: dummy_env(3000.0),
            gpu_index: Some(0),
            check_auto_yield: false,
            cancel_rx: rx,
        })
        .await;

    srv.abort();
    assert!(
        stopped.load(Ordering::SeqCst),
        "backend must be stopped after benchmark"
    );
    assert!(
        res.successful,
        "expected success, got {:?}",
        res.failure_detail
    );
    // Warmup excluded -> exactly 2 measured samples
    assert_eq!(res.samples.len(), 2);
    assert_eq!(res.prefill_tps_median, Some(420.5));
    assert_eq!(res.decode_tps_median, Some(55.25));
    assert_eq!(res.samples[0].prompt_tokens, 256);
    assert_eq!(res.samples[0].gen_tokens, 64);
    // TTFT waited past the 60ms delay before first non-empty reasoning_content chunk
    assert!(
        res.ttft_ms_median.unwrap_or(0.0) >= 50.0,
        "expected TTFT >= 50ms, got {:?}",
        res.ttft_ms_median
    );

    // Check total HTTP calls = 1 warmup + 2 measured, cache_prompt=false, unique nonces
    let captured = requests.lock().unwrap();
    assert_eq!(captured.len(), 3);
    assert_eq!(captured[0]["max_tokens"], WARMUP_MAX_GEN_TOKENS);
    assert_eq!(captured[0]["cache_prompt"], false);
    assert_eq!(captured[1]["max_tokens"], 64);
    assert_eq!(captured[1]["cache_prompt"], false);
    assert_eq!(captured[1]["temperature"], 0.0);
    assert_eq!(captured[1]["seed"], 42);
    let p1 = captured[1]["messages"][0]["content"].as_str().unwrap();
    let p2 = captured[2]["messages"][0]["content"].as_str().unwrap();
    assert_ne!(p1, p2, "prompts should differ by short nonce prefix");
}

#[tokio::test]
async fn benchmark_engine_cancels_mid_bench_and_stops_backend() {
    let (cancel_tx, cancel_rx) = watch::channel(false);
    let requests = Arc::new(Mutex::new(Vec::new()));
    let state = MockServerState {
        requests: Arc::clone(&requests),
        first_chunk_delay: Duration::from_millis(200),
        include_timings: true,
        use_reasoning_content: false,
        cancel_on_req_idx: Some((1, cancel_tx)),
        hit_count: Arc::new(AtomicUsize::new(0)),
    };
    let (port, url, srv) = spawn_mock_sse_server(state).await;
    let stopped = Arc::new(AtomicBool::new(false));
    let runner = Arc::new(MockRunner {
        base_url: url,
        port,
        stopped: Arc::clone(&stopped),
    });
    let vram = Arc::new(MockVramProvider::from_mb("Mock RTX 3080 Ti", 12288, 9000));
    let host = Arc::new(MockHostTelemetry::from_mb(16384, 12000, 6, 12));
    let inspector = Arc::new(DummyInspector(HashMap::new()));

    let engine =
        BenchmarkEngine::new(runner, vram, host, inspector, AutoYieldConfig::default()).unwrap();

    let res = engine
        .run(BenchmarkRequest {
            spec: BenchmarkSpec {
                prompt_tokens_target: 64,
                max_gen_tokens: 32,
                warmup_runs: 1,
                measured_runs: 3,
                temperature: 0.0,
                seed: 42,
                poll_interval_ms: 50,
            },
            launch_spec: dummy_launch_spec(port),
            environment: dummy_env(3000.0),
            gpu_index: Some(0),
            check_auto_yield: false,
            cancel_rx,
        })
        .await;

    srv.abort();
    assert!(!res.successful);
    assert_eq!(res.failure_reason, Some(BenchmarkFailure::Cancelled));
    assert!(
        stopped.load(Ordering::SeqCst),
        "backend MUST be stopped after mid-bench cancellation"
    );
}
