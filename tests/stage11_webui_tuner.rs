//! Integration tests for v0.9.0 Web UI Auto-Tuner & Live Progress:
//! - Full POST /admin/optimize/start -> GET /admin/optimize/status -> Completed lifecycle
//!   with 503/Retry-After on /v1/chat/completions, 409 on /admin/load & /admin/preset & duplicate start,
//!   immediate TUNED profile visibility in GET /admin/status without restart
//! - Idle Ready model auto-unload before optimize & 409 rejection when active lease is held
//! - Bench mode recording benchmark_history without overwriting existing TunedProfile
//! - Manual cancellation preserving completed trials on disk & stopping mock backends
//! - Game Lock preemption (manual POST /admin/lock and Auto-Yield tick)
//! - Validation, auth (401), fail-closed localhost-only (403), and offline dashboard.html check

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use axum::body::Body;
use axum::extract::{ConnectInfo, State};
use axum::http::header::{AUTHORIZATION, CONTENT_TYPE, RETRY_AFTER};
use axum::http::{Request, StatusCode};
use axum::response::Response;
use axum::routing::post;
use axum::{Json, Router};
use chrono::Utc;
use futures_util::stream;
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tokio::sync::{watch, Notify};
use tower::ServiceExt;

use vram_orchestrator::config::{
    AppConfig, AutoYieldConfig, KvCacheType, ModelProfile, MoeStrategy,
};
use vram_orchestrator::gguf::{GgufModelInfo, LayerFootprint};
use vram_orchestrator::hardware::HardwareProfile;
use vram_orchestrator::host::RealHostTelemetry;
use vram_orchestrator::proxy::{build_router, ProxyState};
use vram_orchestrator::solver::MIB;
use vram_orchestrator::storage::{
    total_shard_file_bytes, ProfileKey, ProfileStore, TunedMetricsSummary, TunedProfile,
};
use vram_orchestrator::supervisor::{
    AutoYieldEvaluator, BackendLaunchSpec, BackendRunner, ModelMetadataLoader, ProcessInspector,
    RunningBackend, Supervisor, SupervisorError, SupervisorOptions,
};
use vram_orchestrator::tuner::{TuningConfig, TuningGoal};
use vram_orchestrator::vram::{GpuProcess, VramInfo, VramProvider};

// ---------------------------------------------------------------------------
// Test helpers (mock GGUF, VRAM, ProcessInspector, SSE backend)
// ---------------------------------------------------------------------------

struct ToggleInspector {
    foreign_pid: Arc<AtomicU64>,
    foreign_name: String,
}

impl ToggleInspector {
    fn clean() -> Self {
        Self {
            foreign_pid: Arc::new(AtomicU64::new(0)),
            foreign_name: "game.exe".to_string(),
        }
    }

    fn with_toggle(foreign_pid: Arc<AtomicU64>, foreign_name: &str) -> Self {
        Self {
            foreign_pid,
            foreign_name: foreign_name.to_string(),
        }
    }
}

impl ProcessInspector for ToggleInspector {
    fn process_name(&self, pid: u32) -> Option<String> {
        let target = self.foreign_pid.load(Ordering::Acquire);
        if target != 0 && u64::from(pid) == target {
            Some(self.foreign_name.clone())
        } else {
            None
        }
    }
}

struct MockVram {
    total_bytes: u64,
    free_bytes: Arc<AtomicU64>,
    processes: Arc<Mutex<Vec<GpuProcess>>>,
}

impl MockVram {
    fn new(total_mb: u64, free_mb: u64) -> Self {
        Self {
            total_bytes: total_mb * MIB,
            free_bytes: Arc::new(AtomicU64::new(free_mb * MIB)),
            processes: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn with_processes(total_mb: u64, free_mb: u64, procs: Arc<Mutex<Vec<GpuProcess>>>) -> Self {
        Self {
            total_bytes: total_mb * MIB,
            free_bytes: Arc::new(AtomicU64::new(free_mb * MIB)),
            processes: procs,
        }
    }
}

impl VramProvider for MockVram {
    fn query_gpu(&self, index: u32) -> anyhow::Result<VramInfo> {
        let free = self.free_bytes.load(Ordering::Acquire);
        Ok(VramInfo {
            index,
            vendor: "NVIDIA".into(),
            name: "Mock RTX 3080 Ti".into(),
            total_bytes: self.total_bytes,
            free_bytes: free,
            used_bytes: self.total_bytes.saturating_sub(free),
            compute_capability: Some((8, 6)),
            source: "mock".into(),
        })
    }

    fn list_gpus(&self) -> anyhow::Result<Vec<VramInfo>> {
        Ok(vec![self.query_gpu(0)?])
    }

    fn driver_version(&self) -> anyhow::Result<Option<String>> {
        Ok(Some("566.03".into()))
    }

    fn query_graphics_processes(&self, _index: u32) -> anyhow::Result<Vec<GpuProcess>> {
        Ok(self.processes.lock().unwrap().clone())
    }
}

fn fake_dense_gguf(path: &str, layer_count: u32, layer_mb: u64, embd_mb: u64) -> GgufModelInfo {
    let layers = (0..layer_count)
        .map(|i| LayerFootprint {
            index: i,
            dense_bytes: layer_mb * MIB,
            moe_expert_bytes: 0,
            head_count_kv: 4,
            is_recurrent: false,
        })
        .collect();
    let dense_total = u64::from(layer_count) * layer_mb * MIB;
    GgufModelInfo {
        path: PathBuf::from(path),
        shards: vec![PathBuf::from(path)],
        version: 3,
        architecture: "llama".into(),
        name: Some(path.into()),
        file_type: Some(15),
        block_count: layer_count,
        context_length: 32768,
        embedding_length: 2048,
        head_count: 16,
        head_count_kv_per_layer: vec![4; layer_count as usize],
        key_length: 128,
        value_length: 128,
        sliding_window: None,
        expert_count: 0,
        expert_used_count: 0,
        nextn_predict_layers: 0,
        has_mtp: false,
        mtp_layer_indices: Vec::new(),
        mtp_bytes: 0,
        tokenizer_model: Some("llama".into()),
        vocab_size: Some(32000),
        ssm: None,
        tensor_count: 64,
        total_weights_bytes: dense_total + embd_mb * MIB,
        token_embd_bytes: (embd_mb / 2) * MIB,
        per_layer_embd_bytes: 0,
        output_bytes: (embd_mb - embd_mb / 2) * MIB,
        dense_layer_bytes: dense_total,
        moe_expert_bytes: 0,
        moe_layer_bytes: BTreeMap::new(),
        other_bytes: 0,
        layers,
        file_size_bytes: dense_total + embd_mb * MIB,
        parse_time_us: 10,
    }
}

struct MockMetaLoader(GgufModelInfo);
impl ModelMetadataLoader for MockMetaLoader {
    fn load(&self, _path: &Path) -> anyhow::Result<GgufModelInfo> {
        Ok(self.0.clone())
    }
}

#[derive(Clone)]
struct MockSseState {
    decode_tps: f64,
    prefill_tps: f64,
    delay: Duration,
}

async fn mock_sse_handler(State(st): State<MockSseState>, Json(_body): Json<Value>) -> Response {
    let chunk = json!({
        "choices": [{"delta": {"content": "ok"}}],
        "timings": {
            "prompt_n": 64,
            "prompt_per_second": st.prefill_tps,
            "predicted_n": 16,
            "predicted_per_second": st.decode_tps
        }
    });
    let body = format!("data: {chunk}\n\ndata: [DONE]\n\n");
    let delay = st.delay;
    let s = stream::once(async move {
        if !delay.is_zero() {
            tokio::time::sleep(delay).await;
        }
        Ok::<_, std::io::Error>(axum::body::Bytes::from(body))
    });
    Response::builder()
        .status(StatusCode::OK)
        .header(CONTENT_TYPE, "text/event-stream")
        .body(Body::from_stream(s))
        .unwrap()
}

struct MockServerBackend {
    base_url: String,
    port: u16,
    pid: u32,
    stop_count: Arc<AtomicUsize>,
    active_count: Arc<AtomicUsize>,
    shutdown_tx: Option<watch::Sender<bool>>,
}

#[async_trait]
impl RunningBackend for MockServerBackend {
    fn base_url(&self) -> &str {
        &self.base_url
    }
    fn port(&self) -> u16 {
        self.port
    }
    fn pid(&self) -> Option<u32> {
        Some(self.pid)
    }
    async fn stop(&mut self) -> anyhow::Result<()> {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(true);
            self.stop_count.fetch_add(1, Ordering::AcqRel);
            self.active_count.fetch_sub(1, Ordering::AcqRel);
        }
        Ok(())
    }
}

struct MockTunerRunner {
    starts: Arc<AtomicUsize>,
    stops: Arc<AtomicUsize>,
    active: Arc<AtomicUsize>,
    first_started: Arc<Notify>,
    per_request_delay: Duration,
    slow_after_start_index: Option<usize>,
    slow_start_delay: Duration,
    cancelled_starts: Arc<AtomicBool>,
}

impl MockTunerRunner {
    fn new(per_request_delay: Duration) -> Self {
        Self {
            starts: Arc::new(AtomicUsize::new(0)),
            stops: Arc::new(AtomicUsize::new(0)),
            active: Arc::new(AtomicUsize::new(0)),
            first_started: Arc::new(Notify::new()),
            per_request_delay,
            slow_after_start_index: None,
            slow_start_delay: Duration::ZERO,
            cancelled_starts: Arc::new(AtomicBool::new(false)),
        }
    }

    fn with_slow_start(mut self, after_idx: usize, delay: Duration) -> Self {
        self.slow_after_start_index = Some(after_idx);
        self.slow_start_delay = delay;
        self
    }
}

#[async_trait]
impl BackendRunner for MockTunerRunner {
    async fn start(
        &self,
        spec: &BackendLaunchSpec,
    ) -> Result<Box<dyn RunningBackend>, SupervisorError> {
        let (_tx, rx) = watch::channel(false);
        self.start_cancellable(spec, rx).await
    }

    async fn start_cancellable(
        &self,
        spec: &BackendLaunchSpec,
        mut cancel_rx: watch::Receiver<bool>,
    ) -> Result<Box<dyn RunningBackend>, SupervisorError> {
        let idx = self.starts.fetch_add(1, Ordering::AcqRel);
        self.first_started.notify_waiters();

        if self
            .slow_after_start_index
            .is_some_and(|after| idx >= after)
        {
            tokio::select! {
                biased;
                _ = async {
                    while !*cancel_rx.borrow() {
                        if cancel_rx.changed().await.is_err() {
                            std::future::pending::<()>().await;
                        }
                    }
                } => {
                    self.cancelled_starts.store(true, Ordering::Release);
                    self.stops.fetch_add(1, Ordering::AcqRel);
                    return Err(SupervisorError::Cancelled {
                        model_id: spec.model_id.clone(),
                        reason: "mock cancelled".to_string(),
                    });
                }
                _ = tokio::time::sleep(self.slow_start_delay) => {}
            }
        }

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (stx, mut srx) = watch::channel(false);

        // Vary TPS slightly by launch args so AutoTuner picks a deterministic winner.
        let bonus = if spec.args.windows(2).any(|w| w[0] == "-b" && w[1] == "1024") {
            15.0
        } else {
            0.0
        };
        let state = MockSseState {
            decode_tps: 40.0 + bonus + (idx as f64 % 3.0) * 2.0,
            prefill_tps: 300.0 + bonus * 5.0,
            delay: self.per_request_delay,
        };
        let app = Router::new()
            .route("/v1/chat/completions", post(mock_sse_handler))
            .with_state(state);

        tokio::spawn(async move {
            let _ = axum::serve(listener, app)
                .with_graceful_shutdown(async move {
                    let _ = srx.changed().await;
                })
                .await;
        });

        self.active.fetch_add(1, Ordering::AcqRel);
        Ok(Box::new(MockServerBackend {
            base_url: format!("http://{addr}"),
            port: addr.port(),
            pid: 5000 + idx as u32,
            stop_count: Arc::clone(&self.stops),
            active_count: Arc::clone(&self.active),
            shutdown_tx: Some(stx),
        }))
    }
}

fn build_test_harness(
    store_path: PathBuf,
    runner: Arc<MockTunerRunner>,
    vram: Arc<dyn VramProvider>,
    inspector: Arc<dyn ProcessInspector>,
    api_key: Option<&str>,
    localhost_only: bool,
) -> (Arc<Supervisor>, Router, GgufModelInfo) {
    let mut cfg = AppConfig::default();
    cfg.server.api_key = api_key.map(String::from);
    cfg.server.admin_localhost_only = localhost_only;
    cfg.server.startup_timeout_sec = 5;
    cfg.tuner.auto_apply_profiles = true;
    cfg.tuner.profile_store_path = store_path.clone();
    cfg.auto_yield = AutoYieldConfig {
        enabled: true,
        poll_interval_sec: 1,
        min_free_vram_mb: 512,
        ignore_processes: vec![],
        force_lock_processes: vec!["game.exe".into()],
        min_vram_mb: 256,
        debounce_ticks: 1,
        lock_on_conflict: true,
        release_cooldown_sec: 15,
        allow_force_header: false,
    };

    let model = ModelProfile {
        id: "mock-llm".to_string(),
        path: PathBuf::from("mock-llm.gguf"),
        backend: None,
        draft_path: None,
        mmproj_path: None,
        mmproj_offload_cpu: false,
        target_context: Some(8192),
        min_context: None,
        strict_gpu: None,
        moe_strategy: None,
        moe_cache_cpu_share: None,
        moe_cache_mib: None,
        enable_mtp: None,
        mtp_draft_n_max: None,
        auto_threads: None,
        threads: None,
        threads_batch: None,
        extra_args: vec![],
    };

    let gguf = fake_dense_gguf("mock-llm.gguf", 16, 128, 256);
    let store = ProfileStore::load_or_default(Some(store_path));
    let opts = SupervisorOptions {
        vram_settle_timeout: Duration::from_millis(10),
        vram_poll_interval: Duration::from_millis(5),
        idle_check_interval: Duration::from_secs(60),
        auto_yield_poll_interval: Duration::from_millis(50),
    };
    let sup = Arc::new(
        Supervisor::with_dependencies(
            cfg,
            vec![model],
            vram,
            runner,
            Arc::new(MockMetaLoader(gguf.clone())),
            inspector,
            opts,
        )
        .with_profile_store(store),
    );
    let router = build_router(ProxyState::new(Arc::clone(&sup)).unwrap());
    (sup, router, gguf)
}

fn loopback_req(
    method: &str,
    uri: &str,
    body: Option<Value>,
    bearer: Option<&str>,
) -> Request<Body> {
    let mut builder = Request::builder().method(method).uri(uri);
    if let Some(tok) = bearer {
        builder = builder.header(AUTHORIZATION, format!("Bearer {tok}"));
    }
    let req_body = match body {
        Some(v) => {
            builder = builder.header(CONTENT_TYPE, "application/json");
            Body::from(v.to_string())
        }
        None => Body::empty(),
    };
    let mut req = builder.body(req_body).unwrap();
    req.extensions_mut()
        .insert(ConnectInfo(SocketAddr::from(([127, 0, 0, 1], 40000))));
    req
}

async fn read_json(resp: Response) -> Value {
    let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
        .await
        .unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[tokio::test]
async fn full_optimize_lifecycle_blocks_inference_and_applies_tuned_profile_live() {
    let tmp = tempfile::tempdir().unwrap();
    let store_path = tmp.path().join("profiles.json");
    let runner = Arc::new(MockTunerRunner::new(Duration::from_millis(45)));
    let vram = Arc::new(MockVram::new(12288, 11000));
    let (sup, app, _gguf) = build_test_harness(
        store_path.clone(),
        Arc::clone(&runner),
        vram,
        Arc::new(ToggleInspector::clean()),
        None,
        true,
    );

    // Pre-load idle model to confirm start_optimization unloads it cleanly.
    let lease = sup.acquire("mock-llm").await.unwrap();
    drop(lease);
    assert_eq!(
        sup.admin_status().state,
        vram_orchestrator::supervisor::RuntimePhase::Ready
    );

    // Start optimization.
    let start_resp = app
        .clone()
        .oneshot(loopback_req(
            "POST",
            "/admin/optimize/start",
            Some(json!({
                "model": "mock-llm",
                "mode": "optimize",
                "budget": "quick",
                "goal": "max_decode",
                "max_trials": 3,
                "apply": true
            })),
            None,
        ))
        .await
        .unwrap();
    assert_eq!(start_resp.status(), StatusCode::ACCEPTED);
    let start_json = read_json(start_resp).await;
    assert_eq!(start_json["status"], "running");
    assert_eq!(start_json["model"], "mock-llm");

    // While running: status is optimizing, /v1/chat/completions is 503 Retry-After: 15,
    // /admin/load, /admin/preset, and duplicate /admin/optimize/start are 409 Conflict.
    let st_resp = app
        .clone()
        .oneshot(loopback_req("GET", "/admin/status", None, None))
        .await
        .unwrap();
    let st_json = read_json(st_resp).await;
    assert_eq!(st_json["state"], "optimizing");
    assert!(st_json["active_model"].is_null());
    assert_eq!(st_json["optimization"]["running"], true);

    let chat_resp = app
        .clone()
        .oneshot(loopback_req(
            "POST",
            "/v1/chat/completions",
            Some(json!({"model": "mock-llm", "messages": [{"role": "user", "content": "hi"}]})),
            None,
        ))
        .await
        .unwrap();
    assert_eq!(chat_resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        chat_resp
            .headers()
            .get(RETRY_AFTER)
            .and_then(|v| v.to_str().ok()),
        Some("15")
    );
    let chat_json = read_json(chat_resp).await;
    assert!(
        chat_json["error"]["message"]
            .as_str()
            .unwrap()
            .contains("Model optimization in progress for 'mock-llm'"),
        "unexpected message: {chat_json}"
    );

    let load_resp = app
        .clone()
        .oneshot(loopback_req(
            "POST",
            "/admin/load",
            Some(json!({"model": "mock-llm"})),
            None,
        ))
        .await
        .unwrap();
    assert_eq!(load_resp.status(), StatusCode::CONFLICT);

    let preset_resp = app
        .clone()
        .oneshot(loopback_req(
            "POST",
            "/admin/preset",
            Some(json!({"preset": "max_speed"})),
            None,
        ))
        .await
        .unwrap();
    assert_eq!(preset_resp.status(), StatusCode::CONFLICT);

    let dup_resp = app
        .clone()
        .oneshot(loopback_req(
            "POST",
            "/admin/optimize/start",
            Some(json!({"model": "mock-llm"})),
            None,
        ))
        .await
        .unwrap();
    assert_eq!(dup_resp.status(), StatusCode::CONFLICT);

    // Wait for completion.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(15);
    let final_snap = loop {
        let resp = app
            .clone()
            .oneshot(loopback_req("GET", "/admin/optimize/status", None, None))
            .await
            .unwrap();
        let snap = read_json(resp).await;
        if snap["status"] != "running" {
            break snap;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "optimization timed out: {snap}"
        );
        tokio::time::sleep(Duration::from_millis(40)).await;
    };

    assert_eq!(final_snap["status"], "completed", "snapshot: {final_snap}");
    assert!(final_snap["saved_profile_id"].as_str().is_some());
    assert!(!final_snap["trials"].as_array().unwrap().is_empty());
    assert!(
        store_path.exists(),
        "ProfileStore JSON must be written to disk"
    );

    // Supervisor immediately exposes tuned: true without restart and returns to idle.
    let after_st = read_json(
        app.clone()
            .oneshot(loopback_req("GET", "/admin/status", None, None))
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(after_st["state"], "idle");
    let model_item = after_st["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["id"] == "mock-llm")
        .unwrap();
    assert_eq!(
        model_item["tuned"], true,
        "expected tuned=true: {model_item}"
    );
    assert!(model_item["tuned_summary"].is_object());
    assert_eq!(runner.active.load(Ordering::Acquire), 0);
}

#[tokio::test]
async fn reject_start_when_active_inference_lease_is_held() {
    let tmp = tempfile::tempdir().unwrap();
    let runner = Arc::new(MockTunerRunner::new(Duration::from_millis(10)));
    let vram = Arc::new(MockVram::new(12288, 11000));
    let (sup, app, _gguf) = build_test_harness(
        tmp.path().join("profiles.json"),
        runner,
        vram,
        Arc::new(ToggleInspector::clean()),
        None,
        true,
    );

    let _active_lease = sup.acquire("mock-llm").await.unwrap();
    let resp = app
        .oneshot(loopback_req(
            "POST",
            "/admin/optimize/start",
            Some(json!({"model": "mock-llm"})),
            None,
        ))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::CONFLICT);
}

#[tokio::test]
async fn bench_mode_records_history_without_overwriting_existing_profile() {
    let tmp = tempfile::tempdir().unwrap();
    let store_path = tmp.path().join("profiles.json");
    let runner = Arc::new(MockTunerRunner::new(Duration::from_millis(10)));
    let vram = Arc::new(MockVram::new(12288, 11000));
    let (sup, app, gguf) = build_test_harness(
        store_path.clone(),
        Arc::clone(&runner),
        Arc::clone(&vram) as Arc<dyn VramProvider>,
        Arc::new(ToggleInspector::clean()),
        None,
        true,
    );

    // Seed an existing tuned profile with a sentinel score/speed.
    let hw = HardwareProfile::collect(vram.as_ref(), &RealHostTelemetry, None);
    let key = ProfileKey::build(
        &hw,
        None,
        "mock-llm",
        &gguf,
        total_shard_file_bytes(&gguf),
        8192,
        false,
        0,
        false,
    );
    let pid = key.as_id();
    let sentinel = TunedProfile {
        id: pid.clone(),
        key,
        tuning: TuningConfig {
            context_size: 8192,
            kv_cache_k: KvCacheType::Q8_0,
            kv_cache_v: KvCacheType::Q8_0,
            flash_attention: true,
            batch_size: 512,
            ubatch_size: Some(512),
            threads_gen: 4,
            threads_batch: 6,
            gpu_layers: Some(17),
            moe_strategy: Some(MoeStrategy::StaticPartial),
            gpu_moe_layers: None,
            moe_cache_mib: None,
            enable_mtp: false,
        },
        metrics: TunedMetricsSummary {
            decode_tps_median: 999.0,
            prefill_tps_median: 9999.0,
            ttft_ms_median: 5.0,
            peak_vram_mb: Some(4096.0),
            peak_ram_mb: Some(4096.0),
            startup_time_ms: Some(100.0),
        },
        baseline_decode_tps: 500.0,
        speedup_pct: 99.8,
        score: 2.0,
        enabled: true,
        created_at_utc: Utc::now(),
        updated_at_utc: Utc::now(),
    };
    sup.profile_store().upsert_best_profile(sentinel);
    sup.profile_store().save_async().await;

    let start_resp = app
        .clone()
        .oneshot(loopback_req(
            "POST",
            "/admin/optimize/start",
            Some(json!({
                "model": "mock-llm",
                "mode": "bench",
                "runs": 2
            })),
            None,
        ))
        .await
        .unwrap();
    assert_eq!(start_resp.status(), StatusCode::ACCEPTED);

    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    let snap = loop {
        let s = read_json(
            app.clone()
                .oneshot(loopback_req("GET", "/admin/optimize/status", None, None))
                .await
                .unwrap(),
        )
        .await;
        if s["status"] != "running" {
            break s;
        }
        assert!(tokio::time::Instant::now() < deadline);
        tokio::time::sleep(Duration::from_millis(30)).await;
    };

    assert_eq!(snap["status"], "completed", "bench snap: {snap}");
    assert_eq!(snap["mode"], "bench");
    assert_eq!(snap["trials"].as_array().unwrap().len(), 1);
    assert_eq!(sup.profile_store().history_snapshot().len(), 1);

    let kept = sup.profile_store().find_best_for_model("mock-llm").unwrap();
    assert_eq!(kept.id, pid);
    assert_eq!(kept.metrics.decode_tps_median, 999.0);
    assert_eq!(runner.active.load(Ordering::Acquire), 0);
}

#[tokio::test]
async fn manual_cancel_stops_backend_saves_partial_trials_and_returns_idle() {
    let tmp = tempfile::tempdir().unwrap();
    let store_path = tmp.path().join("profiles.json");
    // Trial #0 finishes fast; Trial #1 blocks in start_cancellable until cancelled.
    let runner = Arc::new(
        MockTunerRunner::new(Duration::from_millis(10)).with_slow_start(1, Duration::from_secs(30)),
    );
    let vram = Arc::new(MockVram::new(12288, 11000));
    let (sup, app, _gguf) = build_test_harness(
        store_path.clone(),
        Arc::clone(&runner),
        vram,
        Arc::new(ToggleInspector::clean()),
        None,
        true,
    );

    // Cancel with no active job -> 409 Conflict.
    let idle_cancel = app
        .clone()
        .oneshot(loopback_req("POST", "/admin/optimize/cancel", None, None))
        .await
        .unwrap();
    assert_eq!(idle_cancel.status(), StatusCode::CONFLICT);

    let start_resp = app
        .clone()
        .oneshot(loopback_req(
            "POST",
            "/admin/optimize/start",
            Some(json!({
                "model": "mock-llm",
                "mode": "optimize",
                "max_trials": 4
            })),
            None,
        ))
        .await
        .unwrap();
    assert_eq!(start_resp.status(), StatusCode::ACCEPTED);

    // Wait until trial #0 finishes and trial #1 is started (blocked in slow_start).
    let wait_deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    while runner.starts.load(Ordering::Acquire) < 2 {
        assert!(tokio::time::Instant::now() < wait_deadline);
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    let cancel_resp = app
        .clone()
        .oneshot(loopback_req("POST", "/admin/optimize/cancel", None, None))
        .await
        .unwrap();
    assert_eq!(cancel_resp.status(), StatusCode::ACCEPTED);
    let cancel_json = read_json(cancel_resp).await;
    assert_eq!(cancel_json["status"], "cancelling");

    let snap_deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    let snap = loop {
        let s = read_json(
            app.clone()
                .oneshot(loopback_req("GET", "/admin/optimize/status", None, None))
                .await
                .unwrap(),
        )
        .await;
        if s["status"] != "running" {
            break s;
        }
        assert!(tokio::time::Instant::now() < snap_deadline);
        tokio::time::sleep(Duration::from_millis(20)).await;
    };

    assert_eq!(snap["status"], "cancelled_by_user", "snap: {snap}");
    assert!(runner.cancelled_starts.load(Ordering::Acquire));
    assert_eq!(runner.active.load(Ordering::Acquire), 0);
    assert_eq!(
        sup.admin_status().state,
        vram_orchestrator::supervisor::RuntimePhase::Idle
    );
    // Partial completed trial #0 must be persisted in benchmark_history and on disk.
    let reloaded = ProfileStore::load_or_default(Some(store_path));
    assert!(
        !reloaded.history_snapshot().is_empty(),
        "expected trial #0 persisted on cancel"
    );
}

#[tokio::test]
async fn game_lock_and_auto_yield_preempt_active_optimization() {
    // 1. Manual POST /admin/lock preemption
    let tmp = tempfile::tempdir().unwrap();
    let runner = Arc::new(
        MockTunerRunner::new(Duration::from_millis(10)).with_slow_start(0, Duration::from_secs(30)),
    );
    let vram = Arc::new(MockVram::new(12288, 11000));
    let (sup, app, _gguf) = build_test_harness(
        tmp.path().join("profiles1.json"),
        Arc::clone(&runner),
        vram,
        Arc::new(ToggleInspector::clean()),
        None,
        true,
    );

    assert_eq!(
        app.clone()
            .oneshot(loopback_req(
                "POST",
                "/admin/optimize/start",
                Some(json!({"model": "mock-llm", "max_trials": 3})),
                None,
            ))
            .await
            .unwrap()
            .status(),
        StatusCode::ACCEPTED
    );

    let wait_deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    while runner.starts.load(Ordering::Acquire) < 1 {
        assert!(tokio::time::Instant::now() < wait_deadline);
        tokio::time::sleep(Duration::from_millis(15)).await;
    }

    let lock_resp = app
        .clone()
        .oneshot(loopback_req("POST", "/admin/lock", Some(json!({})), None))
        .await
        .unwrap();
    assert_eq!(lock_resp.status(), StatusCode::OK);
    let lock_json = read_json(lock_resp).await;
    assert_eq!(lock_json["locked"], true);

    let snap = read_json(
        app.clone()
            .oneshot(loopback_req("GET", "/admin/optimize/status", None, None))
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(snap["status"], "cancelled_by_game_lock", "snap: {snap}");
    assert_eq!(runner.active.load(Ordering::Acquire), 0);
    assert!(sup.game_lock_status().locked);

    // 2. Auto-Yield preemption via foreign GPU process
    let runner2 = Arc::new(
        MockTunerRunner::new(Duration::from_millis(10)).with_slow_start(0, Duration::from_secs(30)),
    );
    let procs = Arc::new(Mutex::new(Vec::new()));
    let foreign_pid = Arc::new(AtomicU64::new(0));
    let vram2 = Arc::new(MockVram::with_processes(12288, 11000, Arc::clone(&procs)));
    let (sup2, app2, _gguf2) = build_test_harness(
        tmp.path().join("profiles2.json"),
        Arc::clone(&runner2),
        vram2,
        Arc::new(ToggleInspector::with_toggle(
            Arc::clone(&foreign_pid),
            "game.exe",
        )),
        None,
        true,
    );

    assert_eq!(
        app2.clone()
            .oneshot(loopback_req(
                "POST",
                "/admin/optimize/start",
                Some(json!({"model": "mock-llm", "max_trials": 3})),
                None,
            ))
            .await
            .unwrap()
            .status(),
        StatusCode::ACCEPTED
    );

    let wait_deadline2 = tokio::time::Instant::now() + Duration::from_secs(10);
    while runner2.starts.load(Ordering::Acquire) < 1 {
        assert!(tokio::time::Instant::now() < wait_deadline2);
        tokio::time::sleep(Duration::from_millis(15)).await;
    }

    foreign_pid.store(7777, Ordering::Release);
    procs.lock().unwrap().push(GpuProcess {
        pid: 7777,
        used_memory_bytes: Some(2048 * MIB),
    });

    let mut eval = AutoYieldEvaluator::new(&sup2.app_config().auto_yield);
    sup2.run_auto_yield_tick(&mut eval).await;

    let snap2 = read_json(
        app2.clone()
            .oneshot(loopback_req("GET", "/admin/optimize/status", None, None))
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(snap2["status"], "cancelled_by_game_lock", "snap2: {snap2}");
    assert_eq!(runner2.active.load(Ordering::Acquire), 0);
    assert!(sup2.game_lock_status().locked);
}

#[tokio::test]
async fn validation_auth_localhost_only_and_offline_dashboard_html() {
    let tmp = tempfile::tempdir().unwrap();
    let runner = Arc::new(MockTunerRunner::new(Duration::from_millis(10)));
    let vram = Arc::new(MockVram::new(12288, 11000));
    let (sup, app, _gguf) = build_test_harness(
        tmp.path().join("profiles.json"),
        runner,
        vram,
        Arc::new(ToggleInspector::clean()),
        Some("secret-token"),
        true,
    );

    // 401 without bearer token on all /admin/optimize/* routes.
    for (method, path, body) in [
        (
            "POST",
            "/admin/optimize/start",
            Some(json!({"model": "mock-llm"})),
        ),
        ("GET", "/admin/optimize/status", None),
        ("POST", "/admin/optimize/cancel", None),
    ] {
        let resp = app
            .clone()
            .oneshot(loopback_req(method, path, body.clone(), None))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED, "{method} {path}");

        // 403 fail-closed when ConnectInfo is missing.
        let mut req_no_ci = Request::builder()
            .method(method)
            .uri(path)
            .header(AUTHORIZATION, "Bearer secret-token");
        let b = match body.clone() {
            Some(v) => {
                req_no_ci = req_no_ci.header(CONTENT_TYPE, "application/json");
                Body::from(v.to_string())
            }
            None => Body::empty(),
        };
        let resp_no_ci = app
            .clone()
            .oneshot(req_no_ci.body(b).unwrap())
            .await
            .unwrap();
        assert_eq!(
            resp_no_ci.status(),
            StatusCode::FORBIDDEN,
            "no ConnectInfo {method} {path}"
        );

        // 403 fail-closed when ConnectInfo is non-loopback.
        let mut req_ext = Request::builder()
            .method(method)
            .uri(path)
            .header(AUTHORIZATION, "Bearer secret-token");
        let b2 = match body {
            Some(v) => {
                req_ext = req_ext.header(CONTENT_TYPE, "application/json");
                Body::from(v.to_string())
            }
            None => Body::empty(),
        };
        let mut req_ext = req_ext.body(b2).unwrap();
        req_ext
            .extensions_mut()
            .insert(ConnectInfo(SocketAddr::from(([192, 168, 1, 55], 50000))));
        let resp_ext = app.clone().oneshot(req_ext).await.unwrap();
        assert_eq!(
            resp_ext.status(),
            StatusCode::FORBIDDEN,
            "non-loopback {method} {path}"
        );
    }

    // 404 unknown model.
    let resp_404 = app
        .clone()
        .oneshot(loopback_req(
            "POST",
            "/admin/optimize/start",
            Some(json!({"model": "does-not-exist"})),
            Some("secret-token"),
        ))
        .await
        .unwrap();
    assert_eq!(resp_404.status(), StatusCode::NOT_FOUND);

    // 503 with Retry-After when Game Lock is active.
    sup.manual_lock(None, Some("test".into())).await;
    let resp_503 = app
        .clone()
        .oneshot(loopback_req(
            "POST",
            "/admin/optimize/start",
            Some(json!({"model": "mock-llm"})),
            Some("secret-token"),
        ))
        .await
        .unwrap();
    assert_eq!(resp_503.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(resp_503.headers().contains_key(RETRY_AFTER));

    // Offline dashboard HTML check: zero http:// or https:// links, contains Auto-Tuner UI.
    let html_resp = app
        .oneshot(loopback_req("GET", "/", None, None))
        .await
        .unwrap();
    assert_eq!(html_resp.status(), StatusCode::OK);
    let html_bytes = axum::body::to_bytes(html_resp.into_body(), 2 * 1024 * 1024)
        .await
        .unwrap();
    let html = String::from_utf8(html_bytes.to_vec()).unwrap();
    assert!(
        !html.contains("http://"),
        "dashboard.html must not contain http://"
    );
    assert!(
        !html.contains("https://"),
        "dashboard.html must not contain https://"
    );
    assert!(html.contains("optimize-modal"));
    assert!(html.contains("opt-live-panel"));
    assert!(html.contains("opt-trials-tbody"));
    assert!(html.contains("Cancel Optimization"));
    let _ = TuningGoal::Balanced;
}
