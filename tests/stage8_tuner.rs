//! Integration tests for Iteration 2 (v0.6.0):
//! - Pure-Rust ProfileStore persistence, atomic overwrite, schema versioning, compatibility checks, ring cap
//! - 2-phase coordinate search space (MoE & Dense, dedup, max_trials)
//! - AutoTuner early pruning (OOM watermark), goal-based winner selection, mid-tune cancellation
//! - Supervisor auto-apply, tighter-VRAM fallback, WDDM spillover auto-disable
//! - Admin API (/admin/profiles, /admin/profiles/reset) auth + fail-closed localhost-only

use std::collections::{BTreeMap, HashMap};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use axum::body::Body;
use axum::extract::{ConnectInfo, State};
use axum::http::header::{AUTHORIZATION, CONTENT_TYPE};
use axum::http::{Request, StatusCode};
use axum::response::Response;
use axum::routing::post;
use axum::{Json, Router};
use chrono::Utc;
use futures_util::stream;
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tokio::sync::watch;
use tower::ServiceExt;

use vram_orchestrator::config::{
    AppConfig, AutoYieldConfig, KvCacheType, ModelProfile, MoeStrategy,
};
use vram_orchestrator::gguf::{GgufModelInfo, LayerFootprint};
use vram_orchestrator::hardware::HardwareProfile;
use vram_orchestrator::host::{HostTelemetry, MockHostTelemetry, RealHostTelemetry};
use vram_orchestrator::proxy::{build_router, ProxyState};
use vram_orchestrator::solver::{solve_with_options, MIB};
use vram_orchestrator::storage::{
    total_shard_file_bytes, ProfileKey, ProfileStore, StoredBenchmarkEntry, TunedMetricsSummary,
    TunedProfile, MAX_BENCHMARK_HISTORY, PROFILE_STORE_SCHEMA_VERSION,
};
use vram_orchestrator::supervisor::{
    BackendLaunchSpec, BackendRunner, ModelMetadataLoader, ProcessInspector, RunningBackend,
    Supervisor, SupervisorError, SupervisorOptions, TimingsSample,
};
use vram_orchestrator::tuner::{
    plan_dry_candidates, AutoTuner, BackendCapabilities, OptimizeRequest, TrialStatus,
    TuningBudget, TuningConfig, TuningGoal,
};
use vram_orchestrator::vram::{MockVramProvider, VramInfo, VramProvider};

struct DummyInspector;
impl ProcessInspector for DummyInspector {
    fn process_name(&self, _pid: u32) -> Option<String> {
        None
    }
}

struct DynamicVram {
    total_bytes: u64,
    free_bytes: Arc<AtomicU64>,
    driver: Option<String>,
}

impl DynamicVram {
    fn new(total_mb: u64, free_mb: u64, driver: Option<&str>) -> Self {
        Self {
            total_bytes: total_mb * MIB,
            free_bytes: Arc::new(AtomicU64::new(free_mb * MIB)),
            driver: driver.map(String::from),
        }
    }

    fn set_free_mb(&self, free_mb: u64) {
        self.free_bytes.store(free_mb * MIB, Ordering::Release);
    }
}

impl VramProvider for DynamicVram {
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
        Ok(self.driver.clone())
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

fn fake_moe_gguf(path: &str, layer_count: u32, dense_mb: u64, moe_mb: u64) -> GgufModelInfo {
    let mut moe_map = BTreeMap::new();
    let mut layers = Vec::new();
    for i in 0..layer_count {
        moe_map.insert(i, moe_mb * MIB);
        layers.push(LayerFootprint {
            index: i,
            dense_bytes: dense_mb * MIB,
            moe_expert_bytes: moe_mb * MIB,
            head_count_kv: 4,
            is_recurrent: false,
        });
    }
    let dense_total = u64::from(layer_count) * dense_mb * MIB;
    let moe_total = u64::from(layer_count) * moe_mb * MIB;
    GgufModelInfo {
        path: PathBuf::from(path),
        shards: vec![PathBuf::from(path)],
        version: 3,
        architecture: "qwen4exp".into(),
        name: Some(path.into()),
        file_type: Some(15),
        block_count: layer_count,
        context_length: 65536,
        embedding_length: 2048,
        head_count: 16,
        head_count_kv_per_layer: vec![4; layer_count as usize],
        key_length: 128,
        value_length: 128,
        sliding_window: None,
        expert_count: 64,
        expert_used_count: 8,
        nextn_predict_layers: 0,
        has_mtp: false,
        mtp_layer_indices: Vec::new(),
        mtp_bytes: 0,
        tokenizer_model: Some("gpt2".into()),
        vocab_size: Some(32000),
        ssm: None,
        tensor_count: 256,
        total_weights_bytes: dense_total + moe_total + 512 * MIB,
        token_embd_bytes: 256 * MIB,
        per_layer_embd_bytes: 0,
        output_bytes: 256 * MIB,
        dense_layer_bytes: dense_total,
        moe_expert_bytes: moe_total,
        moe_layer_bytes: moe_map,
        other_bytes: 0,
        layers,
        file_size_bytes: dense_total + moe_total + 512 * MIB,
        parse_time_us: 10,
    }
}

struct FakeMetadataLoader(GgufModelInfo);
impl ModelMetadataLoader for FakeMetadataLoader {
    fn load(&self, _path: &Path) -> anyhow::Result<GgufModelInfo> {
        Ok(self.0.clone())
    }
}

#[derive(Clone)]
struct TunerMockSseState {
    scores_by_batch: Arc<HashMap<u32, (f64, f64, f64)>>, // batch_size -> (decode, prefill, ttft_ms)
    current_batch: Arc<AtomicU64>,
    cancel_tx: Option<watch::Sender<bool>>,
    cancel_after_hits: Option<usize>,
    hits: Arc<AtomicUsize>,
}

async fn tuner_mock_sse(State(st): State<TunerMockSseState>, _body: Json<Value>) -> Response {
    let hit = st.hits.fetch_add(1, Ordering::SeqCst);
    if let (Some(target), Some(ref tx)) = (st.cancel_after_hits, &st.cancel_tx) {
        if hit == target {
            let _ = tx.send(true);
        }
    }
    let batch = st.current_batch.load(Ordering::Acquire) as u32;
    let (decode, prefill, _ttft) = st
        .scores_by_batch
        .get(&batch)
        .copied()
        .unwrap_or((40.0, 200.0, 200.0));
    let payload = format!(
        "data: {{\"choices\":[{{\"delta\":{{\"content\":\"ok\"}}}}],\"timings\":{{\"prompt_n\":256,\"prompt_per_second\":{prefill},\"predicted_n\":64,\"predicted_per_second\":{decode}}}}}\n\ndata: [DONE]\n\n"
    );
    let s = stream::once(async move {
        tokio::time::sleep(Duration::from_millis(10)).await;
        Ok::<_, std::convert::Infallible>(axum::body::Bytes::from(payload))
    });
    Response::builder()
        .status(200)
        .header(CONTENT_TYPE, "text/event-stream")
        .body(Body::from_stream(s))
        .unwrap()
}

struct MockBackendInstance {
    base_url: String,
    port: u16,
    stopped: Arc<AtomicUsize>,
}

#[async_trait]
impl RunningBackend for MockBackendInstance {
    fn base_url(&self) -> &str {
        &self.base_url
    }
    fn port(&self) -> u16 {
        self.port
    }
    async fn stop(&mut self) -> anyhow::Result<()> {
        self.stopped.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

struct RecordingRunner {
    base_url: String,
    port: u16,
    current_batch: Arc<AtomicU64>,
    launched_args: Arc<Mutex<Vec<Vec<String>>>>,
    stopped: Arc<AtomicUsize>,
    oom_when_gpu_moe_at_least: Option<u32>,
}

#[async_trait]
impl BackendRunner for RecordingRunner {
    async fn start(
        &self,
        spec: &BackendLaunchSpec,
    ) -> Result<Box<dyn RunningBackend>, SupervisorError> {
        self.launched_args.lock().unwrap().push(spec.args.clone());

        // Track `-b` value so the mock SSE server returns speed for this batch size.
        if let Some(pos) = spec.args.iter().position(|a| a == "-b") {
            if let Some(b) = spec.args.get(pos + 1).and_then(|s| s.parse::<u64>().ok()) {
                self.current_batch.store(b, Ordering::Release);
            }
        }

        // Simulate OOM when gpu_moe_layers >= threshold (count omitted from -ot rule).
        if let Some(thresh) = self.oom_when_gpu_moe_at_least {
            if let Some(pos) = spec.args.iter().position(|a| a == "-ot") {
                let ot = spec.args.get(pos + 1).map(String::as_str).unwrap_or("");
                if let Some(start) = ot.find(r"blk\.(").and_then(|i| ot.get(i + 6..)) {
                    if let Some(end) = start.find(')') {
                        let cpu_count =
                            start[..end].split('|').filter(|s| !s.is_empty()).count() as u32;
                        let gpu_moe = 20u32.saturating_sub(cpu_count);
                        if gpu_moe >= thresh {
                            return Err(SupervisorError::BackendStartFailed {
                                model_id: spec.model_id.clone(),
                                reason: "cudaMalloc failed: out of memory".into(),
                            });
                        }
                    }
                }
            }
        }

        Ok(Box::new(MockBackendInstance {
            base_url: self.base_url.clone(),
            port: self.port,
            stopped: Arc::clone(&self.stopped),
        }))
    }
}

async fn spawn_tuner_mock_server(
    state: TunerMockSseState,
) -> (u16, String, tokio::task::JoinHandle<()>) {
    let app = Router::new()
        .route("/v1/chat/completions", post(tuner_mock_sse))
        .with_state(state);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let url = format!("http://127.0.0.1:{port}");
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (port, url, handle)
}

#[tokio::test]
async fn profile_store_atomic_overwrite_future_schema_compat_and_history_cap() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("vram_profiles.json");

    let vram = MockVramProvider::from_mb("RTX 3080 Ti", 12288, 10000);
    let host = MockHostTelemetry::from_mb(16384, 12000, 6, 12);
    let hw = HardwareProfile::collect(&vram, &host, None);
    let model = fake_dense_gguf("m.gguf", 16, 200, 256);

    let key = ProfileKey::build(
        &hw,
        Some("1.0".into()),
        "m",
        &model,
        1000,
        32768,
        false,
        0,
        false,
    );
    let tuning = TuningConfig {
        context_size: 32768,
        kv_cache_k: KvCacheType::Q8_0,
        kv_cache_v: KvCacheType::Q8_0,
        flash_attention: true,
        batch_size: 512,
        ubatch_size: Some(256),
        threads_gen: 8,
        threads_batch: 10,
        gpu_layers: Some(17),
        moe_strategy: None,
        gpu_moe_layers: None,
        moe_cache_mib: None,
        enable_mtp: false,
    };

    let store = ProfileStore::load_or_default(Some(path.clone()));
    assert_eq!(store.schema_version(), PROFILE_STORE_SCHEMA_VERSION);

    // Push > 500 entries and verify ring cap.
    for _ in 0..(MAX_BENCHMARK_HISTORY + 15) {
        store.record_benchmark(StoredBenchmarkEntry {
            timestamp_utc: Utc::now(),
            key: key.clone(),
            tuning: tuning.clone(),
            successful: true,
            failure_reason: None,
            failure_detail: None,
            decode_tps_median: Some(50.0),
            prefill_tps_median: Some(300.0),
            ttft_ms_median: Some(100.0),
            peak_vram_mb: Some(5000.0),
            baseline_vram_mb: None,
            vram_delta_mb: Some(4000.0),
            min_free_vram_mb: None,
            peak_ram_mb: Some(8000.0),
            min_free_ram_mb: None,
            ram_thrashing_warning: false,
            startup_time_ms: Some(1000.0),
            background_load_warning: false,
            score: Some(1.0),
            vram_tier: None,
            total_vram_mb: None,
            total_ram_mb: None,
            logical_cores: None,
            is_windows_wddm: None,
            features: None,
            predicted_decode_tps: None,
            predicted_prefill_tps: None,
            prediction_confidence: None,
        });
    }
    assert_eq!(store.benchmark_history().len(), MAX_BENCHMARK_HISTORY);

    let prof = TunedProfile {
        id: key.as_id(),
        key: key.clone(),
        tuning: tuning.clone(),
        metrics: TunedMetricsSummary {
            decode_tps_median: 55.0,
            prefill_tps_median: 320.0,
            ttft_ms_median: 90.0,
            peak_vram_mb: Some(5200.0),
            peak_ram_mb: Some(8100.0),
            startup_time_ms: Some(1200.0),
        },
        baseline_decode_tps: 50.0,
        speedup_pct: 10.0,
        score: 1.09,
        enabled: true,
        created_at_utc: Utc::now(),
        updated_at_utc: Utc::now(),
    };
    store.upsert_best_profile(prof);
    store.save_async().await;
    // Repeated atomic overwrite on Windows must succeed with no leftover .tmp.
    store.save_async().await;
    assert!(path.exists());
    assert!(!path.with_extension("json.tmp").exists());

    // Reload and verify strict compatibility rejection on driver/backend/ctx/model_fingerprint changes.
    let reloaded = ProfileStore::load_or_default(Some(path.clone()));
    assert!(reloaded.find_compatible_best(&key).is_some());

    let mut diff_drv = key.clone();
    diff_drv.driver_version = Some("999.99".into());
    assert!(reloaded.find_compatible_best(&diff_drv).is_none());

    let mut diff_bk = key.clone();
    diff_bk.backend_version = Some("2.0".into());
    assert!(reloaded.find_compatible_best(&diff_bk).is_none());

    let mut diff_ctx = key.clone();
    diff_ctx.context_size = 16384;
    assert!(reloaded.find_compatible_best(&diff_ctx).is_none());

    let mut diff_fp = key.clone();
    diff_fp.model_fingerprint = "deadbeefdeadbeef".into();
    assert!(reloaded.find_compatible_best(&diff_fp).is_none());

    // Future schema_version must NOT overwrite the user's file.
    let future_path = dir.path().join("future_profiles.json");
    let future_content = r#"{"schema_version": 99, "best_profiles": {}, "future_field": "keep"}"#;
    std::fs::write(&future_path, future_content).unwrap();
    let future_store = ProfileStore::load_or_default(Some(future_path.clone()));
    assert!(future_store.is_read_only());
    assert!(future_store.list_profiles().is_empty());
    future_store.upsert_best_profile(TunedProfile {
        id: "x".into(),
        key,
        tuning,
        metrics: TunedMetricsSummary {
            decode_tps_median: 1.0,
            prefill_tps_median: 1.0,
            ttft_ms_median: 1.0,
            peak_vram_mb: None,
            peak_ram_mb: None,
            startup_time_ms: None,
        },
        baseline_decode_tps: 1.0,
        speedup_pct: 0.0,
        score: 1.0,
        enabled: true,
        created_at_utc: Utc::now(),
        updated_at_utc: Utc::now(),
    });
    future_store.save_async().await;
    assert_eq!(
        std::fs::read_to_string(&future_path).unwrap(),
        future_content
    );
}

#[test]
fn search_space_generates_moe_and_dense_candidates_within_budget() {
    let host = MockHostTelemetry::from_mb(16384, 12000, 6, 12).query_host();
    let vram = VramInfo {
        index: 0,
        vendor: "NVIDIA".into(),
        name: "RTX 3080 Ti".into(),
        total_bytes: 12288 * MIB,
        free_bytes: 10000 * MIB,
        used_bytes: 2288 * MIB,
        compute_capability: Some((8, 6)),
        source: "mock".into(),
    };
    let mut cfg = AppConfig::default().solver;
    cfg.target_context = 16384;
    cfg.kv_cache_preferences = vec![KvCacheType::Q8_0];
    cfg.moe_strategy = MoeStrategy::StaticPartial;

    let moe = fake_moe_gguf("moe.gguf", 20, 100, 500);
    let moe_cands = plan_dry_candidates(
        &moe,
        None,
        None,
        &vram,
        &host,
        &cfg,
        BackendCapabilities::default(),
        TuningBudget::Quick,
        6,
    );
    assert_eq!(moe_cands.len(), 6);
    assert_eq!(moe_cands[0].label, "baseline");
    assert!(moe_cands
        .iter()
        .any(|c| { c.phase == vram_orchestrator::tuner::CandidatePhase::Phase1Coarse }));
    let p2_count = moe_cands
        .iter()
        .filter(|c| c.phase == vram_orchestrator::tuner::CandidatePhase::Phase2Fine)
        .count();
    assert!(
        p2_count >= 2,
        "Quick budget (max_trials=6) must reserve at least 2 slots for Phase2Fine, got {p2_count}: {moe_cands:?}"
    );
    assert!(moe_cands
        .iter()
        .any(|c| c.label.contains("gpu_moe=") || c.label.contains("moe=")));
    assert!(moe_cands.iter().any(|c| c.label.contains("(on P1 winner)")));

    let dense = fake_dense_gguf("dense.gguf", 32, 400, 512);
    let dense_cands = plan_dry_candidates(
        &dense,
        None,
        None,
        &vram,
        &host,
        &cfg,
        BackendCapabilities::default(),
        TuningBudget::Deep,
        10,
    );
    assert!(dense_cands.len() <= 10);
    assert!(dense_cands.iter().any(|c| c.label.contains("ngl=")));
}

#[tokio::test]
async fn autotuner_goal_selection_oom_watermark_and_cancel_history_preservation() {
    // 1. Goal differentiation: batch=512 (base 50/200), batch=256 (faster decode 60/180), batch=1024 (faster prefill 48/360)
    let mut scores = HashMap::new();
    scores.insert(512, (50.0, 200.0, 200.0));
    scores.insert(256, (60.0, 180.0, 220.0));
    scores.insert(1024, (48.0, 360.0, 120.0));

    let current_batch = Arc::new(AtomicU64::new(512));
    let state = TunerMockSseState {
        scores_by_batch: Arc::new(scores),
        current_batch: Arc::clone(&current_batch),
        cancel_tx: None,
        cancel_after_hits: None,
        hits: Arc::new(AtomicUsize::new(0)),
    };
    let (port, url, srv) = spawn_tuner_mock_server(state).await;
    let stopped = Arc::new(AtomicUsize::new(0));
    let launched = Arc::new(Mutex::new(Vec::new()));
    let runner = Arc::new(RecordingRunner {
        base_url: url,
        port,
        current_batch: Arc::clone(&current_batch),
        launched_args: Arc::clone(&launched),
        stopped: Arc::clone(&stopped),
        oom_when_gpu_moe_at_least: None,
    });
    let vram = Arc::new(DynamicVram::new(12288, 10000, Some("560.00")));
    let host = Arc::new(MockHostTelemetry::from_mb(16384, 12000, 6, 12));
    let hw = HardwareProfile::collect(vram.as_ref(), host.as_ref(), None);
    let dense = fake_dense_gguf("d.gguf", 16, 200, 256);

    let mut base_cfg = AppConfig::default().solver;
    base_cfg.target_context = 4096;
    base_cfg.kv_cache_preferences = vec![KvCacheType::Q8_0];
    base_cfg.auto_threads = false;
    base_cfg.threads = Some(8);
    base_cfg.threads_batch = Some(10);

    let store_bal = ProfileStore::in_memory();
    let tuner_bal = AutoTuner::new(
        runner.clone(),
        vram.clone(),
        host.clone(),
        Arc::new(DummyInspector),
        AutoYieldConfig::default(),
        store_bal,
    )
    .unwrap();
    let (_tx1, rx1) = watch::channel(false);
    let res_bal = tuner_bal
        .optimize(OptimizeRequest {
            model_id: "d".into(),
            model_info: dense.clone(),
            model_file_size_bytes: 0,
            draft_info: None,
            mmproj_spec: None,
            base_solver_cfg: base_cfg.clone(),
            extra_args: vec![],
            backend_name: "mock".into(),
            backend_executable: PathBuf::from("mock"),
            backend_version: Some("1.0".into()),
            backend_caps: BackendCapabilities::default(),
            startup_timeout: Duration::from_secs(5),
            hardware: hw.clone(),
            budget: TuningBudget::Deep,
            goal: TuningGoal::MaxDecode,
            max_trials: 10,
            apply: true,
            dry_plan: false,
            model_prune: true,
            check_auto_yield: false,
            cancel_rx: rx1,
        })
        .await;

    let (_tx2, rx2) = watch::channel(false);
    let res_pre = tuner_bal
        .optimize(OptimizeRequest {
            model_id: "d".into(),
            model_info: dense.clone(),
            model_file_size_bytes: 0,
            draft_info: None,
            mmproj_spec: None,
            base_solver_cfg: base_cfg.clone(),
            extra_args: vec![],
            backend_name: "mock".into(),
            backend_executable: PathBuf::from("mock"),
            backend_version: Some("1.0".into()),
            backend_caps: BackendCapabilities::default(),
            startup_timeout: Duration::from_secs(5),
            hardware: hw.clone(),
            budget: TuningBudget::Deep,
            goal: TuningGoal::MaxPrefill,
            max_trials: 10,
            apply: true,
            dry_plan: false,
            model_prune: true,
            check_auto_yield: false,
            cancel_rx: rx2,
        })
        .await;

    srv.abort();
    assert_eq!(
        res_bal.winner_tuning.as_ref().map(|t| t.batch_size),
        Some(256)
    );
    assert_eq!(
        res_pre.winner_tuning.as_ref().map(|t| t.batch_size),
        Some(1024)
    );

    // 2. OOM watermark pruning test on MoE model
    let state2 = TunerMockSseState {
        scores_by_batch: Arc::new(HashMap::new()),
        current_batch: Arc::new(AtomicU64::new(512)),
        cancel_tx: None,
        cancel_after_hits: None,
        hits: Arc::new(AtomicUsize::new(0)),
    };
    let (port2, url2, srv2) = spawn_tuner_mock_server(state2).await;
    let stopped2 = Arc::new(AtomicUsize::new(0));
    let runner_oom = Arc::new(RecordingRunner {
        base_url: url2,
        port: port2,
        current_batch: Arc::new(AtomicU64::new(512)),
        launched_args: Arc::new(Mutex::new(Vec::new())),
        stopped: Arc::clone(&stopped2),
        oom_when_gpu_moe_at_least: Some(8),
    });
    let moe = fake_moe_gguf("moe.gguf", 20, 100, 500);
    let mut moe_cfg = AppConfig::default().solver;
    moe_cfg.target_context = 4096;
    moe_cfg.kv_cache_preferences = vec![KvCacheType::Q8_0];
    let store_oom = ProfileStore::in_memory();
    let tuner_oom = AutoTuner::new(
        runner_oom,
        vram.clone(),
        host.clone(),
        Arc::new(DummyInspector),
        AutoYieldConfig::default(),
        store_oom,
    )
    .unwrap();
    let (_tx3, rx3) = watch::channel(false);
    let res_oom = tuner_oom
        .optimize(OptimizeRequest {
            model_id: "moe".into(),
            model_info: moe,
            model_file_size_bytes: 0,
            draft_info: None,
            mmproj_spec: None,
            base_solver_cfg: moe_cfg,
            extra_args: vec![],
            backend_name: "mock".into(),
            backend_executable: PathBuf::from("mock"),
            backend_version: Some("1.0".into()),
            backend_caps: BackendCapabilities::default(),
            startup_timeout: Duration::from_secs(5),
            hardware: hw.clone(),
            budget: TuningBudget::Quick,
            goal: TuningGoal::Balanced,
            max_trials: 6,
            apply: false,
            dry_plan: false,
            model_prune: true,
            check_auto_yield: false,
            cancel_rx: rx3,
        })
        .await;
    srv2.abort();
    assert!(
        res_oom
            .trials
            .iter()
            .any(|t| t.status == TrialStatus::Failed || t.status == TrialStatus::PrunedWatermark),
        "expected OOM failure or watermark prune, got {:?}",
        res_oom.trials.iter().map(|t| t.status).collect::<Vec<_>>()
    );

    // 2b. Verify Quick budget (max_trials=6) runs BOTH Phase1Coarse and Phase2Fine in optimize().
    let store_q = ProfileStore::in_memory();
    let state_q = TunerMockSseState {
        scores_by_batch: Arc::new(HashMap::new()),
        current_batch: Arc::new(AtomicU64::new(512)),
        cancel_tx: None,
        cancel_after_hits: None,
        hits: Arc::new(AtomicUsize::new(0)),
    };
    let (port_q, url_q, srv_q) = spawn_tuner_mock_server(state_q).await;
    let runner_q = Arc::new(RecordingRunner {
        base_url: url_q,
        port: port_q,
        current_batch: Arc::new(AtomicU64::new(512)),
        launched_args: Arc::new(Mutex::new(Vec::new())),
        stopped: Arc::new(AtomicUsize::new(0)),
        oom_when_gpu_moe_at_least: None,
    });
    let tuner_q = AutoTuner::new(
        runner_q,
        vram.clone(),
        host.clone(),
        Arc::new(DummyInspector),
        AutoYieldConfig::default(),
        store_q,
    )
    .unwrap();
    let (_txq, rxq) = watch::channel(false);
    let moe_q = fake_moe_gguf("moe_q.gguf", 20, 100, 500);
    let mut moe_q_cfg = AppConfig::default().solver;
    moe_q_cfg.target_context = 4096;
    moe_q_cfg.kv_cache_preferences = vec![KvCacheType::Q8_0];
    let res_q = tuner_q
        .optimize(OptimizeRequest {
            model_id: "moe_q".into(),
            model_info: moe_q,
            model_file_size_bytes: 0,
            draft_info: None,
            mmproj_spec: None,
            base_solver_cfg: moe_q_cfg,
            extra_args: vec![],
            backend_name: "mock".into(),
            backend_executable: PathBuf::from("mock"),
            backend_version: Some("1.0".into()),
            backend_caps: BackendCapabilities::default(),
            startup_timeout: Duration::from_secs(5),
            hardware: hw.clone(),
            budget: TuningBudget::Quick,
            goal: TuningGoal::Balanced,
            max_trials: 6,
            apply: false,
            dry_plan: false,
            model_prune: true,
            check_auto_yield: false,
            cancel_rx: rxq,
        })
        .await;
    srv_q.abort();
    assert!(
        res_q.trials.iter().any(|t| t.phase
            == vram_orchestrator::tuner::CandidatePhase::Phase1Coarse
            && t.status == TrialStatus::Ok),
        "Quick budget must run Phase1Coarse candidates"
    );
    assert!(
        res_q.trials.iter().any(|t| t.phase
            == vram_orchestrator::tuner::CandidatePhase::Phase2Fine
            && t.status == TrialStatus::Ok),
        "Quick budget must run Phase2Fine candidates"
    );

    // 3. Cancellation preserves completed benchmark_history entries and stops backend.
    let (cancel_tx, cancel_rx) = watch::channel(false);
    let state3 = TunerMockSseState {
        scores_by_batch: Arc::new(HashMap::new()),
        current_batch: Arc::new(AtomicU64::new(512)),
        cancel_tx: Some(cancel_tx),
        cancel_after_hits: Some(4), // Cancel during candidate #1 after candidate #0 completes
        hits: Arc::new(AtomicUsize::new(0)),
    };
    let (port3, url3, srv3) = spawn_tuner_mock_server(state3).await;
    let stopped3 = Arc::new(AtomicUsize::new(0));
    let runner_cancel = Arc::new(RecordingRunner {
        base_url: url3,
        port: port3,
        current_batch: Arc::new(AtomicU64::new(512)),
        launched_args: Arc::new(Mutex::new(Vec::new())),
        stopped: Arc::clone(&stopped3),
        oom_when_gpu_moe_at_least: None,
    });
    let dir = tempfile::tempdir().unwrap();
    let store_path = dir.path().join("cancel_profiles.json");
    let store_cancel = ProfileStore::load_or_default(Some(store_path.clone()));
    let tuner_cancel = AutoTuner::new(
        runner_cancel,
        vram,
        host,
        Arc::new(DummyInspector),
        AutoYieldConfig::default(),
        store_cancel,
    )
    .unwrap();
    let res_cancel = tuner_cancel
        .optimize(OptimizeRequest {
            model_id: "d".into(),
            model_info: dense,
            model_file_size_bytes: 0,
            draft_info: None,
            mmproj_spec: None,
            base_solver_cfg: base_cfg,
            extra_args: vec![],
            backend_name: "mock".into(),
            backend_executable: PathBuf::from("mock"),
            backend_version: Some("1.0".into()),
            backend_caps: BackendCapabilities::default(),
            startup_timeout: Duration::from_secs(5),
            hardware: hw,
            budget: TuningBudget::Quick,
            goal: TuningGoal::Balanced,
            max_trials: 6,
            apply: true,
            dry_plan: false,
            model_prune: true,
            check_auto_yield: false,
            cancel_rx,
        })
        .await;
    srv3.abort();
    assert!(res_cancel.cancelled);
    assert!(!res_cancel.applied);
    assert!(stopped3.load(Ordering::SeqCst) >= 1);
    let saved = ProfileStore::load_or_default(Some(store_path));
    assert!(
        !saved.benchmark_history().is_empty(),
        "completed trials must be persisted on cancellation"
    );
}

#[tokio::test]
async fn supervisor_auto_apply_fallback_spillover_disable_and_admin_profiles_auth() {
    let dir = tempfile::tempdir().unwrap();
    let store_path = dir.path().join("vram_profiles.json");

    let mut cfg = AppConfig::default();
    cfg.server.api_key = Some("secret-token".into());
    cfg.server.admin_localhost_only = true;
    cfg.tuner.auto_apply_profiles = true;
    cfg.tuner.profile_store_path = store_path.clone();
    cfg.wddm_guard.enabled = true;
    cfg.wddm_guard.calibration_file = Some(dir.path().join("cal.json"));
    cfg.wddm_guard.speed_drop_detection = true;
    cfg.wddm_guard.speed_drop_min_tokens = 32;
    cfg.wddm_guard.speed_drop_consecutive = 1;
    cfg.solver.target_context = 4096;
    cfg.solver.kv_cache_preferences = vec![KvCacheType::Q8_0];

    let model = fake_dense_gguf("mock_dense.gguf", 16, 200, 256);
    let profile = ModelProfile {
        id: "m1".into(),
        path: PathBuf::from("mock_dense.gguf"),
        backend: None,
        draft_path: None,
        mmproj_path: None,
        mmproj_offload_cpu: false,
        target_context: Some(4096),
        min_context: None,
        strict_gpu: Some(true),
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

    let vram = Arc::new(DynamicVram::new(12288, 10000, Some("560.00")));
    let host_info = RealHostTelemetry.query_host();
    let hw = HardwareProfile::collect(vram.as_ref(), &RealHostTelemetry, None);
    let base_plan = solve_with_options(
        &model,
        None,
        None,
        &vram.query_gpu(0).unwrap(),
        &host_info,
        &cfg.solver,
    );
    let mut custom_tuning = TuningConfig::from_solve_result(&base_plan, &cfg.solver, &host_info);
    custom_tuning.batch_size = 1024;
    custom_tuning.ubatch_size = Some(256);
    custom_tuning.threads_gen = 4;
    custom_tuning.threads_batch = 6;

    let key = ProfileKey::build(
        &hw,
        None,
        "m1",
        &model,
        total_shard_file_bytes(&model),
        4096,
        false,
        0,
        false,
    );
    let store = ProfileStore::load_or_default(Some(store_path.clone()));
    store.upsert_best_profile(TunedProfile {
        id: key.as_id(),
        key: key.clone(),
        tuning: custom_tuning,
        metrics: TunedMetricsSummary {
            decode_tps_median: 60.0,
            prefill_tps_median: 400.0,
            ttft_ms_median: 80.0,
            peak_vram_mb: Some(5000.0),
            peak_ram_mb: Some(9000.0),
            startup_time_ms: Some(900.0),
        },
        baseline_decode_tps: 50.0,
        speedup_pct: 20.0,
        score: 1.2,
        enabled: true,
        created_at_utc: Utc::now(),
        updated_at_utc: Utc::now(),
    });
    store.save_async().await;

    let launched = Arc::new(Mutex::new(Vec::new()));
    let stopped = Arc::new(AtomicUsize::new(0));
    let runner = Arc::new(RecordingRunner {
        base_url: "http://127.0.0.1:1".into(),
        port: 1,
        current_batch: Arc::new(AtomicU64::new(0)),
        launched_args: Arc::clone(&launched),
        stopped,
        oom_when_gpu_moe_at_least: None,
    });

    let sup = Arc::new(
        Supervisor::with_dependencies(
            cfg.clone(),
            vec![profile],
            vram.clone(),
            runner.clone(),
            Arc::new(FakeMetadataLoader(model.clone())),
            Arc::new(DummyInspector),
            SupervisorOptions::default(),
        )
        .with_profile_store(store.clone()),
    );

    // 1. Auto-apply succeeds when VRAM is plentiful.
    let lease = sup.acquire("m1").await.unwrap();
    let args = launched.lock().unwrap().last().unwrap().clone();
    assert!(
        args.windows(2).any(|w| w == ["-b", "1024"]),
        "expected -b 1024 in {args:?}"
    );
    let status = sup.admin_status();
    let lp = status.launch_plan.unwrap();
    assert!(lp.tuned_applied);
    assert_eq!(lp.tuned_profile_id.as_deref(), Some(key.as_id().as_str()));
    assert!(status.models[0].tuned);

    // 2. WDDM speed_drop spillover automatically disables the applied tuned profile.
    sup.record_timings_async(
        "m1",
        TimingsSample {
            prompt_per_second: Some(300.0),
            predicted_per_second: Some(60.0),
            prompt_n: Some(128),
            predicted_n: Some(64),
        },
    )
    .await;
    sup.record_timings_async(
        "m1",
        TimingsSample {
            prompt_per_second: Some(50.0),
            predicted_per_second: Some(10.0), // huge drop -> spillover!
            prompt_n: Some(128),
            predicted_n: Some(64),
        },
    )
    .await;
    assert!(
        store.find_compatible_best(&key).is_none(),
        "tuned profile must be auto-disabled after WDDM spillover"
    );
    drop(lease);
    sup.manual_unload(true).await;

    // 3. Tighter live VRAM causes safe fallback to solver.rs instead of blindly applying profile.
    let mut f16_key = key.clone();
    f16_key.context_size = 4096;
    let mut heavy_tuning = TuningConfig::from_solve_result(&base_plan, &cfg.solver, &host_info);
    heavy_tuning.gpu_layers = Some(16);
    heavy_tuning.kv_cache_k = KvCacheType::F16;
    heavy_tuning.kv_cache_v = KvCacheType::F16;
    store.upsert_best_profile(TunedProfile {
        id: f16_key.as_id(),
        key: f16_key,
        tuning: heavy_tuning,
        metrics: TunedMetricsSummary {
            decode_tps_median: 60.0,
            prefill_tps_median: 400.0,
            ttft_ms_median: 80.0,
            peak_vram_mb: Some(8000.0),
            peak_ram_mb: Some(9000.0),
            startup_time_ms: Some(900.0),
        },
        baseline_decode_tps: 50.0,
        speedup_pct: 20.0,
        score: 1.2,
        enabled: true,
        created_at_utc: Utc::now(),
        updated_at_utc: Utc::now(),
    });
    vram.set_free_mb(3500); // Tighter than full F16 + all 16 layers
    let mut tight_cfg = cfg.clone();
    tight_cfg.solver.strict_gpu = false;
    let mut profile_tight = sup.model_profiles()[0].clone();
    profile_tight.strict_gpu = Some(false);
    let sup_tight = Arc::new(
        Supervisor::with_dependencies(
            tight_cfg,
            vec![profile_tight],
            vram.clone(),
            runner.clone(),
            Arc::new(FakeMetadataLoader(model)),
            Arc::new(DummyInspector),
            SupervisorOptions::default(),
        )
        .with_profile_store(store.clone()),
    );
    let _lease2 = sup_tight.acquire("m1").await.unwrap();
    let lp2 = sup_tight.admin_status().launch_plan.unwrap();
    assert!(
        !lp2.tuned_applied,
        "must fall back to dynamic solver plan when live VRAM is tighter"
    );

    // 4. Admin API auth & fail-closed admin_localhost_only checks.
    let app = build_router(ProxyState::new(Arc::clone(&sup)).unwrap());

    // Missing ConnectInfo -> 403 fail-closed
    let req_no_ci = Request::builder()
        .uri("/admin/profiles")
        .header(AUTHORIZATION, "Bearer secret-token")
        .body(Body::empty())
        .unwrap();
    let resp_no_ci = app.clone().oneshot(req_no_ci).await.unwrap();
    assert_eq!(resp_no_ci.status(), StatusCode::FORBIDDEN);

    // Loopback without key -> 401
    let mut req_no_key = Request::builder()
        .uri("/admin/profiles")
        .body(Body::empty())
        .unwrap();
    req_no_key
        .extensions_mut()
        .insert(ConnectInfo(SocketAddr::from(([127, 0, 0, 1], 5555))));
    let resp_no_key = app.clone().oneshot(req_no_key).await.unwrap();
    assert_eq!(resp_no_key.status(), StatusCode::UNAUTHORIZED);

    // Loopback with valid key -> 200 GET /admin/profiles
    let mut req_ok = Request::builder()
        .uri("/admin/profiles")
        .header(AUTHORIZATION, "Bearer secret-token")
        .body(Body::empty())
        .unwrap();
    req_ok
        .extensions_mut()
        .insert(ConnectInfo(SocketAddr::from(([127, 0, 0, 1], 5555))));
    let resp_ok = app.clone().oneshot(req_ok).await.unwrap();
    assert_eq!(resp_ok.status(), StatusCode::OK);

    // POST /admin/profiles/reset?model=m1 with valid key -> 200 and clears entry
    let mut req_reset = Request::builder()
        .method("POST")
        .uri("/admin/profiles/reset?model=m1")
        .header(AUTHORIZATION, "Bearer secret-token")
        .body(Body::empty())
        .unwrap();
    req_reset
        .extensions_mut()
        .insert(ConnectInfo(SocketAddr::from(([127, 0, 0, 1], 5555))));
    let resp_reset = app.oneshot(req_reset).await.unwrap();
    assert_eq!(resp_reset.status(), StatusCode::OK);
    let body = axum::body::to_bytes(resp_reset.into_body(), usize::MAX)
        .await
        .unwrap();
    let val: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(val["removed_count"], json!(1));
}
