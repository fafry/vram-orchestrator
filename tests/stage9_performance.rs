use std::collections::{BTreeMap, HashSet};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use axum::body::Body;
use axum::extract::ConnectInfo;
use axum::http::{Request, StatusCode};
use axum::routing::{get, post};
use axum::{Json, Router};
use chrono::Utc;
use serde_json::json;
use tokio::net::TcpListener;
use tokio::sync::watch;
use tower::ServiceExt;

use vram_orchestrator::benchmark::BenchmarkFailure;
use vram_orchestrator::config::{
    AppConfig, AutoYieldConfig, KvCacheType, ModelProfile, MoeStrategy, ResolvedAuth,
};
use vram_orchestrator::gguf::{GgufModelInfo, LayerFootprint};
use vram_orchestrator::hardware::{HardwareProfile, VramTier};
use vram_orchestrator::host::{HostInfo, HostTelemetry, MockHostTelemetry};
use vram_orchestrator::performance::{
    ConfidenceLevel, PerfFeatures, PerformanceModel, PredictionMethod, QueryContext,
};
use vram_orchestrator::proxy::{build_router, ProxyState};
use vram_orchestrator::solver::{solve_with_options, MIB};
use vram_orchestrator::storage::{
    compute_model_fingerprint, ProfileKey, ProfileStore, StoredBenchmarkEntry,
    PROFILE_STORE_SCHEMA_VERSION,
};
use vram_orchestrator::supervisor::{
    BackendLaunchSpec, BackendRunner, ModelMetadataLoader, ProcessInspector, RunningBackend,
    Supervisor, SupervisorError, SupervisorOptions,
};
use vram_orchestrator::tuner::{
    detect_extra_args_conflicts, generate_phase1_candidates, AutoTuner, BackendCapabilities,
    CandidatePhase, OptimizeRequest, TierTuningPolicy, TrialStatus, TuningBudget, TuningConfig,
    TuningGoal,
};
use vram_orchestrator::vram::{MockVramProvider, VramInfo};

struct DummyInspector;
impl ProcessInspector for DummyInspector {
    fn process_name(&self, _pid: u32) -> Option<String> {
        None
    }
}

struct FakeMetaLoader {
    info: GgufModelInfo,
}
impl ModelMetadataLoader for FakeMetaLoader {
    fn load(&self, _path: &Path) -> anyhow::Result<GgufModelInfo> {
        Ok(self.info.clone())
    }
}

fn fake_dense_gguf(name: &str, layers: u32, per_layer_mb: u64) -> GgufModelInfo {
    let layer_bytes = per_layer_mb * MIB;
    let total_dense = layer_bytes * u64::from(layers);
    let mut layer_vec = Vec::new();
    for i in 0..layers {
        layer_vec.push(LayerFootprint {
            index: i,
            head_count_kv: 8,
            is_recurrent: false,
            dense_bytes: layer_bytes,
            moe_expert_bytes: 0,
        });
    }
    GgufModelInfo {
        path: PathBuf::from(name),
        shards: vec![PathBuf::from(name)],
        version: 3,
        tensor_count: 100,
        architecture: "llama".into(),
        name: Some(name.into()),
        file_type: Some(15),
        block_count: layers,
        context_length: 32768,
        embedding_length: 4096,
        head_count: 32,
        head_count_kv_per_layer: vec![8; layers as usize],
        key_length: 128,
        value_length: 128,
        sliding_window: None,
        expert_count: 0,
        expert_used_count: 0,
        nextn_predict_layers: 0,
        ssm: None,
        tokenizer_model: Some("llama".into()),
        vocab_size: Some(32000),
        layers: layer_vec,
        total_weights_bytes: total_dense + 256 * MIB,
        dense_layer_bytes: total_dense,
        moe_expert_bytes: 0,
        moe_layer_bytes: BTreeMap::new(),
        has_mtp: false,
        mtp_bytes: 0,
        mtp_layer_indices: Vec::new(),
        token_embd_bytes: 128 * MIB,
        per_layer_embd_bytes: 0,
        output_bytes: 128 * MIB,
        other_bytes: 0,
        file_size_bytes: total_dense + 256 * MIB,
        parse_time_us: 0,
    }
}

fn fake_moe_gguf(
    name: &str,
    total_layers: u32,
    shared_mb: u64,
    moe_layer_mb: u64,
) -> GgufModelInfo {
    let mut moe_map = BTreeMap::new();
    let mut layers = Vec::new();
    let moe_bytes = moe_layer_mb * MIB;
    let shared_bytes = shared_mb * MIB;
    for i in 0..total_layers {
        moe_map.insert(i, moe_bytes);
        layers.push(LayerFootprint {
            index: i,
            head_count_kv: 4,
            is_recurrent: false,
            dense_bytes: shared_bytes,
            moe_expert_bytes: moe_bytes,
        });
    }
    let total_moe = moe_bytes * u64::from(total_layers);
    let total_dense = shared_bytes * u64::from(total_layers);
    GgufModelInfo {
        path: PathBuf::from(name),
        shards: vec![PathBuf::from(name)],
        version: 3,
        tensor_count: 400,
        architecture: "qwen3moe".into(),
        name: Some(name.into()),
        file_type: Some(15),
        block_count: total_layers,
        context_length: 65536,
        embedding_length: 2048,
        head_count: 16,
        head_count_kv_per_layer: vec![4; total_layers as usize],
        key_length: 128,
        value_length: 128,
        sliding_window: None,
        expert_count: 128,
        expert_used_count: 8,
        nextn_predict_layers: 0,
        ssm: None,
        tokenizer_model: Some("gpt2".into()),
        vocab_size: Some(151936),
        layers,
        total_weights_bytes: total_dense + total_moe + 512 * MIB,
        dense_layer_bytes: total_dense,
        moe_expert_bytes: total_moe,
        moe_layer_bytes: moe_map,
        has_mtp: false,
        mtp_bytes: 0,
        mtp_layer_indices: Vec::new(),
        token_embd_bytes: 256 * MIB,
        per_layer_embd_bytes: 0,
        output_bytes: 256 * MIB,
        other_bytes: 0,
        file_size_bytes: total_dense + total_moe + 512 * MIB,
        parse_time_us: 0,
    }
}

fn make_tuning(
    ctx: u32,
    batch: u32,
    gpu_moe: Option<u32>,
    gpu_layers: Option<u32>,
) -> TuningConfig {
    TuningConfig {
        context_size: ctx,
        kv_cache_k: KvCacheType::Q8_0,
        kv_cache_v: KvCacheType::Q8_0,
        flash_attention: true,
        batch_size: batch,
        ubatch_size: Some(256.min(batch)),
        threads_gen: 8,
        threads_batch: 10,
        gpu_layers,
        moe_strategy: gpu_moe.map(|_| MoeStrategy::StaticPartial),
        gpu_moe_layers: gpu_moe,
        moe_cache_mib: None,
        enable_mtp: false,
    }
}

#[allow(clippy::too_many_arguments)]
fn make_history_entry(
    hw_fp: &str,
    gpu_name: &str,
    tier: VramTier,
    total_vram_mb: f64,
    model_id: &str,
    model_fp: &str,
    tuning: TuningConfig,
    features: PerfFeatures,
    decode: f64,
    prefill: f64,
    peak_vram_mb: f64,
    failure: Option<BenchmarkFailure>,
) -> StoredBenchmarkEntry {
    StoredBenchmarkEntry {
        timestamp_utc: Utc::now(),
        key: ProfileKey {
            hardware_fingerprint: hw_fp.to_string(),
            gpu_name: gpu_name.to_string(),
            driver_version: Some("566.03".into()),
            backend_version: Some("1.0".into()),
            model_id: model_id.to_string(),
            model_fingerprint: model_fp.to_string(),
            context_size: tuning.context_size,
            parallel: 1,
            draft_model_fingerprint: None,
            mmproj_enabled: false,
            mmproj_offload_cpu: false,
        },
        tuning,
        successful: failure.is_none(),
        failure_reason: failure,
        failure_detail: failure.map(|f| f.to_string()),
        decode_tps_median: failure.is_none().then_some(decode),
        prefill_tps_median: failure.is_none().then_some(prefill),
        ttft_ms_median: failure.is_none().then_some(120.0),
        peak_vram_mb: Some(peak_vram_mb),
        baseline_vram_mb: None,
        vram_delta_mb: Some(peak_vram_mb),
        min_free_vram_mb: None,
        peak_ram_mb: Some(10240.0),
        min_free_ram_mb: None,
        ram_thrashing_warning: false,
        startup_time_ms: Some(1500.0),
        background_load_warning: false,
        score: failure.is_none().then_some(1.0),
        vram_tier: Some(tier),
        total_vram_mb: Some(total_vram_mb),
        total_ram_mb: Some(16384.0),
        logical_cores: Some(12),
        is_windows_wddm: Some(true),
        features: Some(features),
        predicted_decode_tps: None,
        predicted_prefill_tps: None,
        prediction_confidence: None,
    }
}

struct MockRunning {
    base_url: String,
    port: u16,
    stopped: Arc<AtomicUsize>,
}

#[async_trait]
impl RunningBackend for MockRunning {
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

struct CountingRunner {
    base_url: String,
    port: u16,
    starts: Arc<AtomicUsize>,
    stopped: Arc<AtomicUsize>,
}

#[async_trait]
impl BackendRunner for CountingRunner {
    async fn start(
        &self,
        _spec: &BackendLaunchSpec,
    ) -> Result<Box<dyn RunningBackend>, SupervisorError> {
        self.starts.fetch_add(1, Ordering::SeqCst);
        Ok(Box::new(MockRunning {
            base_url: self.base_url.clone(),
            port: self.port,
            stopped: Arc::clone(&self.stopped),
        }))
    }
}

async fn spawn_fast_mock_sse(
    decode_tps: f64,
    prefill_tps: f64,
) -> (u16, String, tokio::task::JoinHandle<()>) {
    let app = Router::new()
        .route("/health", get(|| async { Json(json!({"status": "ok"})) }))
        .route(
            "/v1/chat/completions",
            post(move || async move {
                let body = format!(
                    "data: {{\"choices\":[{{\"delta\":{{\"content\":\"ok\"}}}}]}}\n\n\
                     data: {{\"choices\":[],\"timings\":{{\"prompt_n\":128,\"prompt_per_second\":{prefill_tps},\"predicted_n\":32,\"predicted_per_second\":{decode_tps}}}}}\n\n\
                     data: [DONE]\n\n"
                );
                axum::response::Response::builder()
                    .status(StatusCode::OK)
                    .header("content-type", "text/event-stream")
                    .body(Body::from(body))
                    .unwrap()
            }),
        );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let url = format!("http://127.0.0.1:{port}");
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (port, url, handle)
}

#[test]
fn vram_tier_classification_and_policies_cover_4_to_16plus_gb() {
    assert_eq!(VramTier::from_vram_mb(0), VramTier::CpuOnly);
    assert_eq!(VramTier::from_vram_mb(4096), VramTier::Entry4Gb);
    assert_eq!(VramTier::from_vram_mb(4608), VramTier::Entry4Gb);
    assert_eq!(VramTier::from_vram_mb(6144), VramTier::Budget6To8Gb);
    assert_eq!(VramTier::from_vram_mb(8192), VramTier::Budget6To8Gb);
    assert_eq!(VramTier::from_vram_mb(10240), VramTier::MidRange10To12Gb);
    assert_eq!(VramTier::from_vram_mb(12288), VramTier::MidRange10To12Gb);
    assert_eq!(VramTier::from_vram_mb(24576), VramTier::HighEnd16PlusGb);

    let p4 = TierTuningPolicy::for_tier(VramTier::Entry4Gb, true, 16384);
    assert_eq!(p4.batch_candidates, vec![128, 256]);
    assert_eq!(p4.wddm_headroom_mb, 384);
    assert!((p4.max_safe_vram_ratio - 0.90).abs() < 1e-6);
    assert!(p4.prioritize_q4_kv);
    assert!(p4.should_probe_cpu_only(5, 32));
    assert!(!p4.should_probe_cpu_only(10, 32));
    assert!(p4.is_high_ram_pressure(10000.0, 8000.0)); // 10000 > 8000 * 1.15
    assert!(!p4.is_high_ram_pressure(8000.0, 8000.0));

    let p6 = TierTuningPolicy::for_tier(VramTier::Budget6To8Gb, true, 16384);
    assert_eq!(p6.batch_candidates, vec![256, 512]);
    assert_eq!(p6.wddm_headroom_mb, 512);
    assert!((p6.max_safe_vram_ratio - 0.91).abs() < 1e-6);
    assert!(p6.compare_moekv_q8_vs_q4);
    assert!(p6.should_probe_cpu_only(4, 32));

    let p12_win = TierTuningPolicy::for_tier(VramTier::MidRange10To12Gb, true, 32768);
    assert_eq!(p12_win.batch_candidates, vec![256, 512, 1024]);
    assert_eq!(p12_win.wddm_headroom_mb, 448);
    assert!((p12_win.max_safe_vram_ratio - 0.94).abs() < 1e-6);
    assert!(!p12_win.is_high_ram_pressure(20000.0, 8000.0)); // > 17000 MB host RAM

    let p12_lin = TierTuningPolicy::for_tier(VramTier::MidRange10To12Gb, false, 32768);
    assert_eq!(p12_lin.wddm_headroom_mb, 256);

    let p24 = TierTuningPolicy::for_tier(VramTier::HighEnd16PlusGb, true, 65536);
    assert_eq!(p24.batch_candidates, vec![512, 1024, 2048]);
    assert_eq!(p24.wddm_headroom_mb, 384);
    assert!((p24.max_safe_vram_ratio - 0.95).abs() < 1e-6);
    assert!(p24.focus_mtp_and_all_gpu);

    // Entry4Gb Dense PartialLayers with < 20% GPU layers must emit ngl=0 (cpu-only) and prioritize q4_0 KV.
    let huge_dense = fake_dense_gguf("big.gguf", 64, 400);
    let vram4 = VramInfo {
        index: 0,
        vendor: "NVIDIA".into(),
        name: "GTX 1650".into(),
        total_bytes: 4096 * MIB,
        free_bytes: 3600 * MIB,
        used_bytes: 496 * MIB,
        compute_capability: Some((7, 5)),
        source: "mock".into(),
    };
    let host = HostInfo {
        total_ram_bytes: 16384 * MIB,
        available_ram_bytes: 7000 * MIB,
        physical_cores: 4,
        logical_cores: 8,
        cpu_model: Some("Mock CPU".into()),
        base_freq_mhz: Some(3600),
        isa_features: vec!["AVX2".into()],
    };
    let mut cfg = AppConfig::default().solver;
    cfg.target_context = 4096;
    cfg.strict_gpu = false;
    cfg.kv_cache_preferences = vec![KvCacheType::Q8_0, KvCacheType::Q4_0];
    let mut seen = HashSet::new();
    let cands4 = generate_phase1_candidates(
        &huge_dense,
        None,
        None,
        &vram4,
        &host,
        &cfg,
        BackendCapabilities::default(),
        TuningBudget::Quick,
        &mut seen,
    );
    assert!(
        cands4.iter().any(|c| c.tuning.gpu_layers == Some(0)),
        "expected CPU-only fallback candidate on Entry4Gb when <20% layers fit, got {:?}",
        cands4.iter().map(|c| &c.label).collect::<Vec<_>>()
    );
    assert!(
        cands4.iter().any(|c| c.high_ram_pressure),
        "expected high_ram_pressure flag on 16GB RAM host with heavy offload"
    );
    let first_non_base = cands4
        .iter()
        .find(|c| c.phase == CandidatePhase::Phase1Coarse)
        .expect("phase1 candidate");
    assert!(
        first_non_base.label.contains("q4_0"),
        "expected Entry4Gb to prioritize q4_0 KV, got '{}'",
        first_non_base.label
    );

    // MidRange10To12Gb hybrid MoE cache must leave at least wddm_headroom_mb from physical VRAM.
    let moe = fake_moe_gguf("moe35.gguf", 40, 80, 500);
    let vram12 = VramInfo {
        index: 0,
        vendor: "NVIDIA".into(),
        name: "RTX 3080 Ti".into(),
        total_bytes: 12288 * MIB,
        free_bytes: 12288 * MIB,
        used_bytes: 0,
        compute_capability: Some((8, 6)),
        source: "mock".into(),
    };
    let mut h_cfg = AppConfig::default().solver;
    h_cfg.target_context = 16384;
    h_cfg.safety_margin_mb = 128; // smaller than WDDM tier headroom (448 on Windows / 256 on Linux)
    h_cfg.moe_strategy = MoeStrategy::Hybrid;
    let plan_h = solve_with_options(&moe, None, None, &vram12, &host, &h_cfg);
    let expected_headroom_mb = p12_win.wddm_headroom_mb;
    let projected_mb = plan_h.memory.total_projected_bytes / MIB;
    if cfg!(windows) {
        assert!(
            projected_mb + expected_headroom_mb <= 12288,
            "hybrid plan ({projected_mb} MiB) violated WDDM headroom ({expected_headroom_mb} MiB)"
        );
    }

    // MidRange10To12Gb static partial MoE must probe -1 and -2 offsets below baseline.
    let mut sp_cfg = AppConfig::default().solver;
    sp_cfg.target_context = 16384;
    sp_cfg.moe_strategy = MoeStrategy::StaticPartial;
    let base_sp = solve_with_options(&moe, None, None, &vram12, &host, &sp_cfg);
    let mut seen_m = HashSet::new();
    let cands_m = generate_phase1_candidates(
        &moe,
        None,
        None,
        &vram12,
        &host,
        &sp_cfg,
        BackendCapabilities::default(),
        TuningBudget::Quick,
        &mut seen_m,
    );
    let want_m1 = base_sp.gpu_moe_layers.saturating_sub(1);
    let want_m2 = base_sp.gpu_moe_layers.saturating_sub(2);
    assert!(cands_m
        .iter()
        .any(|c| c.tuning.gpu_moe_layers == Some(want_m1)));
    assert!(cands_m
        .iter()
        .any(|c| c.tuning.gpu_moe_layers == Some(want_m2)));
}

#[test]
fn profile_store_migrates_v1_json_to_v2_without_data_loss() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("vram_profiles.json");
    let v1_json = json!({
        "schema_version": 1,
        "best_profiles": {
            "abc123": {
                "id": "abc123",
                "key": {
                    "hardware_fingerprint": "dad32450f674d51c",
                    "gpu_name": "NVIDIA GeForce RTX 3080 Ti",
                    "driver_version": "610.88",
                    "backend_version": "1.1.1",
                    "model_id": "qwen4-q3",
                    "model_fingerprint": "a4e30a52f101785c",
                    "context_size": 32768,
                    "mmproj_enabled": false,
                    "mmproj_offload_cpu": false
                },
                "tuning": {
                    "context_size": 32768,
                    "kv_cache_k": "q8_0",
                    "kv_cache_v": "q8_0",
                    "flash_attention": true,
                    "batch_size": 512,
                    "ubatch_size": 256,
                    "threads_gen": 8,
                    "threads_batch": 10,
                    "gpu_layers": null,
                    "moe_strategy": "static_partial",
                    "gpu_moe_layers": 19,
                    "moe_cache_mib": null,
                    "enable_mtp": false
                },
                "metrics": {
                    "decode_tps_median": 27.74,
                    "prefill_tps_median": 133.54,
                    "ttft_ms_median": 3200.0,
                    "peak_vram_mb": 10447.0,
                    "peak_ram_mb": 15900.0,
                    "startup_time_ms": 120000.0
                },
                "baseline_decode_tps": 19.47,
                "speedup_pct": 42.47,
                "score": 1.38,
                "enabled": true,
                "created_at_utc": "2026-12-24T09:10:23Z",
                "updated_at_utc": "2026-12-24T09:10:23Z"
            }
        },
        "benchmark_history": [
            {
                "timestamp_utc": "2026-12-24T09:10:23Z",
                "key": {
                    "hardware_fingerprint": "dad32450f674d51c",
                    "gpu_name": "NVIDIA GeForce RTX 3080 Ti",
                    "driver_version": "610.88",
                    "backend_version": "1.1.1",
                    "model_id": "qwen4-q3",
                    "model_fingerprint": "a4e30a52f101785c",
                    "context_size": 32768,
                    "mmproj_enabled": false,
                    "mmproj_offload_cpu": false
                },
                "tuning": {
                    "context_size": 32768,
                    "kv_cache_k": "q8_0",
                    "kv_cache_v": "q8_0",
                    "flash_attention": true,
                    "batch_size": 512,
                    "ubatch_size": 256,
                    "threads_gen": 8,
                    "threads_batch": 10,
                    "gpu_layers": null,
                    "moe_strategy": "static_partial",
                    "gpu_moe_layers": 19,
                    "moe_cache_mib": null,
                    "enable_mtp": false
                },
                "successful": true,
                "failure_reason": null,
                "failure_detail": null,
                "decode_tps_median": 27.74,
                "prefill_tps_median": 133.54,
                "ttft_ms_median": 3200.0,
                "peak_vram_mb": 10447.0,
                "peak_ram_mb": 15900.0,
                "startup_time_ms": 120000.0,
                "background_load_warning": false,
                "score": 1.38
            }
        ]
    });
    std::fs::write(&path, serde_json::to_string_pretty(&v1_json).unwrap()).unwrap();

    let store = ProfileStore::load_or_default(Some(path));
    assert_eq!(store.schema_version(), PROFILE_STORE_SCHEMA_VERSION);
    assert_eq!(PROFILE_STORE_SCHEMA_VERSION, 2);
    assert_eq!(store.list_profiles().len(), 1);
    let hist = store.history_snapshot();
    assert_eq!(hist.len(), 1);
    assert_eq!(hist[0].vram_tier, Some(VramTier::MidRange10To12Gb));
    assert!((hist[0].decode_tps_median.unwrap() - 27.74).abs() < 1e-6);
}

#[test]
fn performance_model_cold_start_similarity_ridge_and_oom_risk() {
    let model = fake_moe_gguf("qwen.gguf", 40, 80, 400);
    let model_fp = compute_model_fingerprint(&model, 0, 0);
    let vram = MockVramProvider::from_mb("RTX 3080 Ti", 12288, 11000).with_compute_capability(8, 6);
    let host = MockHostTelemetry::from_mb(16384, 12000, 6, 12);
    let hw = HardwareProfile::collect(&vram, &host, None);
    let vram_info = VramInfo {
        index: 0,
        vendor: "NVIDIA".into(),
        name: "RTX 3080 Ti".into(),
        total_bytes: 12288 * MIB,
        free_bytes: 11000 * MIB,
        used_bytes: 1288 * MIB,
        compute_capability: Some((8, 6)),
        source: "mock".into(),
    };
    let host_info = host.query_host();
    let mut cfg = AppConfig::default().solver;
    cfg.target_context = 32768;
    let plan = solve_with_options(&model, None, None, &vram_info, &host_info, &cfg);
    let tuning = TuningConfig::from_solve_result(&plan, &cfg, &host_info);
    let pm = PerformanceModel::new();

    // 1. Cold start (0 entries) with WDDM cliff & low PCIe ratio
    let cold = pm.predict(&hw, &model, "qwen", 0, &tuning, &plan, &[]);
    assert_eq!(cold.method, PredictionMethod::ColdStartPrior);
    assert_eq!(cold.confidence_level, ConfidenceLevel::Low);
    assert!(cold.confidence >= 0.10 && cold.confidence <= 0.25);

    let bad_feat = PerfFeatures::from_raw(
        12.0, 16.0, 12.0, 1.0, 24.0, false, 32768,
        0.10,    // low GPU layer ratio -> PCIe penalty
        12000.0, // 97.6% VRAM -> WDDM cliff penalty
        12288.0, 14000.0, 16384.0, &tuning,
    );
    let bad_q = QueryContext {
        hardware_fingerprint: &hw.fingerprint.hash,
        gpu_name: "RTX 3080 Ti",
        vram_tier: VramTier::MidRange10To12Gb,
        total_vram_mb: 12288.0,
        total_ram_mb: 16384.0,
        logical_cores: 12,
        is_windows_wddm: true,
        model_id: "qwen",
        model_fingerprint: &model_fp,
        is_moe: false,
        model_size_gb: 24.0,
        total_layers: 40,
        total_moe_layers: 0,
        predicted_vram_mb: 12000.0,
        features: &bad_feat,
    };
    let policy = TierTuningPolicy::for_tier(VramTier::MidRange10To12Gb, true, 16384);
    let cold_bad = pm.predict_from_context(&bad_q, &policy, &[]);
    assert!(cold_bad
        .rationale
        .iter()
        .any(|r| r.contains("PCIe offload penalty")));
    assert!(cold_bad
        .rationale
        .iter()
        .any(|r| r.contains("WDDM cliff penalty")));

    // 2. Historical similarity across DIFFERENT GPU of the SAME tier (RTX 3080 10 GB)
    let feat_base = PerfFeatures::extract(&hw, &model, 0, &tuning, &plan);
    let sim_hist: Vec<StoredBenchmarkEntry> = (0..4)
        .map(|i| {
            make_history_entry(
                "other_3080_fp",
                "RTX 3080 10GB",
                VramTier::MidRange10To12Gb,
                10240.0,
                "qwen",
                &model_fp,
                tuning.clone(),
                feat_base.clone(),
                36.0 + i as f64,
                210.0 + i as f64 * 5.0,
                9800.0,
                None,
            )
        })
        .collect();
    let sim_pred = pm.predict(&hw, &model, "qwen", 0, &tuning, &plan, &sim_hist);
    assert_eq!(sim_pred.method, PredictionMethod::HistoricalSimilarity);
    assert!(sim_pred.similar_hardware_matches >= 4);
    assert!(sim_pred.confidence >= 0.30 && sim_pred.confidence <= 0.75);

    // 3. Ridge regression on 12 synthetic entries with exact dependency +320 MiB VRAM residual
    let mut ridge_hist = Vec::new();
    for i in 0..12 {
        let offload = 0.25 + (i as f64) * 0.06;
        let pred_vram = 5000.0 + offload * 5500.0;
        let f = PerfFeatures::from_raw(
            12.0,
            16.0,
            12.0,
            1.0,
            20.0,
            true,
            32768,
            offload,
            pred_vram,
            12288.0,
            10000.0,
            16384.0,
            &make_tuning(
                32768,
                256 + (i % 3) as u32 * 256,
                Some((offload * 40.0) as u32),
                None,
            ),
        );
        let true_decode = (20.0 + 35.0 * offload).max(5.0);
        let true_prefill = (120.0 + 220.0 * offload).max(20.0);
        ridge_hist.push(make_history_entry(
            &hw.fingerprint.hash,
            "RTX 3080 Ti",
            VramTier::MidRange10To12Gb,
            12288.0,
            "qwen",
            &model_fp,
            make_tuning(
                32768,
                256 + (i % 3) as u32 * 256,
                Some((offload * 40.0) as u32),
                None,
            ),
            f,
            true_decode,
            true_prefill,
            pred_vram + 320.0,
            None,
        ));
    }
    let query_offload = 0.55;
    let query_pred_vram = 5000.0 + query_offload * 5500.0;
    let query_feat = PerfFeatures::from_raw(
        12.0,
        16.0,
        12.0,
        1.0,
        20.0,
        true,
        32768,
        query_offload,
        query_pred_vram,
        12288.0,
        10000.0,
        16384.0,
        &make_tuning(32768, 512, Some(22), None),
    );
    let q_ridge = QueryContext {
        hardware_fingerprint: &hw.fingerprint.hash,
        gpu_name: "RTX 3080 Ti",
        vram_tier: VramTier::MidRange10To12Gb,
        total_vram_mb: 12288.0,
        total_ram_mb: 16384.0,
        logical_cores: 12,
        is_windows_wddm: true,
        model_id: "qwen",
        model_fingerprint: &model_fp,
        is_moe: true,
        model_size_gb: 20.0,
        total_layers: 40,
        total_moe_layers: 40,
        predicted_vram_mb: query_pred_vram,
        features: &query_feat,
    };
    let ridge_pred = pm.predict_from_context(&q_ridge, &policy, &ridge_hist);
    assert_eq!(ridge_pred.method, PredictionMethod::RidgeHybrid);
    let expected_decode = 20.0 + 35.0 * query_offload;
    let rel_err = (ridge_pred.predicted_decode_tps - expected_decode).abs() / expected_decode;
    assert!(
        rel_err < 0.15,
        "expected Ridge error < 15%, got {:.1}% (pred={:.2}, true={:.2})",
        rel_err * 100.0,
        ridge_pred.predicted_decode_tps,
        expected_decode
    );
    assert!(
        ridge_pred.vram_correction_mb > 150.0,
        "expected positive VRAM correction near +320 MiB, got {}",
        ridge_pred.vram_correction_mb
    );
    assert!(
        ridge_pred.confidence >= 0.70,
        "expected high confidence, got {}",
        ridge_pred.confidence
    );

    // 4. OOM risk increases when history contains OOM on lighter/equal config
    let mut oom_hist = ridge_hist;
    oom_hist.push(make_history_entry(
        &hw.fingerprint.hash,
        "RTX 3080 Ti",
        VramTier::MidRange10To12Gb,
        12288.0,
        "qwen",
        &model_fp,
        make_tuning(32768, 512, Some(20), None),
        query_feat.clone(),
        0.0,
        0.0,
        query_pred_vram - 100.0,
        Some(BenchmarkFailure::Oom),
    ));
    let oom_pred = pm.predict_from_context(&q_ridge, &policy, &oom_hist);
    assert!(
        oom_pred.oom_risk >= 0.80,
        "expected high OOM risk, got {}",
        oom_pred.oom_risk
    );
}

#[tokio::test]
async fn autotuner_model_guided_pruning_respects_flag_and_computes_accuracy() {
    let model = fake_dense_gguf("dense.gguf", 24, 250);
    let model_fp = compute_model_fingerprint(&model, 0, 0);
    let vram = Arc::new(
        MockVramProvider::from_mb("RTX 3080 Ti", 12288, 11000).with_compute_capability(8, 6),
    );
    let host = Arc::new(MockHostTelemetry::from_mb(16384, 12000, 6, 12));
    let hw = HardwareProfile::collect(vram.as_ref(), host.as_ref(), None);
    let mut cfg = AppConfig::default().solver;
    cfg.target_context = 4096;
    cfg.kv_cache_preferences = vec![KvCacheType::Q8_0];
    let vram_info = VramInfo {
        index: 0,
        vendor: "NVIDIA".into(),
        name: "RTX 3080 Ti".into(),
        total_bytes: 12288 * MIB,
        free_bytes: 11000 * MIB,
        used_bytes: 1288 * MIB,
        compute_capability: Some((8, 6)),
        source: "mock".into(),
    };
    let host_info = host.query_host();
    let base_plan = solve_with_options(&model, None, None, &vram_info, &host_info, &cfg);
    let base_tuning = TuningConfig::from_solve_result(&base_plan, &cfg, &host_info);
    let base_feat = PerfFeatures::extract(&hw, &model, 0, &base_tuning, &base_plan);

    // Seed high-confidence history (10 clean runs + 1 OOM on same/lighter config so oom_risk >= 0.75)
    let store_pruned = ProfileStore::in_memory();
    let store_no_prune = ProfileStore::in_memory();
    for i in 0..10 {
        let e = make_history_entry(
            &hw.fingerprint.hash,
            "RTX 3080 Ti",
            VramTier::MidRange10To12Gb,
            12288.0,
            "d",
            &model_fp,
            base_tuning.clone(),
            base_feat.clone(),
            40.0 + (i % 2) as f64 * 0.5,
            250.0,
            7200.0,
            None,
        );
        store_pruned.record_benchmark(e.clone());
        store_no_prune.record_benchmark(e);
    }
    let oom_e = make_history_entry(
        &hw.fingerprint.hash,
        "RTX 3080 Ti",
        VramTier::MidRange10To12Gb,
        12288.0,
        "d",
        &model_fp,
        base_tuning.clone(),
        base_feat.clone(),
        0.0,
        0.0,
        6500.0,
        Some(BenchmarkFailure::Oom),
    );
    store_pruned.record_benchmark(oom_e.clone());
    store_no_prune.record_benchmark(oom_e);

    let (port, url, srv) = spawn_fast_mock_sse(41.0, 260.0).await;
    let starts1 = Arc::new(AtomicUsize::new(0));
    let runner1 = Arc::new(CountingRunner {
        base_url: url.clone(),
        port,
        starts: Arc::clone(&starts1),
        stopped: Arc::new(AtomicUsize::new(0)),
    });
    let tuner1 = AutoTuner::new(
        runner1,
        vram.clone(),
        host.clone(),
        Arc::new(DummyInspector),
        AutoYieldConfig::default(),
        store_pruned,
    )
    .unwrap();
    let (_tx1, rx1) = watch::channel(false);
    let res_pruned = tuner1
        .optimize(OptimizeRequest {
            model_id: "d".into(),
            model_info: model.clone(),
            model_file_size_bytes: 0,
            draft_info: None,
            mmproj_spec: None,
            base_solver_cfg: cfg.clone(),
            extra_args: vec![],
            backend_name: "mock".into(),
            backend_executable: PathBuf::from("mock"),
            backend_version: Some("1.0".into()),
            backend_caps: BackendCapabilities::default(),
            startup_timeout: Duration::from_secs(5),
            hardware: hw.clone(),
            budget: TuningBudget::Quick,
            goal: TuningGoal::Balanced,
            max_trials: 4,
            apply: false,
            dry_plan: false,
            model_prune: true,
            check_auto_yield: false,
            cancel_rx: rx1,
        })
        .await;

    let starts2 = Arc::new(AtomicUsize::new(0));
    let runner2 = Arc::new(CountingRunner {
        base_url: url,
        port,
        starts: Arc::clone(&starts2),
        stopped: Arc::new(AtomicUsize::new(0)),
    });
    let tuner2 = AutoTuner::new(
        runner2,
        vram,
        host,
        Arc::new(DummyInspector),
        AutoYieldConfig::default(),
        store_no_prune,
    )
    .unwrap();
    let (_tx2, rx2) = watch::channel(false);
    let res_no_prune = tuner2
        .optimize(OptimizeRequest {
            model_id: "d".into(),
            model_info: model,
            model_file_size_bytes: 0,
            draft_info: None,
            mmproj_spec: None,
            base_solver_cfg: cfg,
            extra_args: vec![],
            backend_name: "mock".into(),
            backend_executable: PathBuf::from("mock"),
            backend_version: Some("1.0".into()),
            backend_caps: BackendCapabilities::default(),
            startup_timeout: Duration::from_secs(5),
            hardware: hw,
            budget: TuningBudget::Quick,
            goal: TuningGoal::Balanced,
            max_trials: 4,
            apply: false,
            dry_plan: false,
            model_prune: false,
            check_auto_yield: false,
            cancel_rx: rx2,
        })
        .await;
    srv.abort();

    // Baseline #0 is never pruned even under high OOM risk.
    assert_eq!(res_pruned.trials[0].phase, CandidatePhase::Baseline);
    assert_eq!(res_pruned.trials[0].status, TrialStatus::Ok);
    assert!(
        res_pruned
            .trials
            .iter()
            .any(|t| t.status == TrialStatus::PrunedByModel),
        "expected PrunedByModel when confidence >= 0.70 and oom_risk >= 0.75"
    );
    assert!(
        res_no_prune
            .trials
            .iter()
            .all(|t| t.status != TrialStatus::PrunedByModel),
        "expected zero PrunedByModel when model_prune=false"
    );
    assert!(starts1.load(Ordering::SeqCst) < starts2.load(Ordering::SeqCst));

    let acc = res_pruned
        .prediction_accuracy
        .expect("expected prediction accuracy summary");
    assert!(acc.evaluated_trials >= 1);
    assert!(acc.decode_mape_pct < 15.0);
}

#[test]
fn extra_args_conflict_detector_catches_all_managed_flags() {
    let args = vec![
        "--jinja".to_string(),
        "-t".to_string(),
        "8".to_string(),
        "--threads-batch=10".to_string(),
        "-b".to_string(),
        "512".to_string(),
        "--ubatch-size".to_string(),
        "256".to_string(),
        "-ngl".to_string(),
        "20".to_string(),
        "-ctk".to_string(),
        "q8_0".to_string(),
        "--cache-type-v=q4_0".to_string(),
        "-fa".to_string(),
        "on".to_string(),
        "--spec-type".to_string(),
        "draft-mtp".to_string(),
    ];
    let conflicts = detect_extra_args_conflicts(&args);
    for flag in [
        "-t",
        "--threads-batch",
        "-b",
        "--ubatch-size",
        "-ngl",
        "-ctk",
        "--cache-type-v",
        "-fa",
        "--spec-type",
    ] {
        assert!(
            conflicts.contains(&flag.to_string()),
            "missing {flag} in {conflicts:?}"
        );
    }
    assert!(!conflicts.contains(&"--jinja".to_string()));
}

#[tokio::test]
async fn admin_predict_endpoint_auth_404_and_status_cache() {
    let mut cfg = AppConfig::default();
    cfg.server.api_key = Some("secret-key".into());
    cfg.server.admin_localhost_only = true;
    let model = ModelProfile {
        id: "demo-dense".into(),
        path: PathBuf::from("demo.gguf"),
        backend: None,
        target_context: Some(8192),
        min_context: None,
        strict_gpu: None,
        draft_path: None,
        mmproj_path: None,
        mmproj_offload_cpu: false,
        extra_args: vec![],
        moe_strategy: None,
        moe_cache_cpu_share: None,
        moe_cache_mib: None,
        enable_mtp: None,
        mtp_draft_n_max: None,
        auto_threads: None,
        threads: None,
        threads_batch: None,
    };
    let vram = Arc::new(
        MockVramProvider::from_mb("RTX 3080 Ti", 12288, 10000).with_compute_capability(8, 6),
    );
    let runner = Arc::new(CountingRunner {
        base_url: "http://127.0.0.1:1".into(),
        port: 1,
        starts: Arc::new(AtomicUsize::new(0)),
        stopped: Arc::new(AtomicUsize::new(0)),
    });
    let sup = Arc::new(
        Supervisor::with_dependencies(
            cfg,
            vec![model],
            vram,
            runner,
            Arc::new(FakeMetaLoader {
                info: fake_dense_gguf("demo.gguf", 24, 250),
            }),
            Arc::new(DummyInspector),
            SupervisorOptions::default(),
        )
        .with_profile_store(ProfileStore::in_memory()),
    );
    let auth = ResolvedAuth {
        api_key: Some("secret-key".into()),
        admin_api_key: Some("secret-key".into()),
        admin_localhost_only: true,
    };
    let app = build_router(ProxyState::with_auth(sup, auth).unwrap());
    let loopback = ConnectInfo(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 50000));

    // 1. Fail-closed without ConnectInfo -> 403
    let req_no_ci = Request::builder()
        .uri("/admin/predict?model=demo-dense")
        .header("authorization", "Bearer secret-key")
        .body(Body::empty())
        .unwrap();
    let resp_no_ci = app.clone().oneshot(req_no_ci).await.unwrap();
    assert_eq!(resp_no_ci.status(), StatusCode::FORBIDDEN);

    // 2. Missing API key -> 401
    let mut req_no_auth = Request::builder()
        .uri("/admin/predict?model=demo-dense")
        .body(Body::empty())
        .unwrap();
    req_no_auth.extensions_mut().insert(loopback);
    let resp_no_auth = app.clone().oneshot(req_no_auth).await.unwrap();
    assert_eq!(resp_no_auth.status(), StatusCode::UNAUTHORIZED);

    // 3. Unknown model -> 404
    let mut req_404 = Request::builder()
        .uri("/admin/predict?model=does-not-exist")
        .header("authorization", "Bearer secret-key")
        .body(Body::empty())
        .unwrap();
    req_404.extensions_mut().insert(loopback);
    let resp_404 = app.clone().oneshot(req_404).await.unwrap();
    assert_eq!(resp_404.status(), StatusCode::NOT_FOUND);

    // 4. Known model -> 200 with full prediction + vram_tier
    let mut req_ok = Request::builder()
        .uri("/admin/predict?model=demo-dense")
        .header("authorization", "Bearer secret-key")
        .body(Body::empty())
        .unwrap();
    req_ok.extensions_mut().insert(loopback);
    let resp_ok = app.clone().oneshot(req_ok).await.unwrap();
    assert_eq!(resp_ok.status(), StatusCode::OK);
    let body_bytes = axum::body::to_bytes(resp_ok.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let json_ok: serde_json::Value = serde_json::from_slice(&body_bytes).unwrap();
    assert_eq!(json_ok["model_id"], "demo-dense");
    assert_eq!(json_ok["vram_tier"], "mid_range_10_to_12gb");
    assert!(
        json_ok["prediction"]["predicted_decode_tps"]
            .as_f64()
            .unwrap()
            > 0.0
    );

    // 5. GET /admin/status includes gpu.vram_tier and cached models[].prediction
    let mut req_st = Request::builder()
        .uri("/admin/status")
        .header("authorization", "Bearer secret-key")
        .body(Body::empty())
        .unwrap();
    req_st.extensions_mut().insert(loopback);
    let resp_st = app.oneshot(req_st).await.unwrap();
    assert_eq!(resp_st.status(), StatusCode::OK);
    let st_bytes = axum::body::to_bytes(resp_st.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let st_json: serde_json::Value = serde_json::from_slice(&st_bytes).unwrap();
    assert_eq!(st_json["gpu"]["vram_tier"], "mid_range_10_to_12gb");
    assert!(
        st_json["models"][0]["prediction"]["decode_tps"]
            .as_f64()
            .unwrap()
            > 0.0
    );
}
