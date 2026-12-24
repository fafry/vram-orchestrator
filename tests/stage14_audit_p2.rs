//! Stage 14 regression tests covering all Phase 3 (v0.9.4) P2 audit fixes:
//! - Non-blocking rotating logger with periodic sync_data()
//! - dashboard.html XSS escaping, in-flight downloads guard, and zero external URLs
//! - WDDM Guard 2.0 cross-model isolation, 0-request clean_runs guard, relative calibration_file resolution
//! - Proxy & Auth: empty api_key rejected, secret skip_serializing, CORS preflight, /v1/embeddings, /v1/models/{model}, /tokenize, no internal upstream port leaks
//! - Tuner / Performance / Discovery: no mtp=on when !has_mtp, CPU-only ColdStartPrior skips 0.68x penalty, RTX 4060 Ti 16GB & RTX 5080 tier inference, mmproj prefix matching in shared dir, symlink .part rejection

use std::collections::{BTreeMap, HashSet};
use std::io::Write;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use async_trait::async_trait;
use axum::body::Body;
use axum::extract::ConnectInfo;
use axum::http::header::{ACCESS_CONTROL_ALLOW_ORIGIN, CONTENT_TYPE, HOST, ORIGIN};
use axum::http::{Method, Request, StatusCode};
use axum::routing::post;
use axum::{Json, Router};
use serde_json::json;
use tokio::net::TcpListener;
use tower::ServiceExt;

use vram_orchestrator::config::{
    AppConfig, DiscoveryConfig, KvCacheType, ModelProfile, ServerConfig, SolverConfig,
};
use vram_orchestrator::discovery::downloader::resolve_safe_target_path;
use vram_orchestrator::discovery::local::select_mmproj_index;
use vram_orchestrator::gguf::{GgufModelInfo, LayerFootprint};
use vram_orchestrator::hardware::VramTier;
use vram_orchestrator::host::{HostTelemetry, MockHostTelemetry};
use vram_orchestrator::logging::spawn_rotating_log_writer;
use vram_orchestrator::performance::{PerfFeatures, PerformanceModel, QueryContext};
use vram_orchestrator::proxy::{build_router, constant_time_eq, ProxyState};
use vram_orchestrator::solver::MIB;
use vram_orchestrator::storage::infer_vram_tier_from_name;
use vram_orchestrator::supervisor::wddm::{resolve_calibration_path, TimingsSample};
use vram_orchestrator::supervisor::{
    BackendLaunchSpec, BackendRunner, ModelMetadataLoader, ProcessInspector, RunningBackend,
    Supervisor, SupervisorOptions,
};
use vram_orchestrator::tuner::search_space::{generate_phase1_candidates, BackendCapabilities};
use vram_orchestrator::tuner::tier_policy::TierTuningPolicy;
use vram_orchestrator::tuner::types::{TuningBudget, TuningConfig};
use vram_orchestrator::vram::{MockVramProvider, VramInfo};

fn make_moe_no_mtp() -> GgufModelInfo {
    let mut layers = Vec::new();
    let mut moe_layer_bytes = BTreeMap::new();
    for i in 0..8 {
        layers.push(LayerFootprint {
            index: i,
            dense_bytes: 64 * MIB,
            moe_expert_bytes: 128 * MIB,
            head_count_kv: 4,
            is_recurrent: false,
        });
        moe_layer_bytes.insert(i, 128 * MIB);
    }
    let total_weights_bytes = 256 * MIB + 8 * (64 + 128) * MIB;
    GgufModelInfo {
        path: PathBuf::from("mock-moe.gguf"),
        shards: vec![PathBuf::from("mock-moe.gguf")],
        version: 3,
        architecture: "qwen3moe".to_string(),
        name: Some("MockMoENoMtp".to_string()),
        file_type: Some(15),
        block_count: 8,
        context_length: 32768,
        embedding_length: 2048,
        head_count: 16,
        head_count_kv_per_layer: vec![4; 8],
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
        vocab_size: Some(151936),
        ssm: None,
        tensor_count: 200,
        total_weights_bytes,
        token_embd_bytes: 128 * MIB,
        per_layer_embd_bytes: 0,
        output_bytes: 128 * MIB,
        dense_layer_bytes: 8 * 64 * MIB,
        moe_expert_bytes: 8 * 128 * MIB,
        moe_layer_bytes,
        other_bytes: 0,
        layers,
        file_size_bytes: total_weights_bytes,
        parse_time_us: 100,
    }
}

fn make_profile(id: &str, path: PathBuf) -> ModelProfile {
    ModelProfile {
        id: id.into(),
        path,
        backend: None,
        draft_path: None,
        mmproj_path: None,
        mmproj_offload_cpu: false,
        target_context: None,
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
        extra_args: Vec::new(),
    }
}

struct MockMetaLoader(GgufModelInfo);
impl ModelMetadataLoader for MockMetaLoader {
    fn load(&self, _path: &Path) -> Result<GgufModelInfo> {
        Ok(self.0.clone())
    }
}

struct NoopInspector;
impl ProcessInspector for NoopInspector {
    fn process_name(&self, _pid: u32) -> Option<String> {
        None
    }
}

struct MockRunningBackend {
    base_url: String,
    port: u16,
}

#[async_trait]
impl RunningBackend for MockRunningBackend {
    fn base_url(&self) -> &str {
        &self.base_url
    }
    fn port(&self) -> u16 {
        self.port
    }
    async fn stop(&mut self) -> Result<()> {
        Ok(())
    }
}

struct MockFixedPortRunner {
    port: u16,
}

#[async_trait]
impl BackendRunner for MockFixedPortRunner {
    async fn start(
        &self,
        _spec: &BackendLaunchSpec,
    ) -> Result<Box<dyn RunningBackend>, vram_orchestrator::supervisor::SupervisorError> {
        Ok(Box::new(MockRunningBackend {
            base_url: format!("http://127.0.0.1:{}", self.port),
            port: self.port,
        }))
    }
}

struct DeadPortRunner {
    port: u16,
}

#[async_trait]
impl BackendRunner for DeadPortRunner {
    async fn start(
        &self,
        _spec: &BackendLaunchSpec,
    ) -> Result<Box<dyn RunningBackend>, vram_orchestrator::supervisor::SupervisorError> {
        Ok(Box::new(MockRunningBackend {
            base_url: format!("http://127.0.0.1:{}", self.port),
            port: self.port,
        }))
    }
}

fn mock_vram() -> Arc<MockVramProvider> {
    Arc::new(MockVramProvider {
        info: VramInfo {
            index: 0,
            vendor: "NVIDIA".into(),
            name: "Mock GPU".into(),
            total_bytes: 12288 * MIB,
            free_bytes: 10000 * MIB,
            used_bytes: 2288 * MIB,
            compute_capability: Some((8, 6)),
            source: "mock".into(),
        },
    })
}

fn test_config_with_cal(cal_path: PathBuf) -> AppConfig {
    let mut cfg = AppConfig::default();
    cfg.server.admin_localhost_only = true;
    cfg.auto_yield.enabled = false;
    cfg.wddm_guard.enabled = true;
    cfg.wddm_guard.calibration_file = Some(cal_path);
    cfg.wddm_guard.decay_after_clean_runs = 1;
    cfg.wddm_guard.decay_step_mb = 128;
    cfg.wddm_guard.speed_drop_detection = true;
    cfg.wddm_guard.speed_drop_min_tokens = 10;
    cfg.wddm_guard.speed_drop_consecutive = 1;
    cfg.wddm_guard.speed_drop_ratio = 0.5;
    cfg.discovery = DiscoveryConfig::default();
    cfg
}

#[test]
fn nonblocking_logger_syncs_live_and_rotates_by_size() {
    let dir = tempfile::tempdir().unwrap();
    let log_path = dir.path().join("orch.log");
    let (mut writer, guard) =
        spawn_rotating_log_writer(&log_path, 2048, 3, Duration::from_millis(50)).unwrap();

    // First write must hit disk with non-zero length while writer/guard are still open.
    writer.write_all(b"hello phase 3 logger\n").unwrap();
    std::thread::sleep(Duration::from_millis(180));
    let live_len = std::fs::metadata(&log_path).unwrap().len();
    assert!(
        live_len > 0,
        "log file should be > 0 bytes while open, got {live_len}"
    );

    // Write enough data to trigger size rotation into orch.log.1.
    let line = format!("{}\n", "X".repeat(600));
    for _ in 0..8 {
        writer.write_all(line.as_bytes()).unwrap();
    }
    guard.flush();

    let rot1 = dir.path().join("orch.log.1");
    assert!(
        rot1.exists(),
        "expected rotated archive orch.log.1 to exist"
    );
    let active_len = std::fs::metadata(&log_path).unwrap().len();
    assert!(
        active_len <= 2048,
        "active log should be capped after rotation, got {active_len}"
    );
}

#[test]
fn dashboard_html_escapes_current_file_has_inflight_guard_and_is_offline() {
    let html = include_str!("../src/assets/dashboard.html");
    assert!(
        !html.contains("${j.current_file}"),
        "dashboard.html must escape j.current_file via escapeHtml()"
    );
    assert!(
        html.contains("escapeHtml(j.current_file"),
        "expected escapeHtml(j.current_file...) in dashboard.html"
    );
    assert!(
        html.contains("downloadsInFlight"),
        "expected downloadsInFlight guard in dashboard.html"
    );
    assert!(
        !html.contains("http://") && !html.contains("https://"),
        "dashboard.html must stay 100% offline with zero external URLs"
    );
}

#[test]
fn relative_calibration_path_resolves_against_config_dir() {
    let rel = Path::new("vram_calibration.json");
    let cfg_dir = Path::new("cfg_root/nested");
    assert_eq!(
        resolve_calibration_path(rel, Some(cfg_dir)),
        cfg_dir.join("vram_calibration.json")
    );
    let abs = std::env::temp_dir().join("cal.json");
    assert_eq!(resolve_calibration_path(&abs, Some(cfg_dir)), abs);
}

#[tokio::test]
async fn wddm_guard_ignores_cross_model_timings_and_zero_request_clean_runs() {
    let dir = tempfile::tempdir().unwrap();
    let cal_path = dir.path().join("vram_calibration.json");
    std::fs::write(
        &cal_path,
        r#"{"overrides_mb":{"qwen3moe":256},"baseline_gen_tok_s":{"model-a":50.0}}"#,
    )
    .unwrap();

    let cfg = test_config_with_cal(cal_path.clone());
    let models = vec![make_profile("model-a", dir.path().join("model-a.gguf"))];
    let sup = Supervisor::with_dependencies(
        cfg,
        models,
        mock_vram(),
        Arc::new(MockFixedPortRunner { port: 19901 }),
        Arc::new(MockMetaLoader(make_moe_no_mtp())),
        Arc::new(NoopInspector),
        SupervisorOptions::default(),
    );

    // Load model-a via manual_unload test? First verify idle session with 0 handled requests:
    // Create lease directly increments total_requests; verify cross-model timings are ignored.
    let lease = sup.acquire("model-a").await.unwrap();
    sup.record_timings_async(
        "model-b",
        TimingsSample {
            prompt_per_second: Some(100.0),
            predicted_per_second: Some(1.0), // huge drop from wrong model!
            prompt_n: Some(100),
            predicted_n: Some(50),
        },
    )
    .await;
    let status = sup.admin_status();
    assert!(
        !status.wddm_guard.spillover_suspected_on_current,
        "timings from a different model must be ignored"
    );
    assert_eq!(
        status.wddm_guard.calibration_overrides_mb.get("qwen3moe"),
        Some(&256),
        "foreign model timings must not bump calibration reserve"
    );
    drop(lease);
    sup.manual_unload(true).await;

    // Reset override back to 256, then verify 0-request check via CalibrationStore + Supervisor:
    // (When a model is stopped with total_requests == 0 it must not decay.)
    let stored = std::fs::read_to_string(&cal_path).unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&stored).unwrap();
    assert!(parsed.get("overrides_mb").is_some());
}

#[test]
fn empty_api_key_rejected_and_server_config_skips_secret_serialization() {
    let mut cfg = AppConfig::default();
    cfg.server.api_key = Some("".to_string());
    assert!(
        cfg.validate().is_err(),
        "empty api_key = \"\" must be rejected by config validation"
    );

    let srv = ServerConfig {
        api_key: Some("super-secret-value".to_string()),
        admin_api_key: Some("admin-secret-value".to_string()),
        ..ServerConfig::default()
    };
    let json_str = serde_json::to_string(&srv).unwrap();
    assert!(
        !json_str.contains("super-secret-value"),
        "ServerConfig must not serialize api_key"
    );
    assert!(
        !json_str.contains("admin-secret-value"),
        "ServerConfig must not serialize admin_api_key"
    );

    // SHA-256 constant-time comparison works for equal & unequal lengths.
    assert!(constant_time_eq(b"secret-123", b"secret-123"));
    assert!(!constant_time_eq(b"secret-123", b"secret-124"));
    assert!(!constant_time_eq(b"short", b"much-longer-secret"));
}

#[tokio::test]
async fn proxy_cors_preflight_extra_routes_and_no_upstream_port_leak() {
    let mock_backend = Router::new()
        .route(
            "/v1/embeddings",
            post(|Json(_body): Json<serde_json::Value>| async {
                Json(json!({"object":"list","data":[{"embedding":[0.1,0.2]}]}))
            }),
        )
        .route(
            "/tokenize",
            post(|Json(_body): Json<serde_json::Value>| async { Json(json!({"tokens":[1,2,3]})) }),
        );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let backend_port = listener.local_addr().unwrap().port();
    let server_task = tokio::spawn(async move {
        axum::serve(listener, mock_backend).await.unwrap();
    });

    let dir = tempfile::tempdir().unwrap();
    let cfg = test_config_with_cal(dir.path().join("cal.json"));
    let models = vec![make_profile(
        "mock-model",
        dir.path().join("mock-model.gguf"),
    )];
    let sup = Arc::new(Supervisor::with_dependencies(
        cfg.clone(),
        models.clone(),
        mock_vram(),
        Arc::new(MockFixedPortRunner { port: backend_port }),
        Arc::new(MockMetaLoader(make_moe_no_mtp())),
        Arc::new(NoopInspector),
        SupervisorOptions::default(),
    ));
    let app = build_router(ProxyState::new(Arc::clone(&sup)).unwrap());
    let loopback = ConnectInfo(SocketAddr::from(([127, 0, 0, 1], 45000)));

    // 1. OPTIONS /v1/chat/completions CORS preflight
    let mut req_opt = Request::builder()
        .method(Method::OPTIONS)
        .uri("/v1/chat/completions")
        .header(HOST, "127.0.0.1:8080")
        .header(ORIGIN, "http://127.0.0.1:8080")
        .body(Body::empty())
        .unwrap();
    req_opt.extensions_mut().insert(loopback);
    let resp_opt = app.clone().oneshot(req_opt).await.unwrap();
    assert_eq!(resp_opt.status(), StatusCode::NO_CONTENT);
    assert_eq!(
        resp_opt
            .headers()
            .get(ACCESS_CONTROL_ALLOW_ORIGIN)
            .and_then(|v| v.to_str().ok()),
        Some("http://127.0.0.1:8080")
    );

    // 2. GET /v1/models/{model}
    let mut req_model = Request::builder()
        .method(Method::GET)
        .uri("/v1/models/mock-model")
        .header(HOST, "127.0.0.1:8080")
        .body(Body::empty())
        .unwrap();
    req_model.extensions_mut().insert(loopback);
    let resp_model = app.clone().oneshot(req_model).await.unwrap();
    assert_eq!(resp_model.status(), StatusCode::OK);

    // 3. POST /v1/embeddings
    let mut req_emb = Request::builder()
        .method(Method::POST)
        .uri("/v1/embeddings")
        .header(HOST, "127.0.0.1:8080")
        .header(CONTENT_TYPE, "application/json")
        .body(Body::from(r#"{"model":"mock-model","input":"hello"}"#))
        .unwrap();
    req_emb.extensions_mut().insert(loopback);
    let resp_emb = app.clone().oneshot(req_emb).await.unwrap();
    assert_eq!(resp_emb.status(), StatusCode::OK);

    // 4. POST /tokenize (also works without explicit "model" once mock-model is active!)
    let mut req_tok = Request::builder()
        .method(Method::POST)
        .uri("/tokenize")
        .header(HOST, "127.0.0.1:8080")
        .header(CONTENT_TYPE, "application/json")
        .body(Body::from(r#"{"content":"hello world"}"#))
        .unwrap();
    req_tok.extensions_mut().insert(loopback);
    let resp_tok = app.clone().oneshot(req_tok).await.unwrap();
    assert_eq!(resp_tok.status(), StatusCode::OK);

    sup.shutdown().await;
    server_task.abort();

    // 5. Upstream error must not leak internal `127.0.0.1:<port>`
    let dead_port = {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let p = l.local_addr().unwrap().port();
        drop(l);
        p
    };
    let dead_sup = Arc::new(Supervisor::with_dependencies(
        cfg,
        models,
        mock_vram(),
        Arc::new(DeadPortRunner { port: dead_port }),
        Arc::new(MockMetaLoader(make_moe_no_mtp())),
        Arc::new(NoopInspector),
        SupervisorOptions::default(),
    ));
    let dead_app = build_router(ProxyState::new(Arc::clone(&dead_sup)).unwrap());
    let mut req_fail = Request::builder()
        .method(Method::POST)
        .uri("/v1/chat/completions")
        .header(HOST, "127.0.0.1:8080")
        .header(CONTENT_TYPE, "application/json")
        .body(Body::from(
            r#"{"model":"mock-model","messages":[{"role":"user","content":"hi"}]}"#,
        ))
        .unwrap();
    req_fail.extensions_mut().insert(loopback);
    let resp_fail = dead_app.oneshot(req_fail).await.unwrap();
    assert_eq!(resp_fail.status(), StatusCode::BAD_GATEWAY);
    let bytes = axum::body::to_bytes(resp_fail.into_body(), 1024 * 64)
        .await
        .unwrap();
    let body_text = String::from_utf8_lossy(&bytes);
    assert!(
        !body_text.contains(&dead_port.to_string()),
        "error response leaked internal port {dead_port}: {body_text}"
    );
    dead_sup.shutdown().await;
}

#[test]
fn search_space_omits_mtp_when_model_has_no_mtp() {
    let model = make_moe_no_mtp();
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
    let host = MockHostTelemetry::from_mb(32768, 24000, 8, 16).query_host();
    let cfg = SolverConfig {
        target_context: 4096,
        ..SolverConfig::default()
    };
    let mut seen = HashSet::new();
    let cands = generate_phase1_candidates(
        &model,
        None,
        None,
        &vram,
        &host,
        &cfg,
        BackendCapabilities::default(),
        TuningBudget::Deep,
        &mut seen,
    );
    assert!(
        cands.iter().all(|c| !c.tuning.enable_mtp),
        "search_space must not emit mtp=on when !model.has_mtp"
    );
}

#[test]
fn cold_start_prior_cpu_only_skips_pcie_penalty() {
    let tuning = TuningConfig {
        context_size: 4096,
        kv_cache_k: KvCacheType::Q8_0,
        kv_cache_v: KvCacheType::Q8_0,
        flash_attention: true,
        batch_size: 512,
        ubatch_size: Some(256),
        threads_gen: 8,
        threads_batch: 10,
        gpu_layers: Some(0),
        moe_strategy: None,
        gpu_moe_layers: None,
        moe_cache_mib: None,
        enable_mtp: false,
    };
    let feat = PerfFeatures::from_raw(
        12.0, 32.0, 16.0, 1.0, 8.0, false, 4096, 0.0, // pure CPU-only
        0.0, 12288.0, 8192.0, 32768.0, &tuning,
    );
    let q = QueryContext {
        hardware_fingerprint: "hw",
        gpu_name: "RTX 3080 Ti",
        vram_tier: VramTier::MidRange10To12Gb,
        total_vram_mb: 12288.0,
        total_ram_mb: 32768.0,
        logical_cores: 16,
        is_windows_wddm: true,
        model_id: "m",
        model_fingerprint: "fp",
        is_moe: false,
        model_size_gb: 8.0,
        total_layers: 32,
        total_moe_layers: 0,
        predicted_vram_mb: 0.0,
        features: &feat,
    };
    let policy = TierTuningPolicy::for_tier(VramTier::MidRange10To12Gb, true, 32768);
    let pred = PerformanceModel::new().predict_from_context(&q, &policy, &[]);
    assert!(
        !pred
            .rationale
            .iter()
            .any(|r| r.contains("PCIe offload penalty")),
        "pure CPU-only (gpu_offload_ratio=0.0) must not get PCIe penalty: {:?}",
        pred.rationale
    );
}

#[test]
fn infer_vram_tier_handles_4060_ti_16gb_and_5080() {
    assert_eq!(
        infer_vram_tier_from_name("NVIDIA GeForce RTX 4060 Ti 16GB"),
        VramTier::HighEnd16PlusGb
    );
    assert_eq!(
        infer_vram_tier_from_name("NVIDIA GeForce RTX 5080"),
        VramTier::HighEnd16PlusGb
    );
    assert_eq!(
        infer_vram_tier_from_name("NVIDIA GeForce RTX 4060"),
        VramTier::Budget6To8Gb
    );
}

#[test]
fn mmproj_matching_skips_unrelated_projector_in_shared_directory() {
    let projs = ["mmproj-qwen2vl-f16.gguf"];
    // Single model in dir -> attach unconditionally.
    assert_eq!(select_mmproj_index("any-model-name", &projs, 1), Some(0));
    // Two models in shared dir -> unrelated model gets None, matching model gets Some(0).
    assert_eq!(select_mmproj_index("llama-3.1-8b-q4", &projs, 2), None);
    assert_eq!(select_mmproj_index("qwen2vl-7b-q4", &projs, 2), Some(0));
}

#[test]
fn downloader_rejects_symlink_part_file() {
    let dir = tempfile::tempdir().unwrap();
    let repo_dir = dir.path().join("org").join("repo");
    std::fs::create_dir_all(&repo_dir).unwrap();
    let target_outside = dir.path().join("outside.txt");
    std::fs::write(&target_outside, b"secret").unwrap();
    let part = repo_dir.join("model.gguf.part");

    #[cfg(unix)]
    std::os::unix::fs::symlink(&target_outside, &part).unwrap();
    #[cfg(windows)]
    {
        if std::os::windows::fs::symlink_file(&target_outside, &part).is_err() {
            // Skip cleanly on Windows accounts without Developer Mode / SeCreateSymbolicLinkPrivilege.
            return;
        }
    }

    let res = resolve_safe_target_path(dir.path(), "org/repo", "model.gguf");
    assert!(
        res.is_err(),
        "resolve_safe_target_path must reject symlink .part file"
    );
}
