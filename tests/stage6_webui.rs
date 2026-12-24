use std::collections::{BTreeMap, HashMap};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use async_trait::async_trait;
use axum::body::Body;
use axum::extract::ConnectInfo;
use axum::http::header::{AUTHORIZATION, CONTENT_TYPE, LOCATION, RETRY_AFTER};
use axum::http::{Request, StatusCode};
use axum::routing::get;
use axum::Router;
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tower::ServiceExt;

use vram_orchestrator::config::{
    AppConfig, AutoYieldConfig, KvCacheType, ModelProfile, ServerConfig, SolverConfig,
    WddmGuardConfig,
};
use vram_orchestrator::gguf::{GgufModelInfo, LayerFootprint};
use vram_orchestrator::proxy::{build_router, ProxyState};
use vram_orchestrator::solver::MIB;
use vram_orchestrator::supervisor::{
    BackendLaunchSpec, BackendRunner, ModelMetadataLoader, ProcessInspector, RunningBackend,
    Supervisor, SupervisorError, SupervisorOptions,
};
use vram_orchestrator::vram::{MockVramProvider, VramInfo, VramProvider};

struct DummyInspector;
impl ProcessInspector for DummyInspector {
    fn process_name(&self, _pid: u32) -> Option<String> {
        None
    }
}

struct MapLoader {
    models: HashMap<PathBuf, GgufModelInfo>,
}

impl ModelMetadataLoader for MapLoader {
    fn load(&self, path: &Path) -> Result<GgufModelInfo> {
        self.models
            .get(path)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("missing fake model {}", path.display()))
    }
}

struct FakeRunning {
    base_url: String,
    port: u16,
    shutdown_tx: Option<tokio::sync::oneshot::Sender<()>>,
}

#[async_trait]
impl RunningBackend for FakeRunning {
    fn base_url(&self) -> &str {
        &self.base_url
    }
    fn port(&self) -> u16 {
        self.port
    }
    async fn stop(&mut self) -> Result<()> {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        Ok(())
    }
}

struct FakeRunner {
    delay: Duration,
}

#[async_trait]
impl BackendRunner for FakeRunner {
    async fn start(
        &self,
        _spec: &BackendLaunchSpec,
    ) -> Result<Box<dyn RunningBackend>, SupervisorError> {
        if !self.delay.is_zero() {
            tokio::time::sleep(self.delay).await;
        }
        let app = Router::new().route("/health", get(|| async { StatusCode::OK }));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (tx, rx) = tokio::sync::oneshot::channel::<()>();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app)
                .with_graceful_shutdown(async move {
                    let _ = rx.await;
                })
                .await;
        });
        Ok(Box::new(FakeRunning {
            base_url: format!("http://{addr}"),
            port: addr.port(),
            shutdown_tx: Some(tx),
        }))
    }
}

struct TelemetryVramProvider {
    info: VramInfo,
    driver: Option<String>,
    temp: Option<u32>,
}

impl VramProvider for TelemetryVramProvider {
    fn query_gpu(&self, index: u32) -> Result<VramInfo> {
        Ok(VramInfo {
            index,
            ..self.info.clone()
        })
    }
    fn driver_version(&self) -> Result<Option<String>> {
        Ok(self.driver.clone())
    }
    fn temperature_c(&self, _index: u32) -> Result<Option<u32>> {
        Ok(self.temp)
    }
}

fn make_moe_model(path: &Path) -> GgufModelInfo {
    let layers = (0..8)
        .map(|i| LayerFootprint {
            index: i,
            dense_bytes: 80 * MIB,
            moe_expert_bytes: 200 * MIB,
            head_count_kv: 4,
            is_recurrent: false,
        })
        .collect();
    GgufModelInfo {
        path: path.to_path_buf(),
        shards: vec![path.to_path_buf()],
        version: 3,
        architecture: "qwen4exp".into(),
        name: Some("Test-WebUI-MoE".into()),
        file_type: Some(20),
        block_count: 8,
        context_length: 65536,
        embedding_length: 1024,
        head_count: 16,
        head_count_kv_per_layer: vec![4; 8],
        key_length: 64,
        value_length: 64,
        sliding_window: None,
        expert_count: 32,
        expert_used_count: 4,
        nextn_predict_layers: 0,
        has_mtp: false,
        mtp_layer_indices: Vec::new(),
        mtp_bytes: 0,
        tokenizer_model: Some("gpt2".into()),
        vocab_size: Some(32000),
        ssm: None,
        tensor_count: 80,
        total_weights_bytes: 8 * 280 * MIB + 200 * MIB,
        token_embd_bytes: 100 * MIB,
        per_layer_embd_bytes: 0,
        output_bytes: 100 * MIB,
        dense_layer_bytes: 8 * 80 * MIB,
        moe_expert_bytes: 8 * 200 * MIB,
        moe_layer_bytes: (0..8).map(|i| (i, 200 * MIB)).collect(),
        other_bytes: 0,
        layers,
        file_size_bytes: 2440 * MIB,
        parse_time_us: 10,
    }
}

fn setup_test_env(
    server_cfg: ServerConfig,
    delay: Duration,
    with_telemetry: bool,
) -> (Arc<Supervisor>, Router, tempfile::TempDir) {
    let tmp = tempfile::tempdir().unwrap();
    let model_file = tmp.path().join("qwen4-test.gguf");
    std::fs::write(&model_file, vec![0u8; 4096]).unwrap();
    let mmproj_file = tmp.path().join("mmproj-fake.gguf");
    std::fs::write(&mmproj_file, vec![0u8; 4096]).unwrap();
    let cal_file = tmp.path().join("cal.json");

    let mut models_map = HashMap::new();
    models_map.insert(model_file.clone(), make_moe_model(&model_file));

    let models = vec![ModelProfile {
        id: "qwen4".into(),
        path: model_file,
        backend: Some("llama_cpp".into()),
        draft_path: None,
        mmproj_path: Some(mmproj_file),
        mmproj_offload_cpu: false,
        target_context: Some(32768),
        min_context: Some(4096),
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
    }];

    let mut backends = BTreeMap::new();
    backends.insert("llama_cpp".to_string(), PathBuf::from("llama-server.exe"));

    let cfg = AppConfig {
        server: server_cfg,
        backends,
        solver: SolverConfig {
            target_context: 32768,
            min_context: 4096,
            max_context: 65536,
            kv_cache_preferences: vec![KvCacheType::Q8_0, KvCacheType::Q4_0],
            strict_gpu: true,
            ..Default::default()
        },
        auto_yield: AutoYieldConfig {
            enabled: true,
            min_vram_mb: 320,
            release_cooldown_sec: 22,
            force_lock_processes: vec!["cs2.exe".into()],
            ..Default::default()
        },
        wddm_guard: WddmGuardConfig {
            calibration_file: Some(cal_file),
            decay_after_clean_runs: 7,
            decay_step_mb: 192,
            ..Default::default()
        },
        models: models.clone(),
        ..Default::default()
    };

    let vram: Arc<dyn VramProvider> = if with_telemetry {
        Arc::new(TelemetryVramProvider {
            info: MockVramProvider::from_mb("RTX 3080 Ti Mock", 12288, 10240).info,
            driver: Some("566.14".into()),
            temp: Some(47),
        })
    } else {
        Arc::new(MockVramProvider::from_mb("Mock GPU", 12288, 10240))
    };

    let sup = Arc::new(Supervisor::with_dependencies(
        cfg,
        models,
        vram,
        Arc::new(FakeRunner { delay }),
        Arc::new(MapLoader { models: models_map }),
        Arc::new(DummyInspector),
        SupervisorOptions {
            vram_settle_timeout: Duration::ZERO,
            vram_poll_interval: Duration::from_millis(10),
            idle_check_interval: Duration::from_secs(60),
            auto_yield_poll_interval: Duration::from_secs(60),
        },
    ));
    let state = ProxyState::new(Arc::clone(&sup)).unwrap();
    let app = build_router(state);
    (sup, app, tmp)
}

fn req_with_peer(
    method: &str,
    uri: &str,
    peer: Option<SocketAddr>,
    auth: Option<&str>,
    body: Option<Value>,
) -> Request<Body> {
    let mut b = Request::builder().method(method).uri(uri);
    if let Some(tok) = auth {
        b = b.header(AUTHORIZATION, format!("Bearer {tok}"));
    }
    let body = match body {
        Some(v) => {
            b = b.header(CONTENT_TYPE, "application/json");
            Body::from(v.to_string())
        }
        None => Body::empty(),
    };
    let mut req = b.body(body).unwrap();
    if let Some(addr) = peer {
        req.extensions_mut().insert(ConnectInfo(addr));
    }
    req
}

async fn read_json(resp: axum::response::Response) -> Value {
    let bytes = axum::body::to_bytes(resp.into_body(), 2 * 1024 * 1024)
        .await
        .unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

#[tokio::test]
async fn dashboard_serves_html_on_loopback_and_blocks_non_loopback_or_missing_connect_info() {
    let (_sup, app, _tmp) = setup_test_env(
        ServerConfig {
            api_key: Some("super-secret-token".into()),
            admin_localhost_only: true,
            ..Default::default()
        },
        Duration::ZERO,
        true,
    );

    let loopback: SocketAddr = "127.0.0.1:50000".parse().unwrap();
    let remote: SocketAddr = "192.168.1.50:50000".parse().unwrap();

    // GET / works on loopback WITHOUT Authorization header (static HTML has no secrets).
    let resp = app
        .clone()
        .oneshot(req_with_peer("GET", "/", Some(loopback), None, None))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let ct = resp
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert!(ct.contains("text/html"), "unexpected content-type: {ct}");
    let bytes = axum::body::to_bytes(resp.into_body(), 2 * 1024 * 1024)
        .await
        .unwrap();
    let html = String::from_utf8(bytes.to_vec()).unwrap();
    assert!(html.contains("id=\"vram-dashboard\""));
    assert!(html.contains("vram-orchestrator"));
    assert!(!html.contains("super-secret-token"));
    assert!(
        !html.contains("http://"),
        "dashboard HTML must not contain http:// links"
    );
    assert!(
        !html.contains("https://"),
        "dashboard HTML must not contain https:// links"
    );

    // GET /ui redirects to /.
    let ui_resp = app
        .clone()
        .oneshot(req_with_peer("GET", "/ui", Some(loopback), None, None))
        .await
        .unwrap();
    assert!(ui_resp.status().is_redirection());
    assert_eq!(
        ui_resp
            .headers()
            .get(LOCATION)
            .and_then(|v| v.to_str().ok()),
        Some("/")
    );

    // Non-loopback rejected with 403 Forbidden.
    let remote_resp = app
        .clone()
        .oneshot(req_with_peer("GET", "/", Some(remote), None, None))
        .await
        .unwrap();
    assert_eq!(remote_resp.status(), StatusCode::FORBIDDEN);

    // Missing ConnectInfo fails closed with 403 Forbidden.
    let no_info_resp = app
        .oneshot(req_with_peer("GET", "/", None, None, None))
        .await
        .unwrap();
    assert_eq!(no_info_resp.status(), StatusCode::FORBIDDEN);
}

#[tokio::test]
async fn admin_status_includes_extended_telemetry_without_leaking_secrets() {
    let secret = "top-secret-api-key-12345";
    let admin_secret = "top-secret-admin-key-67890";
    let (_sup, app, _tmp) = setup_test_env(
        ServerConfig {
            api_key: Some(secret.into()),
            admin_api_key: Some(admin_secret.into()),
            admin_localhost_only: true,
            ..Default::default()
        },
        Duration::ZERO,
        true,
    );

    let loopback: SocketAddr = "127.0.0.1:50001".parse().unwrap();

    // Missing auth returns 401.
    let unauth = app
        .clone()
        .oneshot(req_with_peer(
            "GET",
            "/admin/status",
            Some(loopback),
            None,
            None,
        ))
        .await
        .unwrap();
    assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

    // Valid admin auth returns all new fields and never leaks key values.
    let resp = app
        .oneshot(req_with_peer(
            "GET",
            "/admin/status",
            Some(loopback),
            Some(admin_secret),
            None,
        ))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let raw = axum::body::to_bytes(resp.into_body(), 2 * 1024 * 1024)
        .await
        .unwrap();
    let raw_str = String::from_utf8(raw.to_vec()).unwrap();
    assert!(!raw_str.contains(secret));
    assert!(!raw_str.contains(admin_secret));

    let v: Value = serde_json::from_str(&raw_str).unwrap();
    assert_eq!(v["version"], env!("CARGO_PKG_VERSION"));
    assert_eq!(v["gpu"]["driver_version"], "566.14");
    assert_eq!(v["gpu"]["temperature_c"], 47);

    assert!(v["host"]["ram_total_mb"].as_f64().unwrap() > 0.0);
    assert!(v["host"]["ram_free_mb"].as_f64().unwrap() >= 0.0);
    assert!(v["host"]["physical_cores"].as_u64().unwrap() >= 1);
    assert!(v["host"]["logical_cores"].as_u64().unwrap() >= 1);
    assert!(v["host"]["auto_threads_t"].as_u64().unwrap() >= 1);
    assert!(v["host"]["auto_threads_tb"].as_u64().unwrap() >= 1);

    let models = v["models"].as_array().unwrap();
    assert_eq!(models.len(), 1);
    assert_eq!(models[0]["id"], "qwen4");
    assert_eq!(models[0]["backend"], "llama_cpp");
    assert_eq!(models[0]["desired_ctx"], 32768);
    assert_eq!(models[0]["mmproj_enabled"], true);
    assert!(models[0]["file_size_gb"].is_number());

    assert_eq!(v["auto_yield"]["min_vram_mb"], 320);
    assert_eq!(v["auto_yield"]["release_cooldown_sec"], 22);
    assert_eq!(v["auto_yield"]["force_lock_processes"], json!(["cs2.exe"]));

    assert_eq!(v["wddm_guard"]["decay_after_clean_runs"], 7);
    assert_eq!(v["wddm_guard"]["decay_step_mb"], 192);

    assert_eq!(v["security"]["auth_enabled"], true);
    assert_eq!(v["security"]["admin_localhost_only"], true);
}

#[tokio::test]
async fn admin_load_validates_unknown_locked_and_loads_detached() {
    let (sup, app, _tmp) = setup_test_env(
        ServerConfig {
            admin_localhost_only: true,
            ..Default::default()
        },
        Duration::from_millis(80),
        false,
    );

    let loopback: SocketAddr = "127.0.0.1:50002".parse().unwrap();

    // Unknown model -> 404 Not Found.
    let not_found = app
        .clone()
        .oneshot(req_with_peer(
            "POST",
            "/admin/load",
            Some(loopback),
            None,
            Some(json!({"model": "does-not-exist"})),
        ))
        .await
        .unwrap();
    assert_eq!(not_found.status(), StatusCode::NOT_FOUND);

    // Query parameter with active Game Lock -> 503 Service Unavailable with Retry-After.
    sup.manual_lock(Some(5), Some("Unit test lock".into()))
        .await;
    let locked = app
        .clone()
        .oneshot(req_with_peer(
            "POST",
            "/admin/load?model=qwen4",
            Some(loopback),
            None,
            None,
        ))
        .await
        .unwrap();
    assert_eq!(locked.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(locked.headers().get(RETRY_AFTER).is_some());
    let locked_body = read_json(locked).await;
    assert_eq!(locked_body["error"]["code"], "gpu_locked");

    // Unlock and trigger valid load -> 202 Accepted.
    sup.manual_unlock().await;
    let accepted = app
        .clone()
        .oneshot(req_with_peer(
            "POST",
            "/admin/load",
            Some(loopback),
            None,
            Some(json!({"model": "qwen4"})),
        ))
        .await
        .unwrap();
    assert_eq!(accepted.status(), StatusCode::ACCEPTED);
    let acc_body = read_json(accepted).await;
    assert_eq!(acc_body["status"], "loading");
    assert_eq!(acc_body["model"], "qwen4");

    // Wait for detached load task to reach Ready and release its lease.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    loop {
        let st = sup.admin_status();
        if st.state == vram_orchestrator::supervisor::RuntimePhase::Ready {
            let am = st.active_model.unwrap();
            assert_eq!(am.id, "qwen4");
            assert_eq!(am.active_requests, 0, "detached load must release lease");
            assert!(!st.launch_plan.unwrap().strategy.is_empty());
            break;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for Ready"
        );
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    // Calling POST /admin/load again when already Ready -> 200 OK already_ready.
    let ready_resp = app
        .oneshot(req_with_peer(
            "POST",
            "/admin/load?model=qwen4",
            Some(loopback),
            None,
            None,
        ))
        .await
        .unwrap();
    assert_eq!(ready_resp.status(), StatusCode::OK);
    let ready_body = read_json(ready_resp).await;
    assert_eq!(ready_body["status"], "already_ready");
    assert_eq!(ready_body["model"], "qwen4");

    sup.shutdown().await;
}
